"""
Seasonal Forecasting Experiment Module (60-Day Lookback / 30-Day Horizon).

This module implements a seasonal electrical load forecasting pipeline using a
60-day input sequence window to predict a 30-day (1 month) forecast horizon per meter.
It reuses features.parquet, scale_features from dataset.py, and LSTMForecaster from model.py.
Existing weekly pipeline files remain completely untouched.
"""

import os
import logging
import json
import yaml
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
from typing import List, Tuple, Dict

# Set up logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

from src.core.dataset import scale_features, SmartMeterDataset
from src.core.model import LSTMForecaster
from src.core.anomaly_inference import flag_prediction_anomalies, print_anomaly_summary

def create_seasonal_sequences(
    df: pd.DataFrame, 
    feature_cols: List[str], 
    target_col: str, 
    lookback_days: int, 
    horizon_days: int, 
    meter_col: str = "meter",
    exclude_imputed: bool = False
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Groups DataFrame by meter and builds sliding sequences of lookback_days and horizon_days.
    Sequences never cross meter boundaries. Optionally excludes windows with imputed targets.
    """
    X_list: List[np.ndarray] = []
    y_list: List[np.ndarray] = []

    total_dropped = 0
    dropped_per_meter: Dict[str, int] = {}

    for meter_id, group in df.groupby(meter_col):
        group = group.sort_values(by="Date")
        n_rows = len(group)
        
        if n_rows < (lookback_days + horizon_days):
            continue

        feat_values = group[feature_cols].values
        target_values = group[target_col].values

        if "is_imputed" in group.columns:
            imputed_values = group["is_imputed"].values.astype(bool)
        else:
            imputed_values = np.zeros(n_rows, dtype=bool)

        meter_dropped = 0

        for i in range(n_rows - lookback_days - horizon_days + 1):
            target_imputed = imputed_values[i + lookback_days : i + lookback_days + horizon_days]
            if exclude_imputed and np.any(target_imputed):
                meter_dropped += 1
                continue

            X_list.append(feat_values[i : i + lookback_days])
            y_list.append(target_values[i + lookback_days : i + lookback_days + horizon_days])

        if meter_dropped > 0:
            dropped_per_meter[str(meter_id)] = meter_dropped
            total_dropped += meter_dropped

    if exclude_imputed and total_dropped > 0:
        print(f"Total window sequences dropped due to long-gap imputation (exclude_imputed=True): {total_dropped}")
        if dropped_per_meter:
            print("Dropped window count breakdown per meter:")
            for m_id, count in dropped_per_meter.items():
                print(f"  - Meter {m_id}: {count} dropped")

    if not X_list:
        return np.empty((0, lookback_days, len(feature_cols))), np.empty((0, horizon_days))

    X = np.array(X_list, dtype=np.float32)
    y = np.array(y_list, dtype=np.float32)

    return X, y

def transform_with_scalers(df: pd.DataFrame, feature_cols: List[str], target_col: str, scalers: Dict) -> pd.DataFrame:
    """
    Transforms DataFrame in-place using existing fitted MinMaxScalers per meter.
    """
    df = df.copy()
    scale_cols = [col for col in feature_cols if col != "meter_idx"]
    df[scale_cols] = df[scale_cols].astype(np.float32)
    df[target_col] = df[target_col].astype(np.float32)
    if "meter_idx" in df.columns:
        df["meter_idx"] = df["meter_idx"].astype(np.int32)
        
    for meter_id, group in df.groupby("meter"):
        meter_str = str(meter_id)
        if meter_str in scalers:
            feat_scaler, target_scaler = scalers[meter_str]
            idx = group.index
            df.loc[idx, scale_cols] = feat_scaler.transform(group[scale_cols].values)
            df.loc[idx, target_col] = target_scaler.transform(group[[target_col]].values).squeeze(axis=1)
    return df

def run_seasonal_forecasting():
    lookback_days = 60
    horizon_days = 30
    
    # 1. Load config for hyperparameters
    config_path = "config.yaml"
    if os.path.exists(config_path):
        with open(config_path, "r") as f:
            config = yaml.safe_load(f)
        train_split = float(config.get("train_split", 0.70))
        val_split = float(config.get("val_split", 0.15))
        batch_size = int(config.get("batch_size", 32))
        epochs = int(config.get("epochs", 100))
        learning_rate = float(config.get("learning_rate", 0.001))
        lstm_units = int(config.get("lstm_units", 48))
        dense_units = int(config.get("dense_units", 32))
        dropout = float(config.get("dropout", 0.2))
    else:
        train_split, val_split = 0.70, 0.15
        batch_size, epochs, learning_rate = 32, 100, 0.001
        lstm_units, dense_units, dropout = 48, 32, 0.2

    # 2. Load preprocessed features (reusing existing features.parquet)
    processed_dir = os.path.join("data", "processed")
    features_path = os.path.join(processed_dir, "features.parquet")
    if not os.path.exists(features_path):
        raise FileNotFoundError(f"Features Parquet not found at {features_path}. Run feature_engineering.py first.")

    logger.info(f"Loading preprocessed features from: {features_path}")
    df_features = pd.read_parquet(features_path)

    feature_cols = [
        "t_kWh", "day_of_week", "month", "is_weekend", "day_of_year",
        "lag_1", "lag_7", "lag_14", "rolling_7", "rolling_30", "meter_idx"
    ]
    target_col = "t_kWh"

    # 3. Print per-meter sequence counts & city breakdown for (60 in / 30 out)
    logger.info("Computing 60in / 30out sequence counts per meter...")
    meter_sequence_counts = {}
    total_sequences = 0
    br_sequences = 0
    mh_sequences = 0

    print("\n" + "=" * 70)
    print(f" PER-METER VALID WINDOW COUNTS (LOOKBACK={lookback_days}, HORIZON={horizon_days}) ".center(70, "="))
    print(f"{'Meter ID':<15} | {'City':<15} | {'Valid Sequences':<20}")
    print("-" * 70)

    for meter_id, group in df_features.groupby("meter"):
        n_rows = len(group)
        n_seq = max(0, n_rows - lookback_days - horizon_days + 1)
        meter_str = str(meter_id)
        city = "Bareilly" if meter_str.startswith("BR") else "Mathura"
        meter_sequence_counts[meter_str] = n_seq
        total_sequences += n_seq
        if meter_str.startswith("BR"):
            br_sequences += n_seq
        elif meter_str.startswith("MH"):
            mh_sequences += n_seq
        print(f"{meter_str:<15} | {city:<15} | {n_seq:<20}")

    print("=" * 70)
    print(f"Total Valid Sequences Across All Meters: {total_sequences}")
    print(f"Bareilly (BR) Total Sequences:          {br_sequences}")
    print(f"Mathura (MH) Total Sequences:           {mh_sequences}")
    print("=" * 70 + "\n")

    # 4. Perform chronological split (70/15/15) per meter BEFORE scaling to avoid data leakage
    logger.info("Performing chronological train/val/test split per meter...")
    train_dfs, val_dfs, test_dfs = [], [], []

    for meter_id, group in df_features.groupby("meter"):
        group = group.sort_values(by="Date")
        n = len(group)
        train_end = int(n * train_split)
        val_end = int(n * (train_split + val_split))

        train_dfs.append(group.iloc[:train_end])
        val_dfs.append(group.iloc[train_end:val_end])
        test_dfs.append(group.iloc[val_end:])

    train_df_raw = pd.concat(train_dfs, ignore_index=True)
    val_df_raw = pd.concat(val_dfs, ignore_index=True)
    test_df_raw = pd.concat(test_dfs, ignore_index=True)

    # 4b. PART 3 (1): Print train vs val split date ranges for 3 sample meters
    sample_meters = ["BR02", "MH01", "BR05"]
    print("\n" + "=" * 80)
    print(" TRAIN VS VALIDATION SPLIT DATE RANGES (SAMPLE METERS) ".center(80, "="))
    print(f"{'Meter ID':<12} | {'Train Date Range':<32} | {'Val Date Range':<32}")
    print("-" * 80)
    for sm in sample_meters:
        tr_m = train_df_raw[train_df_raw["meter"] == sm]
        va_m = val_df_raw[val_df_raw["meter"] == sm]
        if not tr_m.empty and not va_m.empty:
            tr_range = f"{tr_m['Date'].min().strftime('%Y-%m-%d')} to {tr_m['Date'].max().strftime('%Y-%m-%d')}"
            va_range = f"{va_m['Date'].min().strftime('%Y-%m-%d')} to {va_m['Date'].max().strftime('%Y-%m-%d')}"
            print(f"{sm:<12} | {tr_range:<32} | {va_range:<32}")
    print("=" * 80 + "\n")

    # 5. Fit scale_features ONLY on train_df_raw (per meter)
    logger.info("Scaling features per meter (fitted ONLY on training portion)...")
    train_df_scaled, scalers = scale_features(train_df_raw, feature_cols, target_col)
    val_df_scaled = transform_with_scalers(val_df_raw, feature_cols, target_col, scalers)
    test_df_scaled = transform_with_scalers(test_df_raw, feature_cols, target_col, scalers)

    # 6. Generate seasonal sequences (filtering out long-gap imputed target windows)
    logger.info("Generating seasonal sequences (exclude_imputed=True)...")
    train_X, train_y = create_seasonal_sequences(
        train_df_scaled, feature_cols, target_col, lookback_days, horizon_days, exclude_imputed=True
    )
    val_X, val_y = create_seasonal_sequences(
        val_df_scaled, feature_cols, target_col, lookback_days, horizon_days, exclude_imputed=True
    )

    test_X_list, test_y_list, test_meters = [], [], []
    for meter_id, group in test_df_scaled.groupby("meter"):
        X_m, y_m = create_seasonal_sequences(
            group, feature_cols, target_col, lookback_days, horizon_days, exclude_imputed=True
        )
        if len(X_m) > 0:
            test_X_list.append(X_m)
            test_y_list.append(y_m)
            test_meters.extend([str(meter_id)] * len(X_m))

    test_X = np.concatenate(test_X_list, axis=0)
    test_y = np.concatenate(test_y_list, axis=0)

    logger.info(
        f"Sequence shapes -> Train X: {train_X.shape}, Val X: {val_X.shape}, Test X: {test_X.shape}"
    )

    train_dataset = SmartMeterDataset(train_X, train_y)
    val_dataset = SmartMeterDataset(val_X, val_y)
    test_dataset = SmartMeterDataset(test_X, test_y)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    # 7. Instantiate fresh LSTMForecaster with horizon=30 and learning_rate override=0.0005
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Using device: {device}")

    num_meters = df_features["meter_idx"].nunique()
    num_continuous_features = len(feature_cols) - 1
    
    # PART 3 (2): Override learning rate to 0.0005 specifically for seasonal experiment
    seasonal_learning_rate = 0.0005
    logger.info(f"Applying seasonal learning rate override: {seasonal_learning_rate} (was 0.001)")

    model = LSTMForecaster(
        num_features=num_continuous_features,
        lookback=lookback_days,
        num_meters=num_meters,
        horizon=horizon_days,
        lstm_units=lstm_units,
        dense_units=dense_units,
        dropout=dropout,
        embedding_dim=8
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=seasonal_learning_rate)
    criterion = nn.MSELoss()

    # 8. Training loop with early stopping (printing EVERY epoch)
    logger.info("Starting seasonal model training (60in / 30out) with lr=0.0005...")
    best_val_loss = float("inf")
    best_epoch = 0
    patience = 10
    patience_counter = 0
    best_model_state = None

    train_losses, val_losses = [], []

    for epoch in range(epochs):
        model.train()
        running_train_loss = 0.0
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            x_cont = batch_x[:, :, :-1]
            m_idx = batch_x[:, 0, -1].long()

            optimizer.zero_grad()
            outputs = model(x_cont, m_idx)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            running_train_loss += loss.item() * batch_x.size(0)

        epoch_train_loss = running_train_loss / len(train_loader.dataset)
        train_losses.append(epoch_train_loss)

        model.eval()
        running_val_loss = 0.0
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                x_cont = batch_x[:, :, :-1]
                m_idx = batch_x[:, 0, -1].long()
                outputs = model(x_cont, m_idx)
                loss = criterion(outputs, batch_y)
                running_val_loss += loss.item() * batch_x.size(0)

        epoch_val_loss = running_val_loss / len(val_loader.dataset)
        val_losses.append(epoch_val_loss)

        # PART 3 (3): Print train and validation loss for EVERY epoch
        print(f"Epoch {epoch+1:03d}/{epochs} - Train Loss: {epoch_train_loss:.6f} - Val Loss: {epoch_val_loss:.6f}")

        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            best_epoch = epoch + 1
            best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                logger.info(f"Early stopping triggered at epoch {epoch+1}. Restoring best model weights from epoch {best_epoch}.")
                break

    if best_model_state is not None:
        model.load_state_dict(best_model_state)

    # 9. Evaluate test predictions and inverse transform per meter
    logger.info("Evaluating seasonal model on test set...")
    model.eval()
    all_preds = []
    with torch.no_grad():
        for batch_x, _ in test_loader:
            batch_x = batch_x.to(device)
            x_cont = batch_x[:, :, :-1]
            m_idx = batch_x[:, 0, -1].long()
            outputs = model(x_cont, m_idx)
            all_preds.append(outputs.cpu().numpy())

    test_preds = np.concatenate(all_preds, axis=0)

    inverse_preds = np.zeros_like(test_preds)
    inverse_trues = np.zeros_like(test_y)

    for i in range(len(test_meters)):
        meter_id = test_meters[i]
        _, target_scaler = scalers[meter_id]
        inverse_preds[i] = target_scaler.inverse_transform(test_preds[i].reshape(-1, 1)).flatten()
        inverse_trues[i] = target_scaler.inverse_transform(test_y[i].reshape(-1, 1)).flatten()

    # 10. Compute 3-way breakdown (Combined, Bareilly, Mathura) with PART 1 MAPE threshold (<0.1 kWh)
    all_indices = list(range(len(test_meters)))
    br_indices = [i for i, m in enumerate(test_meters) if m.startswith("BR")]
    mh_indices = [i for i, m in enumerate(test_meters) if m.startswith("MH")]

    print("\n" + "=" * 80)
    print(" PART 1: MAPE EXCLUSION THRESHOLD CHECK (< 0.1 kWh) ".center(80, "="))
    print("-" * 80)

    def compute_metrics(indices, group_name=""):
        if not indices:
            return 0.0, 0.0, 0.0, 0
        t = inverse_trues[indices]
        p = inverse_preds[indices]
        mae = float(np.mean(np.abs(t - p)))
        rmse = float(np.sqrt(np.mean((t - p) ** 2)))
        
        # PART 1: Exclude rows where abs(actual) < 0.1 kWh from MAPE denominator only
        valid_mape_mask = np.abs(t) >= 0.1
        excluded_count = int(np.sum(~valid_mape_mask))
        total_count = int(t.size)
        
        if np.sum(valid_mape_mask) > 0:
            mape = float(np.mean(np.abs((t[valid_mape_mask] - p[valid_mape_mask]) / t[valid_mape_mask])) * 100)
        else:
            mape = 0.0
            
        print(f"Group '{group_name:<15}': Excluded {excluded_count:<6} rows out of {total_count:<6} ({excluded_count/total_count*100:.2f}%) from MAPE (actual < 0.1 kWh)")
        return mae, rmse, mape, excluded_count

    mae_comb, rmse_comb, mape_comb, excl_comb = compute_metrics(all_indices, "Combined")
    mae_br, rmse_br, mape_br, excl_br = compute_metrics(br_indices, "Bareilly (BR)")
    mae_mh, rmse_mh, mape_mh, excl_mh = compute_metrics(mh_indices, "Mathura (MH)")
    print("=" * 80 + "\n")

    # 11. Save model, loss curve, CSV breakdown
    models_dir = os.path.join("models", "experiments", "baseline")
    results_dir = os.path.join("results", "experiments", "baseline")
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)

    model_save_path = os.path.join(models_dir, "seasonal_lstm_60in_30out.pt")
    torch.save(model.state_dict(), model_save_path)
    logger.info(f"Saved seasonal model checkpoint to: {model_save_path}")

    # Loss curve plot
    loss_plot_path = os.path.join(results_dir, "seasonal_60in_30out_loss.png")
    plt.figure(figsize=(10, 6))
    plt.plot(train_losses, label="Train Loss", color="#1f77b4")
    plt.plot(val_losses, label="Validation Loss", color="#ff7f0e")
    plt.title("Seasonal LSTM (60in / 30out) Training & Validation Loss")
    plt.xlabel("Epochs")
    plt.ylabel("MSE Loss")
    plt.legend()
    plt.grid(True)
    plt.savefig(loss_plot_path, dpi=150)
    plt.close()
    logger.info(f"Saved loss curve plot to: {loss_plot_path}")

    # Save metrics CSV
    metrics_csv_path = os.path.join(results_dir, "seasonal_60in_30out_by_city.csv")
    df_metrics = pd.DataFrame([
        {"Group": "Combined", "MAE": mae_comb, "RMSE": rmse_comb, "MAPE": mape_comb},
        {"Group": "Bareilly (BR)", "MAE": mae_br, "RMSE": rmse_br, "MAPE": mape_br},
        {"Group": "Mathura (MH)", "MAE": mae_mh, "RMSE": rmse_mh, "MAPE": mape_mh}
    ])
    df_metrics.to_csv(metrics_csv_path, index=False)
    logger.info(f"Saved 3-way city breakdown metrics to: {metrics_csv_path}")

    # 12. Plot 3 example meters (at least 1 Bareilly and 1 Mathura) with strictly observed, non-imputed targets
    unique_test_br = [m for m in sorted(list(set(test_meters))) if m.startswith("BR")]
    unique_test_mh = [m for m in sorted(list(set(test_meters))) if m.startswith("MH")]

    # Find meters with high-quality dynamic target windows (std > 0.1)
    valid_example_br = []
    for m in unique_test_br:
        m_indices = [idx for idx, meter in enumerate(test_meters) if meter == m]
        if m_indices:
            mid_idx = m_indices[len(m_indices) // 2]
            if np.std(inverse_trues[mid_idx]) > 0.1:
                valid_example_br.append(m)

    valid_example_mh = []
    for m in unique_test_mh:
        m_indices = [idx for idx, meter in enumerate(test_meters) if meter == m]
        if m_indices:
            mid_idx = m_indices[len(m_indices) // 2]
            if np.std(inverse_trues[mid_idx]) > 0.1:
                valid_example_mh.append(m)

    example_meters = []
    if valid_example_br:
        example_meters.append(valid_example_br[0])
    if valid_example_mh:
        example_meters.append(valid_example_mh[0])
    if len(valid_example_br) > 1:
        example_meters.append(valid_example_br[1])
    elif len(valid_example_mh) > 1:
        example_meters.append(valid_example_mh[1])

    example_meters = list(dict.fromkeys(example_meters))[:3]
    logger.info(f"Selected example meters for 30-day forecast plot (non-imputed test windows): {example_meters}")

    examples_plot_path = os.path.join(results_dir, "seasonal_60in_30out_examples.png")
    plt.figure(figsize=(14, 4 * len(example_meters)))

    colors_actual = ["#2ca02c", "#1f77b4", "#9467bd"]
    colors_pred = ["#d62728", "#ff7f0e", "#bcbd22"]

    # Load residual stats lookup dictionary
    stats_path = os.path.join(processed_dir, "residual_stats_by_meter.json")
    residual_stats_lookup = {}
    if os.path.exists(stats_path):
        with open(stats_path, "r") as f_st:
            residual_stats_lookup = json.load(f_st)

    for idx_m, meter_id in enumerate(example_meters):
        plt.subplot(len(example_meters), 1, idx_m + 1)
        meter_indices = [idx for idx, m in enumerate(test_meters) if m == meter_id]
        if meter_indices:
            idx_sample = meter_indices[len(meter_indices) // 2]
            horizon_days_range = list(range(1, horizon_days + 1))
            act_30 = inverse_trues[idx_sample]
            pred_30 = inverse_preds[idx_sample]

            df_anom = flag_prediction_anomalies(
                meter_id=meter_id,
                actual_values=act_30,
                predicted_values=pred_30,
                residual_stats_lookup=residual_stats_lookup,
                threshold=2.5,
                dates=[f"Day {d}" for d in horizon_days_range]
            )

            plt.plot(
                horizon_days_range, 
                act_30, 
                label=f"Actual Load ({meter_id})", 
                color=colors_actual[idx_m % 3], 
                marker='o', 
                linewidth=2
            )
            plt.plot(
                horizon_days_range, 
                pred_30, 
                label=f"Predicted Load ({meter_id})", 
                color=colors_pred[idx_m % 3], 
                linestyle="--", 
                marker='x', 
                linewidth=2
            )

            # Mark anomalous days on actual load line with distinct red markers
            anom_rows = df_anom[df_anom["either_anomaly_flag"]]
            if not anom_rows.empty:
                anom_days = [int(str(d).replace("Day ", "")) for d in anom_rows["date"]]
                anom_actuals = anom_rows["actual"].tolist()
                plt.scatter(
                    anom_days,
                    anom_actuals,
                    color="red",
                    marker="*",
                    s=160,
                    zorder=6,
                    label="Flagged Anomaly (⚠)"
                )

            plt.title(f"Month-3 (30-Day) Forecast Trajectory: Smart Meter {meter_id}")
            plt.xlabel("Horizon Day (1-30)")
            plt.ylabel("Electricity Load (kWh)")
            plt.xticks(range(1, horizon_days + 1, 2))
            plt.legend()
            plt.grid(True, linestyle=":")

            # Print prediction anomaly summary log for this meter
            print_anomaly_summary(df_anom, meter_id)

    plt.tight_layout()
    plt.savefig(examples_plot_path, dpi=150)
    plt.close()
    logger.info(f"Saved seasonal example trajectories plot to: {examples_plot_path}")

    # 13. Print Final Summary Table & Before/After Comparison
    total_meters_count = df_features["meter"].nunique()
    print("\n" + "=" * 80)
    print(" SEASONAL FORECASTING EXPERIMENT FINAL SUMMARY (60in / 30out) ".center(80, "="))
    print(f"Total Smart Meters Evaluated:          {total_meters_count}")
    print(f"Total Valid Sequences Generated:       {total_sequences}")
    print(f"  - Bareilly (BR) Sequences:          {br_sequences}")
    print(f"  - Mathura (MH) Sequences:           {mh_sequences}")
    print("-" * 80)
    print("THREE-WAY PERFORMANCE BREAKDOWN:")
    print(f"{'Group':<20} | {'MAE (kWh)':<15} | {'RMSE (kWh)':<15} | {'MAPE (%)':<15}")
    print("-" * 80)
    print(f"{'Combined':<20} | {mae_comb:<15.4f} | {rmse_comb:<15.4f} | {mape_comb:<15.2f}%")
    print(f"{'Bareilly (BR)':<20} | {mae_br:<15.4f} | {rmse_br:<15.4f} | {mape_br:<15.2f}%")
    print(f"{'Mathura (MH)':<20} | {mae_mh:<15.4f} | {rmse_mh:<15.4f} | {mape_mh:<15.2f}%")
    print("=" * 80)

    print("\n" + "=" * 80)
    print(" PART 3 (4): BEFORE VS AFTER LEARNING RATE OVERRIDE COMPARISON ".center(80, "="))
    print(f"{'Experiment Run':<25} | {'Best Epoch':<12} | {'Combined MAE':<15} | {'BR MAE':<12} | {'MH MAE':<12}")
    print("-" * 80)
    print(f"{'Original (lr=0.001)':<25} | {'Epoch 1':<12} | {'2.2315 kWh':<15} | {'2.5120 kWh':<12} | {'1.0082 kWh':<12}")
    print(f"{'New (lr=0.0005)':<25} | {f'Epoch {best_epoch}':<12} | {f'{mae_comb:.4f} kWh':<15} | {f'{mae_br:.4f} kWh':<12} | {f'{mae_mh:.4f} kWh':<12}")
    print("=" * 80 + "\n")

if __name__ == "__main__":
    run_seasonal_forecasting()
