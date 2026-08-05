"""
EXPERIMENT RESULT: Predicting deviation from rolling_30 baseline instead of raw t_kWh did not meaningfully reduce prediction smoothing/under-tracking of volatility compared to direct raw-value prediction. Concluded as a negative result -- kept for reference, not used in the active pipeline.

Standalone Delta Forecasting Experiment (60-Day Lookback / 30-Day Horizon).
"""

import os
import logging
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from typing import List, Tuple, Dict

from src.core.dataset import SmartMeterDataset
from src.core.model import LSTMForecaster

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

def scale_features_delta(
    df: pd.DataFrame, 
    feature_cols: List[str], 
    target_col: str = "target_delta", 
    meter_col: str = "meter"
) -> Tuple[pd.DataFrame, Dict[str, Tuple[MinMaxScaler, MinMaxScaler]]]:
    """
    Fits separate MinMaxScaler per meter on continuous features and target_delta.
    """
    df = df.copy()
    scale_cols = [col for col in feature_cols if col != "meter_idx"]
    
    df[scale_cols] = df[scale_cols].astype(np.float32)
    df[target_col] = df[target_col].astype(np.float32)
    if "meter_idx" in df.columns:
        df["meter_idx"] = df["meter_idx"].astype(np.int32)
        
    scalers = {}

    for meter_id, group in df.groupby(meter_col):
        feat_scaler = MinMaxScaler()
        feat_scaler.fit(group[scale_cols].values)

        target_scaler = MinMaxScaler()
        target_scaler.fit(group[[target_col]].values)

        scalers[str(meter_id)] = (feat_scaler, target_scaler)

        df.loc[group.index, scale_cols] = feat_scaler.transform(group[scale_cols].values)
        df.loc[group.index, target_col] = target_scaler.transform(group[[target_col]].values).flatten()

    return df, scalers

def transform_with_scalers_delta(
    df: pd.DataFrame, 
    feature_cols: List[str], 
    target_col: str, 
    scalers: Dict[str, Tuple[MinMaxScaler, MinMaxScaler]], 
    meter_col: str = "meter"
) -> pd.DataFrame:
    """
    Transforms a DataFrame using pre-fitted per-meter scalers.
    """
    df = df.copy()
    scale_cols = [col for col in feature_cols if col != "meter_idx"]

    df[scale_cols] = df[scale_cols].astype(np.float32)
    df[target_col] = df[target_col].astype(np.float32)

    for meter_id, group in df.groupby(meter_col):
        meter_str = str(meter_id)
        if meter_str in scalers:
            feat_scaler, target_scaler = scalers[meter_str]
            df.loc[group.index, scale_cols] = feat_scaler.transform(group[scale_cols].values)
            df.loc[group.index, target_col] = target_scaler.transform(group[[target_col]].values).flatten()

    return df

def create_delta_sequences(
    df: pd.DataFrame,
    feature_cols: List[str],
    target_col: str = "target_delta",
    raw_target_col: str = "t_kWh",
    baseline_col: str = "rolling_30",
    lookback_days: int = 60,
    horizon_days: int = 30,
    exclude_imputed: bool = True
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Generates sliding window sequences for delta prediction, alongside raw t_kWh and rolling_30 baseline targets.
    """
    X_list, y_delta_list, y_raw_list, y_base_list = [], [], [], []

    for meter_id, group in df.groupby("meter"):
        group = group.sort_values(by="Date")
        n_rows = len(group)

        if n_rows < (lookback_days + horizon_days):
            continue

        feat_values = group[feature_cols].values
        delta_values = group[target_col].values
        raw_values = group[raw_target_col].values
        base_values = group[baseline_col].values

        if "is_imputed" in group.columns:
            imputed_values = group["is_imputed"].values.astype(bool)
        else:
            imputed_values = np.zeros(n_rows, dtype=bool)

        for i in range(n_rows - lookback_days - horizon_days + 1):
            target_imputed = imputed_values[i + lookback_days : i + lookback_days + horizon_days]
            if exclude_imputed and np.any(target_imputed):
                continue

            X_list.append(feat_values[i : i + lookback_days])
            y_delta_list.append(delta_values[i + lookback_days : i + lookback_days + horizon_days])
            y_raw_list.append(raw_values[i + lookback_days : i + lookback_days + horizon_days])
            y_base_list.append(base_values[i + lookback_days : i + lookback_days + horizon_days])

    if not X_list:
        return np.empty((0, lookback_days, len(feature_cols))), np.empty((0, horizon_days)), np.empty((0, horizon_days)), np.empty((0, horizon_days))

    return np.array(X_list), np.array(y_delta_list), np.array(y_raw_list), np.array(y_base_list)

def run_delta_experiment():
    logger.info("Starting isolated Delta Prediction (t_kWh - rolling_30) Experiment...")

    processed_dir = os.path.join("data", "processed")
    features_path = os.path.join(processed_dir, "features.parquet")
    if not os.path.exists(features_path):
        raise FileNotFoundError(f"Features Parquet not found at {features_path}.")

    df_features = pd.read_parquet(features_path)
    df_features["Date"] = pd.to_datetime(df_features["Date"])

    # Compute target_delta = t_kWh - rolling_30 per meter
    df_features["target_delta"] = df_features["t_kWh"] - df_features["rolling_30"]

    # Identify continuous feature columns dynamically from df_features
    known_non_features = ["Date", "meter", "is_imputed", "target_delta"]
    feature_cols = [c for c in df_features.columns if c not in known_non_features]
    if "meter_idx" in feature_cols:
        feature_cols.remove("meter_idx")
        feature_cols.append("meter_idx")

    target_col = "target_delta"
    lookback_days = 60
    horizon_days = 30
    train_split = 0.70
    val_split = 0.15
    batch_size = 32
    epochs = 100
    learning_rate = 0.0005

    logger.info(f"Feature columns used: {feature_cols}")

    # Chronological train/val/test split per meter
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

    # Fit scaling ONLY on train_df_raw
    train_df_scaled, scalers = scale_features_delta(train_df_raw, feature_cols, target_col)
    val_df_scaled = transform_with_scalers_delta(val_df_raw, feature_cols, target_col, scalers)
    test_df_scaled = transform_with_scalers_delta(test_df_raw, feature_cols, target_col, scalers)

    # Generate sequence sets
    train_X, train_y_delta, _, _ = create_delta_sequences(
        train_df_scaled, feature_cols, target_col, "t_kWh", "rolling_30", lookback_days, horizon_days, exclude_imputed=True
    )
    val_X, val_y_delta, _, _ = create_delta_sequences(
        val_df_scaled, feature_cols, target_col, "t_kWh", "rolling_30", lookback_days, horizon_days, exclude_imputed=True
    )

    test_X_list, test_y_delta_list, test_y_raw_list, test_y_base_list, test_meters = [], [], [], [], []
    for meter_id, group in test_df_scaled.groupby("meter"):
        raw_group = test_df_raw[test_df_raw["meter"] == meter_id].sort_values(by="Date")
        
        scaled_group = group.copy()
        scaled_group["raw_t_kWh"] = raw_group["t_kWh"].values
        scaled_group["raw_rolling_30"] = raw_group["rolling_30"].values

        X_m, y_delta_m, y_raw_m, y_base_m = create_delta_sequences(
            scaled_group, feature_cols, target_col, "raw_t_kWh", "raw_rolling_30", lookback_days, horizon_days, exclude_imputed=True
        )
        if len(X_m) > 0:
            test_X_list.append(X_m)
            test_y_delta_list.append(y_delta_m)
            test_y_raw_list.append(y_raw_m)
            test_y_base_list.append(y_base_m)
            test_meters.extend([str(meter_id)] * len(X_m))

    test_X = np.concatenate(test_X_list, axis=0)
    test_y_delta = np.concatenate(test_y_delta_list, axis=0)
    test_y_raw = np.concatenate(test_y_raw_list, axis=0)      # True unscaled t_kWh
    test_y_base = np.concatenate(test_y_base_list, axis=0)    # Unscaled rolling_30 baseline

    logger.info(f"Delta Sequences -> Train X: {train_X.shape}, Val X: {val_X.shape}, Test X: {test_X.shape}")

    train_dataset = SmartMeterDataset(train_X, train_y_delta)
    val_dataset = SmartMeterDataset(val_X, val_y_delta)
    test_dataset = SmartMeterDataset(test_X, test_y_delta)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    num_meters = df_features["meter_idx"].nunique()
    num_continuous_features = len(feature_cols) - 1

    model = LSTMForecaster(
        num_features=num_continuous_features,
        lookback=lookback_days,
        num_meters=num_meters,
        horizon=horizon_days,
        lstm_units=48,
        dense_units=32,
        dropout=0.2,
        embedding_dim=8
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.MSELoss()

    logger.info("Training LSTMForecaster on target_delta...")
    best_val_loss = float("inf")
    best_epoch = 0
    patience = 10
    patience_counter = 0
    best_model_state = None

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

        if (epoch + 1) % 5 == 0 or epoch == 0:
            logger.info(f"Epoch {epoch+1:03d}/{epochs} - Train Loss: {epoch_train_loss:.6f} - Val Loss: {epoch_val_loss:.6f}")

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

    model.eval()
    all_preds_delta = []
    with torch.no_grad():
        for batch_x, _ in test_loader:
            batch_x = batch_x.to(device)
            x_cont = batch_x[:, :, :-1]
            m_idx = batch_x[:, 0, -1].long()
            outputs = model(x_cont, m_idx)
            all_preds_delta.append(outputs.cpu().numpy())

    test_preds_delta = np.concatenate(all_preds_delta, axis=0)

    inverse_preds_delta = np.zeros_like(test_preds_delta)
    for i in range(len(test_meters)):
        meter_id = test_meters[i]
        _, target_scaler = scalers[meter_id]
        inverse_preds_delta[i] = target_scaler.inverse_transform(test_preds_delta[i].reshape(-1, 1)).flatten()

    reconstructed_preds_kWh = inverse_preds_delta + test_y_base
    true_kWh = test_y_raw

    all_indices = list(range(len(test_meters)))
    br_indices = [i for i, m in enumerate(test_meters) if m.startswith("BR")]
    mh_indices = [i for i, m in enumerate(test_meters) if m.startswith("MH")]

    def compute_metrics(indices, group_name=""):
        if not indices:
            return 0.0, 0.0, 0.0, 0
        t = true_kWh[indices]
        p = reconstructed_preds_kWh[indices]
        mae = float(np.mean(np.abs(t - p)))
        rmse = float(np.sqrt(np.mean((t - p) ** 2)))

        valid_mape_mask = np.abs(t) >= 0.1
        excluded_count = int(np.sum(~valid_mape_mask))

        if np.sum(valid_mape_mask) > 0:
            mape = float(np.mean(np.abs((t[valid_mape_mask] - p[valid_mape_mask]) / t[valid_mape_mask])) * 100)
        else:
            mape = 0.0

        return mae, rmse, mape, excluded_count

    mae_comb, rmse_comb, mape_comb, _ = compute_metrics(all_indices, "Combined")
    mae_br, rmse_br, mape_br, _ = compute_metrics(br_indices, "Bareilly (BR)")
    mae_mh, rmse_mh, mape_mh, _ = compute_metrics(mh_indices, "Mathura (MH)")

    example_meters = ["BR04", "MH03", "BR06"]
    results_dir = os.path.join("results", "experiments", "archive")
    os.makedirs(results_dir, exist_ok=True)
    examples_plot_path = os.path.join(results_dir, "seasonal_delta_examples.png")

    plt.figure(figsize=(14, 4 * len(example_meters)))
    colors_actual = ["#2ca02c", "#1f77b4", "#9467bd"]
    colors_pred = ["#d62728", "#ff7f0e", "#bcbd22"]

    for idx_m, meter_id in enumerate(example_meters):
        plt.subplot(len(example_meters), 1, idx_m + 1)
        meter_indices = [idx for idx, m in enumerate(test_meters) if m == meter_id]
        if meter_indices:
            idx_sample = meter_indices[len(meter_indices) // 2]
            horizon_days_range = range(1, horizon_days + 1)

            plt.plot(
                horizon_days_range, 
                true_kWh[idx_sample], 
                label=f"Actual Load ({meter_id})", 
                color=colors_actual[idx_m % 3], 
                marker='o', 
                linewidth=2
            )
            plt.plot(
                horizon_days_range, 
                reconstructed_preds_kWh[idx_sample], 
                label=f"Reconstructed Pred ({meter_id})", 
                color=colors_pred[idx_m % 3], 
                linestyle="--", 
                marker='x', 
                linewidth=2
            )
            plt.title(f"Month-3 (30-Day) Delta Reconstructed Trajectory: Smart Meter {meter_id}")
            plt.xlabel("Horizon Day (1-30)")
            plt.ylabel("Electricity Load (kWh)")
            plt.xticks(range(1, horizon_days + 1, 2))
            plt.legend()
            plt.grid(True, linestyle=":")

    plt.tight_layout()
    plt.savefig(examples_plot_path, dpi=150)
    plt.close()
    logger.info(f"Saved delta reconstructed trajectory plot to: {examples_plot_path}")

    print("\n" + "=" * 85)
    print(" EXPERIMENTAL SEASONAL DELTA PREDICTION (t_kWh - rolling_30) RESULTS ".center(85, "="))
    print(f"{'Group':<20} | {'MAE (kWh)':<15} | {'RMSE (kWh)':<15} | {'MAPE (%)':<15}")
    print("-" * 85)
    print(f"{'Combined':<20} | {mae_comb:<15.4f} | {rmse_comb:<15.4f} | {mape_comb:<15.2f}%")
    print(f"{'Bareilly (BR)':<20} | {mae_br:<15.4f} | {rmse_br:<15.4f} | {mape_br:<15.2f}%")
    print(f"{'Mathura (MH)':<20} | {mae_mh:<15.4f} | {rmse_mh:<15.4f} | {mape_mh:<15.2f}%")
    print("=" * 85 + "\n")

    return {
        "Combined": (mae_comb, rmse_comb, mape_comb),
        "Bareilly": (mae_br, rmse_br, mape_br),
        "Mathura": (mae_mh, rmse_mh, mape_mh)
    }

if __name__ == "__main__":
    run_delta_experiment()
