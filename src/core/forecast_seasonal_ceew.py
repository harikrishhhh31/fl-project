"""
CEEW Seasonal Forecasting Script (60in/30out vs 600in/30out).

Runs seasonal forecasting pipeline on CEEW dataset (Bareilly & Mathura meters).
Evaluates both configurations:
  (a) lookback=60, horizon=30
  (b) lookback=600, horizon=30

Reports detailed metrics (MAE, RMSE, MAPE, WAPE) for:
  - Combined (All CEEW Meters)
  - Bareilly (BR meters)
  - Mathura (MH meters)

Saves models, loss curves, and CSV results to models/ and results/.
"""

import os
import sys
import argparse
import logging
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
from typing import List, Tuple, Dict

# Ensure workspace root is in sys.path
sys.path.insert(0, ".")

# Configure UTF-8 console output
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

from src.core.dataset import scale_features, SmartMeterDataset
from src.core.model import LSTMForecaster
from src.core.forecast_seasonal import create_seasonal_sequences, transform_with_scalers

def run_seasonal_forecasting_ceew(
    lookback_days: int = 60,
    horizon_days: int = 30,
    learning_rate: float = 0.0001,
    batch_size: int = 32,
    epochs: int = 100,
    patience: int = 10
) -> Dict[str, Dict]:
    """
    Runs CEEW seasonal forecasting pipeline for a given (lookback_days, horizon_days) configuration.
    Returns metrics broken down by Combined, Bareilly, and Mathura.
    """
    models_dir = os.path.abspath(os.path.join("models", "experiments", "baseline"))
    results_dir = os.path.abspath(os.path.join("results", "experiments", "baseline"))
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)

    parquet_path = os.path.abspath(os.path.join("data", "processed", "features.parquet"))
    if not os.path.exists(parquet_path):
        raise FileNotFoundError(f"CEEW feature Parquet not found at: {parquet_path}.")

    logger.info(f"\n{'='*80}\n STARTING CEEW SEASONAL FORECASTING ({lookback_days}in / {horizon_days}out, lr={learning_rate}) \n{'='*80}")
    df_features = pd.read_parquet(parquet_path)
    df_features["Date"] = pd.to_datetime(df_features["Date"])

    feature_cols = [
        "t_kWh", "day_of_week", "month", "is_weekend", "day_of_year",
        "lag_1", "lag_7", "lag_14", "rolling_7", "rolling_30", "meter_idx"
    ]
    target_col = "t_kWh"

    # 1. Per-meter sequence count check
    total_valid_seqs = 0
    valid_meters_count = 0
    for meter_id, group in df_features.groupby("meter"):
        n_rows = len(group)
        n_seq = max(0, n_rows - lookback_days - horizon_days + 1)
        if n_seq > 0:
            valid_meters_count += 1
            total_valid_seqs += n_seq

    print("\n" + "=" * 80)
    print(f" CEEW VALID WINDOW COUNTS (LOOKBACK={lookback_days}, HORIZON={horizon_days}) ".center(80, "="))
    print(f"Total Unique Meters in CEEW:        {df_features['meter'].nunique()}")
    print(f"Bareilly Meters (BR):               {df_features[df_features['meter'].str.startswith('BR')]['meter'].nunique()}")
    print(f"Mathura Meters (MH):                {df_features[df_features['meter'].str.startswith('MH')]['meter'].nunique()}")
    print(f"Meters with Valid Sequences (>0):  {valid_meters_count}")
    print(f"Total Valid Sliding Window Seqs:   {total_valid_seqs:,}")
    print("=" * 80 + "\n")

    # 2. Chronological 70/15/15 train/val/test split per meter
    logger.info("Performing chronological train/val/test split (70/15/15) per meter...")
    train_dfs, val_dfs, test_dfs = [], [], []

    for meter_id, group in df_features.groupby("meter"):
        group = group.sort_values(by="Date")
        n = len(group)
        train_end = int(n * 0.70)
        val_end = int(n * 0.85)

        train_dfs.append(group.iloc[:train_end])
        val_dfs.append(group.iloc[train_end:val_end])
        test_dfs.append(group.iloc[val_end:])

    train_df_raw = pd.concat(train_dfs, ignore_index=True)
    val_df_raw = pd.concat(val_dfs, ignore_index=True)
    test_df_raw = pd.concat(test_dfs, ignore_index=True)

    # 3. Fit scaling ONLY on training portion per meter
    logger.info("Scaling features per meter (fitted ONLY on training portion)...")
    train_df_scaled, scalers = scale_features(train_df_raw, feature_cols, target_col)
    val_df_scaled = transform_with_scalers(val_df_raw, feature_cols, target_col, scalers)
    test_df_scaled = transform_with_scalers(test_df_raw, feature_cols, target_col, scalers)

    # 4. Generate seasonal sequences (exclude_imputed=True)
    logger.info(f"Generating seasonal sequences ({lookback_days}in/{horizon_days}out, exclude_imputed=True)...")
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

    if test_X_list:
        test_X = np.concatenate(test_X_list, axis=0)
        test_y = np.concatenate(test_y_list, axis=0)
    else:
        test_X = np.empty((0, lookback_days, len(feature_cols) - 1))
        test_y = np.empty((0, horizon_days))

    logger.info(f"Sequence shapes -> Train X: {train_X.shape}, Val X: {val_X.shape}, Test X: {test_X.shape}")

    if len(train_X) == 0:
        logger.error(f"Cannot train model: Train set sequence count is 0 for CEEW {lookback_days}in/{horizon_days}out.")
        empty_res = {"MAE": float("nan"), "RMSE": float("nan"), "MAPE": float("nan"), "WAPE": float("nan")}
        return {
            "Config": f"{lookback_days}in/{horizon_days}out",
            "Trainable": False,
            "TotalSequences": total_valid_seqs,
            "TrainSequences": 0,
            "BestEpoch": "N/A",
            "Combined": empty_res,
            "Bareilly": empty_res,
            "Mathura": empty_res
        }

    train_dataset = SmartMeterDataset(train_X, train_y)
    val_dataset = SmartMeterDataset(val_X, val_y)
    test_dataset = SmartMeterDataset(test_X, test_y)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    # 5. Instantiate LSTMForecaster
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Using device: {device}")

    num_meters = df_features["meter_idx"].nunique()
    num_continuous_features = len(feature_cols) - 1 # 10 continuous features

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

    # 6. Training loop with early stopping
    logger.info(f"Starting LSTM model training for CEEW ({lookback_days}in / {horizon_days}out) with lr={learning_rate}...")
    best_val_loss = float("inf")
    best_epoch = 0
    patience_counter = 0
    best_model_state = None

    train_losses, val_losses = [], []

    print("\n" + "=" * 70)
    print(f" CEEW PER-EPOCH LOSS LOGGING ({lookback_days}in/{horizon_days}out, lr={learning_rate}) ".center(70, "="))
    print(f"{'Epoch':<10} | {'Train MSE':<18} | {'Val MSE':<18} | {'Status':<15}")
    print("-" * 70)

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
        if len(val_loader.dataset) > 0:
            with torch.no_grad():
                for batch_x, batch_y in val_loader:
                    batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                    x_cont = batch_x[:, :, :-1]
                    m_idx = batch_x[:, 0, -1].long()
                    outputs = model(x_cont, m_idx)
                    loss = criterion(outputs, batch_y)
                    running_val_loss += loss.item() * batch_x.size(0)
            epoch_val_loss = running_val_loss / len(val_loader.dataset)
        else:
            epoch_val_loss = epoch_train_loss

        val_losses.append(epoch_val_loss)

        status_str = ""
        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            best_epoch = epoch + 1
            best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
            status_str = "<-- BEST"
        else:
            patience_counter += 1

        print(f"Epoch {epoch+1:03d}/{epochs:03d} | {epoch_train_loss:<18.6f} | {epoch_val_loss:<18.6f} | {status_str}", flush=True)

        if patience_counter >= patience:
            logger.info(f"Early stopping triggered at epoch {epoch+1}. Restoring best weights from epoch {best_epoch}.")
            break

    print("=" * 70 + "\n")

    if best_model_state is not None:
        model.load_state_dict(best_model_state)

    # 7. Evaluate test set per city (Combined, Bareilly, Mathura)
    logger.info("Evaluating CEEW model on test set by city...")
    model.eval()
    all_preds = []
    with torch.no_grad():
        for batch_x, _ in test_loader:
            batch_x = batch_x.to(device)
            x_cont = batch_x[:, :, :-1]
            m_idx = batch_x[:, 0, -1].long()
            outputs = model(x_cont, m_idx)
            all_preds.append(outputs.cpu().numpy())

    city_metrics = {}
    if all_preds:
        test_preds = np.concatenate(all_preds, axis=0)
        inverse_preds = np.zeros_like(test_preds)
        inverse_trues = np.zeros_like(test_y)

        for i in range(len(test_meters)):
            meter_id = test_meters[i]
            if meter_id in scalers:
                _, target_scaler = scalers[meter_id]
                inverse_preds[i] = target_scaler.inverse_transform(test_preds[i].reshape(-1, 1)).flatten()
                inverse_trues[i] = target_scaler.inverse_transform(test_y[i].reshape(-1, 1)).flatten()

        test_meters_arr = np.array(test_meters)

        def calc_metrics(trues, preds):
            mae = float(np.mean(np.abs(trues - preds)))
            rmse = float(np.sqrt(np.mean((trues - preds) ** 2)))
            wape = float((mae / np.mean(trues)) * 100) if np.mean(trues) > 0 else 0.0
            mask = np.abs(trues) >= 0.1
            mape = float(np.mean(np.abs((trues[mask] - preds[mask]) / trues[mask])) * 100) if np.sum(mask) > 0 else 0.0
            return {"MAE": mae, "RMSE": rmse, "MAPE": mape, "WAPE": wape}

        # Combined
        city_metrics["Combined"] = calc_metrics(inverse_trues, inverse_preds)

        # Bareilly (BR)
        br_mask = np.array([m.startswith("BR") for m in test_meters_arr])
        if np.sum(br_mask) > 0:
            city_metrics["Bareilly"] = calc_metrics(inverse_trues[br_mask], inverse_preds[br_mask])
        else:
            city_metrics["Bareilly"] = {"MAE": float("nan"), "RMSE": float("nan"), "MAPE": float("nan"), "WAPE": float("nan")}

        # Mathura (MH)
        mh_mask = np.array([m.startswith("MH") for m in test_meters_arr])
        if np.sum(mh_mask) > 0:
            city_metrics["Mathura"] = calc_metrics(inverse_trues[mh_mask], inverse_preds[mh_mask])
        else:
            city_metrics["Mathura"] = {"MAE": float("nan"), "RMSE": float("nan"), "MAPE": float("nan"), "WAPE": float("nan")}

    # 8. Save artifacts
    model_save_path = os.path.join(models_dir, f"seasonal_{lookback_days}in_{horizon_days}out.pt")
    torch.save(model.state_dict(), model_save_path)

    results_csv_path = os.path.join(results_dir, f"ceew_seasonal_{lookback_days}in_{horizon_days}out_results.csv")
    res_rows = []
    for grp, m in city_metrics.items():
        res_rows.append({
            "Config": f"{lookback_days}in/{horizon_days}out",
            "Group": grp,
            "MAE": m["MAE"],
            "RMSE": m["RMSE"],
            "MAPE": m["MAPE"],
            "WAPE": m["WAPE"],
            "BestEpoch": best_epoch
        })
    pd.DataFrame(res_rows).to_csv(results_csv_path, index=False)
    logger.info(f"Saved CEEW results to: {results_csv_path}")

    return {
        "Config": f"{lookback_days}in/{horizon_days}out",
        "Trainable": True,
        "TotalSequences": total_valid_seqs,
        "TrainSequences": len(train_X),
        "BestEpoch": best_epoch,
        "Combined": city_metrics.get("Combined", {}),
        "Bareilly": city_metrics.get("Bareilly", {}),
        "Mathura": city_metrics.get("Mathura", {})
    }

def main():
    parser = argparse.ArgumentParser(description="Run CEEW Seasonal Forecasting (60in/30out & 600in/30out)")
    parser.add_argument("--lookback", type=int, default=None, help="Lookback window days")
    parser.add_argument("--horizon", type=int, default=30, help="Forecast horizon days")
    args = parser.parse_args()

    results_summary = []

    if args.lookback is not None:
        res = run_seasonal_forecasting_ceew(lookback_days=args.lookback, horizon_days=args.horizon)
        results_summary.append(res)
    else:
        # Run BOTH configurations in sequence
        logger.info("Running CEEW Configuration 1: 60in / 30out...")
        res_60 = run_seasonal_forecasting_ceew(lookback_days=60, horizon_days=30)
        results_summary.append(res_60)

        logger.info("Running CEEW Configuration 2: 600in / 30out...")
        res_600 = run_seasonal_forecasting_ceew(lookback_days=600, horizon_days=30)
        results_summary.append(res_600)

    # Print Side-by-Side Comparison Table
    print("\n" + "=" * 105)
    print(" CEEW SEASONAL FORECASTING SIDE-BY-SIDE COMPARISON (BAREILLY vs MATHURA) ".center(105, "="))
    print(f"{'Config':<12} | {'Group':<12} | {'Trainable?':<10} | {'Total Seqs':<12} | {'Best Epoch':<10} | {'MAE (kWh)':<10} | {'RMSE (kWh)':<10} | {'WAPE (%)':<10}")
    print("-" * 105)

    for r in results_summary:
        cfg = r["Config"]
        trainable_str = "YES" if r.get("Trainable", False) else "NO"
        seqs = f"{r.get('TotalSequences', 0):,}"
        epoch = str(r.get("BestEpoch", "N/A"))

        if r.get("Trainable", False):
            for grp_name in ["Combined", "Bareilly", "Mathura"]:
                m = r.get(grp_name, {})
                mae_s = f"{m.get('MAE', float('nan')):.4f}"
                rmse_s = f"{m.get('RMSE', float('nan')):.4f}"
                wape_s = f"{m.get('WAPE', float('nan')):.2f}%"
                print(f"{cfg:<12} | {grp_name:<12} | {trainable_str:<10} | {seqs:<12} | {epoch:<10} | {mae_s:<10} | {rmse_s:<10} | {wape_s:<10}")
        else:
            print(f"{cfg:<12} | {'All Groups':<12} | {trainable_str:<10} | {seqs:<12} | {epoch:<10} | {'N/A':<10} | {'N/A':<10} | {'N/A':<10}")

    print("=" * 105 + "\n")

if __name__ == "__main__":
    main()
