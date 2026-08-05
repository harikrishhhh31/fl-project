"""
LCL Seasonal Forecasting Script (Optimized Learning Rate lr=0.0001).

Adapts seasonal forecasting from src/core/forecast_seasonal.py to LCL data.
Supports configurable lookback_days and horizon_days (e.g. 60in/30out and 600in/30out).
Trains a single multi-meter LSTMForecaster with meter embeddings (nn.Embedding), Adam lr=0.0001,
MSE loss, early stopping patience=10, and chronological 70/15/15 per-meter split.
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
from typing import List, Tuple, Dict, Optional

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

def run_seasonal_forecasting_lcl(
    lookback_days: int = 60,
    horizon_days: int = 30,
    learning_rate: float = 0.0001,
    batch_size: int = 32,
    epochs: int = 100,
    patience: int = 10
) -> Dict[str, float]:
    """
    Runs LCL seasonal forecasting pipeline for a given (lookback_days, horizon_days) configuration.
    """
    models_dir = os.path.abspath(os.path.join("models", "lcl"))
    results_dir = os.path.abspath(os.path.join("results", "lcl"))
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)

    parquet_path = os.path.abspath(os.path.join("data", "lcl", "processed", "features_lcl.parquet"))
    if not os.path.exists(parquet_path):
        raise FileNotFoundError(f"LCL feature Parquet not found at: {parquet_path}. Run feature_engineering_lcl.py first.")

    logger.info(f"\n{'='*80}\n STARTING LCL SEASONAL FORECASTING ({lookback_days}in / {horizon_days}out, lr={learning_rate}) \n{'='*80}")
    df_features = pd.read_parquet(parquet_path)
    df_features["Date"] = pd.to_datetime(df_features["Date"])

    feature_cols = [
        "t_kWh", "day_of_week", "month", "is_weekend", "day_of_year",
        "lag_1", "lag_7", "lag_14", "rolling_7", "rolling_30",
        "is_time_of_use", "meter_idx"
    ]
    target_col = "t_kWh"

    # 1. Compute and print per-meter valid window counts & Train vs Val date ranges
    print("\n" + "=" * 80)
    print(f" PER-METER VALID WINDOW COUNTS (LOOKBACK={lookback_days}, HORIZON={horizon_days}) ".center(80, "="))
    print(f"{'Meter ID':<20} | {'Total Daily Rows':<20} | {'Valid Sequences':<20}")
    print("-" * 80)

    meter_seq_counts = {}
    total_valid_seqs = 0
    valid_meters_count = 0

    for meter_id, group in df_features.groupby("meter"):
        n_rows = len(group)
        n_seq = max(0, n_rows - lookback_days - horizon_days + 1)
        meter_str = str(meter_id)
        meter_seq_counts[meter_str] = n_seq
        if n_seq > 0:
            valid_meters_count += 1
            total_valid_seqs += n_seq

    print(f"Total Unique Meters in Dataset:     {df_features['meter'].nunique()}")
    print(f"Meters with Valid Sequences (>0):  {valid_meters_count}")
    print(f"Total Valid Sliding Window Seqs:   {total_valid_seqs:,}")
    print("=" * 80 + "\n")

    # Diagnostic date range printing for sample meters
    sample_meters = ["MAC000006", "MAC000019", "MAC000028", "MAC000055"]
    print("=" * 80)
    print(" TRAIN VS VAL SPLIT DATE RANGES (SAMPLE METERS) ".center(80, "="))
    print(f"{'Meter ID':<15} | {'Train Date Range':<32} | {'Val Date Range':<32}")
    print("-" * 80)
    for sm in sample_meters:
        g = df_features[df_features["meter"] == sm].sort_values("Date")
        n = len(g)
        tr_end = int(n * 0.70)
        va_end = int(n * 0.85)

        tr_m = g.iloc[:tr_end]
        va_m = g.iloc[tr_end:va_end]

        if not tr_m.empty and not va_m.empty:
            tr_range = f"{tr_m['Date'].min().strftime('%Y-%m-%d')} to {tr_m['Date'].max().strftime('%Y-%m-%d')}"
            va_range = f"{va_m['Date'].min().strftime('%Y-%m-%d')} to {va_m['Date'].max().strftime('%Y-%m-%d')}"
            print(f"{sm:<15} | {tr_range:<32} | {va_range:<32}")
    print("=" * 80 + "\n", flush=True)

    if total_valid_seqs < 200:
        logger.warning(
            f"INSUFFICIENT DATA WARNING: Total valid sequences ({total_valid_seqs}) is below 200 "
            f"for configuration {lookback_days}in/{horizon_days}out. Model training may be unreliable."
        )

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

    # 4. Generate seasonal sliding sequences (exclude_imputed=True)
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
        logger.error(f"Cannot train model: Train set sequence count is 0 for {lookback_days}in/{horizon_days}out.")
        return {
            "Config": f"{lookback_days}in/{horizon_days}out",
            "MAE": float("nan"),
            "RMSE": float("nan"),
            "MAPE": float("nan"),
            "TotalSequences": total_valid_seqs,
            "TrainSequences": 0,
            "BestEpoch": "N/A",
            "Trainable": False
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
    num_continuous_features = len(feature_cols) - 1 # 11 continuous features (including is_time_of_use)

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

    # 6. Training loop with early stopping (printing EVERY epoch)
    logger.info(f"Starting LSTM model training ({lookback_days}in / {horizon_days}out) with lr={learning_rate}...")
    best_val_loss = float("inf")
    best_epoch = 0
    patience_counter = 0
    best_model_state = None

    train_losses, val_losses = [], []

    print("\n" + "=" * 70)
    print(f" FULL PER-EPOCH LOSS LOGGING (lr={learning_rate}) ".center(70, "="))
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

    # 7. Evaluate test set and inverse transform
    logger.info("Evaluating model on test set...")
    model.eval()
    all_preds = []
    with torch.no_grad():
        for batch_x, _ in test_loader:
            batch_x = batch_x.to(device)
            x_cont = batch_x[:, :, :-1]
            m_idx = batch_x[:, 0, -1].long()
            outputs = model(x_cont, m_idx)
            all_preds.append(outputs.cpu().numpy())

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

        t_arr = inverse_trues
        p_arr = inverse_preds
        mae = float(np.mean(np.abs(t_arr - p_arr)))
        rmse = float(np.sqrt(np.mean((t_arr - p_arr) ** 2)))

        valid_mape_mask = np.abs(t_arr) >= 0.1
        if np.sum(valid_mape_mask) > 0:
            mape = float(np.mean(np.abs((t_arr[valid_mape_mask] - p_arr[valid_mape_mask]) / t_arr[valid_mape_mask])) * 100)
        else:
            mape = 0.0
    else:
        mae, rmse, mape = float("nan"), float("nan"), float("nan")

    # 8. Save artifacts
    model_save_path = os.path.join(models_dir, f"seasonal_{lookback_days}in_{horizon_days}out.pt")
    torch.save(model.state_dict(), model_save_path)
    logger.info(f"Saved LCL model checkpoint to: {model_save_path}")

    loss_plot_path = os.path.join(results_dir, f"seasonal_{lookback_days}in_{horizon_days}out_loss.png")
    plt.figure(figsize=(10, 6))
    plt.plot(train_losses, label="Train MSE Loss", color="#1f77b4")
    plt.plot(val_losses, label="Val MSE Loss", color="#ff7f0e")
    plt.title(f"LCL Seasonal ({lookback_days}in / {horizon_days}out, lr={learning_rate}) Loss")
    plt.xlabel("Epochs")
    plt.ylabel("MSE Loss")
    plt.legend()
    plt.grid(True)
    plt.savefig(loss_plot_path, dpi=150)
    plt.close()
    logger.info(f"Saved loss curve plot to: {loss_plot_path}")

    results_csv_path = os.path.join(results_dir, f"seasonal_{lookback_days}in_{horizon_days}out_results.csv")
    df_res = pd.DataFrame([{
        "Config": f"{lookback_days}in/{horizon_days}out",
        "MAE": mae,
        "RMSE": rmse,
        "MAPE": mape,
        "LearningRate": learning_rate,
        "TrainSequences": len(train_X),
        "ValSequences": len(val_X),
        "TestSequences": len(test_X),
        "BestEpoch": best_epoch
    }])
    df_res.to_csv(results_csv_path, index=False)
    logger.info(f"Saved test results to: {results_csv_path}")

    print("\n" + "=" * 80)
    print(f" LCL SEASONAL FORECASTING ({lookback_days}in / {horizon_days}out) RESULTS ".center(80, "="))
    print(f"Learning Rate: {learning_rate}")
    print(f"Best Epoch:    {best_epoch}")
    print(f"MAE (kWh):     {mae:.4f}")
    print(f"RMSE (kWh):    {rmse:.4f}")
    print(f"MAPE (%):      {mape:.2f}%")
    print("=" * 80 + "\n")

    return {
        "Config": f"{lookback_days}in/{horizon_days}out",
        "MAE": mae,
        "RMSE": rmse,
        "MAPE": mape,
        "TotalSequences": total_valid_seqs,
        "TrainSequences": len(train_X),
        "BestEpoch": best_epoch,
        "Trainable": True
    }

def main():
    parser = argparse.ArgumentParser(description="Run LCL Seasonal Forecasting Pipeline")
    parser.add_argument("--lookback", type=int, default=None, help="Lookback window days")
    parser.add_argument("--horizon", type=int, default=30, help="Forecast horizon days")
    parser.add_argument("--lr", type=float, default=0.0001, help="Learning rate override")
    args = parser.parse_args()

    results_summary = []

    if args.lookback is not None:
        res = run_seasonal_forecasting_lcl(lookback_days=args.lookback, horizon_days=args.horizon, learning_rate=args.lr)
        results_summary.append(res)
    else:
        # Run BOTH configurations in sequence as required by prompt
        logger.info("Running Configuration 1: 60in / 30out with lr=0.0001...")
        res_60 = run_seasonal_forecasting_lcl(lookback_days=60, horizon_days=30, learning_rate=0.0001)
        results_summary.append(res_60)

        logger.info("Running Configuration 2: 600in / 30out with lr=0.0001...")
        res_600 = run_seasonal_forecasting_lcl(lookback_days=600, horizon_days=30, learning_rate=0.0001)
        results_summary.append(res_600)

    # Print Side-by-Side Comparison Table
    print("\n" + "=" * 90)
    print(" LCL SEASONAL FORECASTING SIDE-BY-SIDE CONFIGURATION COMPARISON ".center(90, "="))
    print(f"{'Configuration':<18} | {'Trainable?':<12} | {'Total Seqs':<14} | {'Best Epoch':<12} | {'MAE (kWh)':<12} | {'RMSE (kWh)':<12}")
    print("-" * 90)

    for r in results_summary:
        cfg = r["Config"]
        trainable_str = "YES" if r.get("Trainable", False) else "NO"
        seqs = f"{r.get('TotalSequences', 0):,}"
        epoch = str(r.get("BestEpoch", "N/A"))
        mae_str = f"{r['MAE']:.4f}" if not np.isnan(r["MAE"]) else "N/A"
        rmse_str = f"{r['RMSE']:.4f}" if not np.isnan(r["RMSE"]) else "N/A"

        print(f"{cfg:<18} | {trainable_str:<12} | {seqs:<14} | {epoch:<12} | {mae_str:<12} | {rmse_str:<12}")

    print("=" * 90 + "\n")

if __name__ == "__main__":
    main()
