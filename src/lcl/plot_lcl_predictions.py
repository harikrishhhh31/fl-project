"""
LCL Predicted vs Actual Line Chart Generator.

Loads the trained LCL seasonal model (models/lcl/seasonal_60in_30out.pt),
evaluates on test meters, and produces a multi-panel visual artifact:
1. 2x2 Grid of 30-day connected trajectories for 4 representative LCL meters
   (High, Medium-High, Medium-Low, Low consumption tiers) with shaded error gaps.
2. Horizon Error Trend Line (Day 1 to Day 30 MAE/RMSE across test horizon).
3. Overall Aggregated Test Load trajectory (Mean Actual vs Mean Predicted).

Saves result to results/lcl/lcl_predicted_vs_actual_lines.png.
"""

import os
import sys
import logging
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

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

def generate_lcl_line_charts():
    logger.info("Starting LCL Predicted vs Actual Line Chart Generation...")

    models_dir = os.path.abspath(os.path.join("models", "lcl"))
    results_dir = os.path.abspath(os.path.join("results", "lcl"))
    os.makedirs(results_dir, exist_ok=True)

    model_path = os.path.join(models_dir, "seasonal_60in_30out.pt")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model checkpoint not found at: {model_path}")

    parquet_path = os.path.abspath(os.path.join("data", "lcl", "processed", "features_lcl.parquet"))
    if not os.path.exists(parquet_path):
        raise FileNotFoundError(f"Features Parquet not found at: {parquet_path}")

    df_features = pd.read_parquet(parquet_path)
    df_features["Date"] = pd.to_datetime(df_features["Date"])

    feature_cols = [
        "t_kWh", "day_of_week", "month", "is_weekend", "day_of_year",
        "lag_1", "lag_7", "lag_14", "rolling_7", "rolling_30",
        "is_time_of_use", "meter_idx"
    ]
    target_col = "t_kWh"
    lookback_days = 60
    horizon_days = 30

    # 1. Chronological split (70/15/15) per meter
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
    test_df_raw = pd.concat(test_dfs, ignore_index=True)

    train_df_scaled, scalers = scale_features(train_df_raw, feature_cols, target_col)
    test_df_scaled = transform_with_scalers(test_df_raw, feature_cols, target_col, scalers)

    # 2. Load model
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

    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    # 3. Predict per test meter
    meter_results = {}
    horizon_errors = []

    for meter_id, group in test_df_scaled.groupby("meter"):
        X_m, y_m = create_seasonal_sequences(
            group, feature_cols, target_col, lookback_days, horizon_days, exclude_imputed=True
        )
        if len(X_m) == 0:
            continue

        # Take first valid test sequence for trajectory plot
        x_seq = torch.tensor(X_m[0:1], dtype=torch.float32).to(device)
        x_cont = x_seq[:, :, :-1]
        m_idx = x_seq[:, 0, -1].long()

        with torch.no_grad():
            pred_scaled = model(x_cont, m_idx).cpu().numpy()[0]

        true_scaled = y_m[0]

        # Inverse transform
        _, target_scaler = scalers[str(meter_id)]
        pred_actual = target_scaler.inverse_transform(pred_scaled.reshape(-1, 1)).flatten()
        true_actual = target_scaler.inverse_transform(true_scaled.reshape(-1, 1)).flatten()

        # Dates for this 30-day window
        # Target dates start after lookback_days
        raw_dates = group["Date"].iloc[lookback_days:lookback_days + horizon_days].values
        if len(raw_dates) < horizon_days:
            dates = pd.date_range(start="2013-11-01", periods=horizon_days, freq="D")
        else:
            dates = pd.to_datetime(raw_dates)

        mae = np.mean(np.abs(true_actual - pred_actual))
        rmse = np.sqrt(np.mean((true_actual - pred_actual) ** 2))
        avg_load = np.mean(true_actual)

        meter_results[str(meter_id)] = {
            "dates": dates,
            "true": true_actual,
            "pred": pred_actual,
            "mae": mae,
            "rmse": rmse,
            "avg_load": avg_load
        }

        # Collect horizon-wise errors across all windows for this meter
        with torch.no_grad():
            for window_idx in range(len(X_m)):
                x_seq_w = torch.tensor(X_m[window_idx:window_idx+1], dtype=torch.float32).to(device)
                p_s = model(x_seq_w[:, :, :-1], x_seq_w[:, 0, -1].long()).cpu().numpy()[0]
                p_a = target_scaler.inverse_transform(p_s.reshape(-1, 1)).flatten()
                t_a = target_scaler.inverse_transform(y_m[window_idx].reshape(-1, 1)).flatten()
                horizon_errors.append(np.abs(t_a - p_a))

    # 4. Select 4 representative meters spanning consumption tiers
    sorted_meters = sorted(meter_results.keys(), key=lambda m: meter_results[m]["avg_load"], reverse=True)
    if len(sorted_meters) >= 4:
        selected_meters = [
            sorted_meters[0],                         # High consumption
            sorted_meters[len(sorted_meters) // 3],     # Medium-High consumption
            sorted_meters[2 * len(sorted_meters) // 3], # Medium-Low consumption
            sorted_meters[-1]                         # Low consumption
        ]
    else:
        selected_meters = sorted_meters

    tier_names = ["High Consumption", "Medium-High Consumption", "Medium-Low Consumption", "Low Consumption"]

    # 5. Plot Multi-panel visualization
    fig = plt.figure(figsize=(16, 12))
    plt.subplots_adjust(hspace=0.35, wspace=0.25)

    # Panels 1-4: 2x2 grid for representative meters
    for i, m_id in enumerate(selected_meters):
        ax = fig.add_subplot(2, 2, i + 1)
        res = meter_results[m_id]
        days = np.arange(1, horizon_days + 1)

        ax.plot(days, res["true"], label="Actual Load (kWh)", color="#1f77b4", linewidth=2.2, marker="o", markersize=4)
        ax.plot(days, res["pred"], label="Predicted Load (kWh)", color="#ff7f0e", linewidth=2.2, linestyle="--", marker="s", markersize=4)

        # Shaded difference region
        ax.fill_between(days, res["true"], res["pred"], color="#ff7f0e", alpha=0.2, label="Difference (Error)")

        ax.set_title(f"{tier_names[i]} (Meter {m_id})\nMAE: {res['mae']:.2f} kWh | RMSE: {res['rmse']:.2f} kWh | Avg Load: {res['avg_load']:.2f} kWh", fontsize=11, fontweight="bold")
        ax.set_xlabel("Forecast Horizon Day (1 to 30)")
        ax.set_ylabel("Daily Electricity Consumption (kWh)")
        ax.legend(loc="upper right", fontsize=9)
        ax.grid(True, linestyle=":", alpha=0.6)

    plot_path1 = os.path.join(results_dir, "lcl_sample_meters_predicted_vs_actual.png")
    plt.savefig(plot_path1, dpi=200, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved representative sample meters plot to: {plot_path1}")

    # Plot 2: Horizon-wise Error Trajectory & Aggregated Load Comparison
    fig2, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    # Ax1: Error per forecast horizon day
    if horizon_errors:
        horizon_matrix = np.array(horizon_errors) # Shape: (N_windows, 30)
        mean_mae_per_day = np.mean(horizon_matrix, axis=0)
        rmse_per_day = np.sqrt(np.mean(horizon_matrix ** 2, axis=0))
        days = np.arange(1, horizon_days + 1)

        ax1.plot(days, mean_mae_per_day, label="Mean Absolute Error (MAE)", color="#e377c2", linewidth=2.5, marker="o")
        ax1.plot(days, rmse_per_day, label="Root Mean Squared Error (RMSE)", color="#d62728", linewidth=2.5, linestyle="--", marker="^")
        ax1.set_title("Forecast Error Across 30-Day Horizon (Day 1 to Day 30)", fontsize=12, fontweight="bold")
        ax1.set_xlabel("Forecast Horizon Day")
        ax1.set_ylabel("Error (kWh)")
        ax1.legend(loc="upper left")
        ax1.grid(True, linestyle=":", alpha=0.6)

    # Ax2: Overall Aggregated Mean Trajectory across all test meters
    all_trues = np.array([res["true"] for res in meter_results.values()])
    all_preds = np.array([res["pred"] for res in meter_results.values()])
    mean_true = np.mean(all_trues, axis=0)
    mean_pred = np.mean(all_preds, axis=0)
    days = np.arange(1, horizon_days + 1)

    ax2.plot(days, mean_true, label="Mean Actual Load (All Test Meters)", color="#1f77b4", linewidth=2.5, marker="o")
    ax2.plot(days, mean_pred, label="Mean Predicted Load (All Test Meters)", color="#ff7f0e", linewidth=2.5, linestyle="--", marker="s")
    ax2.fill_between(days, mean_true, mean_pred, color="#ff7f0e", alpha=0.25, label="Mean Difference / Error Gap")
    ax2.set_title("Aggregated 30-Day Consumption (Actual vs Predicted)", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Forecast Horizon Day")
    ax2.set_ylabel("Average Daily Load per Household (kWh)")
    ax2.legend(loc="upper right")
    ax2.grid(True, linestyle=":", alpha=0.6)

    plt.tight_layout()
    plot_path2 = os.path.join(results_dir, "lcl_horizon_error_and_aggregated_lines.png")
    plt.savefig(plot_path2, dpi=200, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved horizon error and aggregated comparison plot to: {plot_path2}")

    print("\n" + "=" * 80)
    print(" LCL LINE CHART GENERATION COMPLETE ".center(80, "="))
    print(f"Sample Meters Plot:   {plot_path1}")
    print(f"Aggregated & Error:   {plot_path2}")
    print("=" * 80 + "\n")

if __name__ == "__main__":
    generate_lcl_line_charts()
