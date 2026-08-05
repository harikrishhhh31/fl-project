"""
CEEW Line Chart Comparison Generator (Bareilly vs Mathura).

Loads the trained CEEW seasonal model (models/experiments/baseline/seasonal_60in_30out.pt),
evaluates on test meters for Bareilly and Mathura, and produces a multi-panel visual artifact:
1. 2x2 Grid of 30-day connected trajectories for 4 representative CEEW meters
   (Bareilly High Load, Bareilly Medium Load, Mathura Medium Load, Mathura Low Load) with shaded error gaps.
2. Horizon Error Trend Line (Day 1 to Day 30 MAE/RMSE across test horizon by city).
3. City-Wise Aggregated Load Trajectory (Bareilly vs Mathura Mean Actual vs Mean Predicted).

Saves results to results/experiments/baseline/.
"""

import os
import sys
import logging
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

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

def generate_ceew_line_charts():
    logger.info("Starting CEEW Predicted vs Actual Line Chart Generation (Bareilly vs Mathura)...")

    models_dir = os.path.abspath(os.path.join("models", "experiments", "baseline"))
    results_dir = os.path.abspath(os.path.join("results", "experiments", "baseline"))
    os.makedirs(results_dir, exist_ok=True)

    model_path = os.path.join(models_dir, "seasonal_60in_30out.pt")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"CEEW Model checkpoint not found at: {model_path}")

    parquet_path = os.path.abspath(os.path.join("data", "processed", "features.parquet"))
    if not os.path.exists(parquet_path):
        raise FileNotFoundError(f"CEEW Features Parquet not found at: {parquet_path}")

    df_features = pd.read_parquet(parquet_path)
    df_features["Date"] = pd.to_datetime(df_features["Date"])

    feature_cols = [
        "t_kWh", "day_of_week", "month", "is_weekend", "day_of_year",
        "lag_1", "lag_7", "lag_14", "rolling_7", "rolling_30", "meter_idx"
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
    br_horizon_errors = []
    mh_horizon_errors = []

    with torch.no_grad():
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

            pred_scaled = model(x_cont, m_idx).cpu().numpy()[0]
            true_scaled = y_m[0]

            # Inverse transform
            _, target_scaler = scalers[str(meter_id)]
            pred_actual = target_scaler.inverse_transform(pred_scaled.reshape(-1, 1)).flatten()
            true_actual = target_scaler.inverse_transform(true_scaled.reshape(-1, 1)).flatten()

            mae = np.mean(np.abs(true_actual - pred_actual))
            rmse = np.sqrt(np.mean((true_actual - pred_actual) ** 2))
            avg_load = np.mean(true_actual)

            meter_results[str(meter_id)] = {
                "true": true_actual,
                "pred": pred_actual,
                "mae": mae,
                "rmse": rmse,
                "avg_load": avg_load,
                "city": "Bareilly" if str(meter_id).startswith("BR") else "Mathura"
            }

            # Collect horizon errors
            for window_idx in range(len(X_m)):
                x_seq_w = torch.tensor(X_m[window_idx:window_idx+1], dtype=torch.float32).to(device)
                p_s = model(x_seq_w[:, :, :-1], x_seq_w[:, 0, -1].long()).cpu().numpy()[0]
                p_a = target_scaler.inverse_transform(p_s.reshape(-1, 1)).flatten()
                t_a = target_scaler.inverse_transform(y_m[window_idx].reshape(-1, 1)).flatten()
                err = np.abs(t_a - p_a)
                if str(meter_id).startswith("BR"):
                    br_horizon_errors.append(err)
                else:
                    mh_horizon_errors.append(err)

    # Select representative meters (2 Bareilly, 2 Mathura)
    br_meters = sorted([m for m in meter_results if meter_results[m]["city"] == "Bareilly"], key=lambda m: meter_results[m]["avg_load"], reverse=True)
    mh_meters = sorted([m for m in meter_results if meter_results[m]["city"] == "Mathura"], key=lambda m: meter_results[m]["avg_load"], reverse=True)

    selected_meters = [
        br_meters[0],                 # Bareilly High Load
        br_meters[len(br_meters)//2],  # Bareilly Medium Load
        mh_meters[0],                 # Mathura Medium Load
        mh_meters[-1]                 # Mathura Low Load
    ]
    labels = [
        "Bareilly High Load",
        "Bareilly Medium Load",
        "Mathura Medium Load",
        "Mathura Low Load"
    ]

    # Plot 1: 2x2 Grid of 30-Day Trajectories
    fig = plt.figure(figsize=(16, 12))
    plt.subplots_adjust(hspace=0.35, wspace=0.25)
    days = np.arange(1, horizon_days + 1)

    for i, m_id in enumerate(selected_meters):
        ax = fig.add_subplot(2, 2, i + 1)
        res = meter_results[m_id]

        ax.plot(days, res["true"], label="Actual Load (kWh)", color="#1f77b4", linewidth=2.2, marker="o", markersize=4)
        ax.plot(days, res["pred"], label="Predicted Load (kWh)", color="#ff7f0e", linewidth=2.2, linestyle="--", marker="s", markersize=4)

        ax.fill_between(days, res["true"], res["pred"], color="#ff7f0e", alpha=0.2, label="Difference (Error)")

        ax.set_title(f"{labels[i]} (Meter {m_id})\nMAE: {res['mae']:.2f} kWh | RMSE: {res['rmse']:.2f} kWh | Avg Load: {res['avg_load']:.2f} kWh", fontsize=11, fontweight="bold")
        ax.set_xlabel("Forecast Horizon Day (1 to 30)")
        ax.set_ylabel("Daily Electricity Consumption (kWh)")
        ax.legend(loc="upper right", fontsize=9)
        ax.grid(True, linestyle=":", alpha=0.6)

    plot_path1 = os.path.join(results_dir, "ceew_sample_meters_predicted_vs_actual.png")
    plt.savefig(plot_path1, dpi=200, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved CEEW sample meters plot to: {plot_path1}")

    # Plot 2: Horizon-wise Error & City Aggregated Comparison
    fig2, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    # Ax1: Horizon Error (Bareilly vs Mathura)
    if br_horizon_errors and mh_horizon_errors:
        br_err_matrix = np.array(br_horizon_errors)
        mh_err_matrix = np.array(mh_horizon_errors)

        br_mae_per_day = np.mean(br_err_matrix, axis=0)
        mh_mae_per_day = np.mean(mh_err_matrix, axis=0)

        ax1.plot(days, br_mae_per_day, label="Bareilly MAE (High Load Tier)", color="#d62728", linewidth=2.5, marker="o")
        ax1.plot(days, mh_mae_per_day, label="Mathura MAE (Low Load Tier)", color="#2ca02c", linewidth=2.5, marker="s")
        ax1.set_title("CEEW Forecast Error Across 30-Day Horizon by City", fontsize=12, fontweight="bold")
        ax1.set_xlabel("Forecast Horizon Day")
        ax1.set_ylabel("Mean Absolute Error (kWh)")
        ax1.legend(loc="upper left")
        ax1.grid(True, linestyle=":", alpha=0.6)

    # Ax2: Aggregated Consumption (Bareilly vs Mathura)
    br_trues = np.array([res["true"] for res in meter_results.values() if res["city"] == "Bareilly"])
    br_preds = np.array([res["pred"] for res in meter_results.values() if res["city"] == "Bareilly"])

    mh_trues = np.array([res["true"] for res in meter_results.values() if res["city"] == "Mathura"])
    mh_preds = np.array([res["pred"] for res in meter_results.values() if res["city"] == "Mathura"])

    br_mean_t, br_mean_p = np.mean(br_trues, axis=0), np.mean(br_preds, axis=0)
    mh_mean_t, mh_mean_p = np.mean(mh_trues, axis=0), np.mean(mh_preds, axis=0)

    ax2.plot(days, br_mean_t, label="Bareilly Mean Actual", color="#1f77b4", linewidth=2.2, marker="o")
    ax2.plot(days, br_mean_p, label="Bareilly Mean Predicted", color="#ff7f0e", linewidth=2.2, linestyle="--")

    ax2.plot(days, mh_mean_t, label="Mathura Mean Actual", color="#2ca02c", linewidth=2.2, marker="^")
    ax2.plot(days, mh_mean_p, label="Mathura Mean Predicted", color="#9467bd", linewidth=2.2, linestyle="--")

    ax2.set_title("Aggregated 30-Day Trajectories (Bareilly vs Mathura)", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Forecast Horizon Day")
    ax2.set_ylabel("Average Daily Load (kWh)")
    ax2.legend(loc="upper right")
    ax2.grid(True, linestyle=":", alpha=0.6)

    plt.tight_layout()
    plot_path2 = os.path.join(results_dir, "ceew_horizon_error_and_city_trajectories.png")
    plt.savefig(plot_path2, dpi=200, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved CEEW horizon error and city trajectories plot to: {plot_path2}")

    print("\n" + "=" * 80)
    print(" CEEW LINE CHART GENERATION COMPLETE ".center(80, "="))
    print(f"Sample Meters Plot:      {plot_path1}")
    print(f"Horizon & City Lines:    {plot_path2}")
    print("=" * 80 + "\n")

if __name__ == "__main__":
    generate_ceew_line_charts()
