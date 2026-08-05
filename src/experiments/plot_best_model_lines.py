"""
Connected-Line Comparison Script for 30-Day Seasonal Forecast (Best Model: Huber + Weather).

This module loads models/seasonal_huber_weather.pt, selects 4 representative meters spanning consumption tiers
(Bareilly-high, Bareilly-medium, Mathura-medium, Mathura-low), runs inference on a test window,
and plots a 2x2 grid of connected 30-day trajectories with shaded error gaps.
"""

import os
import logging
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from typing import List, Tuple, Dict

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

from src.core.dataset import scale_features, SmartMeterDataset
from src.core.model import LSTMForecaster
from src.core.forecast_seasonal import create_seasonal_sequences, transform_with_scalers
from src.experiments.weather.seasonal_weather import fetch_daily_weather

def generate_lines_plot():
    logger.info("Starting 2x2 Connected-Line Trajectory Analysis for Best Model (Huber + Weather)...")

    models_dir = os.path.join("models", "experiments", "huber_weather")
    best_model_path = os.path.join(models_dir, "seasonal_huber_weather.pt")
    if not os.path.exists(best_model_path):
        raise FileNotFoundError(f"Best model checkpoint not found at {best_model_path}.")

    # 1. Fetch weather and load features.parquet
    df_weather_br = fetch_daily_weather("Bareilly")
    df_weather_br["city_key"] = "Bareilly"

    df_weather_mh = fetch_daily_weather("Mathura")
    df_weather_mh["city_key"] = "Mathura"

    df_weather_combined = pd.concat([df_weather_br, df_weather_mh], ignore_index=True)

    processed_dir = os.path.join("data", "processed")
    features_path = os.path.join(processed_dir, "features.parquet")
    if not os.path.exists(features_path):
        raise FileNotFoundError(f"Features Parquet not found at {features_path}.")

    df_features = pd.read_parquet(features_path)
    df_features["Date"] = pd.to_datetime(df_features["Date"])

    df_features["city_key"] = df_features["meter"].apply(lambda m: "Bareilly" if str(m).startswith("BR") else "Mathura")
    df_features = pd.merge(df_features, df_weather_combined, on=["city_key", "Date"], how="left")
    df_features = df_features.drop(columns=["city_key"])

    weather_cols = ["temperature", "humidity", "precipitation", "wind_speed"]
    df_features[weather_cols] = df_features.groupby("meter")[weather_cols].ffill().bfill()

    feature_cols = [
        "t_kWh", "day_of_week", "month", "is_weekend", "day_of_year",
        "lag_1", "lag_7", "lag_14", "rolling_7", "rolling_30",
        "temperature", "humidity", "precipitation", "wind_speed",
        "meter_idx"
    ]
    target_col = "t_kWh"
    lookback_days = 60
    horizon_days = 30
    train_split = 0.70
    val_split = 0.15

    # 2. Train/val/test split per meter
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
    test_df_raw = pd.concat(test_dfs, ignore_index=True)

    train_df_scaled, scalers = scale_features(train_df_raw, feature_cols, target_col)
    test_df_scaled = transform_with_scalers(test_df_raw, feature_cols, target_col, scalers)

    # 3. Instantiate model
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

    model.load_state_dict(torch.load(best_model_path, map_location=device))
    model.eval()

    # 4. Target 4 representative meters spanning tiers
    target_meters = [
        ("BR36", "Bareilly (High Tier)"),
        ("BR04", "Bareilly (Medium Tier)"),
        ("MH03", "Mathura (Medium Tier)"),
        ("MH15", "Mathura (Low Tier)")
    ]

    results_dir = os.path.join("results", "experiments", "comparison")
    os.makedirs(results_dir, exist_ok=True)
    plot_save_path = os.path.join(results_dir, "best_model_lines_comparison.png")

    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    axes_flat = axes.flatten()

    colors_actual = ["#2ca02c", "#1f77b4", "#17becf", "#9467bd"]
    colors_pred = ["#d62728", "#ff7f0e", "#e377c2", "#bcbd22"]

    horizon_days_range = range(1, horizon_days + 1)

    for idx, (m_id, tier_label) in enumerate(target_meters):
        ax = axes_flat[idx]

        meter_scaled = test_df_scaled[test_df_scaled["meter"] == m_id]
        if meter_scaled.empty:
            logger.warning(f"Meter {m_id} not found in test set.")
            continue

        X_m, y_m = create_seasonal_sequences(
            meter_scaled, feature_cols, target_col, lookback_days, horizon_days, exclude_imputed=True
        )

        if len(X_m) == 0:
            logger.warning(f"No valid test sequences for meter {m_id}.")
            continue

        # Select middle window for a representative trajectory
        sample_idx = len(X_m) // 2
        seq_x = torch.tensor(X_m[sample_idx:sample_idx+1], dtype=torch.float32).to(device)

        x_cont = seq_x[:, :, :-1]
        m_idx_tensor = seq_x[:, 0, -1].long()

        with torch.no_grad():
            pred_scaled = model(x_cont, m_idx_tensor).cpu().numpy().squeeze(0)

        true_scaled = y_m[sample_idx]

        _, target_scaler = scalers[m_id]
        true_kwh = target_scaler.inverse_transform(true_scaled.reshape(-1, 1)).flatten()
        pred_kwh = target_scaler.inverse_transform(pred_scaled.reshape(-1, 1)).flatten()

        window_mae = float(np.mean(np.abs(true_kwh - pred_kwh)))
        valid_mape = np.abs(true_kwh) >= 0.1
        if np.sum(valid_mape) > 0:
            window_mape = float(np.mean(np.abs((true_kwh[valid_mape] - pred_kwh[valid_mape]) / true_kwh[valid_mape])) * 100)
        else:
            window_mape = 0.0

        # Plot solid connected line for Actual
        ax.plot(
            horizon_days_range, 
            true_kwh, 
            label=f"Actual Load ({m_id})", 
            color=colors_actual[idx], 
            marker='o', 
            markersize=5,
            linewidth=2
        )

        # Plot dashed connected line for Predicted
        ax.plot(
            horizon_days_range, 
            pred_kwh, 
            label=f"Predicted Load ({m_id})", 
            color=colors_pred[idx], 
            linestyle="--", 
            marker='x', 
            markersize=6,
            linewidth=2
        )

        # Shade area between actual and predicted
        ax.fill_between(
            horizon_days_range, 
            true_kwh, 
            pred_kwh, 
            color=colors_pred[idx], 
            alpha=0.18, 
            label="Error Gap"
        )

        ax.set_title(f"Smart Meter {m_id} [{tier_label}]\nWindow MAE: {window_mae:.2f} kWh | Window MAPE: {window_mape:.1f}%", fontsize=11, fontweight="bold")
        ax.set_xlabel("Horizon Day (1-30)", fontsize=10)
        ax.set_ylabel("Electricity Load (kWh)", fontsize=10)
        ax.set_xticks(range(1, horizon_days + 1, 2))
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(loc="upper right", fontsize=9)

    plt.suptitle("Actual vs Predicted Load (30-Day Forecast) -- Best Model: Huber + Weather", fontsize=14, fontweight="bold", y=0.99)
    plt.tight_layout()
    plt.savefig(plot_save_path, dpi=150)
    plt.close()
    logger.info(f"Saved 2x2 connected line trajectories plot to: {plot_save_path}")

if __name__ == "__main__":
    generate_lines_plot()
