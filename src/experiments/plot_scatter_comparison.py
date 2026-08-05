"""
Scatter Plot Comparison Script for 30-Day Seasonal Forecast (Best Model).

This module loads the best available seasonal model (seasonal_huber_weather.pt or seasonal_weather.pt),
runs inference across the ENTIRE test set, inverse-scales all predictions and actuals, flattens them into
individual points, and generates two scatter plots:
1. Actual vs Predicted Load (colored by City) -> results/scatter_actual_vs_predicted.png
2. Actual vs Predicted Load (colored by Error Magnitude) -> results/scatter_by_error_magnitude.png

Prints overall, Bareilly-only, and Mathura-only R², MAE, and RMSE.
"""

import os
import logging
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score
from typing import List, Tuple, Dict

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

from src.core.dataset import scale_features, SmartMeterDataset
from src.core.model import LSTMForecaster
from src.core.forecast_seasonal import create_seasonal_sequences, transform_with_scalers
from src.experiments.weather.seasonal_weather import fetch_daily_weather

def generate_scatter_plots():
    logger.info("Starting Scatter Plot Comparison Analysis for Best Seasonal Model...")

    # 1. Determine best model checkpoint path
    models_dir = os.path.join("models", "experiments", "huber_weather")
    best_model_path = os.path.join(models_dir, "seasonal_huber_weather.pt")
    if not os.path.exists(best_model_path):
        best_model_path = os.path.join("models", "experiments", "weather", "seasonal_weather.pt")
        if not os.path.exists(best_model_path):
            raise FileNotFoundError(f"Neither seasonal_huber_weather.pt nor seasonal_weather.pt found in {models_dir}.")

    logger.info(f"Using best model checkpoint: {best_model_path}")

    # 2. Fetch daily weather for both cities idempotently
    df_weather_br = fetch_daily_weather("Bareilly")
    df_weather_br["city_key"] = "Bareilly"

    df_weather_mh = fetch_daily_weather("Mathura")
    df_weather_mh["city_key"] = "Mathura"

    df_weather_combined = pd.concat([df_weather_br, df_weather_mh], ignore_index=True)

    # 3. Load features.parquet and merge weather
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
    batch_size = 32

    # 4. Split and scale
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

    test_dataset = SmartMeterDataset(test_X, test_y)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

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

    all_preds = []
    with torch.no_grad():
        for batch_x, _ in test_loader:
            batch_x = batch_x.to(device)
            x_cont = batch_x[:, :, :-1]
            m_idx = batch_x[:, 0, -1].long()
            outputs = model(x_cont, m_idx)
            all_preds.append(outputs.cpu().numpy())

    test_preds = np.concatenate(all_preds, axis=0)

    # 5. Inverse scale to real kWh
    inverse_preds = np.zeros_like(test_preds)
    inverse_trues = np.zeros_like(test_y)

    for i in range(len(test_meters)):
        meter_id = test_meters[i]
        _, target_scaler = scalers[meter_id]
        inverse_preds[i] = target_scaler.inverse_transform(test_preds[i].reshape(-1, 1)).flatten()
        inverse_trues[i] = target_scaler.inverse_transform(test_y[i].reshape(-1, 1)).flatten()

    # 6. Flatten every (sample, horizon_day) pair into individual points
    flattened_trues = inverse_trues.flatten()
    flattened_preds = inverse_preds.flatten()

    meter_ids_expanded = []
    cities_expanded = []
    for i in range(len(test_meters)):
        m_id = test_meters[i]
        city = "Bareilly" if m_id.startswith("BR") else "Mathura"
        meter_ids_expanded.extend([m_id] * horizon_days)
        cities_expanded.extend([city] * horizon_days)

    meter_ids_expanded = np.array(meter_ids_expanded)
    cities_expanded = np.array(cities_expanded)

    # 7. Compute Statistics & R² Metrics
    overall_mae = float(np.mean(np.abs(flattened_trues - flattened_preds)))
    overall_rmse = float(np.sqrt(np.mean((flattened_trues - flattened_preds) ** 2)))
    overall_r2 = float(r2_score(flattened_trues, flattened_preds))

    br_mask = cities_expanded == "Bareilly"
    mh_mask = cities_expanded == "Mathura"

    br_trues, br_preds = flattened_trues[br_mask], flattened_preds[br_mask]
    mh_trues, mh_preds = flattened_trues[mh_mask], flattened_preds[mh_mask]

    br_mae = float(np.mean(np.abs(br_trues - br_preds)))
    br_rmse = float(np.sqrt(np.mean((br_trues - br_preds) ** 2)))
    br_r2 = float(r2_score(br_trues, br_preds))

    mh_mae = float(np.mean(np.abs(mh_trues - mh_preds)))
    mh_rmse = float(np.sqrt(np.mean((mh_trues - mh_preds) ** 2)))
    mh_r2 = float(r2_score(mh_trues, mh_preds))

    print("\n" + "=" * 80)
    print(" OVERALL & CITY-WISE R², MAE, RMSE METRICS ".center(80, "="))
    print(f"{'Group':<20} | {'Count (Points)':<15} | {'R² Score':<12} | {'MAE (kWh)':<12} | {'RMSE (kWh)':<12}")
    print("-" * 80)
    print(f"{'Overall (Combined)':<20} | {len(flattened_trues):<15} | {overall_r2:<12.4f} | {overall_mae:<12.4f} | {overall_rmse:<12.4f}")
    print(f"{'Bareilly (BR)':<20} | {len(br_trues):<15} | {br_r2:<12.4f} | {br_mae:<12.4f} | {br_rmse:<12.4f}")
    print(f"{'Mathura (MH)':<20} | {len(mh_trues):<15} | {mh_r2:<12.4f} | {mh_mae:<12.4f} | {mh_rmse:<12.4f}")
    print("=" * 80 + "\n")

    results_dir = os.path.join("results", "experiments", "comparison")
    os.makedirs(results_dir, exist_ok=True)

    # 8. PLOT 1: Scatter Colored by City
    plt.figure(figsize=(9, 8))

    plt.scatter(
        flattened_trues[br_mask], 
        flattened_preds[br_mask], 
        c="#1f77b4", 
        label="Bareilly (BR)", 
        alpha=0.25, 
        s=12, 
        edgecolors="none"
    )
    plt.scatter(
        flattened_trues[mh_mask], 
        flattened_preds[mh_mask], 
        c="#ff7f0e", 
        label="Mathura (MH)", 
        alpha=0.25, 
        s=12, 
        edgecolors="none"
    )

    # Perfect prediction line y = x
    max_val = max(np.max(flattened_trues), np.max(flattened_preds)) * 1.05
    plt.plot([0, max_val], [0, max_val], 'k--', linewidth=2, label="Perfect Prediction (y = x)")

    plt.title("Actual vs Predicted Load -- 30-Day Seasonal Forecast (Best Model)", fontsize=13, fontweight="bold", pad=12)
    plt.xlabel("Actual Load (kWh)", fontsize=11)
    plt.ylabel("Predicted Load (kWh)", fontsize=11)
    plt.xlim(0, max_val)
    plt.ylim(0, max_val)
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend(fontsize=10, loc="upper left")

    # Text box with R², MAE, RMSE metrics
    text_str = f"Overall Performance:\nR²  = {overall_r2:.4f}\nMAE  = {overall_mae:.4f} kWh\nRMSE = {overall_rmse:.4f} kWh"
    props = dict(boxstyle="round,pad=0.5", facecolor="white", alpha=0.85, edgecolor="gray")
    plt.gca().text(0.65, 0.08, text_str, transform=plt.gca().transAxes, fontsize=10, verticalalignment="bottom", bbox=props)

    plt.tight_layout()
    scatter_city_path = os.path.join(results_dir, "scatter_actual_vs_predicted.png")
    plt.savefig(scatter_city_path, dpi=150)
    plt.close()
    logger.info(f"Saved scatter plot (by city) to: {scatter_city_path}")

    # 9. PLOT 2: Scatter Colored by Absolute Error Magnitude
    abs_errors = np.abs(flattened_trues - flattened_preds)

    plt.figure(figsize=(9, 8))
    scatter = plt.scatter(
        flattened_trues, 
        flattened_preds, 
        c=abs_errors, 
        cmap="coolwarm", 
        alpha=0.3, 
        s=12, 
        edgecolors="none"
    )

    cbar = plt.colorbar(scatter)
    cbar.set_label("Absolute Error Magnitude |Actual - Predicted| (kWh)", fontsize=10)

    plt.plot([0, max_val], [0, max_val], 'k--', linewidth=2, label="Perfect Prediction (y = x)")

    plt.title("Actual vs Predicted Load Colored by Error Magnitude (Best Model)", fontsize=13, fontweight="bold", pad=12)
    plt.xlabel("Actual Load (kWh)", fontsize=11)
    plt.ylabel("Predicted Load (kWh)", fontsize=11)
    plt.xlim(0, max_val)
    plt.ylim(0, max_val)
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend(fontsize=10, loc="upper left")

    plt.gca().text(0.65, 0.08, text_str, transform=plt.gca().transAxes, fontsize=10, verticalalignment="bottom", bbox=props)

    plt.tight_layout()
    scatter_err_path = os.path.join(results_dir, "scatter_by_error_magnitude.png")
    plt.savefig(scatter_err_path, dpi=150)
    plt.close()
    logger.info(f"Saved scatter plot (by error magnitude) to: {scatter_err_path}")

if __name__ == "__main__":
    generate_scatter_plots()
