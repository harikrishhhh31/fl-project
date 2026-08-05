"""
EXPERIMENT 2 — Weather Reintroduction Seasonal Forecasting (60-Day Lookback / 30-Day Horizon).

This module fetches historical daily weather data from Open-Meteo API for Bareilly and Mathura,
merges it onto features.parquet by (city, Date), and trains an LSTMForecaster with 14 continuous features + meter_idx.
"""

import os
import logging
import json
import urllib.request
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
from typing import List, Tuple, Dict

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

from src.core.dataset import scale_features, SmartMeterDataset
from src.core.model import LSTMForecaster
from src.core.forecast_seasonal import create_seasonal_sequences, transform_with_scalers

CITY_COORDINATES = {
    "Bareilly": {"lat": 28.367, "lon": 79.4304},
    "Mathura": {"lat": 27.4924, "lon": 77.6737}
}

def fetch_daily_weather(city: str, start_date: str = "2019-01-01", end_date: str = "2021-12-31") -> pd.DataFrame:
    """
    Fetches daily weather parameters for a city from Open-Meteo Archive API and saves to data/weather/{city}_daily_weather.csv.
    """
    weather_dir = os.path.join("data", "weather")
    os.makedirs(weather_dir, exist_ok=True)
    csv_path = os.path.join(weather_dir, f"{city}_daily_weather.csv")

    if os.path.exists(csv_path):
        logger.info(f"Loading existing weather data from: {csv_path}")
        df_weather = pd.read_csv(csv_path)
        df_weather["Date"] = pd.to_datetime(df_weather["Date"])
        return df_weather

    logger.info(f"Fetching Open-Meteo weather data for {city} ({start_date} to {end_date})...")
    lat = CITY_COORDINATES[city]["lat"]
    lon = CITY_COORDINATES[city]["lon"]

    url = (
        f"https://archive-api.open-meteo.com/v1/archive?"
        f"latitude={lat}&longitude={lon}&start_date={start_date}&end_date={end_date}&"
        f"daily=temperature_2m_mean,relative_humidity_2m_mean,precipitation_sum,wind_speed_10m_mean&"
        f"timezone=auto"
    )

    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req) as response:
        data = json.loads(response.read().decode())

    daily = data["daily"]
    df_weather = pd.DataFrame({
        "Date": pd.to_datetime(daily["time"]),
        "temperature": daily["temperature_2m_mean"],
        "humidity": daily["relative_humidity_2m_mean"],
        "precipitation": daily["precipitation_sum"],
        "wind_speed": daily["wind_speed_10m_mean"]
    })

    # Forward fill any potential missing values in weather variables
    df_weather[["temperature", "humidity", "precipitation", "wind_speed"]] = (
        df_weather[["temperature", "humidity", "precipitation", "wind_speed"]].ffill().bfill()
    )

    df_weather.to_csv(csv_path, index=False)
    logger.info(f"Saved weather data to: {csv_path}")
    return df_weather

def run_weather_experiment():
    logger.info("Starting EXPERIMENT 2 — Weather Reintroduction Seasonal Forecasting...")

    # 1. Fetch weather for both cities
    df_weather_br = fetch_daily_weather("Bareilly")
    df_weather_br["city_key"] = "Bareilly"

    df_weather_mh = fetch_daily_weather("Mathura")
    df_weather_mh["city_key"] = "Mathura"

    df_weather_combined = pd.concat([df_weather_br, df_weather_mh], ignore_index=True)

    # 2. Load features.parquet
    processed_dir = os.path.join("data", "processed")
    features_path = os.path.join(processed_dir, "features.parquet")
    if not os.path.exists(features_path):
        raise FileNotFoundError(f"Features Parquet not found at {features_path}.")

    df_features = pd.read_parquet(features_path)
    df_features["Date"] = pd.to_datetime(df_features["Date"])

    # Determine city key for each row
    df_features["city_key"] = df_features["meter"].apply(lambda m: "Bareilly" if str(m).startswith("BR") else "Mathura")

    # Merge weather features onto df_features by (city_key, Date)
    df_features = pd.merge(df_features, df_weather_combined, on=["city_key", "Date"], how="left")
    df_features = df_features.drop(columns=["city_key"])

    # Forward fill any NaN weather values if date extends beyond weather file
    weather_cols = ["temperature", "humidity", "precipitation", "wind_speed"]
    df_features[weather_cols] = df_features.groupby("meter")[weather_cols].ffill().bfill()

    logger.info(f"Data shape after merging weather: {df_features.shape}")

    # 3. Define feature columns (14 continuous features + meter_idx at index -1)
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
    epochs = 100
    learning_rate = 0.0005

    # 4. Chronological train/val/test split per meter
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

    # 5. Fit scale_features ONLY on train_df_raw
    logger.info("Scaling features per meter (including weather variables)...")
    train_df_scaled, scalers = scale_features(train_df_raw, feature_cols, target_col)
    val_df_scaled = transform_with_scalers(val_df_raw, feature_cols, target_col, scalers)
    test_df_scaled = transform_with_scalers(test_df_raw, feature_cols, target_col, scalers)

    # 6. Generate seasonal sequences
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

    logger.info(f"Sequence shapes -> Train X: {train_X.shape}, Val X: {val_X.shape}, Test X: {test_X.shape}")

    train_dataset = SmartMeterDataset(train_X, train_y)
    val_dataset = SmartMeterDataset(val_X, val_y)
    test_dataset = SmartMeterDataset(test_X, test_y)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    # 7. Instantiate LSTMForecaster with num_features=14
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Using device: {device}")

    num_meters = df_features["meter_idx"].nunique()
    num_continuous_features = len(feature_cols) - 1 # 14 continuous features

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

    # 8. Training loop with early stopping
    logger.info("Starting Weather-enriched seasonal model training (60in / 30out)...")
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

    # 9. Evaluate test set
    logger.info("Evaluating Weather-enriched model on test set...")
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

    # 10. Compute metrics
    all_indices = list(range(len(test_meters)))
    br_indices = [i for i, m in enumerate(test_meters) if m.startswith("BR")]
    mh_indices = [i for i, m in enumerate(test_meters) if m.startswith("MH")]

    def compute_metrics(indices, group_name=""):
        if not indices:
            return 0.0, 0.0, 0.0, 0
        t = inverse_trues[indices]
        p = inverse_preds[indices]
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

    # 11. Save artifacts
    models_dir = os.path.join("models", "experiments", "weather")
    results_dir = os.path.join("results", "experiments", "weather")
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)

    model_save_path = os.path.join(models_dir, "seasonal_weather.pt")
    torch.save(model.state_dict(), model_save_path)
    logger.info(f"Saved Weather model checkpoint to: {model_save_path}")

    loss_plot_path = os.path.join(results_dir, "seasonal_weather_loss.png")
    plt.figure(figsize=(10, 6))
    plt.plot(train_losses, label="Train Loss", color="#1f77b4")
    plt.plot(val_losses, label="Val Loss", color="#ff7f0e")
    plt.title("Seasonal Weather-Enriched Model Loss")
    plt.xlabel("Epochs")
    plt.ylabel("MSE Loss")
    plt.legend()
    plt.grid(True)
    plt.savefig(loss_plot_path, dpi=150)
    plt.close()
    logger.info(f"Saved Weather loss curve plot to: {loss_plot_path}")

    metrics_csv_path = os.path.join(results_dir, "seasonal_weather_by_city.csv")
    df_metrics = pd.DataFrame([
        {"Group": "Combined", "MAE": mae_comb, "RMSE": rmse_comb, "MAPE": mape_comb},
        {"Group": "Bareilly (BR)", "MAE": mae_br, "RMSE": rmse_br, "MAPE": mape_br},
        {"Group": "Mathura (MH)", "MAE": mae_mh, "RMSE": rmse_mh, "MAPE": mape_mh}
    ])
    df_metrics.to_csv(metrics_csv_path, index=False)
    logger.info(f"Saved Weather city breakdown metrics to: {metrics_csv_path}")

    print("\n" + "=" * 80)
    print(" EXPERIMENT 2 — WEATHER REINTRODUCTION RESULTS ".center(80, "="))
    print(f"{'Group':<20} | {'MAE (kWh)':<15} | {'RMSE (kWh)':<15} | {'MAPE (%)':<15}")
    print("-" * 80)
    print(f"{'Combined':<20} | {mae_comb:<15.4f} | {rmse_comb:<15.4f} | {mape_comb:<15.2f}%")
    print(f"{'Bareilly (BR)':<20} | {mae_br:<15.4f} | {rmse_br:<15.4f} | {mape_br:<15.2f}%")
    print(f"{'Mathura (MH)':<20} | {mae_mh:<15.4f} | {rmse_mh:<15.4f} | {mape_mh:<15.2f}%")
    print("=" * 80 + "\n")

if __name__ == "__main__":
    run_weather_experiment()
