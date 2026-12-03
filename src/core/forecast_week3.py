"""
Week 3 Forecast Evaluation Script.

This script extracts a 21-day chronological window from the test set of a specified
meter ID, feeds the first 14 days (weeks 1-2) into the trained embedding LSTM model,
and compares the predicted load for the subsequent 7 days (week 3) against the ground truth.
"""

import os
import argparse
import random
import json
import yaml
import joblib
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

from src.core.dataset import create_sequences, scale_features
from src.core.model import LSTMForecaster
from src.core.anomaly_inference import flag_prediction_anomalies, print_anomaly_summary

def evaluate_week3():
    # 1. Parse command-line arguments
    parser = argparse.ArgumentParser(description="Evaluate week 3 model prediction vs actual load.")
    parser.add_argument(
        "--meter_id", 
        type=str, 
        default=None, 
        help="The smart meter ID to evaluate (e.g. BR05). Defaults to random test meter."
    )
    args = parser.parse_args()

    # 2. Load configuration parameters
    config_path = "config.yaml"
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found at: {config_path}")
    
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    
    lookback = int(config["lookback"])
    horizon = int(config["horizon"])
    train_split = float(config["train_split"])
    val_split = float(config["val_split"])

    # 3. Load mapping, features data, and residual stats lookup
    processed_dir = os.path.join("data", "processed")
    features_path = os.path.join(processed_dir, "features.parquet")
    mapping_path = os.path.join(processed_dir, "meter_id_mapping.json")
    stats_path = os.path.join(processed_dir, "residual_stats_by_meter.json")
    
    if not os.path.exists(features_path):
        raise FileNotFoundError(f"Preprocessed features Parquet not found at: {features_path}")
    if not os.path.exists(mapping_path):
        raise FileNotFoundError(f"Meter ID mapping JSON not found at: {mapping_path}")
        
    with open(mapping_path, "r") as f_map:
        meter_id_mapping = json.load(f_map)

    residual_stats_lookup = {}
    if os.path.exists(stats_path):
        with open(stats_path, "r") as f_stat:
            residual_stats_lookup = json.load(f_stat)
    else:
        print(f"Residual stats not found at {stats_path}. Running build_residual_stats to generate...")
        from src.core.build_residual_stats import build_residual_stats
        residual_stats_lookup = build_residual_stats()
        
    df_features = pd.read_parquet(features_path)
    df_features["Date"] = pd.to_datetime(df_features["Date"])

    # Determine unique meter IDs
    all_meters = sorted(df_features["meter"].unique())

    # Randomly select a meter if not provided
    if args.meter_id is None:
        # Use a seed for choosing a random meter to remain reproducible on default run
        random.seed(42)
        meter_id = random.choice(all_meters)
        print(f"No --meter_id provided. Selected default random meter: {meter_id}")
    else:
        meter_id = args.meter_id
        if meter_id not in all_meters:
            raise ValueError(
                f"Meter ID '{meter_id}' not found in the dataset. "
                f"Available meters: {all_meters[:10]}..."
            )

    # 4. Load trained model state and per-meter MinMaxScaler dictionary
    scalers_path = os.path.join("models", "core", "scalers.joblib")
    if not os.path.exists(scalers_path):
        raise FileNotFoundError(
            f"Fitted scalers not found at: {scalers_path}. "
            "Please run train.py first to compile and save them."
        )
    scalers = joblib.load(scalers_path)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_path = os.path.join("models", "core", "centralized_lstm.pt")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model checkpoint not found at: {model_path}. Please run train.py first.")
    
    checkpoint = torch.load(model_path, map_location=device)
    num_meters = checkpoint["meter_embedding.weight"].shape[0]
    num_continuous_features = 10 # t_kWh, day_of_week, month, is_weekend, day_of_year, 3 lags, 2 rollings

    model = LSTMForecaster(
        num_features=num_continuous_features,
        lookback=lookback,
        num_meters=num_meters,
        horizon=horizon,
        embedding_dim=8
    ).to(device)
    
    model.load_state_dict(checkpoint)
    model.eval()

    # 5. Extract a 21-day window from the test set for this meter
    meter_df = df_features[df_features["meter"] == meter_id].sort_values(by="Date").copy()
    n = len(meter_df)
    val_end = int(n * (train_split + val_split))
    test_meter_df = meter_df.iloc[val_end:].copy()

    if len(test_meter_df) < 21:
        raise ValueError(
            f"Meter {meter_id} has only {len(test_meter_df)} records in the test set. "
            "Need at least 21 days to evaluate a complete week 3 forecast."
        )

    # Select the first 21-day window from the test period for consistency
    window_df = test_meter_df.iloc[0:21].copy()
    start_date_str = window_df["Date"].iloc[0].strftime("%Y-%m-%d")
    end_date_str = window_df["Date"].iloc[-1].strftime("%Y-%m-%d")
    print(f"Evaluating {meter_id} on 21-day test window: {start_date_str} to {end_date_str}")

    # Days 1-14 (Weeks 1-2 input)
    input_df = window_df.iloc[0:14].copy()
    # Days 15-21 (Week 3 target ground truth)
    ground_truth_df = window_df.iloc[14:21].copy()

    # 6. Scale features using the loaded scalers
    feat_scaler, target_scaler = scalers[meter_id]
    
    feature_cols = [
        "t_kWh", "day_of_week", "month", "is_weekend", "day_of_year",
        "lag_1", "lag_7", "lag_14", "rolling_7", "rolling_30"
    ]
    target_col = "t_kWh"

    # Scale the continuous features for weeks 1-2
    input_features = input_df[feature_cols].copy()
    input_scaled = feat_scaler.transform(input_features.values)

    # Reshape scaled input to (1, lookback, num_continuous_features)
    x_tensor = torch.tensor(input_scaled, dtype=torch.float32).unsqueeze(0).to(device)
    
    # Extract meter_idx integer lookup
    raw_meter_idx = meter_id_mapping.get(meter_id, 0)
    meter_idx = raw_meter_idx if raw_meter_idx < num_meters else (raw_meter_idx % num_meters)
    m_idx_tensor = torch.tensor([meter_idx], dtype=torch.long).to(device)

    # 7. Predict using the model
    with torch.no_grad():
        pred_scaled = model(x_tensor, m_idx_tensor).squeeze(0).cpu().numpy()

    # 8. Inverse transform predictions and actuals
    actual_raw = ground_truth_df[target_col].values
    pred_raw = target_scaler.inverse_transform(pred_scaled.reshape(-1, 1)).flatten()
    dates = ground_truth_df["Date"].tolist()

    # Flag prediction-time anomalies
    df_anomalies = flag_prediction_anomalies(
        meter_id=meter_id,
        actual_values=actual_raw,
        predicted_values=pred_raw,
        residual_stats_lookup=residual_stats_lookup,
        threshold=2.5,
        dates=dates
    )

    # 9. Format table display and print columns
    print("\n" + "=" * 105)
    print(f" WEEK 3 FORECAST VS ACTUAL LOAD COMPARISON (METER: {meter_id}) ".center(105, "="))
    print(
        f"{'Day':<5} | {'Date':<12} | {'Actual kWh':<14} | {'Predicted kWh':<16} | "
        f"{'Abs Error (kWh)':<16} | {'Pct Error (%)':<12} | {'Anomaly Flag':<15}"
    )
    print("-" * 105)

    abs_errors = []
    pct_errors = []

    for day_idx in range(7):
        date_str = dates[day_idx].strftime("%Y-%m-%d")
        act = actual_raw[day_idx]
        pred = pred_raw[day_idx]
        abs_err = abs(act - pred)
        pct_err = (abs_err / act * 100) if act > 0 else 0.0

        abs_errors.append(abs_err)
        pct_errors.append(pct_err)

        row_anom = df_anomalies.iloc[day_idx]
        if row_anom["either_anomaly_flag"]:
            if row_anom["is_residual_anomaly"] and row_anom["is_extreme_usage"]:
                flag_str = "⚠ ANOMALY (Both)"
            elif row_anom["is_residual_anomaly"]:
                flag_str = "⚠ ANOMALY (Res)"
            else:
                flag_str = "⚠ ANOMALY (Ext)"
        else:
            flag_str = ""

        print(
            f"{day_idx+1:<5} | {date_str:<12} | {act:<14.4f} | {pred:<16.4f} | "
            f"{abs_err:<16.4f} | {pct_err:<12.2f}% | {flag_str:<15}"
        )
        
    print("=" * 105)

    # 10. Print overall week 3 forecast metrics
    single_mae = np.mean(abs_errors)
    single_rmse = np.sqrt(np.mean(np.array(abs_errors) ** 2))
    single_mape = np.mean(pct_errors)

    print("SUMMARY METRICS FOR WEEK 3:")
    print(f"  MAE:  {single_mae:.4f} kWh")
    print(f"  RMSE: {single_rmse:.4f} kWh")
    print(f"  MAPE: {single_mape:.2f}%")
    print("=" * 105)

    # Print prediction anomaly summary log
    print_anomaly_summary(df_anomalies, meter_id)

    # 11. Plot curves and save
    plt.figure(figsize=(10, 6))
    plt.plot(dates, actual_raw, label="Actual Load", color="#2ca02c", linewidth=2.5, marker='o')
    plt.plot(
        dates, 
        pred_raw, 
        label="Predicted Week 3 Load", 
        color="#d62728", 
        linestyle="--", 
        linewidth=2.5, 
        marker='x'
    )

    # Mark anomalous days on actual load line with distinct red markers
    anom_rows = df_anomalies[df_anomalies["either_anomaly_flag"]]
    if not anom_rows.empty:
        anom_dates = anom_rows["date"].tolist()
        anom_actuals = anom_rows["actual"].tolist()
        plt.scatter(
            anom_dates,
            anom_actuals,
            color="red",
            marker="*",
            s=160,
            zorder=6,
            label="Flagged Anomaly (⚠)"
        )

    # Format Date scale labels on X-axis
    plt.gca().xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
    plt.gca().xaxis.set_major_locator(mdates.DayLocator())
    plt.gcf().autofmt_xdate()

    plt.title(
        f"Week 3 (7-Day) Forecast vs Actuals for Smart Meter: {meter_id}\n"
        f"(Input History Weeks 1-2: {input_df['Date'].iloc[0].strftime('%Y-%m-%d')} "
        f"to {input_df['Date'].iloc[-1].strftime('%Y-%m-%d')})"
    )
    plt.xlabel("Date")
    plt.ylabel("Electricity consumption (kWh)")
    plt.legend()
    plt.grid(True, linestyle=":")

    results_dir = os.path.join("results", "core")
    os.makedirs(results_dir, exist_ok=True)
    plot_save_path = os.path.join(results_dir, f"week3_forecast_{meter_id}.png")
    
    plt.savefig(plot_save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Successfully saved plot to: {plot_save_path}")

if __name__ == "__main__":
    evaluate_week3()

