"""
Build Residual Statistics Lookup Script.

This script evaluates the trained centralized baseline LSTM model on historical test set data
for each smart meter, computes the per-meter residual mean & standard deviation, as well as
each meter's historical consumption mean & standard deviation.

The output is saved as data/processed/residual_stats_by_meter.json.
"""

import os
import json
import yaml
import joblib
import numpy as np
import pandas as pd
import torch

from src.core.dataset import create_sequences
from src.core.model import LSTMForecaster

def build_residual_stats():
    # 1. Load config
    config_path = "config.yaml"
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found at: {config_path}")
    
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
        
    lookback = int(config.get("lookback", 14))
    horizon = int(config.get("horizon", 7))
    train_split = float(config.get("train_split", 0.70))
    val_split = float(config.get("val_split", 0.15))

    # 2. Load dataset and mapping
    processed_dir = os.path.join("data", "processed")
    features_path = os.path.join(processed_dir, "features.parquet")
    mapping_path = os.path.join(processed_dir, "meter_id_mapping.json")
    
    if not os.path.exists(features_path):
        raise FileNotFoundError(f"Features Parquet not found at: {features_path}")
    if not os.path.exists(mapping_path):
        raise FileNotFoundError(f"Meter mapping JSON not found at: {mapping_path}")

    with open(mapping_path, "r") as f:
        meter_id_mapping = json.load(f)
        
    df_features = pd.read_parquet(features_path)

    # 3. Load scalers and model
    scalers_path = os.path.join("models", "core", "scalers.joblib")
    model_path = os.path.join("models", "core", "centralized_lstm.pt")
    
    if not os.path.exists(scalers_path):
        raise FileNotFoundError(f"Scalers not found at: {scalers_path}")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model checkpoint not found at: {model_path}")

    scalers = joblib.load(scalers_path)
    device = "cpu"
    
    checkpoint = torch.load(model_path, map_location=device)
    num_meters = checkpoint["meter_embedding.weight"].shape[0]
    num_continuous_features = 10
    
    model = LSTMForecaster(
        num_features=num_continuous_features,
        lookback=lookback,
        num_meters=num_meters,
        horizon=horizon,
        embedding_dim=8
    ).to(device)
    
    model.load_state_dict(checkpoint)
    model.eval()

    feature_cols = [
        "t_kWh", "day_of_week", "month", "is_weekend", "day_of_year",
        "lag_1", "lag_7", "lag_14", "rolling_7", "rolling_30"
    ]
    target_col = "t_kWh"

    stats_lookup = {}
    print("Computing residual and consumption statistics per meter...")

    all_meters = sorted(df_features["meter"].unique())

    for meter_id in all_meters:
        meter_str = str(meter_id)
        meter_df = df_features[df_features["meter"] == meter_id].sort_values(by="Date").copy()
        
        # Historical consumption stats
        cons_values = meter_df[target_col].values
        cons_mean = float(np.mean(cons_values))
        cons_std = float(np.std(cons_values))

        # Split test period
        n = len(meter_df)
        val_end = int(n * (train_split + val_split))
        test_meter_df = meter_df.iloc[val_end:].copy()

        if meter_str not in scalers or len(test_meter_df) < (lookback + horizon):
            stats_lookup[meter_str] = {
                "mean": 0.0,
                "std": 1.0,
                "residual_mean": 0.0,
                "residual_std": 1.0,
                "consumption_mean": cons_mean,
                "consumption_std": cons_std if cons_std > 0 else 1.0
            }
            continue

        feat_scaler, target_scaler = scalers[meter_str]

        # Scale test features
        scaled_test_df = test_meter_df.copy()
        scaled_test_df[feature_cols] = feat_scaler.transform(test_meter_df[feature_cols].values)
        scaled_test_df[target_col] = target_scaler.transform(test_meter_df[[target_col]].values).squeeze(axis=1)

        # Build sliding windows
        X_m, y_m = create_sequences(scaled_test_df, feature_cols, target_col, lookback, horizon)

        if len(X_m) == 0:
            stats_lookup[meter_str] = {
                "mean": 0.0,
                "std": 1.0,
                "residual_mean": 0.0,
                "residual_std": 1.0,
                "consumption_mean": cons_mean,
                "consumption_std": cons_std if cons_std > 0 else 1.0
            }
            continue

        # Predict
        X_tensor = torch.tensor(X_m, dtype=torch.float32).to(device)
        raw_m_idx = meter_id_mapping.get(meter_str, 0)
        m_idx = raw_m_idx if raw_m_idx < num_meters else (raw_m_idx % num_meters)
        m_tensor = torch.tensor([m_idx] * len(X_m), dtype=torch.long).to(device)

        with torch.no_grad():
            preds_scaled = model(X_tensor, m_tensor).cpu().numpy()

        # Inverse transform
        preds_raw = target_scaler.inverse_transform(preds_scaled.reshape(-1, 1)).reshape(preds_scaled.shape)
        trues_raw = target_scaler.inverse_transform(y_m.reshape(-1, 1)).reshape(y_m.shape)

        residuals = (trues_raw - preds_raw).flatten()
        res_mean = float(np.mean(residuals))
        res_std = float(np.std(residuals))

        if res_std < 1e-6:
            res_std = 1.0

        stats_lookup[meter_str] = {
            "mean": res_mean,
            "std": res_std,
            "residual_mean": res_mean,
            "residual_std": res_std,
            "consumption_mean": cons_mean,
            "consumption_std": cons_std if cons_std > 0 else 1.0
        }

    output_path = os.path.join(processed_dir, "residual_stats_by_meter.json")
    with open(output_path, "w") as f:
        json.dump(stats_lookup, f, indent=2)

    print(f"Successfully calculated and saved residual stats for {len(stats_lookup)} meters to: {output_path}")
    return stats_lookup

if __name__ == "__main__":
    build_residual_stats()
