"""
EXPERIMENT 3 — Per-Cluster Models Seasonal Forecasting (60-Day Lookback / 30-Day Horizon).

This module clusters 84 meters into 3 consumption tiers (Low, Medium, High) based on avg_t_kWh quantile splits,
trains a separate LSTMForecaster for each cluster, evaluates per cluster, and pools test predictions for overall metrics.
"""

import os
import logging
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

def run_clustered_experiment():
    logger.info("Starting EXPERIMENT 3 — Per-Cluster Models Seasonal Forecasting...")

    processed_dir = os.path.join("data", "processed")
    features_path = os.path.join(processed_dir, "features.parquet")
    if not os.path.exists(features_path):
        raise FileNotFoundError(f"Features Parquet not found at {features_path}.")

    df_features = pd.read_parquet(features_path)
    df_features["Date"] = pd.to_datetime(df_features["Date"])

    # 1. Compute per-meter average t_kWh and assign consumption clusters
    meter_avg_load = df_features.groupby("meter")["t_kWh"].mean().reset_index()
    q33 = meter_avg_load["t_kWh"].quantile(0.3333)
    q66 = meter_avg_load["t_kWh"].quantile(0.6667)

    def assign_cluster(avg_val):
        if avg_val <= q33:
            return "low"
        elif avg_val <= q66:
            return "medium"
        else:
            return "high"

    meter_avg_load["cluster"] = meter_avg_load["t_kWh"].apply(assign_cluster)
    meter_cluster_map = dict(zip(meter_avg_load["meter"], meter_avg_load["cluster"]))

    print("\n" + "=" * 80)
    print(" PER-METER CONSUMPTION CLUSTERING (3 TIERS) ".center(80, "="))
    print(f"Low Tier (<= {q33:.2f} kWh):     {sorted(meter_avg_load[meter_avg_load['cluster']=='low']['meter'].tolist())}")
    print(f"Medium Tier ({q33:.2f}-{q66:.2f} kWh): {sorted(meter_avg_load[meter_avg_load['cluster']=='medium']['meter'].tolist())}")
    print(f"High Tier (> {q66:.2f} kWh):    {sorted(meter_avg_load[meter_avg_load['cluster']=='high']['meter'].tolist())}")
    print("=" * 80 + "\n")

    df_features["cluster"] = df_features["meter"].map(meter_cluster_map)

    feature_cols = [
        "t_kWh", "day_of_week", "month", "is_weekend", "day_of_year",
        "lag_1", "lag_7", "lag_14", "rolling_7", "rolling_30", "meter_idx"
    ]
    target_col = "t_kWh"
    lookback_days = 60
    horizon_days = 30
    train_split = 0.70
    val_split = 0.15
    batch_size = 32
    epochs = 100
    learning_rate = 0.0005

    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Using device: {device}")

    all_pooled_preds = []
    all_pooled_trues = []
    all_pooled_meters = []

    cluster_metrics_summary = {}

    # 2. Iterate over each cluster and train a dedicated model
    for cluster_name in ["low", "medium", "high"]:
        logger.info(f"\n--- Training Cluster Model: {cluster_name.upper()} ---")
        df_c = df_features[df_features["cluster"] == cluster_name].copy()

        # Remap meter_idx within this cluster to 0..N_cluster-1
        unique_cluster_meters = sorted(df_c["meter"].unique())
        meter_to_cluster_idx = {m: idx for idx, m in enumerate(unique_cluster_meters)}
        df_c["meter_idx"] = df_c["meter"].map(meter_to_cluster_idx)

        # Train/val/test split per meter for this cluster
        train_dfs, val_dfs, test_dfs = [], [], []
        for meter_id, group in df_c.groupby("meter"):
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

        # Scale per meter
        train_df_scaled, scalers = scale_features(train_df_raw, feature_cols, target_col)
        val_df_scaled = transform_with_scalers(val_df_raw, feature_cols, target_col, scalers)
        test_df_scaled = transform_with_scalers(test_df_raw, feature_cols, target_col, scalers)

        # Create sequences
        train_X, train_y = create_seasonal_sequences(train_df_scaled, feature_cols, target_col, lookback_days, horizon_days, exclude_imputed=True)
        val_X, val_y = create_seasonal_sequences(val_df_scaled, feature_cols, target_col, lookback_days, horizon_days, exclude_imputed=True)

        test_X_list, test_y_list, test_meters_cluster = [], [], []
        for meter_id, group in test_df_scaled.groupby("meter"):
            X_m, y_m = create_seasonal_sequences(group, feature_cols, target_col, lookback_days, horizon_days, exclude_imputed=True)
            if len(X_m) > 0:
                test_X_list.append(X_m)
                test_y_list.append(y_m)
                test_meters_cluster.extend([str(meter_id)] * len(X_m))

        if not test_X_list:
            continue

        test_X = np.concatenate(test_X_list, axis=0)
        test_y = np.concatenate(test_y_list, axis=0)

        logger.info(f"Cluster {cluster_name.upper()} sequence shapes -> Train: {train_X.shape}, Val: {val_X.shape}, Test: {test_X.shape}")

        train_dataset = SmartMeterDataset(train_X, train_y)
        val_dataset = SmartMeterDataset(val_X, val_y)
        test_dataset = SmartMeterDataset(test_X, test_y)

        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

        num_cluster_meters = len(unique_cluster_meters)
        num_continuous_features = len(feature_cols) - 1

        model = LSTMForecaster(
            num_features=num_continuous_features,
            lookback=lookback_days,
            num_meters=num_cluster_meters,
            horizon=horizon_days,
            lstm_units=48,
            dense_units=32,
            dropout=0.2,
            embedding_dim=min(8, num_cluster_meters)
        ).to(device)

        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
        criterion = nn.MSELoss()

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

            if epoch_val_loss < best_val_loss:
                best_val_loss = epoch_val_loss
                best_epoch = epoch + 1
                best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    logger.info(f"Cluster {cluster_name.upper()} early stopping at epoch {epoch+1}. Best epoch: {best_epoch}")
                    break

        if best_model_state is not None:
            model.load_state_dict(best_model_state)

        # Save model
        models_dir = os.path.join("models", "experiments", "clustered")
        os.makedirs(models_dir, exist_ok=True)
        torch.save(model.state_dict(), os.path.join(models_dir, f"seasonal_cluster_{cluster_name}.pt"))

        # Predict & inverse scale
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

        for i in range(len(test_meters_cluster)):
            meter_id = test_meters_cluster[i]
            _, target_scaler = scalers[meter_id]
            inverse_preds[i] = target_scaler.inverse_transform(test_preds[i].reshape(-1, 1)).flatten()
            inverse_trues[i] = target_scaler.inverse_transform(test_y[i].reshape(-1, 1)).flatten()

        c_mae = float(np.mean(np.abs(inverse_trues - inverse_preds)))
        c_rmse = float(np.sqrt(np.mean((inverse_trues - inverse_preds) ** 2)))
        c_valid_mape = np.abs(inverse_trues) >= 0.1
        c_mape = float(np.mean(np.abs((inverse_trues[c_valid_mape] - inverse_preds[c_valid_mape]) / inverse_trues[c_valid_mape])) * 100)

        cluster_metrics_summary[cluster_name] = (c_mae, c_rmse, c_mape)
        logger.info(f"Cluster {cluster_name.upper()} Test Metrics -> MAE: {c_mae:.4f}, RMSE: {c_rmse:.4f}, MAPE: {c_mape:.2f}%")

        all_pooled_preds.append(inverse_preds)
        all_pooled_trues.append(inverse_trues)
        all_pooled_meters.extend(test_meters_cluster)

    # 3. Combine pooled predictions across all clusters
    pooled_preds = np.concatenate(all_pooled_preds, axis=0)
    pooled_trues = np.concatenate(all_pooled_trues, axis=0)
    pooled_meters = all_pooled_meters

    all_indices = list(range(len(pooled_meters)))
    br_indices = [i for i, m in enumerate(pooled_meters) if m.startswith("BR")]
    mh_indices = [i for i, m in enumerate(pooled_meters) if m.startswith("MH")]

    def compute_metrics(indices):
        if not indices:
            return 0.0, 0.0, 0.0
        t = pooled_trues[indices]
        p = pooled_preds[indices]
        mae = float(np.mean(np.abs(t - p)))
        rmse = float(np.sqrt(np.mean((t - p) ** 2)))
        valid_mape_mask = np.abs(t) >= 0.1
        if np.sum(valid_mape_mask) > 0:
            mape = float(np.mean(np.abs((t[valid_mape_mask] - p[valid_mape_mask]) / t[valid_mape_mask])) * 100)
        else:
            mape = 0.0
        return mae, rmse, mape

    mae_comb, rmse_comb, mape_comb = compute_metrics(all_indices)
    mae_br, rmse_br, mape_br = compute_metrics(br_indices)
    mae_mh, rmse_mh, mape_mh = compute_metrics(mh_indices)

    # Save metrics CSV
    results_dir = os.path.join("results", "experiments", "clustered")
    os.makedirs(results_dir, exist_ok=True)
    metrics_csv_path = os.path.join(results_dir, "seasonal_clustered_by_city.csv")
    df_metrics = pd.DataFrame([
        {"Group": "Combined", "MAE": mae_comb, "RMSE": rmse_comb, "MAPE": mape_comb},
        {"Group": "Bareilly (BR)", "MAE": mae_br, "RMSE": rmse_br, "MAPE": mape_br},
        {"Group": "Mathura (MH)", "MAE": mae_mh, "RMSE": rmse_mh, "MAPE": mape_mh}
    ])
    df_metrics.to_csv(metrics_csv_path, index=False)
    logger.info(f"Saved Clustered pooled city breakdown metrics to: {metrics_csv_path}")

    print("\n" + "=" * 80)
    print(" EXPERIMENT 3 — PER-CLUSTER SEASONAL FORECASTING RESULTS ".center(80, "="))
    print(f"{'Tier / Group':<20} | {'MAE (kWh)':<15} | {'RMSE (kWh)':<15} | {'MAPE (%)':<15}")
    print("-" * 80)
    for c_name in ["low", "medium", "high"]:
        c_mae, c_rmse, c_mape = cluster_metrics_summary[c_name]
        print(f"{'Tier: ' + c_name.capitalize():<20} | {c_mae:<15.4f} | {c_rmse:<15.4f} | {c_mape:<15.2f}%")
    print("-" * 80)
    print(f"{'Combined (Pooled)':<20} | {mae_comb:<15.4f} | {rmse_comb:<15.4f} | {mape_comb:<15.2f}%")
    print(f"{'Bareilly (BR)':<20} | {mae_br:<15.4f} | {rmse_br:<15.4f} | {mape_br:<15.2f}%")
    print(f"{'Mathura (MH)':<20} | {mae_mh:<15.4f} | {rmse_mh:<15.4f} | {mape_mh:<15.2f}%")
    print("=" * 80 + "\n")

if __name__ == "__main__":
    run_clustered_experiment()
