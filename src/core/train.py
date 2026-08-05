"""
Training Module for Smart Grid Centralized LSTM Model.

This module loads the configuration, preprocessed features, scales data,
splits it chronologically, trains the LSTMForecaster model with early stopping,
evaluates metrics on the test set, and saves results.
"""

import os
import logging
import yaml
import json
import torch
import torch.nn as nn
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from typing import List, Tuple, Dict

# Set up logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

from src.core.dataset import scale_features, create_sequences, SmartMeterDataset
from src.core.model import LSTMForecaster

def run_training() -> None:
    # 1. Load config.yaml
    config_path = "config.yaml"
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found at: {config_path}")
    
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    
    lookback = int(config["lookback"])
    horizon = int(config["horizon"])
    lstm_units = int(config["lstm_units"])
    dense_units = int(config["dense_units"])
    dropout = float(config["dropout"])
    batch_size = int(config["batch_size"])
    epochs = int(config["epochs"])
    learning_rate = float(config["learning_rate"])
    train_split = float(config["train_split"])
    val_split = float(config["val_split"])
    
    # 2. Load preprocessed features
    processed_dir = os.path.join("data", "processed")
    features_path = os.path.join(processed_dir, "features.parquet")
    if not os.path.exists(features_path):
        raise FileNotFoundError(
            f"Preprocessed features not found at: {features_path}. "
            "Please run feature engineering first."
        )
    
    logger.info(f"Loading preprocessed features from: {features_path}")
    df_features = pd.read_parquet(features_path)
    
    # Define columns (10 continuous features + meter_idx at index -1)
    feature_cols = [
        "t_kWh", "day_of_week", "month", "is_weekend", "day_of_year",
        "lag_1", "lag_7", "lag_14", "rolling_7", "rolling_30", "meter_idx"
    ]
    target_col = "t_kWh"
    
    # Apply scaling per meter
    logger.info("Scaling features per meter...")
    df_scaled, scalers = scale_features(df_features, feature_cols, target_col)
    
    # Save scalers to models directory for inference/evaluation
    models_dir = os.path.join("models", "core")
    os.makedirs(models_dir, exist_ok=True)
    joblib.dump(scalers, os.path.join(models_dir, "scalers.joblib"))
    logger.info("Saved fitted scalers to models/core/scalers.joblib")
    
    # 3. Chronological split (not random) train/val/test per meter
    logger.info("Performing chronological train/val/test split...")
    train_dfs: List[pd.DataFrame] = []
    val_dfs: List[pd.DataFrame] = []
    test_dfs: List[pd.DataFrame] = []
    
    for meter_id, group in df_scaled.groupby("meter"):
        group = group.sort_values(by="Date")
        n = len(group)
        
        train_end = int(n * train_split)
        val_end = int(n * (train_split + val_split))
        
        train_dfs.append(group.iloc[:train_end])
        val_dfs.append(group.iloc[train_end:val_end])
        test_dfs.append(group.iloc[val_end:])
        
    train_df = pd.concat(train_dfs, ignore_index=True)
    val_df = pd.concat(val_dfs, ignore_index=True)
    test_df = pd.concat(test_dfs, ignore_index=True)
    
    logger.info(
        f"Split sizes -> Train DF: {train_df.shape[0]}, "
        f"Val DF: {val_df.shape[0]}, Test DF: {test_df.shape[0]}"
    )
    
    # Create sequences
    train_X, train_y = create_sequences(train_df, feature_cols, target_col, lookback, horizon)
    val_X, val_y = create_sequences(val_df, feature_cols, target_col, lookback, horizon)
    
    # Create test sequences and track which meter each test sequence belongs to
    test_X_list: List[np.ndarray] = []
    test_y_list: List[np.ndarray] = []
    test_meters: List[str] = []
    
    for meter_id, group in test_df.groupby("meter"):
        X_m, y_m = create_sequences(group, feature_cols, target_col, lookback, horizon)
        if len(X_m) > 0:
            test_X_list.append(X_m)
            test_y_list.append(y_m)
            test_meters.extend([str(meter_id)] * len(X_m))
            
    if not test_X_list:
        raise ValueError("Not enough test data to construct a single sequence.")
        
    test_X = np.concatenate(test_X_list, axis=0)
    test_y = np.concatenate(test_y_list, axis=0)
    
    logger.info(
        f"Sequence shapes -> Train X: {train_X.shape}, Val X: {val_X.shape}, Test X: {test_X.shape}"
    )
    
    # 4. Wrap in SmartMeterDataset + DataLoader
    train_dataset = SmartMeterDataset(train_X, train_y)
    val_dataset = SmartMeterDataset(val_X, val_y)
    test_dataset = SmartMeterDataset(test_X, test_y)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    # 5. Instantiate LSTMForecaster, optimizer, criterion
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Using device: {device}")
    
    num_meters = df_features["meter_idx"].nunique()
    # Continuous features exclude meter_idx
    num_continuous_features = len(feature_cols) - 1
    
    model = LSTMForecaster(
        num_features=num_continuous_features,
        lookback=lookback,
        num_meters=num_meters,
        horizon=horizon,
        lstm_units=lstm_units,
        dense_units=dense_units,
        dropout=dropout,
        embedding_dim=8
    ).to(device)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.MSELoss()
    
    # 6. Training loop with early stopping (patience=10)
    logger.info("Starting model training...")
    best_val_loss = float("inf")
    patience = 10
    patience_counter = 0
    best_model_state = None
    
    train_losses: List[float] = []
    val_losses: List[float] = []
    
    for epoch in range(epochs):
        # Training phase
        model.train()
        running_train_loss = 0.0
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            # Separate continuous features and meter indices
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
        
        # Validation phase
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
        
        # Log progress at intervals or if important
        if (epoch + 1) % 5 == 0 or epoch == 0:
            logger.info(
                f"Epoch {epoch+1:03d}/{epochs} - Train Loss: {epoch_train_loss:.6f} - Val Loss: {epoch_val_loss:.6f}"
            )
            
        # Check early stopping
        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                logger.info(f"Early stopping triggered at epoch {epoch+1}. Restoring best model weights.")
                break
                
    # Restore best weights
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
        
    # 7. Compute MAE, RMSE, MAPE on the test set using inverse-transform
    logger.info("Evaluating model on test set...")
    model.eval()
    all_preds: List[np.ndarray] = []
    with torch.no_grad():
        for batch_x, _ in test_loader:
            batch_x = batch_x.to(device)
            x_cont = batch_x[:, :, :-1]
            m_idx = batch_x[:, 0, -1].long()
            
            outputs = model(x_cont, m_idx)
            all_preds.append(outputs.cpu().numpy())
            
    test_preds = np.concatenate(all_preds, axis=0)
    
    # Perform per-meter inverse transformation
    inverse_preds = np.zeros_like(test_preds)
    inverse_trues = np.zeros_like(test_y)
    
    for i in range(len(test_meters)):
        meter_id = test_meters[i]
        _, target_scaler = scalers[meter_id]
        
        # Reshape to (horizon, 1) for scaler, inverse transform, and flatten back to (horizon,)
        inverse_preds[i] = target_scaler.inverse_transform(test_preds[i].reshape(-1, 1)).flatten()
        inverse_trues[i] = target_scaler.inverse_transform(test_y[i].reshape(-1, 1)).flatten()
        
    # Compute 3-way metrics breakdown (Combined, Bareilly, Mathura)
    all_indices = list(range(len(test_meters)))
    br_indices = [i for i, m in enumerate(test_meters) if str(m).startswith("BR")]
    mh_indices = [i for i, m in enumerate(test_meters) if str(m).startswith("MH")]

    def compute_group_metrics(indices, group_name=""):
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
            
        logger.info(f"Group '{group_name:<15}': Excluded {excluded_count:<6} rows from MAPE (actual < 0.1 kWh)")
        return mae, rmse, mape, excluded_count

    mae_comb, rmse_comb, mape_comb, _ = compute_group_metrics(all_indices, "Combined")
    mae_br, rmse_br, mape_br, _ = compute_group_metrics(br_indices, "Bareilly (BR)")
    mae_mh, rmse_mh, mape_mh, _ = compute_group_metrics(mh_indices, "Mathura (MH)")
    
    mae = mae_comb
    rmse = rmse_comb
    mape = mape_comb
    
    # 8. Save best model state_dict
    models_dir = os.path.join("models", "core")
    os.makedirs(models_dir, exist_ok=True)
    model_save_path = os.path.join(models_dir, "centralized_lstm.pt")
    torch.save(model.state_dict(), model_save_path)
    logger.info(f"Saved best model weights to: {model_save_path}")
    
    # 9. Save loss curve plot
    results_dir = os.path.join("results", "core")
    os.makedirs(results_dir, exist_ok=True)
    plot_save_path = os.path.join(results_dir, "centralized_loss_curve.png")
    
    plt.figure(figsize=(10, 6))
    plt.plot(train_losses, label="Train Loss", color="#1f77b4")
    plt.plot(val_losses, label="Validation Loss", color="#ff7f0e")
    plt.title("Centralized LSTM Training & Validation Loss")
    plt.xlabel("Epochs")
    plt.ylabel("MSE Loss")
    plt.legend()
    plt.grid(True)
    plt.savefig(plot_save_path, dpi=150)
    plt.close()
    logger.info(f"Saved centralized loss curve plot to: {plot_save_path}")
    
    # Plot actual vs predicted comparison
    comparison_plot_path = os.path.join(results_dir, "centralized_predictions_vs_actuals.png")
    
    # Load meter ID mapping
    mapping_path = os.path.join("data", "processed", "meter_id_mapping.json")
    if os.path.exists(mapping_path):
        with open(mapping_path, "r") as f_map:
            meter_id_mapping = json.load(f_map)
    else:
        # Fallback if mapping file doesn't exist
        meter_id_mapping = {m: idx for idx, m in enumerate(sorted(list(set(test_meters))))}
        
    # Get unique meters in the test set
    unique_test_meters = sorted(list(set(test_meters)))
    
    # Randomly select 3 distinct meters from those present in the test set (fixed seed for reproducibility)
    import random
    random.seed(42)
    selected_meters = random.sample(unique_test_meters, min(3, len(unique_test_meters)))
    selected_meters = sorted(selected_meters)
    
    plt.figure(figsize=(18, 10))
    
    # Row 1: Day-1 forecast vs actual (3 subplots in one row)
    for i, meter_id in enumerate(selected_meters):
        plt.subplot(2, 3, i + 1)
        meter_indices = [idx for idx, m in enumerate(test_meters) if m == meter_id]
        
        actual_day1 = [inverse_trues[idx][0] for idx in meter_indices]
        pred_day1 = [inverse_preds[idx][0] for idx in meter_indices]
        timeline = range(len(meter_indices))
        
        plt.plot(timeline, actual_day1, label="Actual Load", color="#2ca02c", linewidth=2, marker='o', markersize=3)
        plt.plot(timeline, pred_day1, label="Predicted (1-day ahead)", color="#d62728", linestyle="--", linewidth=2, marker='x', markersize=3)
        plt.title(f"Day-1 Forecast vs Actual: {meter_id}")
        plt.xlabel("Sequence Index")
        plt.ylabel("Electricity Load (kWh)")
        plt.legend()
        plt.grid(True, linestyle=":")
        
    # Row 2: 7-day trajectory plot showing one example trajectory per selected meter (wide subplot)
    plt.subplot(2, 1, 2)
    colors_actual = ["#1f77b4", "#9467bd", "#17becf"]
    colors_pred = ["#ff7f0e", "#bcbd22", "#d62728"]
    
    for i, meter_id in enumerate(selected_meters):
        meter_indices = [idx for idx, m in enumerate(test_meters) if m == meter_id]
        if meter_indices:
            # Pick the middle sample as representative
            idx = meter_indices[len(meter_indices) // 2]
            horizon_days = range(1, horizon + 1)
            
            plt.plot(horizon_days, inverse_trues[idx], color=colors_actual[i % 3], label=f"Actual {meter_id}", marker='o', linewidth=2)
            plt.plot(horizon_days, inverse_preds[idx], color=colors_pred[i % 3], label=f"Pred {meter_id}", marker='x', linestyle="--", linewidth=2)
            
    plt.title("Comparison of 7-Day Forecast Trajectories across Selected Meters")
    plt.xlabel("Horizon Day")
    plt.ylabel("Electricity consumption (kWh)")
    plt.xticks(range(1, horizon + 1))
    plt.legend()
    plt.grid(True, linestyle=":")
    
    plt.tight_layout()
    plt.savefig(comparison_plot_path, dpi=150)
    plt.close()
    logger.info(f"Saved predictions vs actuals comparison plot to: {comparison_plot_path}")
    
    # 10. Print final metrics
    print("\n" + "=" * 80)
    print(" CENTRALIZED WEEKLY FORECASTING FINAL SUMMARY (14in / 7out) ".center(80, "="))
    print("-" * 80)
    print("THREE-WAY PERFORMANCE BREAKDOWN:")
    print(f"{'Group':<20} | {'MAE (kWh)':<15} | {'RMSE (kWh)':<15} | {'MAPE (%)':<15}")
    print("-" * 80)
    print(f"{'Combined':<20} | {mae_comb:<15.4f} | {rmse_comb:<15.4f} | {mape_comb:<15.2f}%")
    print(f"{'Bareilly (BR)':<20} | {mae_br:<15.4f} | {rmse_br:<15.4f} | {mape_br:<15.2f}%")
    print(f"{'Mathura (MH)':<20} | {mae_mh:<15.4f} | {rmse_mh:<15.4f} | {mape_mh:<15.2f}%")
    print("=" * 80 + "\n")

if __name__ == "__main__":
    run_training()
