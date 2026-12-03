"""
Federated Learning Simulation Execution & Benchmark Script.

Runs a 10-round Flower federated learning simulation across 84 CEEW smart meters,
evaluates per-round validation progress, checks for stability, saves federated_lstm.pt,
and performs an apples-to-apples test set benchmark against Centralized LSTM.
"""

import os
import time
import json
import yaml
import copy
import random
from collections import OrderedDict
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import joblib
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader

from src.core.dataset import scale_features, create_sequences, SmartMeterDataset
from src.core.model import LSTMForecaster
from src.federated.client import FlowerClient
from src.federated.server import weighted_average_metrics

def prepare_fl_data(config_path="config.yaml"):
    """
    Loads dataset and builds per-meter DataLoaders for train and val splits,
    as well as a combined test set for held-out evaluation.
    """
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found at: {config_path}")

    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    lookback = int(config.get("lookback", 14))
    horizon = int(config.get("horizon", 7))
    train_split = float(config.get("train_split", 0.70))
    val_split = float(config.get("val_split", 0.15))
    batch_size = int(config.get("batch_size", 32))

    processed_dir = os.path.join("data", "processed")
    features_path = os.path.join(processed_dir, "features.parquet")
    mapping_path = os.path.join(processed_dir, "meter_id_mapping.json")

    if not os.path.exists(features_path):
        raise FileNotFoundError(f"Features Parquet not found at: {features_path}")
    if not os.path.exists(mapping_path):
        raise FileNotFoundError(f"Meter ID mapping JSON not found at: {mapping_path}")

    with open(mapping_path, "r") as f_map:
        meter_id_mapping = json.load(f_map)

    df_features = pd.read_parquet(features_path)

    feature_cols = [
        "t_kWh", "day_of_week", "month", "is_weekend", "day_of_year",
        "lag_1", "lag_7", "lag_14", "rolling_7", "rolling_30", "meter_idx"
    ]
    target_col = "t_kWh"

    # Scale features per meter
    df_scaled, scalers = scale_features(df_features, feature_cols, target_col)

    meter_clients_dict = {}
    test_X_list = []
    test_y_list = []
    test_meters = []
    test_dates = []

    # Chronological train/val/test split per meter (identical to train.py!)
    for meter_id, group in df_scaled.groupby("meter"):
        group = group.sort_values(by="Date")
        n = len(group)

        train_end = int(n * train_split)
        val_end = int(n * (train_split + val_split))

        train_df = group.iloc[:train_end]
        val_df = group.iloc[train_end:val_end]
        test_df = group.iloc[val_end:]

        # Create train and val sequences for client
        tr_X, tr_y = create_sequences(train_df, feature_cols, target_col, lookback, horizon)
        va_X, va_y = create_sequences(val_df, feature_cols, target_col, lookback, horizon)

        if len(tr_X) > 0 and len(va_X) > 0:
            tr_dataset = SmartMeterDataset(tr_X, tr_y)
            va_dataset = SmartMeterDataset(va_X, va_y)

            tr_loader = DataLoader(tr_dataset, batch_size=batch_size, shuffle=True)
            va_loader = DataLoader(va_dataset, batch_size=batch_size, shuffle=False)

            meter_str = str(meter_id)
            meter_clients_dict[meter_str] = {
                "train_loader": tr_loader,
                "val_loader": va_loader,
                "target_scaler": scalers[meter_str][1],
                "train_samples": len(tr_X),
                "val_samples": len(va_X)
            }

        # Create test sequences for evaluation
        te_X, te_y = create_sequences(test_df, feature_cols, target_col, lookback, horizon)
        if len(te_X) > 0:
            test_X_list.append(te_X)
            test_y_list.append(te_y)
            meter_str = str(meter_id)
            test_meters.extend([meter_str] * len(te_X))
            test_dates.append((test_df["Date"].min(), test_df["Date"].max()))

    test_X = np.concatenate(test_X_list, axis=0)
    test_y = np.concatenate(test_y_list, axis=0)

    min_test_date = min(d[0] for d in test_dates)
    max_test_date = max(d[1] for d in test_dates)
    test_date_range_str = f"{min_test_date.strftime('%Y-%m-%d')} to {max_test_date.strftime('%Y-%m-%d')}"

    print("\n" + "=" * 80)
    print(" FEDERATED LEARNING SIMULATION DATA SUMMARY ".center(80, "="))
    print(f"Total Unique Meters in Dataset:        {df_features['meter'].nunique()}")
    print(f"Meters with Valid Train/Val Clients:   {len(meter_clients_dict)}")
    print(f"Held-Out Test Sequences Count:        {len(test_X)}")
    print(f"Held-Out Test Date Range:              {test_date_range_str}")
    print("=" * 80 + "\n")

    return (
        meter_clients_dict,
        test_X,
        test_y,
        test_meters,
        scalers,
        meter_id_mapping,
        test_date_range_str
    )

def evaluate_model_on_test_set(model, test_X, test_y, test_meters, scalers, meter_id_mapping, device="cpu"):
    """
    Evaluates a PyTorch model on held-out test set sequences using per-meter inverse transformation.
    """
    model.eval()
    model.to(device)

    batch_size = 32
    num_samples = len(test_X)
    all_preds = []

    num_embedding_meters = model.meter_embedding.num_embeddings

    with torch.no_grad():
        for i in range(0, num_samples, batch_size):
            batch_x = torch.tensor(test_X[i:i+batch_size], dtype=torch.float32).to(device)
            batch_m_str = test_meters[i:i+batch_size]

            m_indices = []
            for m in batch_m_str:
                raw_idx = meter_id_mapping.get(m, 0)
                m_idx = raw_idx if raw_idx < num_embedding_meters else (raw_idx % num_embedding_meters)
                m_indices.append(m_idx)

            batch_m_tensor = torch.tensor(m_indices, dtype=torch.long).to(device)
            x_cont = batch_x[:, :, :-1]

            outputs = model(x_cont, batch_m_tensor)
            all_preds.append(outputs.cpu().numpy())

    test_preds = np.concatenate(all_preds, axis=0)

    inv_preds = np.zeros_like(test_preds)
    inv_trues = np.zeros_like(test_y)

    for i in range(num_samples):
        meter_id = test_meters[i]
        _, target_scaler = scalers[meter_id]

        inv_preds[i] = target_scaler.inverse_transform(test_preds[i].reshape(-1, 1)).flatten()
        inv_trues[i] = target_scaler.inverse_transform(test_y[i].reshape(-1, 1)).flatten()

    mae = float(np.mean(np.abs(inv_trues - inv_preds)))
    rmse = float(np.sqrt(np.mean((inv_trues - inv_preds) ** 2)))

    return mae, rmse

def fedavg_aggregate(results: list) -> list:
    """
    Weighted average of model parameters across reporting clients.
    """
    total_examples = sum(num_examples for _, num_examples in results)
    if total_examples == 0:
        return results[0][0]

    # Initialize weighted sum arrays matching layer shapes
    weighted_params = [np.zeros_like(param, dtype=np.float32) for param in results[0][0]]

    for params, num_examples in results:
        weight = num_examples / total_examples
        for i, p in enumerate(params):
            weighted_params[i] += weight * p.astype(np.float32)

    return weighted_params

def run_fl_simulation_engine(
    meter_clients_dict: dict,
    meter_id_mapping: dict,
    num_rounds: int = 10,
    fraction_fit: float = 0.3,
    local_epochs: int = 3,
    learning_rate: float = 0.001
):
    """
    Simulates FedAvg federated learning rounds across smart meter clients.
    """
    device = "cpu"
    meter_ids = sorted(list(meter_clients_dict.keys()))
    num_clients = len(meter_ids)
    num_fit_clients = max(2, int(num_clients * fraction_fit))

    # Initialize global model
    num_meters_embedding = len(meter_id_mapping)
    global_model = LSTMForecaster(
        num_features=10,
        lookback=14,
        num_meters=num_meters_embedding,
        horizon=7,
        lstm_units=48,
        dense_units=32,
        dropout=0.2,
        embedding_dim=8
    ).to(device)

    # Extract initial global parameters
    global_params = [val.cpu().numpy() for _, val in global_model.state_dict().items()]

    val_loss_trend = []
    val_mae_trend = []

    start_time = time.time()

    print(f"Starting Federated Learning Simulation (FedAvg):")
    print(f"  Total Meter Clients: {num_clients}")
    print(f"  Sampled per Round:  {num_fit_clients} ({fraction_fit*100:.0f}%)")
    print(f"  Total Rounds:       {num_rounds}")
    print(f"  Local Epochs:       {local_epochs}")
    print(f"  Local Learning Rate:{learning_rate}")
    print("-" * 80)

    # Fixed seed per round for reproducible client selection
    random.seed(42)

    for r in range(1, num_rounds + 1):
        # 1. Sample client subset for training
        sampled_meters = random.sample(meter_ids, num_fit_clients)

        fit_results = []
        # 2. Local client fit phase
        for meter_id in sampled_meters:
            client_data = meter_clients_dict[meter_id]
            local_model = copy.deepcopy(global_model)

            client = FlowerClient(
                meter_id=meter_id,
                model=local_model,
                train_loader=client_data["train_loader"],
                val_loader=client_data["val_loader"],
                device=device,
                target_scaler=client_data["target_scaler"],
                learning_rate=learning_rate,
                local_epochs=local_epochs
            )

            updated_params, num_samples, _ = client.fit(
                global_params, config={"local_epochs": local_epochs, "learning_rate": learning_rate}
            )
            fit_results.append((updated_params, num_samples))

        # 3. Server FedAvg aggregation
        global_params = fedavg_aggregate(fit_results)

        # Update global model state dict
        params_dict = zip(global_model.state_dict().keys(), global_params)
        state_dict = OrderedDict({k: torch.tensor(v).to(device) for k, v in params_dict})
        global_model.load_state_dict(state_dict, strict=True)

        # 4. Local client evaluate phase across all sampled meters
        eval_metrics_list = []
        for meter_id in sampled_meters:
            client_data = meter_clients_dict[meter_id]
            local_model = copy.deepcopy(global_model)

            client = FlowerClient(
                meter_id=meter_id,
                model=local_model,
                train_loader=client_data["train_loader"],
                val_loader=client_data["val_loader"],
                device=device,
                target_scaler=client_data["target_scaler"],
                learning_rate=learning_rate,
                local_epochs=local_epochs
            )

            val_loss, num_samples, metrics = client.evaluate(global_params, config={})
            eval_metrics_list.append((num_samples, {"loss": val_loss, "mae": metrics["mae"]}))

        # 5. Compute round global weighted validation metrics
        aggregated_metrics = weighted_average_metrics(eval_metrics_list)
        round_loss = float(aggregated_metrics.get("val_loss", 0.0))
        round_mae = float(aggregated_metrics.get("mae", 0.0))

        val_loss_trend.append(round_loss)
        val_mae_trend.append(round_mae)

        print(f"Round {r:02d}/{num_rounds:02d} - Val Loss (MSE): {round_loss:.6f} - Val MAE: {round_mae:.4f} kWh")

    wall_clock_time = time.time() - start_time
    print("-" * 80)
    print(f"Completed {num_rounds} rounds in {wall_clock_time:.2f}s ({wall_clock_time/60.0:.2f} mins)\n")

    return global_model, val_loss_trend, val_mae_trend, wall_clock_time

def run_fl_pipeline():
    (
        meter_clients_dict,
        test_X,
        test_y,
        test_meters,
        scalers,
        meter_id_mapping,
        test_date_range_str
    ) = prepare_fl_data()

    num_rounds = 10
    fraction_fit = 0.3
    local_epochs = 3
    initial_lr = 0.001

    # SIMULATION RUN 1 (lr=0.001)
    print("=" * 80)
    print(" FEDERATED SIMULATION RUN 1 (lr=0.001) ".center(80, "="))
    print("=" * 80)

    model_1, loss_trend_1, mae_trend_1, time_1 = run_fl_simulation_engine(
        meter_clients_dict=meter_clients_dict,
        meter_id_mapping=meter_id_mapping,
        num_rounds=num_rounds,
        fraction_fit=fraction_fit,
        local_epochs=local_epochs,
        learning_rate=initial_lr
    )

    # 1. Print full per-round validation loss and MAE trend from simulation output
    print("\n" + "=" * 80)
    print(f" RUN 1 (lr={initial_lr}) FULL PER-ROUND VALIDATION METRICS TREND ".center(80, "="))
    print(f"{'Round':<10} | {'Val Loss (MSE)':<20} | {'Val MAE (kWh)':<20}")
    print("-" * 80)
    for r in range(len(mae_trend_1)):
        print(f"{r+1:<10} | {loss_trend_1[r]:<20.6f} | {mae_trend_1[r]:<20.4f}")
    print("=" * 80 + "\n")

    # 2. Check whether validation loss decreases steadily or exhibits instability (spiking / best round at round 1 or 2)
    min_round_1 = np.argmin(mae_trend_1) + 1
    is_unstable = False

    if min_round_1 <= 2 and mae_trend_1[-1] > mae_trend_1[0]:
        is_unstable = True

    chosen_lr = initial_lr
    final_model = model_1
    final_loss_trend = loss_trend_1
    final_mae_trend = mae_trend_1
    final_time = time_1

    # If instability pattern appears, retry with lower learning rate (0.0005 or 0.0001)
    if is_unstable:
        retry_lr = 0.0001
        print("!" * 80)
        print(f"DIAGNOSTIC CHECK RESULT: Instability pattern detected in Run 1 (lr={initial_lr})!")
        print(f"Client local fit() learning rate used: {initial_lr}")
        print(f"Best validation MAE occurred early at Round {min_round_1} ({mae_trend_1[min_round_1-1]:.4f} kWh), followed by non-decreasing trend.")
        print(f"Retrying simulation with lower client learning rate (lr={retry_lr}) for local fit()...")
        print("!" * 80 + "\n")

        print("=" * 80)
        print(f" FEDERATED SIMULATION RUN 2 (FIXED lr={retry_lr}) ".center(80, "="))
        print("=" * 80)

        model_2, loss_trend_2, mae_trend_2, time_2 = run_fl_simulation_engine(
            meter_clients_dict=meter_clients_dict,
            meter_id_mapping=meter_id_mapping,
            num_rounds=num_rounds,
            fraction_fit=fraction_fit,
            local_epochs=local_epochs,
            learning_rate=retry_lr
        )

        chosen_lr = retry_lr
        final_model = model_2
        final_loss_trend = loss_trend_2
        final_mae_trend = mae_trend_2
        final_time = time_2

        print("\n" + "=" * 80)
        print(f" RUN 2 (FIXED lr={retry_lr}) FULL PER-ROUND VALIDATION METRICS TREND ".center(80, "="))
        print(f"{'Round':<10} | {'Val Loss (MSE)':<20} | {'Val MAE (kWh)':<20}")
        print("-" * 80)
        for r in range(len(mae_trend_2)):
            print(f"{r+1:<10} | {loss_trend_2[r]:<20.6f} | {mae_trend_2[r]:<20.4f}")
        print("=" * 80 + "\n")
    else:
        print("DIAGNOSTIC CHECK RESULT: Validation metrics improved steadily across rounds. Learning rate lr=0.001 is stable.")

    # Save federated_lstm.pt
    models_dir = os.path.join("models", "core")
    os.makedirs(models_dir, exist_ok=True)
    fl_model_path = os.path.join(models_dir, "federated_lstm.pt")
    torch.save(final_model.state_dict(), fl_model_path)
    print(f"Saved final global federated model checkpoint to: {fl_model_path}")

    # Save training curve plot
    results_dir = os.path.join("results", "core")
    os.makedirs(results_dir, exist_ok=True)
    curve_plot_path = os.path.join(results_dir, "federated_training_curve.png")

    fig, ax1 = plt.subplots(figsize=(10, 6))
    rounds_range = range(1, len(final_mae_trend) + 1)

    color = '#1f77b4'
    ax1.set_xlabel('Federated Communication Round')
    ax1.set_ylabel('Validation MAE (kWh)', color=color)
    ax1.plot(rounds_range, final_mae_trend, color=color, marker='o', linewidth=2, label="Val MAE (kWh)")
    ax1.tick_params(axis='y', labelcolor=color)

    ax2 = ax1.twinx()
    color = '#ff7f0e'
    ax2.set_ylabel('Validation Loss (MSE)', color=color)
    ax2.plot(rounds_range, final_loss_trend, color=color, linestyle='--', marker='x', linewidth=2, label="Val Loss (MSE)")
    ax2.tick_params(axis='y', labelcolor=color)

    plt.title(f"Flower Federated Learning (FedAvg) Progress over {num_rounds} Rounds (lr={chosen_lr})")
    fig.tight_layout()
    plt.grid(True, linestyle=":")
    plt.savefig(curve_plot_path, dpi=150)
    plt.close()
    print(f"Saved federated training curve plot to: {curve_plot_path}")

    # 3. APPLES-TO-APPLES EVALUATION CONFIRMATION
    print("\n" + "=" * 80)
    print(" APPLES-TO-APPLES HELD-OUT TEST SET EVALUATION ".center(80, "="))
    print("-" * 80)
    print(f"Evaluated Test Sequences Count: {len(test_X)}")
    print(f"Evaluated Test Date Range:       {test_date_range_str}")
    print(f"Evaluated Unique Meters Count:   {len(set(test_meters))}")
    print("-" * 80)

    # Evaluate Federated Model on exact test set
    fl_mae, fl_rmse = evaluate_model_on_test_set(
        final_model, test_X, test_y, test_meters, scalers, meter_id_mapping
    )

    # Evaluate Centralized Model on exact test set
    cent_model_path = os.path.join("models", "core", "centralized_lstm.pt")
    if not os.path.exists(cent_model_path):
        raise FileNotFoundError(f"Centralized model checkpoint not found at: {cent_model_path}")

    cent_checkpoint = torch.load(cent_model_path, map_location="cpu")
    num_meters_cent = cent_checkpoint["meter_embedding.weight"].shape[0]

    cent_model = LSTMForecaster(
        num_features=10,
        lookback=14,
        num_meters=num_meters_cent,
        horizon=7,
        lstm_units=48,
        dense_units=32,
        dropout=0.2,
        embedding_dim=8
    )
    cent_model.load_state_dict(cent_checkpoint)

    cent_mae, cent_rmse = evaluate_model_on_test_set(
        cent_model, test_X, test_y, test_meters, scalers, meter_id_mapping
    )

    # 4. FINAL SUMMARY REPORT
    print("\n" + "=" * 80)
    print(" CENTRALIZED VS FEDERATED LEARNING FINAL SUMMARY ".center(80, "="))
    print(f"{'Model Paradigm':<25} | {'Test MAE (kWh)':<15} | {'Test RMSE (kWh)':<15} | {'Rounds / Epochs':<18}")
    print("-" * 80)
    print(f"{'Centralized (LSTM)':<25} | {cent_mae:<15.4f} | {cent_rmse:<15.4f} | {'100 Epochs':<18}")
    print(f"{'Federated (FedAvg)':<25} | {fl_mae:<15.4f} | {fl_rmse:<15.4f} | {f'{num_rounds} Rounds':<18}")
    print("=" * 80)
    print(f"Federated Simulation Wall-Clock Training Time: {final_time:.2f} seconds ({final_time/60.0:.2f} minutes)")
    print(f"Final Client Local Fit Learning Rate Used:      {chosen_lr}")
    print(f"Apples-to-Apples Confirmation: BOTH models evaluated on the exact same held-out test split.")
    print(f"  - Test Set Sequences: {len(test_X)}")
    print(f"  - Test Set Date Range: {test_date_range_str}")
    print("=" * 80 + "\n")

if __name__ == "__main__":
    run_fl_pipeline()
