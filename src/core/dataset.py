"""
Dataset Module for PyTorch direct multi-step forecasting.

This module provides feature scaling per meter, sequence generation for 
direct multi-step forecasting, and the custom PyTorch Dataset implementation.
"""

import os
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset
from sklearn.preprocessing import MinMaxScaler
from typing import List, Tuple, Dict

def scale_features(
    df: pd.DataFrame, 
    feature_cols: List[str], 
    target_col: str, 
    meter_col: str = "meter"
) -> Tuple[pd.DataFrame, Dict[str, Tuple[MinMaxScaler, MinMaxScaler]]]:
    """
    Fits separate MinMaxScaler per meter on its rows, transforms the data in-place,
    and returns the scaled DataFrame along with a dictionary of the fitted scalers.

    Parameters:
        df: Input DataFrame with features and meter column.
        feature_cols: List of feature column names to scale.
        target_col: Target column name to scale.
        meter_col: Name of the meter column identifying unique meters.

    Returns:
        df: The transformed DataFrame (scaled in place).
        scalers: Dict mapping meter_id to a tuple of (feature_scaler, target_scaler).
    """
    df = df.copy()
    # Exclude meter_idx from MinMaxScaler scaling (must stay as a raw integer)
    scale_cols = [col for col in feature_cols if col != "meter_idx"]
    
    # Cast float feature columns and target to float32 to avoid dtype deprecation warnings
    df[scale_cols] = df[scale_cols].astype(np.float32)
    df[target_col] = df[target_col].astype(np.float32)
    if "meter_idx" in df.columns:
        df["meter_idx"] = df["meter_idx"].astype(np.int32)
        
    scalers = {}

    for meter_id, group in df.groupby(meter_col):
        # Fit MinMaxScaler on features (excluding meter_idx) for this meter
        feat_scaler = MinMaxScaler()
        feat_scaler.fit(group[scale_cols].values)

        # Fit MinMaxScaler on target for this meter
        target_scaler = MinMaxScaler()
        target_scaler.fit(group[[target_col]].values)

        # Store scalers
        scalers[str(meter_id)] = (feat_scaler, target_scaler)

        # Transform in place for this meter's rows
        idx = group.index
        df.loc[idx, scale_cols] = feat_scaler.transform(group[scale_cols].values)
        df.loc[idx, target_col] = target_scaler.transform(group[[target_col]].values).squeeze(axis=1)

    return df, scalers

def create_sequences(
    df: pd.DataFrame, 
    feature_cols: List[str], 
    target_col: str, 
    lookback: int, 
    horizon: int, 
    meter_col: str = "meter",
    exclude_imputed: bool = False
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Groups the DataFrame by meter, and generates sliding window sequences for features and targets.
    Windows do not cross meter boundaries. Optionally filters out windows containing long-gap imputed targets.

    Parameters:
        df: Scaled DataFrame containing the smart meter records.
        feature_cols: List of column names used as inputs.
        target_col: Name of the target column.
        lookback: Input window size (number of previous time steps).
        horizon: Forecasting horizon size (number of future steps to predict).
        meter_col: Name of the meter column identifying unique meters.
        exclude_imputed: If True, skips windows whose horizon target portion contains any is_imputed=True row.

    Returns:
        X: Feature array of shape (n_samples, lookback, n_features).
        y: Target array of shape (n_samples, horizon).
    """
    X_list: List[np.ndarray] = []
    y_list: List[np.ndarray] = []

    total_dropped = 0
    dropped_per_meter: Dict[str, int] = {}

    # Process each meter group separately
    for meter_id, group in df.groupby(meter_col):
        group = group.sort_values(by="Date")
        n_rows = len(group)
        
        # If there are not enough samples for a single sequence, skip this meter
        if n_rows < (lookback + horizon):
            continue

        feat_values = group[feature_cols].values
        target_values = group[target_col].values
        
        if "is_imputed" in group.columns:
            imputed_values = group["is_imputed"].values.astype(bool)
        else:
            imputed_values = np.zeros(n_rows, dtype=bool)

        meter_dropped = 0

        # Build sliding windows
        for i in range(n_rows - lookback - horizon + 1):
            target_imputed = imputed_values[i + lookback : i + lookback + horizon]
            if exclude_imputed and np.any(target_imputed):
                meter_dropped += 1
                continue

            X_list.append(feat_values[i : i + lookback])
            y_list.append(target_values[i + lookback : i + lookback + horizon])

        if meter_dropped > 0:
            dropped_per_meter[str(meter_id)] = meter_dropped
            total_dropped += meter_dropped

    if exclude_imputed and total_dropped > 0:
        print(f"Total window sequences dropped due to long-gap imputation (exclude_imputed=True): {total_dropped}")
        if dropped_per_meter:
            print("Dropped window count breakdown per meter:")
            for m_id, count in dropped_per_meter.items():
                print(f"  - Meter {m_id}: {count} dropped")

    if not X_list:
        return np.empty((0, lookback, len(feature_cols))), np.empty((0, horizon))

    X = np.array(X_list, dtype=np.float32)
    y = np.array(y_list, dtype=np.float32)

    return X, y

class SmartMeterDataset(Dataset):
    """
    Custom PyTorch Dataset wrapper for smart meter sliding window tensors.
    """
    def __init__(self, X: np.ndarray, y: np.ndarray):
        """
        Parameters:
            X: Input feature array of shape (n_samples, lookback, n_features).
            y: Target array of shape (n_samples, horizon).
        """
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.X[idx], self.y[idx]

if __name__ == "__main__":
    # Define paths
    processed_dir = os.path.join("data", "processed")
    parquet_path = os.path.join(processed_dir, "features.parquet")

    # Generate dummy features file if not exists for demonstration
    if not os.path.exists(parquet_path):
        print(f"File {parquet_path} not found. Generating dummy features for demonstration...")
        dates = pd.date_range("2023-01-01", "2023-06-30", freq="D")
        
        m1 = pd.DataFrame({
            "meter": "M1",
            "Date": dates,
            "t_kWh": np.random.uniform(5.0, 20.0, len(dates)),
            "day_of_week": dates.dayofweek,
            "month": dates.month,
            "is_weekend": dates.dayofweek.isin([5, 6]).astype(int),
            "day_of_year": dates.dayofyear,
            "lag_1": np.random.uniform(5.0, 20.0, len(dates)),
            "lag_7": np.random.uniform(5.0, 20.0, len(dates)),
            "lag_14": np.random.uniform(5.0, 20.0, len(dates)),
            "rolling_7": np.random.uniform(5.0, 20.0, len(dates)),
            "rolling_30": np.random.uniform(5.0, 20.0, len(dates)),
            "meter_idx": 0
        })
        
        m2 = pd.DataFrame({
            "meter": "M2",
            "Date": dates,
            "t_kWh": np.random.uniform(10.0, 30.0, len(dates)),
            "day_of_week": dates.dayofweek,
            "month": dates.month,
            "is_weekend": dates.dayofweek.isin([5, 6]).astype(int),
            "day_of_year": dates.dayofyear,
            "lag_1": np.random.uniform(10.0, 30.0, len(dates)),
            "lag_7": np.random.uniform(10.0, 30.0, len(dates)),
            "lag_14": np.random.uniform(10.0, 30.0, len(dates)),
            "rolling_7": np.random.uniform(10.0, 30.0, len(dates)),
            "rolling_30": np.random.uniform(10.0, 30.0, len(dates)),
            "meter_idx": 1
        })
        
        df_dummy = pd.concat([m1, m2], ignore_index=True)
        os.makedirs(processed_dir, exist_ok=True)
        df_dummy.to_parquet(parquet_path, index=False)
        print("Dummy features saved.")

    # Load features
    print(f"Loading features from: {parquet_path}")
    df_features = pd.read_parquet(parquet_path)
    print(f"Initial shape: {df_features.shape}")

    # Define columns
    feature_cols = [
        "t_kWh", "day_of_week", "month", "is_weekend", "day_of_year",
        "lag_1", "lag_7", "lag_14", "rolling_7", "rolling_30", "meter_idx"
    ]
    target_col = "t_kWh"

    # Scale features per meter
    print("Applying MinMaxScaler scaling per meter...")
    df_scaled, scalers = scale_features(df_features, feature_cols, target_col)
    
    print(f"Number of unique meters found: {df_features['meter'].nunique()}")
    print(f"Final combined feature dataframe shape after changes: {df_features.shape}")

    # Create sequences
    lookback = 14
    horizon = 7
    print(f"Creating sliding window sequences (lookback={lookback}, horizon={horizon})...")
    X, y = create_sequences(df_scaled, feature_cols, target_col, lookback, horizon)

    print(f"Final X shape: {X.shape}")
    print(f"Final y shape: {y.shape}")
