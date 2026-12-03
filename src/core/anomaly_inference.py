"""
Prediction-Time Anomaly Inference Module.

This module provides standalone functions to flag prediction anomalies at inference time.
It evaluates two distinct types of anomalies:
  1. Residual-based anomaly: abs(actual - predicted - res_mean) > threshold * res_std
  2. Extreme usage edge case: abs(actual - cons_mean) > 3.0 * cons_std

This module works independently of Federated Learning round-based detection.
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, Union, List, Optional

def flag_prediction_anomalies(
    meter_id: str,
    actual_values: Union[np.ndarray, List[float], pd.Series],
    predicted_values: Union[np.ndarray, List[float], pd.Series],
    residual_stats_lookup: Dict[str, Dict[str, float]],
    threshold: float = 2.5,
    dates: Optional[Union[List[Any], pd.Series, np.ndarray]] = None
) -> pd.DataFrame:
    """
    Flags prediction-time anomalies for a specific meter given actual and predicted loads.

    Parameters:
        meter_id: Unique smart meter identifier (e.g. 'BR05').
        actual_values: Actual load values (1D array-like).
        predicted_values: Model predicted load values (1D array-like).
        residual_stats_lookup: Lookup dict mapping meter_id -> stats dict containing
                               residual mean/std and consumption mean/std.
        threshold: Multiplier for stored residual std (default: 2.5).
        dates: Optional array/list of dates corresponding to the forecast horizon.

    Returns:
        pd.DataFrame containing:
          - date
          - actual
          - predicted
          - residual
          - is_residual_anomaly
          - is_extreme_usage
          - either_anomaly_flag
    """
    actuals = np.asarray(actual_values, dtype=float).flatten()
    preds = np.asarray(predicted_values, dtype=float).flatten()
    n = len(actuals)

    if len(preds) != n:
        raise ValueError(f"Length mismatch between actuals ({n}) and predictions ({len(preds)}).")

    residuals = actuals - preds

    # Retrieve meter statistics from lookup dictionary
    stats = residual_stats_lookup.get(str(meter_id), {})

    # Extract residual mean & std
    res_mean = stats.get("residual_mean", stats.get("mean", 0.0))
    res_std = stats.get("residual_std", stats.get("std", None))

    # If stored residual std is missing or 0, fallback to sample residual std or small default
    if res_std is None or res_std <= 1e-8:
        res_std = float(np.std(residuals)) if len(residuals) > 1 else 1.0
        if res_std <= 1e-8:
            res_std = 1.0

    # Extract consumption mean & std (historical descriptive stats for extreme usage)
    cons_mean = stats.get("consumption_mean", stats.get("hist_mean", float(np.mean(actuals))))
    cons_std = stats.get("consumption_std", stats.get("hist_std", float(np.std(actuals))))

    if cons_std <= 1e-8:
        cons_std = float(np.std(actuals)) if len(actuals) > 1 else 1.0
        if cons_std <= 1e-8:
            cons_std = 1.0

    # Flag 1: Residual anomaly (abs(residual) > threshold * res_std)
    # Using abs(residual - res_mean) to account for any slight systematic model bias
    is_residual_anomaly = np.abs(residuals - res_mean) > (threshold * res_std)

    # Flag 2: Extreme usage edge case (actual > 3 std from historical mean)
    is_extreme_usage = np.abs(actuals - cons_mean) > (3.0 * cons_std)

    # Combined flag (either condition met)
    either_anomaly_flag = is_residual_anomaly | is_extreme_usage

    # Handle dates column
    if dates is not None and len(dates) == n:
        date_col = dates
    else:
        date_col = [f"Day {i+1}" for i in range(n)]

    df_res = pd.DataFrame({
        "date": date_col,
        "actual": actuals,
        "predicted": preds,
        "residual": residuals,
        "is_residual_anomaly": is_residual_anomaly,
        "is_extreme_usage": is_extreme_usage,
        "either_anomaly_flag": either_anomaly_flag
    })

    return df_res

def print_anomaly_summary(df_anomalies: pd.DataFrame, meter_id: str):
    """
    Prints summary log of flagged anomalies for a meter.
    """
    total_days = len(df_anomalies)
    flagged_df = df_anomalies[df_anomalies["either_anomaly_flag"]]
    n_flagged = len(flagged_df)

    print("\n" + "=" * 80)
    print(f" ANOMALY INFERENCE SUMMARY (METER: {meter_id}) ".center(80, "="))
    print(f"{n_flagged} of {total_days} days flagged as anomalous/extreme for meter {meter_id}")

    if n_flagged > 0:
        print("-" * 80)
        print(f"{'Date/Day':<12} | {'Actual':<10} | {'Predicted':<10} | {'Residual':<10} | {'Type':<25}")
        print("-" * 80)
        for _, row in flagged_df.iterrows():
            d_str = str(row['date'])
            if hasattr(row['date'], 'strftime'):
                d_str = row['date'].strftime("%Y-%m-%d")
            
            anomaly_types = []
            if row['is_residual_anomaly']:
                anomaly_types.append("Residual (>2.5 std)")
            if row['is_extreme_usage']:
                anomaly_types.append("Extreme Usage (>3 std)")
            type_str = ", ".join(anomaly_types)

            print(
                f"{d_str:<12} | {row['actual']:<10.4f} | {row['predicted']:<10.4f} | "
                f"{row['residual']:<10.4f} | {type_str:<25}"
            )
    print("=" * 80 + "\n")
