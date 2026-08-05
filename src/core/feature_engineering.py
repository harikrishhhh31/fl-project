"""
Feature Engineering Module for Smart Grid Load Forecasting.

This module provides data cleaning, interpolation, outlier clipping, and 
temporal/lag/rolling feature generation for smart meter energy consumption data.
"""

import os
import pandas as pd
import numpy as np
from typing import List

def build_features(
    df: pd.DataFrame, 
    meter_col: str = "meter", 
    date_col: str = "Date", 
    target_col: str = "t_kWh",
    max_gap_days: int = 7
) -> pd.DataFrame:
    """
    Cleans and engineers features from raw smart meter load profiles per meter.
    Detects gaps in raw dates longer than max_gap_days and tags imputed rows.

    Parameters:
        df: Input DataFrame with at least columns for meter, Date, and t_kWh.
        meter_col: Name of the column identifying unique smart meters.
        date_col: Name of the column identifying dates.
        target_col: Name of the target load column (t_kWh).
        max_gap_days: Maximum threshold of consecutive missing days before flagging as long gap imputation.

    Returns:
        A combined DataFrame across all meters with engineered features and is_imputed column,
        sorted by meter then Date.
    """
    if df.empty:
        return pd.DataFrame()

    # Ensure Date column is in datetime format
    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col])

    processed_dfs: List[pd.DataFrame] = []

    # Process each meter independently
    for meter_id, group in df.groupby(meter_col):
        group = group.copy()
        group = group.sort_values(by=date_col)

        # 0. Detect long gaps in original pre-reindex dates (> max_gap_days)
        obs_dates = group[date_col].drop_duplicates().sort_values().reset_index(drop=True)
        date_diffs = obs_dates.diff().dt.days

        long_gaps = []
        for i in range(1, len(obs_dates)):
            gap_len = date_diffs.iloc[i]
            if gap_len > max_gap_days:
                prev_d = obs_dates.iloc[i - 1]
                curr_d = obs_dates.iloc[i]
                long_gaps.append((prev_d, curr_d, gap_len))
                print(
                    f"Meter {meter_id}: Detected long gap of {gap_len} days "
                    f"between {prev_d.strftime('%Y-%m-%d')} and {curr_d.strftime('%Y-%m-%d')}"
                )

        # 1. Reindex each meter's rows to a complete daily calendar range (min to max date for that meter)
        min_date = group[date_col].min()
        max_date = group[date_col].max()
        full_date_range = pd.date_range(start=min_date, end=max_date, freq="D")

        group = group.set_index(date_col)
        group = group.reindex(full_date_range)
        group.index.name = date_col

        # Fill the meter column back for the reindexed daily dates
        group[meter_col] = meter_id

        # Flag is_imputed: True for any date falling inside a long gap (> max_gap_days), False otherwise
        group["is_imputed"] = False
        for prev_d, curr_d, _ in long_gaps:
            gap_mask = (group.index > prev_d) & (group.index < curr_d)
            group.loc[gap_mask, "is_imputed"] = True

        # Fill missing t_kWh with ffill() then linear interpolate()
        group[target_col] = group[target_col].ffill().interpolate(method="linear")

        # 2. IQR-clip t_kWh (Q1 - 1.5*IQR to Q3 + 1.5*IQR), computed per meter
        q1 = group[target_col].quantile(0.25)
        q3 = group[target_col].quantile(0.75)
        iqr = q3 - q1
        if not pd.isna(iqr):
            lower_bound = q1 - 1.5 * iqr
            upper_bound = q3 + 1.5 * iqr
            group[target_col] = group[target_col].clip(lower=lower_bound, upper=upper_bound)

        # 3. Add temporal features: day_of_week (0-6), month (1-12), is_weekend (0/1), day_of_year
        group["day_of_week"] = group.index.dayofweek
        group["month"] = group.index.month
        group["is_weekend"] = group.index.dayofweek.isin([5, 6]).astype(int)
        group["day_of_year"] = group.index.dayofyear

        # 4. Add lag features: lag_1, lag_7, lag_14 (shift on t_kWh, per meter)
        group["lag_1"] = group[target_col].shift(1)
        group["lag_7"] = group[target_col].shift(7)
        group["lag_14"] = group[target_col].shift(14)

        # 5. Add rolling features: rolling_7, rolling_30 (mean of t_kWh shifted by 1, per meter, min_periods=1)
        shifted_target = group[target_col].shift(1)
        group["rolling_7"] = shifted_target.rolling(window=7, min_periods=1).mean()
        group["rolling_30"] = shifted_target.rolling(window=30, min_periods=1).mean()

        # 6. Drop rows with any NaN (from lag/rolling warm-up)
        group = group.dropna()

        # Reset index to bring Date back as a column
        group = group.reset_index()

        processed_dfs.append(group)

    if not processed_dfs:
        return pd.DataFrame()

    # 7. Return the combined dataframe across all meters, sorted by meter then Date
    combined_df = pd.concat(processed_dfs, ignore_index=True)
    
    # Build a globally consistent stable mapping by checking all meters in df and available CSV files
    all_meters = set(combined_df[meter_col].unique())
    raw_dir = os.path.join("data", "raw")
    if os.path.exists(raw_dir):
        for f_name in os.listdir(raw_dir):
            if f_name.endswith(".csv"):
                try:
                    temp_df = pd.read_csv(os.path.join(raw_dir, f_name), usecols=[meter_col])
                    all_meters.update(temp_df[meter_col].unique())
                except Exception:
                    pass
                    
    sorted_meters = sorted(list(all_meters))
    meter_to_idx = {str(m): idx for idx, m in enumerate(sorted_meters)}
    
    # Add meter_idx column
    combined_df["meter_idx"] = combined_df[meter_col].map(meter_to_idx).astype(int)
    
    # Save the mapping file
    mapping_dir = os.path.join("data", "processed")
    os.makedirs(mapping_dir, exist_ok=True)
    import json
    mapping_path = os.path.join(mapping_dir, "meter_id_mapping.json")
    with open(mapping_path, "w") as f_out:
        json.dump(meter_to_idx, f_out, indent=4)
        
    combined_df = combined_df.sort_values(by=[meter_col, date_col]).reset_index(drop=True)
    return combined_df

if __name__ == "__main__":
    # Define file paths
    raw_dir = os.path.join("data", "raw")
    processed_dir = os.path.join("data", "processed")
    
    br_path = os.path.join(raw_dir, "SM Cleaned Data BR Aggregated.csv")
    mh_path = os.path.join(raw_dir, "SM Cleaned Data MH Aggregated.csv")
    out_path = os.path.join(processed_dir, "features.parquet")

    # Ensure processed directory exists
    os.makedirs(processed_dir, exist_ok=True)

    loaded_dfs = []
    
    # Process BR file if it exists
    if os.path.exists(br_path):
        print(f"Loading raw data from: {br_path}")
        df_br = pd.read_csv(br_path)
        print(f"Shape of BR raw data before processing: {df_br.shape}")
        df_br_feat = build_features(df_br)
        print(f"Shape of BR data after feature engineering: {df_br_feat.shape}")
        loaded_dfs.append(df_br_feat)
    else:
        print(f"File not found: {br_path}")

    # Process MH file if it exists
    if os.path.exists(mh_path):
        print(f"Loading raw data from: {mh_path}")
        df_mh = pd.read_csv(mh_path)
        print(f"Shape of MH raw data before processing: {df_mh.shape}")
        df_mh_feat = build_features(df_mh)
        print(f"Shape of MH data after feature engineering: {df_mh_feat.shape}")
        loaded_dfs.append(df_mh_feat)
    else:
        print(f"File not found: {mh_path}")

    if loaded_dfs:
        # Concatenate and save to data/processed/features.parquet
        final_df = pd.concat(loaded_dfs, ignore_index=True)
        
        # Align meter_idx globally on the final concatenated dataframe
        sorted_meters = sorted(final_df["meter"].unique())
        meter_to_idx = {str(m): idx for idx, m in enumerate(sorted_meters)}
        final_df["meter_idx"] = final_df["meter"].map(meter_to_idx).astype(int)
        
        # Save the global mapping to json
        import json
        with open(os.path.join(processed_dir, "meter_id_mapping.json"), "w") as f_out:
            json.dump(meter_to_idx, f_out, indent=4)
            
        br_rows = final_df[final_df["meter"].str.startswith("BR")]
        mh_rows = final_df[final_df["meter"].str.startswith("MH")]
        
        br_imputed_count = br_rows["is_imputed"].sum()
        mh_imputed_count = mh_rows["is_imputed"].sum()
        
        print("\n" + "=" * 75)
        print(" SUMMARY OF LONG GAPS AND IMPUTED ROWS BY CITY (> 7 DAYS) ".center(75, "="))
        print(f"{'City':<20} | {'Meters Count':<15} | {'Total Rows':<15} | {'Imputed Rows (is_imputed=True)':<30}")
        print("-" * 75)
        print(f"{'Bareilly (BR)':<20} | {br_rows['meter'].nunique():<15} | {len(br_rows):<15} | {br_imputed_count:<30}")
        print(f"{'Mathura (MH)':<20} | {mh_rows['meter'].nunique():<15} | {len(mh_rows):<15} | {mh_imputed_count:<30}")
        print("=" * 75 + "\n")
        
        print(f"Number of unique meters found: {len(sorted_meters)}")
        print(f"Updated Dataframe Columns ({len(final_df.columns)} columns): {list(final_df.columns)}")
        print(f"Final combined feature dataframe shape after changes: {final_df.shape}")
        print(f"Saving concatenated features of shape {final_df.shape} to {out_path}")
        final_df.to_parquet(out_path, index=False)
        print("Feature engineering pipeline completed successfully.")
    else:
        print("No raw data files were processed. Please place the raw files in data/raw.")
