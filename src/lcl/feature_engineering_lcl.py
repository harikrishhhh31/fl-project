"""
LCL Feature Engineering Module.

Adapts feature engineering from src/core/feature_engineering.py to the LCL dataset.
Aggregates half-hourly consumption readings from data/raw/lcl/lcl_subsample_300.csv
to daily resolution, detects long gaps (>7 days), applies ffill/linear interpolation,
computes temporal/lag/rolling features, includes binary time-of-use tariff encoding,
and saves the output to data/lcl/processed/features_lcl.parquet.
"""

import os
import sys
import json
import polars as pl
import pandas as pd
import numpy as np
from typing import Tuple

# Ensure workspace root is in sys.path for module imports
sys.path.insert(0, ".")

# Configure UTF-8 for console output on Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from src.core.feature_engineering import build_features

def run_lcl_feature_engineering() -> pd.DataFrame:
    input_csv = os.path.abspath(os.path.join("data", "raw", "lcl", "lcl_subsample_300.csv"))
    output_dir = os.path.abspath(os.path.join("data", "lcl", "processed"))
    output_parquet = os.path.join(output_dir, "features_lcl.parquet")
    output_mapping = os.path.join(output_dir, "meter_id_mapping_lcl.json")

    os.makedirs(output_dir, exist_ok=True)

    if not os.path.exists(input_csv):
        raise FileNotFoundError(f"Input subsample CSV not found at: {input_csv}. Run subsample_lcl.py first.")

    print("=" * 80)
    print(" LCL FEATURE ENGINEERING PIPELINE ".center(80, "="))
    print(f"Input File:        {input_csv}")
    print(f"Output Parquet:    {output_parquet}")
    print(f"Output Mapping:    {output_mapping}")
    print("=" * 80 + "\n")

    # 1. Load data/raw/lcl/lcl_subsample_300.csv using Polars
    print("[STEP 1/6] Loading subsample CSV into Polars...")
    df_raw = pl.read_csv(input_csv, schema_overrides={"KWH/hh (per half hour) ": pl.String})
    rows_before_agg = len(df_raw)
    print(f"[SUCCESS] Loaded {rows_before_agg:,} half-hourly rows.")

    # 2. Match exact column names (handling trailing spaces) and rename
    col_map = {}
    for c in df_raw.columns:
        c_clean = c.strip()
        if c_clean == "LCLid":
            col_map[c] = "meter"
        elif c_clean == "DateTime":
            col_map[c] = "raw_datetime"
        elif "KWH/hh" in c_clean:
            col_map[c] = "t_kWh_halfhourly"
        elif c_clean == "stdorToU":
            col_map[c] = "stdorToU"

    df_raw = df_raw.rename(col_map)
    print(f"Renamed columns: {col_map}")

    # 3. Check for non-numeric string values before casting
    print("\n[STEP 2/6] Checking for non-numeric string values in t_kWh_halfhourly...")
    df_clean_str = df_raw.with_columns(pl.col("t_kWh_halfhourly").str.strip_chars().alias("kwh_clean"))
    non_numeric_rows = df_clean_str.filter(
        pl.col("kwh_clean").cast(pl.Float64, strict=False).is_null()
    )
    non_numeric_count = len(non_numeric_rows)
    print(f"Found {non_numeric_count:,} non-numeric/null rows in t_kWh_halfhourly.")
    if non_numeric_count > 0:
        unique_non_num = non_numeric_rows["kwh_clean"].unique().to_list()
        print(f"Non-numeric values converted to NaN: {unique_non_num}")

    # Cast to Float64 (coercing non-numeric values to NaN)
    df_parsed = df_clean_str.with_columns([
        pl.col("raw_datetime").str.slice(0, 10).alias("Date"),
        pl.col("kwh_clean").cast(pl.Float64, strict=False).alias("t_kWh_halfhourly"),
        (pl.col("stdorToU") == "ToU").cast(pl.Int32).alias("is_time_of_use")
    ])

    # 4. Aggregate to DAILY resolution per meter
    print("\n[STEP 3/6] Aggregating half-hourly readings to DAILY load per meter...")
    df_daily_pl = df_parsed.group_by(["meter", "Date"]).agg([
        pl.col("t_kWh_halfhourly").sum().alias("t_kWh"),
        pl.col("is_time_of_use").first().alias("is_time_of_use")
    ]).sort(["meter", "Date"])

    df_daily_pd = df_daily_pl.to_pandas()
    rows_after_agg = len(df_daily_pd)
    unique_meters_count = df_daily_pd["meter"].nunique()
    avg_daily_rows_per_meter = rows_after_agg / unique_meters_count

    print(f"[SUCCESS] Aggregation Complete:")
    print(f"  - Rows Before Aggregation (Half-Hourly): {rows_before_agg:,}")
    print(f"  - Rows After Aggregation (Daily):       {rows_after_agg:,}")
    print(f"  - Total Unique Meters:                 {unique_meters_count}")
    print(f"  - Average Daily Rows per Meter:        {avg_daily_rows_per_meter:.1f}")

    # 5. Apply gap detection, interpolation, temporal, lag, and rolling feature engineering
    print("\n[STEP 4/6] Applying gap-detection (>7 days) and building temporal/lag/rolling features...")
    df_feat = build_features(df_daily_pd, meter_col="meter", date_col="Date", target_col="t_kWh", max_gap_days=7)

    # 6. Build stable meter_idx mapping for the 300 LCL meters and save mapping JSON
    print("\n[STEP 5/6] Encoding meter_idx and saving LCL meter mapping JSON...")
    sorted_meters = sorted(list(df_feat["meter"].unique()))
    meter_to_idx = {str(m): idx for idx, m in enumerate(sorted_meters)}
    df_feat["meter_idx"] = df_feat["meter"].map(meter_to_idx).astype(int)

    with open(output_mapping, "w") as f_map:
        json.dump(meter_to_idx, f_map, indent=4)
    print(f"[SUCCESS] Saved 300 meter ID mapping to: {output_mapping}")

    # 7. Final Sanity Checks & Parquet Export
    print("\n[STEP 6/6] Verifying feature DataFrame and saving Parquet output...")
    null_counts = df_feat.isnull().sum()
    print("Null count across all engineered columns:")
    for col_name, null_cnt in null_counts.items():
        print(f"  - {col_name:<20}: {null_cnt}")

    if df_feat["t_kWh"].isnull().sum() == 0:
        print("[CONFIRMED] No NaN values remain in t_kWh after gap handling.")

    df_feat = df_feat.sort_values(by=["meter", "Date"]).reset_index(drop=True)
    df_feat.to_parquet(output_parquet, index=False)

    print("\n" + "=" * 80)
    print(" LCL FEATURE ENGINEERING FINAL SUMMARY ".center(80, "="))
    print(f"Output Parquet File:        {output_parquet}")
    print(f"Final Dataframe Shape:      {df_feat.shape}")
    print(f"Unique Meters Encoded:      {df_feat['meter'].nunique()}")
    print(f"Engineered Columns ({len(df_feat.columns)}): {list(df_feat.columns)}")
    print("=" * 80 + "\n")

    return df_feat

if __name__ == "__main__":
    run_lcl_feature_engineering()
