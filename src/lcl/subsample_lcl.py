"""
LCL Dataset Subsampling Module.

Streams through the ~150M row Low Carbon London (LCL) dataset in data/raw/lcl/,
randomly samples 300 unique household IDs (seed=42), and incrementally writes the
filtered rows to data/raw/lcl/lcl_subsample_300.csv using out-of-core streaming.
"""

import os
import sys
import glob
import time
import random
import polars as pl

# Configure UTF-8 encoding for terminal output on Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

def run_subsampling(seed: int = 42, target_households_count: int = 300):
    lcl_dir = os.path.abspath(os.path.join("data", "raw", "lcl"))
    output_csv = os.path.abspath(os.path.join(lcl_dir, "lcl_subsample_300.csv"))

    if not os.path.exists(lcl_dir):
        raise FileNotFoundError(f"LCL directory not found at: {lcl_dir}")

    # Gather source CSV files, excluding output subsample CSV if present
    csv_files = sorted([
        f for f in glob.glob(os.path.join(lcl_dir, "*.csv"))
        if not os.path.basename(f).startswith("lcl_subsample_300")
    ])

    if not csv_files:
        raise FileNotFoundError(f"No source CSV files found in {lcl_dir}")

    print("=" * 80)
    print(" LCL DATASET SUBSAMPLING PIPELINE (OUT-OF-CORE / POLARS STREAMING) ".center(80, "="))
    print(f"Source Directory:      {lcl_dir}")
    print(f"Source CSV Files:      {len(csv_files)} files found")
    print(f"Target Subsample File: {output_csv}")
    print(f"Target Households:     {target_households_count} (Random Seed: {seed})")
    print("=" * 80 + "\n")

    # 1. Identify unique household IDs using Polars Lazy Scan without loading all data into memory
    print("[STEP 1/3] Scanning unique household IDs across all CSV files...")
    t_start_ids = time.time()
    lazy_df = pl.scan_csv(csv_files)
    
    # Extract unique household IDs
    unique_households = sorted(lazy_df.select(pl.col("LCLid").unique()).collect()["LCLid"].to_list())
    t_ids_elapsed = time.time() - t_start_ids
    print(f"[SUCCESS] Identified {len(unique_households):,} unique households across dataset in {t_ids_elapsed:.2f} seconds.\n")

    # 2. Randomly sample target_households_count household IDs with fixed seed
    print(f"[STEP 2/3] Randomly sampling {target_households_count} household IDs (seed={seed})...")
    random.seed(seed)
    sampled_households = set(random.sample(unique_households, target_households_count))
    sampled_preview = sorted(list(sampled_households))[:5]
    print(f"[SUCCESS] Sampled {len(sampled_households)} households. Sample preview: {sampled_preview}...\n")

    # 3. Stream through the full dataset file-by-file / chunk-by-chunk and append filtered rows
    print("[STEP 3/3] Streaming through full dataset and filtering rows for sampled households...")
    if os.path.exists(output_csv):
        os.remove(output_csv)

    t_stream_start = time.time()
    total_subsample_rows = 0
    header_written = False

    with open(output_csv, "ab") as f_out:
        for idx, fpath in enumerate(csv_files, 1):
            # Read chunk/file schema safely
            df_chunk = pl.read_csv(fpath, schema_overrides={"KWH/hh (per half hour) ": pl.String})
            
            # Filter for sampled households
            filtered_df = df_chunk.filter(pl.col("LCLid").is_in(sampled_households))
            
            chunk_rows = len(filtered_df)
            total_subsample_rows += chunk_rows

            if chunk_rows > 0:
                if not header_written:
                    filtered_df.write_csv(f_out, include_header=True)
                    header_written = True
                else:
                    filtered_df.write_csv(f_out, include_header=False)

            # Print progress every 10 files/chunks or at completion
            if idx % 10 == 0 or idx == len(csv_files):
                elapsed = time.time() - t_stream_start
                pct = (idx / len(csv_files)) * 100
                print(f"Progress: [{idx:3d}/{len(csv_files):3d}] ({pct:5.1f}%) | Subsampled Rows: {total_subsample_rows:9,} | Elapsed: {elapsed:5.1f}s")

    t_stream_elapsed = time.time() - t_stream_start
    print(f"\n[SUCCESS] Streaming and filtering completed in {t_stream_elapsed:.2f} seconds.\n")

    # 4. Final Subsample Verification & Metrics Calculation
    print("Calculating final verification metrics from generated subsample file...")
    sub_lazy = pl.scan_csv(output_csv)

    # Confirmed unique households count
    confirmed_households = len(sub_lazy.select(pl.col("LCLid").unique()).collect()["LCLid"])

    # Date range covered
    date_bounds = sub_lazy.select([
        pl.col("DateTime").min().alias("min_date"),
        pl.col("DateTime").max().alias("max_date")
    ]).collect()

    min_date = date_bounds["min_date"][0]
    max_date = date_bounds["max_date"][0]

    # File size
    file_size_bytes = os.path.getsize(output_csv)
    file_size_mb = file_size_bytes / (1024 * 1024)

    print("\n" + "=" * 80)
    print(" SUBSAMPLE CREATION FINAL VERIFICATION SUMMARY ".center(80, "="))
    print(f"Output File Path:            {output_csv}")
    print(f"Total Rows in Subsample:     {total_subsample_rows:,}")
    print(f"Confirmed Unique Households:  {confirmed_households}")
    print(f"Date Range Covered:          {min_date} to {max_date}")
    print(f"Output File Size:            {file_size_mb:.2f} MB ({file_size_bytes:,} bytes)")
    print("=" * 80 + "\n")

if __name__ == "__main__":
    run_subsampling()
