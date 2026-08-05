"""
FINAL COMPARISON SCRIPT FOR 30-DAY SEASONAL EXPERIMENTS.

This module loads test metrics from:
1. Baseline (forecast_seasonal.py)
2. Experiment 1 (Huber Loss)
3. Experiment 2 (Weather)
4. Experiment 3 (Clustered)
5. Experiment 4 (Huber + Weather)

It prints a clean comparison table, generates 5-bar comparison charts for Combined MAE and RMSE,
and outputs a plain-text lever assessment.
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def run_comparison():
    results_dir = os.path.join("results", "experiments")
    
    files = {
        "Baseline": os.path.join(results_dir, "baseline", "seasonal_60in_30out_by_city.csv"),
        "Huber Loss": os.path.join(results_dir, "huber", "seasonal_huber_by_city.csv"),
        "Weather": os.path.join(results_dir, "weather", "seasonal_weather_by_city.csv"),
        "Clustered": os.path.join(results_dir, "clustered", "seasonal_clustered_by_city.csv"),
        "Huber + Weather": os.path.join(results_dir, "huber_weather", "seasonal_huber_weather_by_city.csv")
    }

    comparison_data = []

    for name, path in files.items():
        if not os.path.exists(path):
            raise FileNotFoundError(f"Results CSV for '{name}' not found at {path}. Make sure to run all experiments first.")
        
        df = pd.read_csv(path)
        
        comb_row = df[df["Group"] == "Combined"].iloc[0]
        br_row = df[df["Group"].str.contains("Bareilly")].iloc[0]
        mh_row = df[df["Group"].str.contains("Mathura")].iloc[0]

        comparison_data.append({
            "Approach": name,
            "Combined_MAE": float(comb_row["MAE"]),
            "Combined_RMSE": float(comb_row["RMSE"]),
            "Combined_MAPE": float(comb_row["MAPE"]),
            "Bareilly_MAE": float(br_row["MAE"]),
            "Mathura_MAE": float(mh_row["MAE"])
        })

    df_comp = pd.DataFrame(comparison_data)

    # 1. Print Summary Table
    print("\n" + "=" * 105)
    print(" FINAL COMPARISON OF SEASONAL 30-DAY FORECASTING EXPERIMENTS ".center(105, "="))
    print(f"{'Approach':<18} | {'Combined MAE':<14} | {'Combined RMSE':<14} | {'Combined MAPE':<14} | {'Bareilly MAE':<14} | {'Mathura MAE':<14}")
    print("-" * 105)
    for _, row in df_comp.iterrows():
        print(f"{row['Approach']:<18} | {row['Combined_MAE']:<14.4f} | {row['Combined_RMSE']:<14.4f} | {row['Combined_MAPE']:<13.2f}% | {row['Bareilly_MAE']:<14.4f} | {row['Mathura_MAE']:<14.4f}")
    print("=" * 105 + "\n")

    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]

    comparison_dir = os.path.join(results_dir, "comparison")
    os.makedirs(comparison_dir, exist_ok=True)

    # 2. Bar Chart for Combined MAE
    plt.figure(figsize=(11, 6))
    bars = plt.bar(df_comp["Approach"], df_comp["Combined_MAE"], color=colors, width=0.5)
    plt.title("Combined MAE Comparison Across 30-Day Seasonal Experiments")
    plt.ylabel("Combined MAE (kWh)")
    plt.grid(axis="y", linestyle="--", alpha=0.7)

    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + 0.02, f"{height:.4f}", ha="center", va="bottom", fontweight="bold")

    mae_chart_path = os.path.join(comparison_dir, "experiment_comparison_mae.png")
    plt.tight_layout()
    plt.savefig(mae_chart_path, dpi=150)
    plt.close()
    print(f"Saved Combined MAE comparison chart to: {mae_chart_path}")

    # 3. Bar Chart for Combined RMSE
    plt.figure(figsize=(11, 6))
    bars = plt.bar(df_comp["Approach"], df_comp["Combined_RMSE"], color=colors, width=0.5)
    plt.title("Combined RMSE Comparison Across 30-Day Seasonal Experiments")
    plt.ylabel("Combined RMSE (kWh)")
    plt.grid(axis="y", linestyle="--", alpha=0.7)

    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + 0.03, f"{height:.4f}", ha="center", va="bottom", fontweight="bold")

    rmse_chart_path = os.path.join(comparison_dir, "experiment_comparison_rmse.png")
    plt.tight_layout()
    plt.savefig(rmse_chart_path, dpi=150)
    plt.close()
    print(f"Saved Combined RMSE comparison chart to: {rmse_chart_path}")

    # 4. Plain-Text Conclusion
    baseline_mae = df_comp[df_comp["Approach"] == "Baseline"]["Combined_MAE"].values[0]
    best_row = df_comp.sort_values(by="Combined_MAE").iloc[0]
    best_name = best_row["Approach"]
    best_mae = best_row["Combined_MAE"]

    diff_kwh = baseline_mae - best_mae
    pct_change = (diff_kwh / baseline_mae) * 100

    print("\n" + "=" * 105)
    print(" EXPERIMENT CONCLUSION & LEVER ASSESSMENT ".center(105, "="))
    print("-" * 105)
    print(f"Baseline Combined MAE:       {baseline_mae:.4f} kWh")
    print(f"Best Performing Approach:    {best_name} (Combined MAE: {best_mae:.4f} kWh)")

    if best_name == "Baseline":
        print("Conclusion: None of the experimental levers improved upon the baseline MSE-trained multi-meter model.")
    else:
        if diff_kwh > 0:
            print(f"Conclusion: The '{best_name}' approach produced the lowest combined MAE, outperforming baseline by {diff_kwh:.4f} kWh ({pct_change:.2f}% reduction in error).")
        else:
            print(f"Conclusion: '{best_name}' yielded MAE of {best_mae:.4f} kWh compared to baseline {baseline_mae:.4f} kWh.")
    print("=" * 105 + "\n")

if __name__ == "__main__":
    run_comparison()
