# Project Audit Report: Smart Grid Federated Learning (`smart-grid-fl`)

**Audit Date**: August 5, 2026  
**Scope**: Complete inventory of files under project root, `src/`, `src/federated/`, `src/experiments/`, `models/`, `results/`, `data/processed/`, and `data/weather/` (excluding `data/raw/` and `.git/`).  
**Mode**: Read-Only Audit (No files modified, moved, renamed, or deleted).

---

## 1. Active Core Pipeline

The Active Core Pipeline implements raw data preprocessing, feature engineering, baseline centralized multi-meter LSTM training (14-day lookback, 7-day horizon), and single-meter Week 3 evaluation.

### Root Configuration & Control Files

- **[run_project.bat](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/run_project.bat)**
  - *What it does*: Windows batch script that installs dependencies, executes feature engineering, prints progress, and launches Flower federated server and clients in separate command prompt windows.
  - *Pipeline Status*: **ACTIVE PIPELINE** (Main execution entry point).

- **[config.yaml](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/config.yaml)**
  - *What it does*: Centralized YAML file defining lookback window (`14`), forecast horizon (`7`), LSTM architecture parameters (`48` units, `32` dense units, `0.2` dropout), batch size (`32`), max epochs (`100`), learning rate (`0.001`), and data split ratios (`70/15/15`).
  - *Pipeline Status*: **ACTIVE PIPELINE**.

- **[requirements.txt](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/requirements.txt)**
  - *What it does*: Lists required Python packages (`torch`, `flwr`, `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `pyarrow`, `joblib`, `pyyaml`).
  - *Pipeline Status*: **ACTIVE PIPELINE**.

- **[README.md](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/README.md)**
  - *What it does*: Project documentation outlining architectural choices, run instructions, directory output mappings, and experimental results summary.
  - *Pipeline Status*: **ACTIVE PIPELINE**.

- **[.gitignore](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/.gitignore)**
  - *What it does*: Specifies untracked files (`data/raw/`, virtual environments, Python caches).
  - *Pipeline Status*: **ACTIVE PIPELINE**.

---

### Python Core Modules

#### 1. [src/__init__.py](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/src/__init__.py)
- **Summary**: Package initialization marker for `src`.
- **Depends On**: None.
- **Produces**: Nothing.
- **Pipeline Status**: **ACTIVE PIPELINE**.

#### 2. [src/feature_engineering.py](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/src/feature_engineering.py)
- **Summary**: Cleans raw smart meter CSVs per meter, detects/flags long gap imputations (>7 consecutive missing days) with `is_imputed`, clips IQR outliers per meter, builds calendar features (`day_of_week`, `month`, `is_weekend`, `day_of_year`), lag features (`lag_1`, `lag_7`, `lag_14`), and rolling means (`rolling_7`, `rolling_30`), and maps meter IDs to integer indices.
- **Depends On**: Raw CSV files in `data/raw/` (`SM Cleaned Data BR Aggregated.csv`, `SM Cleaned Data MH Aggregated.csv`).
- **Produces**: [features.parquet](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/data/processed/features.parquet) and [meter_id_mapping.json](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/data/processed/meter_id_mapping.json).
- **Pipeline Status**: **ACTIVE PIPELINE**.

#### 3. [src/dataset.py](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/src/dataset.py)
- **Summary**: Implements per-meter MinMaxScaler scaling (`scale_features`), boundary-aware sliding window sequence generation (`create_sequences`), and PyTorch `SmartMeterDataset` wrapper.
- **Depends On**: `pandas`, `numpy`, `torch`, `sklearn.preprocessing.MinMaxScaler`.
- **Produces**: On standalone execution (`__main__`), generates a dummy `features.parquet` if missing.
- **Pipeline Status**: **ACTIVE PIPELINE** (Core dataset/data-loader utility imported across training and evaluation scripts).

#### 4. [src/model.py](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/src/model.py)
- **Summary**: Defines `LSTMForecaster`, a PyTorch neural network combining a single-layer LSTM for continuous temporal features with a learned categorical `nn.Embedding` lookup for smart meter identity.
- **Depends On**: `torch`, `torch.nn`.
- **Produces**: Nothing on disk (contains a verification main block).
- **Pipeline Status**: **ACTIVE PIPELINE** (Core model architecture definition imported by all training/experiment scripts).

#### 5. [src/train.py](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/src/train.py)
- **Summary**: Trains the baseline 14-in / 7-out centralized LSTM model using per-meter 70/15/15 chronological splits, Adam optimizer, MSE loss, and early stopping (`patience=10`), then saves weights and evaluation figures.
- **Depends On**: [config.yaml](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/config.yaml), [features.parquet](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/data/processed/features.parquet), [src/dataset.py](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/src/dataset.py), [src/model.py](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/src/model.py).
- **Produces**: 
  - [models/scalers.joblib](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/models/scalers.joblib)
  - [models/centralized_lstm.pt](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/models/centralized_lstm.pt)
  - [results/centralized_loss_curve.png](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/results/centralized_loss_curve.png)
  - [results/centralized_predictions_vs_actuals.png](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/results/centralized_predictions_vs_actuals.png)
- **Pipeline Status**: **ACTIVE PIPELINE** (Primary weekly baseline training script).

#### 6. [src/forecast_week3.py](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/src/forecast_week3.py)
- **Summary**: Extracts a 21-day chronological test window for a selected meter, feeds weeks 1–2 (14 days) to `centralized_lstm.pt`, forecasts week 3 (7 days), prints a daily metric breakdown table, and plots predicted vs. actual load curves.
- **Depends On**: [config.yaml](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/config.yaml), [features.parquet](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/data/processed/features.parquet), [meter_id_mapping.json](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/data/processed/meter_id_mapping.json), [scalers.joblib](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/models/scalers.joblib), [centralized_lstm.pt](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/models/centralized_lstm.pt), [src/dataset.py](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/src/dataset.py), [src/model.py](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/src/model.py).
- **Produces**: [results/week3_forecast_BR05.png](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/results/week3_forecast_BR05.png), [results/week3_forecast_MH01.png](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/results/week3_forecast_MH01.png).
- **Pipeline Status**: **ACTIVE PIPELINE** (Primary weekly baseline evaluation/inference script).

---

### Processed Data Files

- **[data/processed/features.parquet](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/data/processed/features.parquet)** (2.45 MB)
  - *What it is*: Engineered parquet dataset containing cleaned load data, calendar features, lags, rolling statistics, and gap imputation flags for all 84 meters.
  - *Pipeline Status*: **ACTIVE PIPELINE**.

- **[data/processed/meter_id_mapping.json](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/data/processed/meter_id_mapping.json)** (1.42 KB)
  - *What it is*: JSON lookup map connecting string meter IDs (e.g. `"BR01"`, `"MH01"`) to unique categorical integers (`0..83`).
  - *Pipeline Status*: **ACTIVE PIPELINE**.

---

## 2. Active Federated Learning

The federated learning module orchestrates distributed multi-client training simulations using Flower (`flwr`).

- **[src/federated/__init__.py](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/src/federated/__init__.py)**
  - *Summary*: Package initialization marker for `src.federated`.
  - *Depends On*: None.
  - *Produces*: Nothing.
  - *Pipeline Status*: **ACTIVE FEDERATED PIPELINE**.

- **[src/federated/server.py](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/src/federated/server.py)**
  - *Summary*: Launches the Flower Federated Learning coordination server using `FedAvg` strategy for 3 rounds over gRPC (`0.0.0.0:8080`).
  - *Depends On*: `flwr`.
  - *Produces*: Direct console logs during simulation rounds.
  - *Pipeline Status*: **ACTIVE FEDERATED PIPELINE** (Server entry point launched by `run_project.bat`).

- **[src/federated/client.py](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/src/federated/client.py)**
  - *Summary*: Defines `FlowerClient`, a `fl.client.NumPyClient` subclass wrapping PyTorch model parameters for gRPC transmission during federated rounds.
  - *Depends On*: `flwr`, `torch`, `collections.OrderedDict`, `numpy`.
  - *Produces*: Direct console logs during local client training.
  - *Pipeline Status*: **ACTIVE FEDERATED PIPELINE** (Client simulation template script launched by `run_project.bat`).  
  *Note*: `fit()` and `evaluate()` currently contain placeholder stub comments (`# Local training logic here`) and return hardcoded zero loss; local dataset loading and training steps need full implementation.

---

## 3. Experiments (Seasonal Accuracy Tuning)

These scripts implement 60-day lookback / 30-day horizon (seasonal) load forecasting experiments to address prediction smoothing across long horizons.

#### 1. [src/forecast_seasonal.py](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/src/forecast_seasonal.py)
- **Summary**: Baseline 60-in / 30-out seasonal LSTM training script with a learning rate override (`0.0005`), filtering of imputed target windows (`exclude_imputed=True`), and 3-way metric breakdown (Combined, Bareilly, Mathura).
- **Depends On**: [features.parquet](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/data/processed/features.parquet), [src/dataset.py](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/src/dataset.py), [src/model.py](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/src/model.py).
- **Produces**: 
  - [models/seasonal_lstm_60in_30out.pt](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/models/seasonal_lstm_60in_30out.pt)
  - [results/seasonal_60in_30out_loss.png](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/results/seasonal_60in_30out_loss.png)
  - [results/seasonal_60in_30out_by_city.csv](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/results/seasonal_60in_30out_by_city.csv)
  - [results/seasonal_60in_30out_examples.png](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/results/seasonal_60in_30out_examples.png)
- **Classification**: **SEASONAL EXPERIMENT (Baseline)**.

#### 2. [src/experiments/seasonal_huber.py](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/src/experiments/seasonal_huber.py)
- **Summary**: Experiment 1 for seasonal forecasting. Replaces standard `MSELoss()` with robust `nn.HuberLoss(delta=1.0)` during 60-in/30-out model training to reduce sensitivity to load spikes.
- **Depends On**: [features.parquet](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/data/processed/features.parquet), [src/dataset.py](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/src/dataset.py), [src/model.py](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/src/model.py), [src/forecast_seasonal.py](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/src/forecast_seasonal.py).
- **Produces**: 
  - [models/seasonal_huber.pt](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/models/seasonal_huber.pt)
  - [results/seasonal_huber_loss.png](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/results/seasonal_huber_loss.png)
  - [results/seasonal_huber_by_city.csv](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/results/seasonal_huber_by_city.csv)
- **Classification**: **SEASONAL EXPERIMENT**.

#### 3. [src/experiments/seasonal_weather.py](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/src/experiments/seasonal_weather.py)
- **Summary**: Experiment 2 for seasonal forecasting. Fetches daily historical weather parameters (temperature, humidity, precipitation, wind speed) from the Open-Meteo API, merges them onto `features.parquet`, and trains a weather-enriched 14-feature seasonal LSTM.
- **Depends On**: [features.parquet](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/data/processed/features.parquet), Open-Meteo Archive API, [src/dataset.py](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/src/dataset.py), [src/model.py](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/src/model.py), [src/forecast_seasonal.py](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/src/forecast_seasonal.py).
- **Produces**: 
  - [data/weather/Bareilly_daily_weather.csv](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/data/weather/Bareilly_daily_weather.csv)
  - [data/weather/Mathura_daily_weather.csv](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/data/weather/Mathura_daily_weather.csv)
  - [models/seasonal_weather.pt](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/models/seasonal_weather.pt)
  - [results/seasonal_weather_loss.png](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/results/seasonal_weather_loss.png)
  - [results/seasonal_weather_by_city.csv](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/results/seasonal_weather_by_city.csv)
- **Classification**: **SEASONAL EXPERIMENT**.

#### 4. [src/experiments/seasonal_clustered.py](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/src/experiments/seasonal_clustered.py)
- **Summary**: Experiment 3 for seasonal forecasting. Clusters meters into Low, Medium, and High consumption tiers based on mean load quantiles, trains a dedicated `LSTMForecaster` per cluster, and pools test predictions.
- **Depends On**: [features.parquet](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/data/processed/features.parquet), [src/dataset.py](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/src/dataset.py), [src/model.py](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/src/model.py), [src/forecast_seasonal.py](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/src/forecast_seasonal.py).
- **Produces**: 
  - [models/seasonal_cluster_low.pt](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/models/seasonal_cluster_low.pt)
  - [models/seasonal_cluster_medium.pt](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/models/seasonal_cluster_medium.pt)
  - [models/seasonal_cluster_high.pt](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/models/seasonal_cluster_high.pt)
  - [results/seasonal_clustered_by_city.csv](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/results/seasonal_clustered_by_city.csv)
- **Classification**: **SEASONAL EXPERIMENT**.

#### 5. [src/experiments/seasonal_huber_weather.py](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/src/experiments/seasonal_huber_weather.py)
- **Summary**: Experiment 4 for seasonal forecasting. Combines `HuberLoss(delta=1.0)` with the 14-feature weather-enriched dataset to produce the overall best seasonal model.
- **Depends On**: [features.parquet](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/data/processed/features.parquet), [data/weather/*](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/data/weather), [src/dataset.py](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/src/dataset.py), [src/model.py](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/src/model.py), [src/forecast_seasonal.py](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/src/forecast_seasonal.py), [src/experiments/seasonal_weather.py](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/src/experiments/seasonal_weather.py).
- **Produces**: 
  - [models/seasonal_huber_weather.pt](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/models/seasonal_huber_weather.pt)
  - [results/seasonal_huber_weather_loss.png](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/results/seasonal_huber_weather_loss.png)
  - [results/seasonal_huber_weather_by_city.csv](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/results/seasonal_huber_weather_by_city.csv)
- **Classification**: **SEASONAL EXPERIMENT (Best Model)**.

#### 6. [src/experiments/compare_all.py](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/src/experiments/compare_all.py)
- **Summary**: Aggregates test CSV results across all 5 seasonal experiments, prints a unified summary table, generates MAE/RMSE bar charts, and outputs a lever assessment.
- **Depends On**: Results CSVs in `results/` (`seasonal_60in_30out_by_city.csv`, `seasonal_huber_by_city.csv`, `seasonal_weather_by_city.csv`, `seasonal_clustered_by_city.csv`, `seasonal_huber_weather_by_city.csv`).
- **Produces**: 
  - [results/experiment_comparison_mae.png](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/results/experiment_comparison_mae.png)
  - [results/experiment_comparison_rmse.png](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/results/experiment_comparison_rmse.png)
- **Classification**: **SEASONAL EXPERIMENT**.

#### 7. [src/experiments/plot_best_model_lines.py](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/src/experiments/plot_best_model_lines.py)
- **Summary**: Loads the best seasonal model (`seasonal_huber_weather.pt`) and generates a 2x2 grid of connected 30-day forecast trajectories with shaded error gaps across 4 consumption-tier meters.
- **Depends On**: [seasonal_huber_weather.pt](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/models/seasonal_huber_weather.pt), [features.parquet](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/data/processed/features.parquet), [data/weather/*](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/data/weather), [src/dataset.py](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/src/dataset.py), [src/model.py](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/src/model.py), [src/forecast_seasonal.py](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/src/forecast_seasonal.py), [src/experiments/seasonal_weather.py](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/src/experiments/seasonal_weather.py).
- **Produces**: [results/best_model_lines_comparison.png](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/results/best_model_lines_comparison.png).
- **Classification**: **SEASONAL EXPERIMENT**.

#### 8. [src/experiments/plot_scatter_comparison.py](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/src/experiments/plot_scatter_comparison.py)
- **Summary**: Runs full test set inference on the best seasonal model checkpoint, un-scales predictions to real kWh, and plots actual vs. predicted load colored by City and Error Magnitude alongside R² scores.
- **Depends On**: [seasonal_huber_weather.pt](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/models/seasonal_huber_weather.pt), [features.parquet](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/data/processed/features.parquet), [data/weather/*](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/data/weather), [src/dataset.py](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/src/dataset.py), [src/model.py](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/src/model.py), [src/forecast_seasonal.py](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/src/forecast_seasonal.py), [src/experiments/seasonal_weather.py](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/src/experiments/seasonal_weather.py).
- **Produces**: 
  - [results/scatter_actual_vs_predicted.png](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/results/scatter_actual_vs_predicted.png)
  - [results/scatter_by_error_magnitude.png](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/results/scatter_by_error_magnitude.png)
- **Classification**: **SEASONAL EXPERIMENT**.

#### 9. [src/experiments/forecast_seasonal_delta.py](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/src/experiments/forecast_seasonal_delta.py)
- **Summary**: Standalone negative-result experiment predicting deviation targets (`t_kWh - rolling_30`). Reframed targets, trained an LSTM, reconstructed raw predictions, and concluded that deviation reframing did not reduce smoothing.
- **Depends On**: [features.parquet](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/data/processed/features.parquet), [src/dataset.py](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/src/dataset.py), [src/model.py](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/src/model.py).
- **Produces**: [results/seasonal_delta_examples.png](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/results/seasonal_delta_examples.png).
- **Classification**: **SEASONAL EXPERIMENT (Negative / Archived Result)**.

---

## 4. Models Inventory

| Model File | Size | Producing Script | Status / Role |
| :--- | :--- | :--- | :--- |
| **[centralized_lstm.pt](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/models/centralized_lstm.pt)** | 60.1 KB | `src/train.py` | **Active Best Model (Weekly Baseline)** — 14in/7out multi-meter LSTM weights used by `forecast_week3.py`. |
| **[scalers.joblib](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/models/scalers.joblib)** | 73.0 KB | `src/train.py` | **Active Scaler Dictionary** — Per-meter `MinMaxScaler` objects used by `forecast_week3.py`. |
| **[seasonal_huber_weather.pt](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/models/seasonal_huber_weather.pt)** | 66.3 KB | `src/experiments/seasonal_huber_weather.py` | **Active Best Model (Seasonal 30-Day)** — Huber Loss + Weather model achieving lowest Combined MAE (`2.1677 kWh`). |
| **[seasonal_weather.pt](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/models/seasonal_weather.pt)** | 66.2 KB | `src/experiments/seasonal_weather.py` | **Superseded Experiment** — MSE Loss + Weather seasonal model checkpoint. |
| **[seasonal_huber.pt](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/models/seasonal_huber.pt)** | 63.1 KB | `src/experiments/seasonal_huber.py` | **Superseded Experiment** — Huber Loss (no weather) seasonal model checkpoint. |
| **[seasonal_lstm_60in_30out.pt](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/models/seasonal_lstm_60in_30out.pt)** | 63.3 KB | `src/forecast_seasonal.py` | **Superseded Experiment** — Baseline MSE 60in/30out seasonal model checkpoint. |
| **[seasonal_cluster_high.pt](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/models/seasonal_cluster_high.pt)** | 61.4 KB | `src/experiments/seasonal_clustered.py` | **Superseded Experiment** — Dedicated cluster model for High consumption tier meters. |
| **[seasonal_cluster_medium.pt](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/models/seasonal_cluster_medium.pt)** | 61.5 KB | `src/experiments/seasonal_clustered.py` | **Superseded Experiment** — Dedicated cluster model for Medium consumption tier meters. |
| **[seasonal_cluster_low.pt](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/models/seasonal_cluster_low.pt)** | 61.4 KB | `src/experiments/seasonal_clustered.py` | **Superseded Experiment** — Dedicated cluster model for Low consumption tier meters. |

---

## 5. Results Inventory

| Result File | Size | Producing Script | What it Visualizes / Contains | Pipeline Origin |
| :--- | :--- | :--- | :--- | :--- |
| **[centralized_loss_curve.png](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/results/centralized_loss_curve.png)** | 65.8 KB | `src/train.py` | Train vs. Val MSE loss curves over epochs for weekly baseline model. | **Active Core Pipeline** |
| **[centralized_predictions_vs_actuals.png](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/results/centralized_predictions_vs_actuals.png)** | 408.2 KB | `src/train.py` | Day-1 predictions vs actuals & 7-day forecast trajectories for 3 sample meters. | **Active Core Pipeline** |
| **[week3_forecast_BR05.png](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/results/week3_forecast_BR05.png)** | 83.5 KB | `src/forecast_week3.py` | Week 3 actual vs predicted daily load curve for smart meter BR05. | **Active Core Pipeline** |
| **[week3_forecast_MH01.png](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/results/week3_forecast_MH01.png)** | 91.6 KB | `src/forecast_week3.py` | Week 3 actual vs predicted daily load curve for smart meter MH01. | **Active Core Pipeline** |
| **[seasonal_60in_30out_loss.png](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/results/seasonal_60in_30out_loss.png)** | 68.5 KB | `src/forecast_seasonal.py` | Train & Val MSE loss curves for 60in/30out seasonal baseline model. | **Seasonal Baseline** |
| **[seasonal_60in_30out_by_city.csv](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/results/seasonal_60in_30out_by_city.csv)** | 227 Bytes | `src/forecast_seasonal.py` | Combined, Bareilly, and Mathura MAE/RMSE/MAPE metrics for seasonal baseline. | **Seasonal Baseline** |
| **[seasonal_60in_30out_examples.png](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/results/seasonal_60in_30out_examples.png)** | 364.0 KB | `src/forecast_seasonal.py` | 30-day actual vs predicted load trajectories for 3 sample meters (seasonal baseline). | **Seasonal Baseline** |
| **[seasonal_huber_loss.png](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/results/seasonal_huber_loss.png)** | 66.9 KB | `src/experiments/seasonal_huber.py` | Huber Loss training and validation curves for Experiment 1. | **Seasonal Experiment** |
| **[seasonal_huber_by_city.csv](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/results/seasonal_huber_by_city.csv)** | 225 Bytes | `src/experiments/seasonal_huber.py` | Combined, Bareilly, and Mathura metrics for Huber Loss experiment. | **Seasonal Experiment** |
| **[seasonal_weather_loss.png](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/results/seasonal_weather_loss.png)** | 66.0 KB | `src/experiments/seasonal_weather.py` | MSE loss curves for Weather-enriched seasonal model (Experiment 2). | **Seasonal Experiment** |
| **[seasonal_weather_by_city.csv](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/results/seasonal_weather_by_city.csv)** | 227 Bytes | `src/experiments/seasonal_weather.py` | Combined, Bareilly, and Mathura metrics for Weather experiment. | **Seasonal Experiment** |
| **[seasonal_clustered_by_city.csv](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/results/seasonal_clustered_by_city.csv)** | 226 Bytes | `src/experiments/seasonal_clustered.py` | Combined, Bareilly, and Mathura metrics for Clustered models (Experiment 3). | **Seasonal Experiment** |
| **[seasonal_huber_weather_loss.png](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/results/seasonal_huber_weather_loss.png)** | 67.3 KB | `src/experiments/seasonal_huber_weather.py` | Huber loss curves for Weather + Huber model (Experiment 4). | **Seasonal Experiment** |
| **[seasonal_huber_weather_by_city.csv](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/results/seasonal_huber_weather_by_city.csv)** | 224 Bytes | `src/experiments/seasonal_huber_weather.py` | Combined, Bareilly, and Mathura metrics for Best Model (Huber + Weather). | **Seasonal Experiment** |
| **[seasonal_delta_examples.png](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/results/seasonal_delta_examples.png)** | 367.2 KB | `src/experiments/forecast_seasonal_delta.py` | Reconstructed 30-day trajectories predicting delta from rolling_30 baseline. | **Seasonal Experiment (Archived)** |
| **[experiment_comparison_mae.png](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/results/experiment_comparison_mae.png)** | 48.9 KB | `src/experiments/compare_all.py` | 5-bar chart comparing Combined MAE across all 30-day seasonal experiments. | **Seasonal Experiment** |
| **[experiment_comparison_rmse.png](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/results/experiment_comparison_rmse.png)** | 47.8 KB | `src/experiments/compare_all.py` | 5-bar chart comparing Combined RMSE across all 30-day seasonal experiments. | **Seasonal Experiment** |
| **[best_model_lines_comparison.png](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/results/best_model_lines_comparison.png)** | 498.2 KB | `src/experiments/plot_best_model_lines.py` | 2x2 grid of connected 30-day actual vs predicted load curves with shaded error gaps for 4 tier meters. | **Seasonal Experiment** |
| **[scatter_actual_vs_predicted.png](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/results/scatter_actual_vs_predicted.png)** | 528.6 KB | `src/experiments/plot_scatter_comparison.py` | Scatter plot of all test points colored by City (Bareilly vs Mathura) with y=x line and R² text box. | **Seasonal Experiment** |
| **[scatter_by_error_magnitude.png](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/results/scatter_by_error_magnitude.png)** | 476.5 KB | `src/experiments/plot_scatter_comparison.py` | Scatter plot of all test points colored by absolute error magnitude (`\|actual - pred\|`). | **Seasonal Experiment** |

---

## 6. Duplicate Logic Found

A detailed code review revealed significant code duplication across training and evaluation scripts:

1. **Metric Computation & MAPE Exclusion Thresholding**:
   - The computation of MAE, RMSE, and MAPE (excluding actual values `< 0.1 kWh` from the MAPE denominator) is independently implemented inline across **10 separate scripts**: `train.py`, `forecast_seasonal.py`, `compare_all.py`, `forecast_seasonal_delta.py`, `plot_best_model_lines.py`, `plot_scatter_comparison.py`, `seasonal_clustered.py`, `seasonal_huber.py`, `seasonal_huber_weather.py`, and `seasonal_weather.py`. None of these scripts import shared metric utilities.

2. **Sliding Window Sequence Generation & Feature Scaling**:
   - `src/forecast_seasonal.py` defines `create_seasonal_sequences` and `transform_with_scalers`, which are imported by `plot_best_model_lines.py`, `plot_scatter_comparison.py`, `seasonal_clustered.py`, `seasonal_huber.py`, `seasonal_huber_weather.py`, and `seasonal_weather.py`.
   - `create_seasonal_sequences` is functionally identical to `create_sequences` in `src/dataset.py`, differing only in parameter names (`lookback_days`, `horizon_days`).
   - `forecast_seasonal_delta.py` redefines its own duplicate versions: `scale_features_delta`, `transform_with_scalers_delta`, and `create_delta_sequences`.

3. **Open-Meteo Weather Fetching & Merging Logic**:
   - The logic for merging weather variables (`temperature`, `humidity`, `precipitation`, `wind_speed`) onto `features.parquet` via `city_key` and performing `ffill().bfill()` is duplicated verbatim in `seasonal_weather.py`, `seasonal_huber_weather.py`, `plot_best_model_lines.py`, and `plot_scatter_comparison.py`.

4. **PyTorch Training Loop & Early Stopping Boilerplate**:
   - The exact PyTorch training loop (batch feature separation, forward pass, loss calculation, backward pass, optimizer step, running loss accumulation, validation loop, patience-based early stopping, and restoring `best_model_state`) is repeated almost line-for-line in `train.py`, `forecast_seasonal.py`, `seasonal_huber.py`, `seasonal_weather.py`, `seasonal_clustered.py`, `seasonal_huber_weather.py`, and `forecast_seasonal_delta.py`.

5. **Chronological Data Splitting Boilerplate**:
   - The per-meter chronological split (`group.groupby("meter")`, `train_end = int(n * 0.70)`, `val_end = int(n * 0.85)`) is duplicated across `train.py`, `forecast_seasonal.py`, and all 5 seasonal experiment scripts.

---

## 7. Dead / Unused Files

1. **[src/evaluate.py](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/src/evaluate.py)** (1.31 KB)
   - **Reason**: Contains helper functions `evaluate_metrics` and `run_evaluation`. A global code search confirms that **no other script in the codebase imports or references this module**. Every training and experiment script re-implements evaluation logic inline instead of calling `src.evaluate`.

2. **[src/experiments/forecast_seasonal_delta.py](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/src/experiments/forecast_seasonal_delta.py)** (16.2 KB)
   - **Reason**: Represents an isolated negative-result experiment (predicting `target_delta = t_kWh - rolling_30`). It is not imported by any file, nor is it part of the active pipeline or included in `compare_all.py`. (The file header explicitly states: *"Concluded as a negative result -- kept for reference, not used in the active pipeline"*).

3. **[src/federated/client.py](file:///c:/Users/harikrishhhh/OneDrive/Attachments/Desktop/federated%20learning/smart-grid-fl/src/federated/client.py)** (1.57 KB - Partial Incomplete Stub)
   - **Reason**: While `run_project.bat` launches `client.py`, the `fit()` and `evaluate()` methods contain placeholder comments (`# Local training logic here`) and hardcoded returns (`loss = 0.0`). The client is not connected to `src/dataset.py` or `src/model.py` for actual federated parameter training or evaluation.
