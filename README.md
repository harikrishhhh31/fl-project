# Smart Grid Federated Learning (smart-grid-fl)

Privacy-preserving smart grid electricity load forecasting using Federated Learning.

---

## 1. Project Overview
This project provides a Federated Learning (FL) framework to forecast the next 7 days of electricity load (consumption) per smart meter. The forecasting is performed using a single-layer Long Short-Term Memory (LSTM) network without depending on weather features. It is built using **PyTorch** for model definitions and **Flower (`flwr`)** for federated orchestration.

---

## 2. Architectural Choices

### Why a Modular `.py` Structure over a Single Jupyter Notebook?
1. **Federated Learning Importability**: Federated learning orchestrations (such as Flower's client and server scripts) must dynamically import model definitions, preprocessing functions, and custom dataset classes. Jupyter notebook cells cannot be directly imported into external scripts without complex custom code or exporting to `.py` first.
2. **Iterative Development**: Iterating on features or network architectures requires modular isolation. With `.py` files, developers can edit `model.py` or `dataset.py` independently without having to re-run a long notebook's cell history top-to-bottom.
3. **Prevention of State Leakage**: In single-notebook workflows, variables and states are often defined once and reused across many cells, leading to silent state leaks and execution ordering dependencies. Explicit modules enforce clean boundaries between definition, training, and evaluation.
4. **Notebook Scope**: Jupyter notebooks remain excellent tools for exploratory data analysis (EDA) and initial prototyping, but are not suitable for modular production ML pipelines.

### Why Direct Multi-Step Output over Recursive Forecasting?
1. **Error Compounding**: Recursive/iterative forecasting feeds each day's prediction back in as an input feature for the subsequent day's forecast. Small errors in the first steps compound exponentially across the 7-day forecasting horizon.
2. **Bias Compounding in Federated Learning**: In FL, each smart grid node (client) trains on local, non-IID data distributions. Recursive forecasting re-injects client-specific local distribution biases into feedback loops, degrading model performance prior to central aggregation (`FedAvg`). Direct forecasting avoids this loop by predicting the entire horizon from the raw lookback window.
3. **Faster Aggregation Convergence**: Direct output models tend to stabilize and converge in fewer federated rounds because there is no recursive feedback loop instability to correct during client iterations.
4. **Homogeneous Architecture**: Direct forecasting outputs a fixed prediction dimension (7 output values), allowing `FedAvg` to average clients' weights cleanly since all model layouts are architecturally identical.

---

## 3. Datasets & Provenance

The project uses two public smart-meter datasets. Raw CSVs are **not committed** to this repository (they are excluded by the `*.csv` rule in `.gitignore`) because of their size. Download them from the links below and place them in the paths shown so the pipeline can be reproduced in the future.

### 3.1 CEEW Smart Meter Dataset — Mathura & Bareilly (primary dataset)

| Field | Details |
|---|---|
| **Title** | High frequency smart meter data from two districts in India (Mathura and Bareilly) |
| **Provider** | Council on Energy, Environment and Water (CEEW), New Delhi |
| **Authors** | Shalu Agrawal, Sunil Mani, Karthik Ganesan, Abhishek Jain |
| **Published** | 2021 (Version 2.0), Harvard Dataverse |
| **DOI** | [10.7910/DVN/GOCHJH](https://doi.org/10.7910/DVN/GOCHJH) |
| **Primary access** | [Harvard Dataverse record](https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi%3A10.7910%2FDVN%2FGOCHJH) |
| **CSV mirror used here** | [Kaggle — Electricity smart meter data from Indian two city](https://www.kaggle.com/datasets/pythonafroz/electricity-smart-meter-data-from-india) · [alternate mirror](https://www.kaggle.com/datasets/jehanbhathena/smart-meter-data-mathura-and-bareilly) |
| **Coverage** | ~100 urban households in Bareilly (**BR**) and Mathura (**MH**) districts, Uttar Pradesh, India |
| **Period** | May 2019 – October 2021 (this repo's daily series start in 2019) |
| **Native resolution** | 3-minute intervals: `t_kWh`, avg voltage, avg current, frequency |
| **Repo subset** | Daily aggregated, **84 meters** after cleaning (`meter`, `Date`, `t_kWh`) |
| **Companion report** | [What Smart Meters Can Tell Us (CEEW, 2020)](https://www.ceew.in/publications/what-smart-meters-can-tell-us) |

Files expected in `data/raw/`:
- `data/raw/SM Cleaned Data BR Aggregated.csv` — Bareilly meters (`BR01`…)
- `data/raw/SM Cleaned Data MH Aggregated.csv` — Mathura meters (`MH01`…)

**Citation:**
> Agrawal, Shalu; Mani, Sunil; Ganesan, Karthik; Jain, Abhishek, 2021, "High frequency smart meter data from two districts in India (Mathura and Bareilly)", https://doi.org/10.7910/DVN/GOCHJH, Harvard Dataverse, V2.

### 3.2 Low Carbon London (LCL) — optional comparison sub-pipeline

| Field | Details |
|---|---|
| **Title** | SmartMeter Energy Consumption Data in London Households (Low Carbon London project) |
| **Provider** | UK Power Networks / Greater London Authority |
| **Coverage** | 5,567 households, Greater London, UK |
| **Period** | November 2011 – February 2014 |
| **Native resolution** | Half-hourly `KWH/hh` (~167M rows); columns `LCLid`, `stdorToU`, `DateTime`, `KWH/hh (per half hour)` |
| **Official access** | [London Datastore](https://data.london.gov.uk/dataset/smartmeter-energy-consumption-data-in-london-households-vqm0d) |
| **Refactored 2013 subset** | [4TU.ResearchData — DOI 10.4121/fbbe775b-48d8-469f-a39b-b64488bfd6fd](https://doi.org/10.4121/fbbe775b-48d8-469f-a39b-b64488bfd6fd) |
| **Kaggle mirror** | [Smart meters in London](https://www.kaggle.com/datasets/jeanmidev/smart-meters-in-london) (`CC_LCL-FullData.csv`) |
| **Licence** | Creative Commons Attribution (CC BY) |

Files expected in `data/raw/lcl/`:
- `data/raw/lcl/CC_LCL-FullData.csv` (or the 168 split CSVs from the London Datastore)
- `src/lcl/subsample_lcl.py` streams the full file and writes `data/raw/lcl/lcl_subsample_300.csv` (300 households, seed 42) for the LCL pipeline.

**Citation:**
> Tindemans, Simon (2023), "Low Carbon London smart meter data (refactored)", https://doi.org/10.4121/fbbe775b-48d8-469f-a39b-b64488bfd6fd, 4TU.ResearchData.

### 3.3 Data flow

```text
CEEW raw CSVs ──► src/core/feature_engineering.py ──► data/processed/features.parquet
                                                     ├─► data/processed/meter_id_mapping.json
                                                     └─► data/processed/residual_stats_by_meter.json
LCL raw CSVs  ──► src/lcl/subsample_lcl.py ──► src/lcl/feature_engineering_lcl.py ──► data/lcl/processed/features_lcl.parquet
```

Raw CSVs are git-ignored; the processed `.parquet` / `.json` artifacts are committed so the pipeline can run without re-downloading the multi-GB sources.

---

## 4. How to Run the Project

### Prerequisite: Setup Data
Download the raw datasets using the links in [Section 3](#3-datasets--provenance) and place them in `data/raw/`:
- `smart-grid-fl/data/raw/SM Cleaned Data BR Aggregated.csv`
- `smart-grid-fl/data/raw/SM Cleaned Data MH Aggregated.csv`

### Step 1: Install Dependencies
Run from the workspace directory:
```bash
pip install -r requirements.txt
```

### Step 2: Feature Engineering
Execute the feature engineering script to clean the data, apply IQR clipping, perform daily reindexing, build rolling metrics, and construct temporal features:
```bash
python -m src.core.feature_engineering
```

### Step 3: Run Centralized LSTM Training
Train the baseline centralized model locally with early stopping:
```bash
python -m src.core.train
```

### Step 4: Run Federated Learning (Simulation)
Start the Flower coordination server:
```bash
python -m src.federated.server
```
*(In separate terminals)* Start the clients to run federated learning:
```bash
python -m src.federated.client
```

---

## 5. Viewing Project Outputs

Once you execute the scripts, the outputs will be located in the following directories:

| Output Artifact | Location | Description |
|---|---|---|
| **Engineered Dataset** | `data/processed/features.parquet` | Preprocessed, interpolated, and cleaned feature dataset. |
| **Model Weights** | `models/core/centralized_lstm.pt` | Saved state dictionary containing the best trained weights of the centralized model. |
| **Training History** | `results/core/centralized_loss_curve.png` | Plot of Train vs. Validation MSE loss curves over the training epochs. |
| **Performance Metrics** | Terminal Output | Print logs displaying the final test **MAE**, **RMSE**, and **MAPE** after target inverse scaling. |

---

## 6. Experimental Results & Mitigation Attempts

The following mitigation strategies were evaluated to address prediction over-smoothing and variance under-tracking in the 30-day seasonal forecast:

1. **Meter Entity Embeddings (`nn.Embedding`)**:
   - *Status*: **Kept (Active Pipeline)**.
   - *Outcome*: Successfully provides client identity context, allowing a unified multi-meter LSTM to customize predictions per smart meter.
2. **Learning Rate Optimization (`learning_rate=0.0005`)**:
   - *Status*: **Kept (Active for Seasonal)**.
   - *Outcome*: Solved validation loss divergence caused by seasonal train/validation distribution shifts, allowing validation loss to decrease past Epoch 1.
3. **Rolling Standard Deviation Volatility Features (`rolling_std_7`, `rolling_std_30`)**:
   - *Status*: **Reverted (No Meaningful Improvement)**.
   - *Outcome*: Evaluated rolling variance features to inform the model of local load volatility; resulted in negligible metric changes and was reverted to maintain a clean 11-feature baseline.
4. **Delta / Deviation-Target Reframing (`target_delta = t_kWh - rolling_30`)**:
   - *Status*: **Archived (`src/archive/forecast_seasonal_delta.py`)**.
   - *Outcome*: Reframed the prediction target to forecast deviations from the 30-day rolling baseline. Concluded as an isolated experiment without changing the production pipeline.

**Conclusion**: The observed prediction smoothing across long horizons is a structural property of direct multi-step MSE-trained forecasting on non-stationary smart meter data, rather than a fixable feature engineering or target framing issue.
