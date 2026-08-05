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

## 3. How to Run the Project

### Prerequisite: Setup Data
Ensure you have the raw data files placed in the `data/raw` folder:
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

## 4. Viewing Project Outputs

Once you execute the scripts, the outputs will be located in the following directories:

| Output Artifact | Location | Description |
|---|---|---|
| **Engineered Dataset** | `data/processed/features.parquet` | Preprocessed, interpolated, and cleaned feature dataset. |
| **Model Weights** | `models/core/centralized_lstm.pt` | Saved state dictionary containing the best trained weights of the centralized model. |
| **Training History** | `results/core/centralized_loss_curve.png` | Plot of Train vs. Validation MSE loss curves over the training epochs. |
| **Performance Metrics** | Terminal Output | Print logs displaying the final test **MAE**, **RMSE**, and **MAPE** after target inverse scaling. |

---

## 5. Experimental Results & Mitigation Attempts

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
