import os
import torch
import pandas as pd
import numpy as np
from src.dataset import scale_features, SmartMeterDataset
from src.forecast_seasonal import create_seasonal_sequences, transform_with_scalers
from src.model import LSTMForecaster

df_features = pd.read_parquet('data/processed/features.parquet')
df_features['Date'] = pd.to_datetime(df_features['Date'])

train_dfs, val_dfs, test_dfs = [], [], []

for meter_id, group in df_features.groupby('meter'):
    group = group.sort_values(by='Date')
    n = len(group)
    train_end = int(n * 0.70)
    val_end = int(n * 0.85)

    train_dfs.append(group.iloc[:train_end])
    val_dfs.append(group.iloc[train_end:val_end])
    test_dfs.append(group.iloc[val_end:])

train_df_raw = pd.concat(train_dfs, ignore_index=True)
test_df_raw = pd.concat(test_dfs, ignore_index=True)

feature_cols = [
    't_kWh', 'day_of_week', 'month', 'is_weekend', 'day_of_year',
    'lag_1', 'lag_7', 'lag_14', 'rolling_7', 'rolling_30', 'meter_idx'
]
target_col = 't_kWh'
lookback_days = 60
horizon_days = 30

train_df_scaled, scalers = scale_features(train_df_raw, feature_cols, target_col)
test_df_scaled = transform_with_scalers(test_df_raw, feature_cols, target_col, scalers)

test_X_list, test_y_list, test_meters = [], [], []
for meter_id, group in test_df_scaled.groupby('meter'):
    X_m, y_m = create_seasonal_sequences(
        group, feature_cols, target_col, lookback_days, horizon_days, exclude_imputed=True
    )
    if len(X_m) > 0:
        test_X_list.append(X_m)
        test_y_list.append(y_m)
        test_meters.extend([str(meter_id)] * len(X_m))

test_X = np.concatenate(test_X_list, axis=0)
test_y = np.concatenate(test_y_list, axis=0)

device = 'cuda' if torch.cuda.is_available() else 'cpu'
num_meters = df_features['meter_idx'].nunique()
num_continuous_features = len(feature_cols) - 1

model = LSTMForecaster(
    num_features=num_continuous_features,
    lookback=lookback_days,
    num_meters=num_meters,
    horizon=horizon_days,
    embedding_dim=8
).to(device)

model_path = os.path.join('models', 'seasonal_lstm_60in_30out.pt')
if os.path.exists(model_path):
    model.load_state_dict(torch.load(model_path, map_location=device))
model.eval()

test_dataset = SmartMeterDataset(test_X, test_y)
test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=32, shuffle=False)

all_preds = []
with torch.no_grad():
    for batch_x, _ in test_loader:
        batch_x = batch_x.to(device)
        x_cont = batch_x[:, :, :-1]
        m_idx = batch_x[:, 0, -1].long()
        outputs = model(x_cont, m_idx)
        all_preds.append(outputs.cpu().numpy())

test_preds = np.concatenate(all_preds, axis=0)

inverse_preds = np.zeros_like(test_preds)
inverse_trues = np.zeros_like(test_y)

for i in range(len(test_meters)):
    meter_id = test_meters[i]
    _, target_scaler = scalers[meter_id]
    inverse_preds[i] = target_scaler.inverse_transform(test_preds[i].reshape(-1, 1)).flatten()
    inverse_trues[i] = target_scaler.inverse_transform(test_y[i].reshape(-1, 1)).flatten()

# Compute per-meter statistics
meter_stats = []
unique_meters = sorted(list(set(test_meters)))

for m_id in unique_meters:
    indices = [i for i, m in enumerate(test_meters) if m == m_id]
    t_m = inverse_trues[indices]
    p_m = inverse_preds[indices]
    
    avg_level = float(np.mean(t_m))
    std_volatility = float(np.std(t_m))
    mae = float(np.mean(np.abs(t_m - p_m)))
    
    valid_mape = np.abs(t_m) >= 0.1
    if np.sum(valid_mape) > 0:
        mape = float(np.mean(np.abs((t_m[valid_mape] - p_m[valid_mape]) / t_m[valid_mape])) * 100)
    else:
        mape = 0.0
        
    city = 'Bareilly' if m_id.startswith('BR') else 'Mathura'
    meter_stats.append({
        'Meter': m_id,
        'City': city,
        'Avg_t_kWh': avg_level,
        'Std_Volat': std_volatility,
        'MAE': mae,
        'MAPE': mape,
        'Windows': len(indices)
    })

df_stats = pd.DataFrame(meter_stats)

print('\n' + '=' * 85)
print(' PER-METER SEASONAL PERFORMANCE ANALYSIS (SORTED BY MAE DESCENDING) '.center(85, '='))
print(f'{"Meter":<10} | {"City":<10} | {"Avg t_kWh":<12} | {"Std (Volat)":<12} | {"MAE (kWh)":<12} | {"MAPE (%)":<12}')
print('-' * 85)

for _, row in df_stats.sort_values(by='MAE', ascending=False).iterrows():
    print(f"{row['Meter']:<10} | {row['City']:<10} | {row['Avg_t_kWh']:<12.2f} | {row['Std_Volat']:<12.2f} | {row['MAE']:<12.4f} | {row['MAPE']:<12.2f}%")

print('=' * 85)

print('\nCITY-WISE SUMMARY:')
for city, grp in df_stats.groupby('City'):
    print(f"{city}: Count={len(grp)}, Mean Avg_t_kWh={grp['Avg_t_kWh'].mean():.2f} kWh, Mean Std={grp['Std_Volat'].mean():.2f} kWh, Mean MAE={grp['MAE'].mean():.4f} kWh, Mean MAPE={grp['MAPE'].mean():.2f}%")

print('\nCORRELATIONS WITH MAE AND MAPE:')
corr_mean = df_stats['MAE'].corr(df_stats['Avg_t_kWh'])
corr_std = df_stats['MAE'].corr(df_stats['Std_Volat'])
corr_mape_mean = df_stats['MAPE'].corr(df_stats['Avg_t_kWh'])

print(f'Correlation(MAE, Avg_t_kWh): {corr_mean:.4f}')
print(f'Correlation(MAE, Std_Volat): {corr_std:.4f}')
print(f'Correlation(MAPE, Avg_t_kWh): {corr_mape_mean:.4f}')
