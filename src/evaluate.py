import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np

def evaluate_metrics(y_true: np.ndarray, y_pred: np.ndarray):
    """
    Computes regression metrics: MAE, RMSE, MAPE.
    """
    mae = np.mean(np.abs(y_true - y_pred))
    rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
    
    # Avoid division by zero in MAPE
    epsilon = 1e-5
    mape = np.mean(np.abs((y_true - y_pred) / (y_true + epsilon))) * 100
    
    return {"MAE": mae, "RMSE": rmse, "MAPE": mape}

def run_evaluation(model: nn.Module, test_loader: DataLoader, device: str = "cpu"):
    """
    Evaluates the model over the full test dataset.
    """
    model.eval()
    all_preds = []
    all_trues = []
    
    with torch.no_grad():
        for batch_x, batch_y in test_loader:
            batch_x = batch_x.to(device)
            outputs = model(batch_x)
            all_preds.append(outputs.cpu().numpy())
            all_trues.append(batch_y.numpy())
            
    preds = np.concatenate(all_preds, axis=0)
    trues = np.concatenate(all_trues, axis=0)
    
    metrics = evaluate_metrics(trues, preds)
    return metrics, trues, preds

if __name__ == "__main__":
    print("Evaluation module placeholder. Implements validation metrics calculation.")
