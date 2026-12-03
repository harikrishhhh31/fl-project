"""
Flower Federated Learning Client Module for Smart Grid Load Forecasting.

Wraps PyTorch LSTMForecaster model and meter-level PyTorch DataLoaders into a Flower NumPyClient.
Each client represents a single smart meter.
"""

import copy
from collections import OrderedDict
from typing import Dict, Tuple, List, Optional, Any
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import flwr as fl

class FlowerClient(fl.client.NumPyClient):
    """
    Flower Client representing an individual smart meter node.
    """
    def __init__(
        self,
        meter_id: str,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        device: str = "cpu",
        target_scaler: Optional[Any] = None,
        learning_rate: float = 0.001,
        local_epochs: int = 3
    ):
        self.meter_id = str(meter_id)
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.target_scaler = target_scaler
        self.learning_rate = learning_rate
        self.local_epochs = local_epochs
        self.criterion = nn.MSELoss()

    def get_parameters(self, config: Dict[str, Any] = None) -> List[np.ndarray]:
        """
        Returns model state_dict weights as a list of NumPy arrays.
        """
        return [val.cpu().numpy() for _, val in self.model.state_dict().items()]

    def set_parameters(self, parameters: List[np.ndarray]) -> None:
        """
        Loads incoming parameter arrays into the local PyTorch model.
        """
        params_dict = zip(self.model.state_dict().keys(), parameters)
        state_dict = OrderedDict({k: torch.tensor(v).to(self.device) for k, v in params_dict})
        self.model.load_state_dict(state_dict, strict=True)

    def fit(self, parameters: List[np.ndarray], config: Dict[str, Any]) -> Tuple[List[np.ndarray], int, Dict[str, float]]:
        """
        Trains the local model on the client's own meter data.
        """
        self.set_parameters(parameters)
        
        epochs = int(config.get("local_epochs", self.local_epochs))
        lr = float(config.get("learning_rate", self.learning_rate))

        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        self.model.train()
        
        running_loss = 0.0
        total_samples = 0

        for _ in range(epochs):
            for batch_x, batch_y in self.train_loader:
                batch_x = batch_x.to(self.device)
                batch_y = batch_y.to(self.device)
                
                # Continuous features exclude meter_idx (last feature column)
                x_cont = batch_x[:, :, :-1]
                m_idx = batch_x[:, 0, -1].long()

                optimizer.zero_grad()
                outputs = self.model(x_cont, m_idx)
                loss = self.criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()

                batch_size = batch_x.size(0)
                running_loss += loss.item() * batch_size
                total_samples += batch_size

        n_dataset = len(self.train_loader.dataset)
        avg_train_loss = running_loss / max(1, total_samples)

        return self.get_parameters(config={}), n_dataset, {"loss": float(avg_train_loss)}

    def evaluate(self, parameters: List[np.ndarray], config: Dict[str, Any]) -> Tuple[float, int, Dict[str, float]]:
        """
        Evaluates the global model on the client's local validation split.
        Returns REAL validation MSE loss, sample count, and inverse-transformed MAE (kWh).
        """
        self.set_parameters(parameters)
        self.model.eval()

        running_loss = 0.0
        total_samples = 0

        all_preds = []
        all_trues = []

        with torch.no_grad():
            for batch_x, batch_y in self.val_loader:
                batch_x = batch_x.to(self.device)
                batch_y = batch_y.to(self.device)

                x_cont = batch_x[:, :, :-1]
                m_idx = batch_x[:, 0, -1].long()

                outputs = self.model(x_cont, m_idx)
                loss = self.criterion(outputs, batch_y)

                batch_size = batch_x.size(0)
                running_loss += loss.item() * batch_size
                total_samples += batch_size

                all_preds.append(outputs.cpu().numpy())
                all_trues.append(batch_y.cpu().numpy())

        n_dataset = len(self.val_loader.dataset)
        val_loss = running_loss / max(1, total_samples)

        # Compute MAE in actual kWh if scaler is provided
        if self.target_scaler is not None and all_preds:
            preds_arr = np.concatenate(all_preds, axis=0)
            trues_arr = np.concatenate(all_trues, axis=0)

            inv_preds = self.target_scaler.inverse_transform(preds_arr.reshape(-1, 1)).reshape(preds_arr.shape)
            inv_trues = self.target_scaler.inverse_transform(trues_arr.reshape(-1, 1)).reshape(trues_arr.shape)

            val_mae = float(np.mean(np.abs(inv_trues - inv_preds)))
        elif all_preds:
            preds_arr = np.concatenate(all_preds, axis=0)
            trues_arr = np.concatenate(all_trues, axis=0)
            val_mae = float(np.mean(np.abs(trues_arr - preds_arr)))
        else:
            val_mae = float(val_loss)

        return float(val_loss), n_dataset, {"mae": val_mae}

def make_client_fn(
    meter_clients_dict: Dict[str, Dict[str, Any]],
    base_model: nn.Module,
    device: str = "cpu",
    learning_rate: float = 0.001,
    local_epochs: int = 3
):
    """
    Returns a client factory function (client_fn) for Flower.
    """
    meter_ids = sorted(list(meter_clients_dict.keys()))

    def client_fn(cid: str) -> fl.client.Client:
        # Convert cid index string to meter ID
        try:
            cid_idx = int(cid)
            meter_id = meter_ids[cid_idx]
        except (ValueError, IndexError):
            meter_id = str(cid)

        client_data = meter_clients_dict[meter_id]
        train_loader = client_data["train_loader"]
        val_loader = client_data["val_loader"]
        target_scaler = client_data["target_scaler"]

        # Each client receives its own copy of the local PyTorch model instance
        local_model = copy.deepcopy(base_model)

        np_client = FlowerClient(
            meter_id=meter_id,
            model=local_model,
            train_loader=train_loader,
            val_loader=val_loader,
            device=device,
            target_scaler=target_scaler,
            learning_rate=learning_rate,
            local_epochs=local_epochs
        )
        return np_client.to_client()

    return client_fn
