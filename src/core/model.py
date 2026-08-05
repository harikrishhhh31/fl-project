"""
Model Module for Smart Grid Load Forecasting.

This module defines the LSTM-based PyTorch network architecture with
meter identity embeddings used for multi-step electrical load forecasting.
"""

import torch
import torch.nn as nn

class LSTMForecaster(nn.Module):
    """
    LSTM Neural Network for direct multi-step forecasting of electricity consumption
    incorporating smart meter identity embeddings.
    """
    def __init__(
        self, 
        num_features: int, 
        lookback: int, 
        num_meters: int,
        horizon: int = 7, 
        lstm_units: int = 48, 
        dense_units: int = 32, 
        dropout: float = 0.2,
        embedding_dim: int = 8
    ):
        """
        Initializes the model architecture.

        Parameters:
            num_features: Number of continuous input features per time step (excluding meter_idx).
            lookback: Input sequence window length.
            num_meters: Total number of unique smart meters for embedding lookup.
            horizon: Number of future steps to forecast.
            lstm_units: Dimensionality of the LSTM hidden state.
            dense_units: Dimensionality of the first fully connected hidden layer.
            dropout: Dropout probability.
            embedding_dim: Size of the learned meter embedding vector.
        """
        super().__init__()
        self.lookback = lookback
        
        # Single-layer LSTM for continuous temporal features
        self.lstm = nn.LSTM(
            input_size=num_features,
            hidden_size=lstm_units,
            num_layers=1,
            batch_first=True
        )
        
        # Learned embedding for smart meter categorical identity
        self.meter_embedding = nn.Embedding(
            num_embeddings=num_meters, 
            embedding_dim=embedding_dim
        )
        
        self.dropout = nn.Dropout(dropout)
        
        # Dense layers combining temporal and identity information
        self.fc1 = nn.Linear(lstm_units + embedding_dim, dense_units)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(dense_units, horizon)

    def forward(self, x: torch.Tensor, meter_idx: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Parameters:
            x: Continuous input features of shape (batch, lookback, num_features).
            meter_idx: Categorical meter indices of shape (batch,).

        Returns:
            Output forecast tensor of shape (batch, horizon).
        """
        # lstm_out shape: (batch, lookback, lstm_units)
        lstm_out, _ = self.lstm(x)
        
        # Extract the hidden output of the final time step
        final_timestep_out = lstm_out[:, -1, :] # (batch, lstm_units)
        
        # Look up the learned embedding
        emb = self.meter_embedding(meter_idx) # (batch, embedding_dim)
        
        # Concatenate LSTM state with the embedding vector
        combined = torch.cat([final_timestep_out, emb], dim=1) # (batch, lstm_units + embedding_dim)
        
        out = self.dropout(combined)
        out = self.fc1(out)
        out = self.relu(out)
        out = self.fc2(out)
        return out

if __name__ == "__main__":
    print("Instantiating LSTMForecaster with meter embeddings...")
    model = LSTMForecaster(
        num_features=10, 
        lookback=14, 
        num_meters=5, 
        horizon=7, 
        embedding_dim=8
    )
    
    dummy_x = torch.randn(4, 14, 10)
    dummy_meter_idx = torch.tensor([0, 1, 2, 3], dtype=torch.long)
    
    print(f"Running dummy forward pass with inputs:")
    print(f"  - x shape: {dummy_x.shape}")
    print(f"  - meter_idx shape: {dummy_meter_idx.shape}")
    
    dummy_output = model(dummy_x, dummy_meter_idx)
    print(f"Output shape: {dummy_output.shape}")
    
    assert dummy_output.shape == (4, 7), "Output shape mismatch!"
    print("Verification successful!")
