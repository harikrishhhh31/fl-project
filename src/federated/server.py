"""
Flower Federated Learning Server Module.

Defines FedAvg strategy and metrics aggregation functions for global evaluation.
"""

from typing import List, Tuple, Dict, Optional, Any
import flwr as fl
from flwr.common import Metrics, Scalar

def weighted_average_metrics(metrics: List[Tuple[int, Dict[str, Scalar]]]) -> Dict[str, Scalar]:
    """
    Computes sample-weighted average of validation loss and MAE across reporting clients.
    """
    total_examples = sum(num_examples for num_examples, _ in metrics)
    if total_examples == 0:
        return {}

    weighted_mae = sum(num_examples * float(m.get("mae", 0.0)) for num_examples, m in metrics)
    weighted_loss = sum(num_examples * float(m.get("loss", 0.0)) for num_examples, m in metrics)

    return {
        "mae": weighted_mae / total_examples,
        "val_loss": weighted_loss / total_examples
    }

def get_fedavg_strategy(
    fraction_fit: float = 0.3,
    fraction_evaluate: float = 0.3,
    min_fit_clients: int = 2,
    min_evaluate_clients: int = 2,
    min_available_clients: int = 2,
    local_epochs: int = 3,
    learning_rate: float = 0.001,
    initial_parameters: Optional[Any] = None
) -> fl.server.strategy.FedAvg:
    """
    Instantiates FedAvg strategy configured with metric aggregation and fit parameters.
    """
    def on_fit_config_fn(server_round: int) -> Dict[str, Scalar]:
        return {
            "local_epochs": local_epochs,
            "learning_rate": learning_rate,
            "server_round": server_round
        }

    strategy = fl.server.strategy.FedAvg(
        fraction_fit=fraction_fit,
        fraction_evaluate=fraction_evaluate,
        min_fit_clients=min_fit_clients,
        min_evaluate_clients=min_evaluate_clients,
        min_available_clients=min_available_clients,
        evaluate_metrics_aggregation_fn=weighted_average_metrics,
        on_fit_config_fn=on_fit_config_fn,
        initial_parameters=initial_parameters
    )
    return strategy
