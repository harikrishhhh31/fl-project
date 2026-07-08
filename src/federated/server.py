import flwr as fl

def start_server(server_address="0.0.0.0:8080", rounds=3):
    """
    Launches Flower server using FedAvg strategy.
    """
    strategy = fl.server.strategy.FedAvg(
        fraction_fit=1.0,
        fraction_evaluate=1.0,
        min_fit_clients=2,
        min_evaluate_clients=2,
        min_available_clients=2,
    )
    
    print(f"Starting Flower Federated Learning server on {server_address}...")
    fl.server.start_server(
        server_address=server_address,
        config=fl.server.ServerConfig(num_rounds=rounds),
        strategy=strategy,
    )

if __name__ == "__main__":
    start_server()
