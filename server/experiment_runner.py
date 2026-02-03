import os
import requests
import torch
from typing import Optional, List, Dict, Any
from settings import Settings, get_settings
from clients.fl_client import FLClient

def run_federated_experiment(settings: Settings, num_clients: Optional[int] = None):
    """
    Orchestrates a full federated learning experiment.
    This is intended to be run as a background task from the server.
    """
    num_clients = num_clients or settings.training.num_clients
    num_rounds = settings.training.num_rounds
    
    print(f"\n🧪 Starting Automated FL Experiment")
    print(f"   Clients: {num_clients} | Rounds: {num_rounds}")
    print(f"   Strategy: {settings.aggregation.aggregation_strategy.value}")
    print("-" * 60)
    
    # 1. Collect available client data files
    client_ids = []
    for i in range(1, num_clients + 1):
        client_id = f"client_{i}"
        data_path = os.path.join(
            settings.paths.client_datasets_path,
            f"{client_id}.csv"
        )
        if os.path.exists(data_path):
            client_ids.append(client_id)
        else:
            print(f"⚠️  Skipping {client_id}: data file not found at {data_path}")
    
    if len(client_ids) < settings.training.min_clients_for_aggregation:
        print(f"❌ Not enough clients found. Need {settings.training.min_clients_for_aggregation}, found {len(client_ids)}")
        return
    
    # 2. Run FL rounds
    for round_num in range(1, num_rounds + 1):
        print(f"\n🔄 ROUND {round_num}/{num_rounds}")
        
        # Each client trains for THIS round only
        for client_id in client_ids:
            try:
                data_path = os.path.join(settings.paths.client_datasets_path, f"{client_id}.csv")
                client = FLClient(client_id=client_id, data_path=data_path, server_url=settings.server.url)
                
                client.load_data()
                client.build_model()
                client.register_with_server()
                
                # Execute only the specific round
                client.run_single_round(round_num)
            except Exception as e:
                print(f"  ❌ Error in {client_id} during round {round_num}: {e}")
        
        # 3. Trigger aggregation on server
        print(f"  📥 Triggering aggregation...")
        try:
            requests.post(
                f"{settings.server.url}/aggregate",
                json={
                    "strategy": settings.aggregation.aggregation_strategy.value,
                    "use_weights": True,
                    "fedprox_mu": settings.aggregation.fedprox_mu
                },
                timeout=30
            )
        except Exception as e:
            print(f"  ❌ Aggregation trigger failed: {e}")
            
    print(f"\n✅ Federated Experiment Completed.")
    print("-" * 60)
