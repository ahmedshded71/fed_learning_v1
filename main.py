# ==============================================================================
# Federated Learning System - Main Entry Point
# ==============================================================================
"""
Main entry point for the Federated Learning system.
Provides a unified CLI for starting server, clients, and running experiments.
"""

import os
import sys
import argparse
import asyncio
import subprocess
import time
from typing import Optional
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from settings import get_settings, Settings


def print_banner():
    """Print a simple ASCII FL system banner to avoid encoding issues."""
    banner = """
    *****************************************************************
    *                                                               *
    *   FEDERATED LEARNING SYSTEM v2.1 - FastAPI Edition           *
    *                                                               *
    *****************************************************************
    """
    print(banner)


def start_server(settings: Settings):
    """Start the FastAPI server."""
    import uvicorn
    
    print(f"\n🚀 Starting Federated Learning Server...")
    print(f"   Host: {settings.server.host}")
    print(f"   Port: {settings.server.port}")
    print(f"   Workers: {settings.server.workers}")
    print(f"   Debug: {settings.server.debug}")
    print(f"\n📚 API Documentation: {settings.server.url}/docs")
    print(f"📊 Health Check: {settings.server.url}/health")
    print("-" * 60)
    
    uvicorn.run(
        "server.fastapi_server:app",
        host=settings.server.host,
        port=settings.server.port,
        reload=settings.server.debug,
        workers=settings.server.workers,
        log_level="info" if not settings.server.debug else "debug"
    )


def start_client(client_id: str, settings: Settings):
    """Start a single FL client."""
    from clients.fl_client import FLClient
    
    data_path = os.path.join(
        settings.paths.client_datasets_path,
        f"{client_id}.csv"
    )
    
    if not os.path.exists(data_path):
        print(f"⚠️  Warning: Data file not found for {client_id}: {data_path}")
        return None
    
    print(f"\n👤 Starting Client: {client_id}")
    print(f"   Data Path: {data_path}")
    print(f"   Server: {settings.server.url}")
    
    client = FLClient(
        client_id=client_id,
        data_path=data_path,
        server_url=settings.server.url
    )
    
    return client.run_federated_learning(plot_results=False)


def run_experiment(settings: Settings, num_clients: Optional[int] = None):
    """Run a complete FL experiment with multiple clients."""
    import requests
    import torch
    
    num_clients = num_clients or settings.training.num_clients
    num_rounds = settings.training.num_rounds
    
    print(f"\n🧪 Starting Federated Learning Experiment")
    print(f"   Clients: {num_clients}")
    print(f"   Rounds: {num_rounds}")
    print(f"   Strategy: {settings.aggregation.aggregation_strategy.value}")
    print("-" * 60)
    
    # Check server health
    try:
        response = requests.get(f"{settings.server.url}/health", timeout=5)
        if response.status_code != 200:
            print("❌ Server is not responding. Please start the server first.")
            print(f"   Run: python main.py server")
            return
        print("✅ Server is healthy")
    except requests.exceptions.ConnectionError:
        print("❌ Cannot connect to server. Please start the server first.")
        print(f"   Run: python main.py server")
        return
    
    # Collect available client data files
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
            print(f"⚠️  Skipping {client_id}: data file not found")
    
    if len(client_ids) < settings.training.min_clients_for_aggregation:
        print(f"❌ Not enough clients. Need at least {settings.training.min_clients_for_aggregation}")
        return
    
    print(f"\n📊 Running experiment with {len(client_ids)} clients: {client_ids}")
    
    all_metrics = {}
    
    # Run FL rounds
    for round_num in range(1, num_rounds + 1):
        print(f"\n{'='*60}")
        print(f"🔄 ROUND {round_num}/{num_rounds}")
        print("="*60)
        
        round_metrics = []
        
        # Each client trains
        # Each client trains
        for client_id in client_ids:
            print(f"\n  Training {client_id}...")
            # We need to use a cleaner way to invoke single round without re-initializing everything
            # This logic assumes start_client returns immediately, but start_client in its current form runs the whole loop.
            # We must refactor start_client to be stateful or just instantiate FLClient here.
            
            from clients.fl_client import FLClient
            data_path = os.path.join(settings.paths.client_datasets_path, f"{client_id}.csv")
            
            # Initialize client just once if possible, or re-init per round (less efficient but safer for demo)
            client = FLClient(client_id=client_id, data_path=data_path, server_url=settings.server.url)
            
            # Use the new run_single_round method we added
            client.load_data()
            client.build_model()
            # Register is idempotent-ish
            client.register_with_server()
            
            metrics = client.run_single_round(round_num)
            
            if metrics:
                round_metrics.append({
                    "client_id": client_id,
                    "metrics": metrics
                })
        
        # Trigger aggregation
        print(f"\n  📥 Triggering aggregation with strategy: {settings.aggregation.aggregation_strategy.value}")
        try:
            response = requests.post(
                f"{settings.server.url}/aggregate",
                json={
                    "strategy": settings.aggregation.aggregation_strategy.value,
                    "use_weights": True,
                    "fedprox_mu": settings.aggregation.fedprox_mu,
                    "trim_ratio": settings.aggregation.trim_ratio
                },
                timeout=30
            )
            if response.status_code == 200:
                result = response.json()
                print(f"  ✅ Aggregation complete: {result.get('message', 'Success')}")
            else:
                print(f"  ⚠️ Aggregation returned status: {response.status_code}")
        except Exception as e:
            print(f"  ❌ Aggregation failed: {e}")
        
        all_metrics[round_num] = round_metrics
    
    # Print final results
    print(f"\n{'='*60}")
    print("📊 EXPERIMENT RESULTS")
    print("="*60)
    
    # Get final evaluation
    try:
        response = requests.get(f"{settings.server.url}/evaluate", timeout=30)
        if response.status_code == 200:
            eval_results = response.json()
            print(f"\n🎯 Latest Aggregated Model Performance:")
            print(f"   Accuracy:  {eval_results.get('accuracy', 0):.4f}")
            print(f"   Precision: {eval_results.get('precision', 0):.4f}")
            print(f"   Recall:    {eval_results.get('recall', 0):.4f}")
            print(f"   F1-Score:  {eval_results.get('f1_score', 0):.4f}")
            if eval_results.get('roc_auc'):
                print(f"   ROC-AUC:   {eval_results.get('roc_auc'):.4f}")
            print(f"\n   Confusion Matrix:")
            for row in eval_results.get('confusion_matrix', []):
                print(f"   {row}")
                
        # Get BEST model evaluation
        response = requests.get(f"{settings.server.url}/evaluate", params={"version": "best"}, timeout=30)
        if response.status_code == 200:
            best_results = response.json()
            print(f"\n⭐ BEST Overall Model Performance (Found during experiment):")
            print(f"   Accuracy:  {best_results.get('accuracy', 0):.4f}")
            print(f"   F1-Score:  {best_results.get('f1_score', 0):.4f}")
            
    except Exception as e:
        print(f"⚠️ Could not get evaluation: {e}")
    
    # Get all metrics
    try:
        response = requests.get(f"{settings.server.url}/metrics", timeout=10)
        if response.status_code == 200:
            metrics_data = response.json()
            stats = metrics_data.get('statistics', {})
            print(f"\n📈 Training Statistics:")
            print(f"   Best Accuracy: {stats.get('best_accuracy', 0):.4f}")
            print(f"   Avg Accuracy:  {stats.get('avg_accuracy', 0):.4f}")
            print(f"   Latest Loss:   {stats.get('latest_loss', 0):.4f}")
            print(f"   Avg Loss:      {stats.get('avg_loss', 0):.4f}")
    except Exception as e:
        print(f"⚠️ Could not get metrics: {e}")
    
    print(f"\n✅ Experiment completed successfully!")
    print("="*60)


def evaluate_model(settings: Settings):
    """Evaluate the current aggregated model."""
    import requests
    
    print("\n📊 Evaluating Aggregated Model...")
    print("-" * 60)
    
    try:
        response = requests.get(f"{settings.server.url}/evaluate", timeout=30)
        
        if response.status_code == 200:
            results = response.json()
            
            print(f"\n🎯 Model Performance Metrics:")
            print(f"   ┌─────────────────────────────────────┐")
            print(f"   │ Accuracy:    {results.get('accuracy', 0):>8.4f}             │")
            print(f"   │ Precision:   {results.get('precision', 0):>8.4f}             │")
            print(f"   │ Recall:      {results.get('recall', 0):>8.4f}             │")
            print(f"   │ F1-Score:    {results.get('f1_score', 0):>8.4f}             │")
            if results.get('roc_auc'):
                print(f"   │ ROC-AUC:     {results.get('roc_auc'):>8.4f}             │")
            print(f"   │ Test Samples: {results.get('num_test_samples', 0):>7}             │")
            print(f"   │ Eval Time:   {results.get('evaluation_time', 0):>8.4f}s            │")
            print(f"   └─────────────────────────────────────┘")
            
            print(f"\n   Confusion Matrix:")
            cm = results.get('confusion_matrix', [])
            for row in cm:
                print(f"   {row}")
            
            return results
        else:
            print(f"❌ Evaluation failed: {response.status_code}")
            return None
            
    except requests.exceptions.ConnectionError:
        print("❌ Cannot connect to server. Please start the server first.")
        return None
    except Exception as e:
        print(f"❌ Error: {e}")
        return None


def show_config(settings: Settings):
    """Display current configuration."""
    settings.print_config()


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Federated Learning System - FastAPI Edition",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py server                 # Start the FL server
  python main.py client --id client_1   # Start a single client
  python main.py experiment             # Run full FL experiment
  python main.py experiment --clients 5 # Run with 5 clients
  python main.py evaluate               # Evaluate the model
  python main.py config                 # Show configuration
        """
    )
    
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    
    # Server command
    server_parser = subparsers.add_parser("server", help="Start the FL server")
    server_parser.add_argument("--host", type=str, help="Server host")
    server_parser.add_argument("--port", type=int, help="Server port")
    server_parser.add_argument("--debug", action="store_true", help="Enable debug mode")
    
    # Client command
    client_parser = subparsers.add_parser("client", help="Start a FL client")
    client_parser.add_argument("--id", type=str, required=True, help="Client ID")
    client_parser.add_argument("--rounds", type=int, help="Number of rounds")
    
    # Experiment command
    exp_parser = subparsers.add_parser("experiment", help="Run FL experiment")
    exp_parser.add_argument("--clients", type=int, help="Number of clients")
    exp_parser.add_argument("--rounds", type=int, help="Number of rounds")
    exp_parser.add_argument("--strategy", type=str, 
                           choices=["fedavg", "fedprox", "median", "trimmed_mean", "krum"],
                           help="Aggregation strategy")
    
    # Evaluate command
    eval_parser = subparsers.add_parser("evaluate", help="Evaluate the model")
    
    # Config command
    config_parser = subparsers.add_parser("config", help="Show configuration")
    
    args = parser.parse_args()
    
    # Get settings
    settings = get_settings()
    settings.ensure_directories()
    
    # Print banner
    print_banner()
    
    if args.command == "server":
        # Override settings from command line
        if args.host:
            settings.server.host = args.host
        if args.port:
            settings.server.port = args.port
        if args.debug:
            settings.server.debug = True
        
        start_server(settings)
        
    elif args.command == "client":
        start_client(args.id, settings)
        
    elif args.command == "experiment":
        # Override settings from command line
        if args.rounds:
            settings.training.num_rounds = args.rounds
        if args.strategy:
            from settings import AggregationStrategyType
            settings.aggregation.aggregation_strategy = AggregationStrategyType(args.strategy)
        
        run_experiment(settings, num_clients=args.clients)
        
    elif args.command == "evaluate":
        evaluate_model(settings)
        
    elif args.command == "config":
        show_config(settings)
        
    else:
        # No command specified, show help
        parser.print_help()
        print("\n💡 Quick Start:")
        print("   1. Start server:     python main.py server")
        print("   2. Run experiment:   python main.py experiment --clients 3 --rounds 5")
        print("   3. Evaluate model:   python main.py evaluate")


if __name__ == "__main__":
    main()
