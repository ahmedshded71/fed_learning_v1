# ==============================================================================
# Base Client Class for Federated Learning
# ==============================================================================
"""
Base client implementation providing core FL functionality.
"""

import os
import sys
import io
import time
import math
import torch
import torch.nn as nn
import requests
from typing import Optional, Tuple, Dict, Any
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from settings import get_settings, get_client_upload_dir, get_client_log_path
from utils.logger import get_client_logger
from utils.data_utils import load_and_validate_data, prepare_data_for_training
from server.model_builder import build_model


class FLClientBase:
    """
    Base class for Federated Learning clients.
    
    Provides core functionality for:
    - Server communication (registration, model download/upload)
    - Local training
    - Metrics reporting
    """
    
    def __init__(
        self,
        client_id: str,
        data_path: str,
        server_url: str = None
    ):
        """
        Initialize the FL client.
        
        Args:
            client_id: Unique identifier for this client
            data_path: Path to client's local dataset
            server_url: URL of the FL server (default from settings)
        """
        self.settings = get_settings()
        self.client_id = client_id
        self.data_path = data_path
        self.server_url = server_url or self.settings.server.url
        
        # Initialize logger
        self.logger = get_client_logger(client_id)
        
        # Training configuration
        self.batch_size = self.settings.training.batch_size
        self.epochs = self.settings.training.epochs
        self.learning_rate = self.settings.training.learning_rate
        self.num_rounds = self.settings.training.num_rounds
        
        # Model configuration
        self.hidden_layers = self.settings.model.hidden_layers_list
        self.activations = self.settings.model.activations_list
        self.output_activation = self.settings.model.output_activation
        self.dropout_rate = self.settings.model.dropout_rate
        self.use_batch_norm = self.settings.model.use_batch_norm
        self.use_residual = self.settings.model.use_residual
        
        # Upload directory
        self.upload_dir = get_client_upload_dir(client_id)
        
        # Model and data
        self.model = None
        self.data_loader = None
        self.input_dim = None
        self.output_dim = None
        
        # Metrics tracking
        self.round_metrics = []
        
        self.logger.info(f"Client {client_id} initialized")
        self.logger.info(f"Server URL: {self.server_url}")
        self.logger.info(f"Data path: {self.data_path}")
    
    def load_data(self) -> DataLoader:
        """Load and prepare client's local dataset."""
        self.logger.info("Loading local dataset...")
        
        df, stats = load_and_validate_data(self.data_path, verbose=True)
        # Enable normalization for better convergence
        self.data_loader, self.input_dim, self.output_dim = prepare_data_for_training(
            df, batch_size=self.batch_size, normalize=True
        )
        
        self.logger.info(f"Data loaded: {stats['num_samples']} samples, {stats['num_features']} features")
        return self.data_loader
    
    def build_model(self) -> nn.Module:
        """Build the local model architecture."""
        self.model = build_model(
            input_dim=self.input_dim,
            hidden_layers=self.hidden_layers,
            output_dim=self.output_dim,
            activations=self.activations,
            output_activation=self.output_activation,
            dropout_rate=self.dropout_rate,
            use_batch_norm=self.use_batch_norm,
            use_residual=self.use_residual
        )
        
        total_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        self.logger.info(f"Model built: {total_params} trainable parameters")
        
        return self.model
    
    def register_with_server(self) -> bool:
        """Register this client with the server."""
        try:
            response = requests.post(
                f"{self.server_url}/register_client",
                json={"client_id": self.client_id},
                timeout=10
            )
            if response.status_code == 200:
                self.logger.info("Successfully registered with server")
                return True
            else:
                self.logger.warning(f"Registration failed: {response.status_code}")
                return False
        except requests.exceptions.RequestException as e:
            self.logger.error(f"Failed to register with server: {e}")
            return False
    
    def download_global_model(self, version: str = "latest") -> Optional[dict]:
        """Download the global model from server (latest or best)."""
        try:
            params = {"version": version}
            response = requests.get(f"{self.server_url}/get_model", params=params, timeout=30)
            
            if response.status_code == 200:
                name = "best_model.pth" if version == "best" else "global_model.pth"
                model_path = os.path.join(self.upload_dir, name)
                with open(model_path, 'wb') as f:
                    f.write(response.content)
                
                state_dict = torch.load(model_path)
                self.logger.info(f"Global model ({version}) downloaded successfully")
                return state_dict
            else:
                self.logger.warning(f"Model version '{version}' not available (status: {response.status_code})")
                return None
                
        except requests.exceptions.RequestException as e:
            self.logger.error(f"Failed to download global model: {e}")
            return None
    
    def train_local_model(self) -> Tuple[dict, float, float]:
        """
        Train the model on local data.
        
        Returns:
            Tuple of (state_dict, accuracy, loss)
        """
        self.model.train()
        # Add momentum to helping SGD converge faster
        optimizer = torch.optim.SGD(self.model.parameters(), lr=self.learning_rate, momentum=0.9)
        criterion = nn.CrossEntropyLoss()
        
        total_loss = 0
        correct = 0
        total = 0
        
        for epoch in range(self.epochs):
            epoch_loss = 0
            epoch_correct = 0
            epoch_total = 0
            
            for x_batch, y_batch in self.data_loader:
                optimizer.zero_grad()
                outputs = self.model(x_batch)
                loss = criterion(outputs, y_batch)
                loss.backward()
                optimizer.step()
                
                epoch_loss += loss.item()
                _, predicted = torch.max(outputs, 1)
                epoch_correct += (predicted == y_batch).sum().item()
                epoch_total += y_batch.size(0)
            
            total_loss += epoch_loss
            correct += epoch_correct
            total += epoch_total
        
        accuracy = correct / total if total > 0 else 0.0
        avg_loss = total_loss / (len(self.data_loader) * self.epochs) if len(self.data_loader) > 0 else 0.0
        
        # Calculate academic metrics
        all_preds = []
        all_targets = []
        all_probs = []
        
        self.model.eval()
        with torch.no_grad():
            for x_batch, y_batch in self.data_loader:
                outputs = self.model(x_batch)
                probs = torch.softmax(outputs, dim=1)
                _, predicted = torch.max(outputs, 1)
                all_preds.extend(predicted.cpu().numpy())
                all_targets.extend(y_batch.cpu().numpy())
                all_probs.extend(probs.cpu().numpy())
        
        metrics = {
            "accuracy": accuracy,
            "loss": avg_loss,
            "precision": float(precision_score(all_targets, all_preds, average='weighted', zero_division=0)),
            "recall": float(recall_score(all_targets, all_preds, average='weighted', zero_division=0)),
            "f1_score": float(f1_score(all_targets, all_preds, average='weighted', zero_division=0)),
            "confusion_matrix": confusion_matrix(all_targets, all_preds).tolist()
        }
        
        # ROC-AUC if applicable
        try:
            if len(set(all_targets)) > 1:
                if self.output_dim == 2:
                    metrics["roc_auc"] = float(roc_auc_score(all_targets, [p[1] for p in all_probs]))
                else:
                    metrics["roc_auc"] = float(roc_auc_score(all_targets, all_probs, multi_class='ovr'))
        except:
            pass
            
        self.logger.info(f"Local training complete: Accuracy={accuracy:.4f}, Loss={avg_loss:.4f}, F1={metrics.get('f1_score', 0):.4f}")
        
        return self.model.state_dict(), metrics
    
    def upload_weights(self, round_num: int, weights: dict) -> bool:
        """
        Upload trained weights to server.
        Uses in-memory buffer to avoid disk I/O and redundancy.
        """
        try:
            # Save weights to memory buffer
            buffer = io.BytesIO()
            torch.save(weights, buffer)
            buffer.seek(0)
            
            weight_filename = f"{self.client_id}_round{round_num}.pth"
            
            response = requests.post(
                f"{self.server_url}/upload_weights",
                files={'file': (weight_filename, buffer)},
                timeout=60  # Increased timeout for larger models
            )
            
            if response.status_code == 200:
                self.logger.info(f"Weights uploaded: {weight_filename}")
                return True
            else:
                self.logger.error(f"Weight upload failed: {response.status_code} - {response.text}")
                return False
                
        except requests.exceptions.RequestException as e:
            self.logger.error(f"Failed to upload weights: {e}")
            return False
        except Exception as e:
            self.logger.error(f"Error preparing weights for upload: {e}")
            return False
    
    def upload_metrics(self, round_num: int, metrics_data: dict) -> bool:
        """Upload training metrics to server."""
        metrics = {
            "client_id": self.client_id,
            "round": round_num,
            "accuracy": self._sanitize_value(metrics_data.get('accuracy', 0)),
            "loss": self._sanitize_value(metrics_data.get('loss', 0)),
            "precision": self._sanitize_value(metrics_data.get('precision')),
            "recall": self._sanitize_value(metrics_data.get('recall')),
            "f1_score": self._sanitize_value(metrics_data.get('f1_score')),
            "roc_auc": self._sanitize_value(metrics_data.get('roc_auc')),
            "confusion_matrix": metrics_data.get('confusion_matrix')
        }
        
        try:
            response = requests.post(
                f"{self.server_url}/upload_metrics",
                json=metrics,
                timeout=10
            )
            
            if response.status_code == 200:
                self.logger.info("Metrics uploaded successfully")
                return True
            else:
                self.logger.warning(f"Metrics upload failed: {response.status_code}")
                return False
                
        except requests.exceptions.RequestException as e:
            self.logger.error(f"Failed to upload metrics: {e}")
            return False
    
    def wait_for_aggregation(self, round_num: int, timeout: int = 300) -> bool:
        """
        Wait for server to complete aggregation for this round.
        
        Args:
            round_num: Current round number
            timeout: Maximum time to wait (seconds)
        
        Returns:
            True if aggregation completed, False on timeout
        """
        start_time = time.time()
        poll_interval = 2  # seconds
        
        while time.time() - start_time < timeout:
            try:
                response = requests.get(
                    f"{self.server_url}/round_status",
                    params={"round": round_num},
                    timeout=10
                )
                
                if response.status_code == 200:
                    status = response.json()
                    if status.get("aggregated", False):
                        self.logger.info(f"Round {round_num} aggregation complete")
                        return True
                
            except requests.exceptions.RequestException:
                pass
            
            time.sleep(poll_interval)
        
        self.logger.warning(f"Timeout waiting for round {round_num} aggregation")
        return False
    
    def run_single_round(self, round_num: int) -> dict:
        """
        Execute a single round of federated learning.
        
        Args:
            round_num: Current round number
            
        Returns:
            Dictionary of metrics for this round
        """
        self.logger.log_round_start(round_num, self.num_rounds)
        
        # Download global model
        state_dict = self.download_global_model()
        if state_dict:
            self.model.load_state_dict(state_dict)
        
        # Train locally
        weights, metrics_data = self.train_local_model()
        
        # Upload weights and metrics
        self.upload_weights(round_num, weights)
        self.upload_metrics(round_num, metrics_data)
        
        self.logger.log_round_complete(round_num)
        
        return {
            "round": round_num,
            "accuracy": metrics_data.get("accuracy", 0),
            "loss": metrics_data.get("loss", 0)
        }

    def run_federated_learning(self) -> list:
        """
        Execute the full federated learning loop.
        
        Returns:
            List of metrics for each round
        """
        self.logger.log_round_start(0, self.num_rounds)
        self.logger.info("Starting Federated Learning")
        
        # Load data and build model
        self.load_data()
        self.build_model()
        
        # Register with server
        self.register_with_server()
        
        all_metrics = []
        
        for round_num in range(1, self.num_rounds + 1):
            metrics = self.run_single_round(round_num)
            all_metrics.append(metrics)
            
            # Trigger aggregation
            try:
                requests.post(f"{self.server_url}/aggregate", timeout=10)
            except:
                pass
        
        self.logger.info("Federated Learning completed")
        self._save_final_model()
        
        return all_metrics
    
    def _save_final_model(self):
        """Download and save the final aggregated model."""
        state_dict = self.download_global_model()
        if state_dict:
            cache_dir = os.path.join(os.path.dirname(self.data_path), "..", "cached_model")
            os.makedirs(cache_dir, exist_ok=True)
            cache_path = os.path.join(cache_dir, f"{self.client_id}_final_model.pth")
            torch.save(state_dict, cache_path)
            self.logger.info(f"Final model saved to: {cache_path}")
    
    @staticmethod
    def _sanitize_value(value: float) -> float:
        """Sanitize float values for JSON serialization."""
        if math.isnan(value) or math.isinf(value):
            return 0.0
        return round(value, 6)
