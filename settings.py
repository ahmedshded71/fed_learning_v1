# ==============================================================================
# Pydantic Settings for Federated Learning System
# ==============================================================================
"""
Central configuration using Pydantic Settings with environment variable support.
All settings can be configured via .env file or environment variables.
"""

import os
from typing import List, Optional
from enum import Enum
from functools import lru_cache

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


# ==============================================================================
# Base Directory
# ==============================================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


# ==============================================================================
# Enums
# ==============================================================================

class AggregationStrategyType(str, Enum):
    """Available aggregation strategies."""
    FEDAVG = "fedavg"
    FEDPROX = "fedprox"
    MEDIAN = "median"
    TRIMMED_MEAN = "trimmed_mean"
    KRUM = "krum"


class LogLevel(str, Enum):
    """Logging levels."""
    DEBUG = "DEBUG"
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"
    CRITICAL = "CRITICAL"


# ==============================================================================
# Settings Classes
# ==============================================================================

class ServerSettings(BaseSettings):
    """Server configuration settings."""
    
    model_config = SettingsConfigDict(
        env_prefix="FL_SERVER_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )
    
    host: str = Field(default="127.0.0.1", description="Server host address")
    port: int = Field(default=10000, ge=1, le=65535, description="Server port")
    debug: bool = Field(default=False, description="Enable debug mode")
    workers: int = Field(default=1, ge=1, description="Number of uvicorn workers")
    
    @property
    def url(self) -> str:
        """Get the full server URL."""
        return f"http://{self.host}:{self.port}"


class TrainingSettings(BaseSettings):
    """Training configuration settings."""
    
    model_config = SettingsConfigDict(
        env_prefix="FL_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )
    
    num_rounds: int = Field(default=5, ge=1, description="Number of federated learning rounds")
    batch_size: int = Field(default=16, ge=1, description="Training batch size")
    epochs: int = Field(default=5, ge=1, description="Local epochs per round")
    learning_rate: float = Field(default=0.01, gt=0, description="Learning rate")
    
    # Client settings
    num_clients: int = Field(default=3, ge=1, description="Number of clients to use")
    min_clients_for_aggregation: int = Field(
        default=2, ge=1, 
        description="Minimum clients required before aggregation"
    )
    
    @field_validator("min_clients_for_aggregation")
    @classmethod
    def validate_min_clients(cls, v, info):
        """Ensure min_clients <= num_clients."""
        num_clients = info.data.get("num_clients", 3)
        if v > num_clients:
            return num_clients
        return v


class ModelSettings(BaseSettings):
    """Model architecture configuration."""
    
    model_config = SettingsConfigDict(
        env_prefix="FL_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )
    
    hidden_layers: str = Field(
        default="256,128,64,32",
        description="Comma-separated hidden layer sizes"
    )
    activations: str = Field(
        default="relu,relu,relu,relu",
        description="Comma-separated activation functions"
    )
    output_activation: str = Field(default="sigmoid", description="Output layer activation")
    dropout_rate: float = Field(default=0.3, ge=0, le=1, description="Dropout rate")
    use_batch_norm: bool = Field(default=False, description="Use batch normalization")
    use_residual: bool = Field(default=False, description="Use residual connections")
    
    @property
    def hidden_layers_list(self) -> List[int]:
        """Parse hidden layers string to list of integers."""
        return [int(x.strip()) for x in self.hidden_layers.split(",")]
    
    @property
    def activations_list(self) -> List[str]:
        """Parse activations string to list."""
        return [x.strip().lower() for x in self.activations.split(",")]


class AggregationSettings(BaseSettings):
    """Aggregation strategy configuration."""
    
    model_config = SettingsConfigDict(
        env_prefix="FL_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )
    
    aggregation_strategy: AggregationStrategyType = Field(
        default=AggregationStrategyType.FEDAVG,
        description="Aggregation strategy to use"
    )
    fedprox_mu: float = Field(
        default=0.01, ge=0, le=1,
        description="FedProx proximal coefficient"
    )
    trim_ratio: float = Field(
        default=0.1, ge=0, lt=0.5,
        description="Trimmed mean trim ratio"
    )


class LoggingSettings(BaseSettings):
    """Logging configuration."""
    
    model_config = SettingsConfigDict(
        env_prefix="FL_LOG_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )
    
    level: LogLevel = Field(default=LogLevel.INFO, description="Logging level")
    to_file: bool = Field(default=True, description="Log to file")
    to_console: bool = Field(default=True, description="Log to console")


class PathSettings(BaseSettings):
    """Path configuration."""
    
    model_config = SettingsConfigDict(
        env_prefix="FL_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )
    
    dataset_dir: str = Field(default="dataset", description="Dataset directory")
    uploads_dir: str = Field(default="server/uploads", description="Uploads directory")
    logs_dir: str = Field(default="logs", description="Logs directory")
    
    def get_absolute_path(self, relative_path: str) -> str:
        """Convert relative path to absolute."""
        return os.path.join(BASE_DIR, relative_path)
    
    @property
    def dataset_path(self) -> str:
        return self.get_absolute_path(self.dataset_dir)
    
    @property
    def uploads_path(self) -> str:
        return self.get_absolute_path(self.uploads_dir)
    
    @property
    def logs_path(self) -> str:
        return self.get_absolute_path(self.logs_dir)
    
    @property
    def client_datasets_path(self) -> str:
        return os.path.join(self.dataset_path, "client_datasets")
    
    @property
    def aggregated_model_path(self) -> str:
        return os.path.join(BASE_DIR, "server", "aggregated_model.pth")


# ==============================================================================
# Main Settings Class
# ==============================================================================

class Settings(BaseSettings):
    """
    Main settings class that aggregates all configuration sections.
    
    Usage:
        settings = get_settings()
        print(settings.server.url)
        print(settings.training.num_rounds)
    """
    
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )
    
    # Nested settings
    server: ServerSettings = Field(default_factory=ServerSettings)
    training: TrainingSettings = Field(default_factory=TrainingSettings)
    model: ModelSettings = Field(default_factory=ModelSettings)
    aggregation: AggregationSettings = Field(default_factory=AggregationSettings)
    logging: LoggingSettings = Field(default_factory=LoggingSettings)
    paths: PathSettings = Field(default_factory=PathSettings)
    
    def ensure_directories(self):
        """Create required directories if they don't exist."""
        os.makedirs(self.paths.uploads_path, exist_ok=True)
        os.makedirs(self.paths.logs_path, exist_ok=True)
        os.makedirs(self.paths.client_datasets_path, exist_ok=True)
    
    def print_config(self):
        """Print current configuration."""
        print("\n" + "=" * 60)
        print("FEDERATED LEARNING CONFIGURATION")
        print("=" * 60)
        
        print(f"\n📡 Server:")
        print(f"   URL: {self.server.url}")
        print(f"   Debug: {self.server.debug}")
        
        print(f"\n🎯 Training:")
        print(f"   Rounds: {self.training.num_rounds}")
        print(f"   Epochs: {self.training.epochs}")
        print(f"   Batch Size: {self.training.batch_size}")
        print(f"   Learning Rate: {self.training.learning_rate}")
        print(f"   Clients: {self.training.num_clients}")
        print(f"   Min Clients for Aggregation: {self.training.min_clients_for_aggregation}")
        
        print(f"\n🧠 Model:")
        print(f"   Hidden Layers: {self.model.hidden_layers_list}")
        print(f"   Activations: {self.model.activations_list}")
        print(f"   Dropout: {self.model.dropout_rate}")
        print(f"   Batch Norm: {self.model.use_batch_norm}")
        print(f"   Residual: {self.model.use_residual}")
        
        print(f"\n🔄 Aggregation:")
        print(f"   Strategy: {self.aggregation.aggregation_strategy.value}")
        print(f"   FedProx μ: {self.aggregation.fedprox_mu}")
        print(f"   Trim Ratio: {self.aggregation.trim_ratio}")
        
        print(f"\n📁 Paths:")
        print(f"   Dataset: {self.paths.dataset_path}")
        print(f"   Uploads: {self.paths.uploads_path}")
        print(f"   Logs: {self.paths.logs_path}")
        
        print("=" * 60 + "\n")


# ==============================================================================
# Settings Factory
# ==============================================================================

@lru_cache()
def get_settings() -> Settings:
    """
    Get cached settings instance.
    
    Uses lru_cache to ensure settings are only loaded once.
    """
    return Settings()


def clear_settings_cache():
    """Clear the settings cache to force reload from .env."""
    get_settings.cache_clear()


# ==============================================================================
# Legacy Compatibility
# ==============================================================================

# For backward compatibility with existing code
def get_legacy_config():
    """Get configuration in legacy format for backward compatibility."""
    settings = get_settings()
    
    return {
        "SERVER_URL": settings.server.url,
        "NUM_ROUNDS": settings.training.num_rounds,
        "BATCH_SIZE": settings.training.batch_size,
        "EPOCHS": settings.training.epochs,
        "LEARNING_RATE": settings.training.learning_rate,
        "NUM_CLIENTS": settings.training.num_clients,
        "hidden_layers": settings.model.hidden_layers_list,
        "activations": settings.model.activations_list,
        "output_activation": settings.model.output_activation,
        "dropout_rate": settings.model.dropout_rate,
    }


# Legacy exports for backward compatibility
settings = get_settings()

SERVER_URL = settings.server.url
NUM_ROUNDS = settings.training.num_rounds
BATCH_SIZE = settings.training.batch_size
EPOCHS = settings.training.epochs
LEARNING_RATE = settings.training.learning_rate
NUM_CLIENTS = settings.training.num_clients

hidden_layers = settings.model.hidden_layers_list
activations = settings.model.activations_list
output_activation = settings.model.output_activation
dropout_rate = settings.model.dropout_rate

DATASET_DIR = settings.paths.dataset_path
CLIENT_DATASETS_DIR = settings.paths.client_datasets_path
SERVER_DIR = os.path.join(BASE_DIR, "server")
LOGS_DIR = settings.paths.logs_path
UPLOADS_DIR = settings.paths.uploads_path
AGGREGATED_MODEL_PATH = settings.paths.aggregated_model_path


# Utility functions
def get_client_data_path(client_id: str) -> str:
    """Get the data path for a specific client."""
    return os.path.join(CLIENT_DATASETS_DIR, f"{client_id}.csv")


def get_client_upload_dir(client_id: str) -> str:
    """Get the upload directory for a specific client."""
    path = os.path.join(UPLOADS_DIR, client_id)
    os.makedirs(path, exist_ok=True)
    return path


def get_client_log_path(client_id: str) -> str:
    """Get the log file path for a specific client."""
    return os.path.join(LOGS_DIR, f"{client_id}.log")


# ==============================================================================
# Main
# ==============================================================================

if __name__ == "__main__":
    settings = get_settings()
    settings.print_config()
