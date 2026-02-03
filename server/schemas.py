# ==============================================================================
# Pydantic Schemas for FastAPI Server
# ==============================================================================
"""
Pydantic models for request/response validation in the FastAPI server.
"""

from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from datetime import datetime
from enum import Enum


# ==============================================================================
# Enums
# ==============================================================================

class AggregationStrategyEnum(str, Enum):
    """Available aggregation strategies."""
    FEDAVG = "fedavg"
    FEDPROX = "fedprox"
    MEDIAN = "median"
    TRIMMED_MEAN = "trimmed_mean"
    KRUM = "krum"


class ClientStatus(str, Enum):
    """Client connection status."""
    CONNECTED = "connected"
    TRAINING = "training"
    UPLOADING = "uploading"
    IDLE = "idle"
    DISCONNECTED = "disconnected"


# ==============================================================================
# Request Models
# ==============================================================================

class ClientRegistration(BaseModel):
    """Client registration request."""
    client_id: str = Field(..., description="Unique identifier for the client")
    dataset_size: Optional[int] = Field(None, description="Number of samples in client's dataset")
    
    class Config:
        json_schema_extra = {
            "example": {
                "client_id": "client_1",
                "dataset_size": 500
            }
        }


class MetricsUpload(BaseModel):
    """Training metrics upload request."""
    client_id: str = Field(..., description="Client identifier")
    round: int = Field(..., ge=1, description="Training round number")
    accuracy: float = Field(..., ge=0.0, le=1.0, description="Training accuracy")
    loss: float = Field(..., ge=0.0, description="Training loss")
    precision: Optional[float] = Field(None, ge=0.0, le=1.0)
    recall: Optional[float] = Field(None, ge=0.0, le=1.0)
    f1_score: Optional[float] = Field(None, ge=0.0, le=1.0)
    roc_auc: Optional[float] = Field(None, ge=0.0, le=1.0)
    confusion_matrix: Optional[List[List[int]]] = Field(None, description="Confusion matrix as nested list")
    epochs: Optional[int] = Field(None, description="Number of local epochs")
    training_time: Optional[float] = Field(None, description="Training time in seconds")
    
    class Config:
        json_schema_extra = {
            "example": {
                "client_id": "client_1",
                "round": 1,
                "accuracy": 0.92,
                "loss": 0.25,
                "epochs": 5,
                "training_time": 15.5
            }
        }


class AggregationRequest(BaseModel):
    """Model aggregation request."""
    strategy: AggregationStrategyEnum = Field(
        default=AggregationStrategyEnum.FEDAVG,
        description="Aggregation strategy to use"
    )
    use_weights: bool = Field(
        default=True,
        description="Whether to weight by dataset size"
    )
    fedprox_mu: Optional[float] = Field(
        default=0.01,
        ge=0.0,
        le=1.0,
        description="FedProx proximal coefficient"
    )
    trim_ratio: Optional[float] = Field(
        default=0.1,
        ge=0.0,
        lt=0.5,
        description="Trimmed mean trim ratio"
    )
    
    class Config:
        json_schema_extra = {
            "example": {
                "strategy": "fedavg",
                "use_weights": True
            }
        }


class EvaluationRequest(BaseModel):
    """Model evaluation request."""
    test_data_path: Optional[str] = Field(
        None,
        description="Path to test dataset (uses default if not provided)"
    )


class RoundStatusQuery(BaseModel):
    """Round status query parameters."""
    round_num: int = Field(..., ge=1, description="Round number to query")


# ==============================================================================
# Response Models
# ==============================================================================

class HealthResponse(BaseModel):
    """Health check response."""
    status: str = Field(default="healthy")
    server_time: datetime = Field(default_factory=datetime.now)
    version: str = Field(default="2.0.0")
    aggregation_strategies: List[str] = Field(
        default_factory=lambda: [s.value for s in AggregationStrategyEnum]
    )


class MessageResponse(BaseModel):
    """Generic message response."""
    message: str
    success: bool = True
    details: Optional[Dict[str, Any]] = None


class ClientInfo(BaseModel):
    """Client information."""
    client_id: str
    status: ClientStatus
    dataset_size: Optional[int]
    last_seen: datetime
    rounds_completed: int


class ClientsListResponse(BaseModel):
    """List of registered clients."""
    clients: List[ClientInfo]
    total_clients: int
    active_clients: int


class RoundMetrics(BaseModel):
    """Metrics for a single round."""
    round_num: int
    client_metrics: List[MetricsUpload]
    aggregated_accuracy: Optional[float]
    aggregated_loss: Optional[float]
    aggregation_strategy: Optional[str]
    timestamp: datetime


class MetricsResponse(BaseModel):
    """All metrics response."""
    rounds: List[RoundMetrics]
    total_rounds: int
    best_accuracy: float
    latest_loss: float


class AggregationResponse(BaseModel):
    """Aggregation result response."""
    message: str
    success: bool
    strategy: str
    num_clients: int
    round_num: int
    model_path: str


class EvaluationResult(BaseModel):
    """Model evaluation result."""
    accuracy: float
    loss: float
    precision: float
    recall: float
    f1_score: float
    roc_auc: Optional[float]
    confusion_matrix: List[List[int]]
    classification_report: Dict[str, Any]
    num_test_samples: int
    evaluation_time: float


class ModelInfo(BaseModel):
    """Global model information."""
    input_dim: int
    output_dim: int
    hidden_layers: List[int]
    total_parameters: int
    last_aggregation: Optional[datetime]
    aggregation_strategy: Optional[str]
    rounds_completed: int


class RoundStatusResponse(BaseModel):
    """Round status response."""
    round_num: int
    clients_uploaded: int
    total_clients: int
    aggregated: bool
    ready_for_next_round: bool


class ServerStats(BaseModel):
    """Server statistics."""
    total_clients: int
    active_clients: int
    current_round: int
    total_rounds_completed: int
    total_aggregations: int
    uptime_seconds: float
    best_accuracy: Optional[float] = None
    best_round: Optional[int] = None
    model_info: ModelInfo
