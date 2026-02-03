# ==============================================================================
# FastAPI Server for Federated Learning
# ==============================================================================
"""
Modern FastAPI-based server for Federated Learning with:
- Async endpoints for better performance
- Multiple aggregation strategies
- Real-time metrics tracking
- Comprehensive model evaluation
- OpenAPI documentation
"""

import os
import sys
import io
import time
import torch
import pandas as pd
import numpy as np
from datetime import datetime
from typing import Dict, List, Optional, Any
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, UploadFile, HTTPException, Query, BackgroundTasks
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
import uvicorn
import shutil
import dotenv

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from server.model_builder import build_model
from server.aggregation_strategies import (
    AggregatorFactory, 
    AggregationStrategy,
    aggregate_models
)
from settings import get_settings, clear_settings_cache
from server.schemas import (
    HealthResponse,
    MessageResponse,
    ClientRegistration,
    MetricsUpload,
    AggregationRequest,
    AggregationResponse,
    EvaluationResult,
    ModelInfo,
    RoundStatusResponse,
    ServerStats,
    ClientStatus,
    ClientInfo,
    ClientsListResponse,
    MetricsResponse,
    RoundMetrics,
    AggregationStrategyEnum,
)

# ==============================================================================
# Configuration
# ==============================================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(BASE_DIR, '..'))
UPLOAD_FOLDER = os.path.join(BASE_DIR, 'uploads')
MODEL_PATH = os.path.join(BASE_DIR, 'aggregated_model.pth')
BEST_MODEL_PATH = os.path.join(BASE_DIR, 'best_model.pth')
DATA_PATH = os.path.join(ROOT_DIR, 'dataset', 'client_datasets', 'client_2.csv')

# Ensure directories exist
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Model hyperparameters (Legacy constants, ideally removed later)
HIDDEN_LAYERS = [256, 128, 64, 32]
ACTIVATIONS = ['relu', 'relu', 'relu', 'relu']
OUTPUT_ACTIVATION = "sigmoid"
DROPOUT_RATE = 0.3


# ==============================================================================
# Server State
# ==============================================================================

class ServerState:
    """Manages server state and model."""
    
    def __init__(self):
        self.start_time = time.time()
        self.global_model = None
        self.input_dim = None
        self.output_dim = None
        
        # Client management
        self.registered_clients: Dict[str, ClientInfo] = {}
        self.client_weights_list: List[Dict[str, torch.Tensor]] = []
        self.client_dataset_sizes: Dict[str, int] = {}
        
        # Metrics tracking
        self.metrics_log: List[Dict[str, Any]] = []
        self.round_metrics: Dict[int, RoundMetrics] = {}
        
        # Aggregation tracking
        self.current_round = 0
        self.total_aggregations = 0
        self.last_aggregation_time: Optional[datetime] = None
        self.last_aggregation_strategy: Optional[str] = None
        self.last_evaluation: Optional[Dict[str, Any]] = None
        self.global_metrics_log: List[Dict[str, Any]] = []
        self.best_accuracy: float = 0.0
        self.best_round: int = 0
        
        # Initialize model
        self._initialize_model()
    
    def _initialize_model(self):
        """Initialize the global model."""
        try:
            # Find any CSV file to determine dimensions
            data_dir = os.path.join(ROOT_DIR, 'dataset', 'client_datasets')
            files = [f for f in os.listdir(data_dir) if f.endswith('.csv')]
            if not files:
                raise Exception("No datasets found to initialize model dimensions")
            
            sample_path = os.path.join(data_dir, files[0])
            df = pd.read_csv(sample_path)
            self.input_dim = df.shape[1] - 1
            num_classes = len(df.iloc[:, -1].unique())
            self.output_dim = num_classes if num_classes > 1 else 2
            
            settings = get_settings()
            self.global_model = build_model(
                self.input_dim,
                settings.model.hidden_layers_list,
                self.output_dim,
                settings.model.activations_list,
                settings.model.output_activation,
                settings.model.dropout_rate,
                use_batch_norm=settings.model.use_batch_norm,
                use_residual=settings.model.use_residual
            )
            
            # Load existing model if available
            if os.path.exists(MODEL_PATH):
                try:
                    self.global_model.load_state_dict(torch.load(MODEL_PATH))
                    print(f"[Server] Loaded existing model from {MODEL_PATH}")
                except Exception as e:
                    print(f"[Server] Warning: Could not load existing model (architecture change?): {e}")
                    # Save initial model
                    torch.save(self.global_model.state_dict(), MODEL_PATH)
            else:
                # Save initial model
                torch.save(self.global_model.state_dict(), MODEL_PATH)
                print(f"[Server] Created new model, saved to {MODEL_PATH}")
                
        except Exception as e:
            print(f"[Server] Error initializing model: {e}")
            raise
    
    def get_model_info(self) -> ModelInfo:
        """Get model information."""
        total_params = sum(p.numel() for p in self.global_model.parameters())
        settings = get_settings()
        return ModelInfo(
            input_dim=self.input_dim,
            output_dim=self.output_dim,
            hidden_layers=settings.model.hidden_layers_list,
            total_parameters=total_params,
            last_aggregation=self.last_aggregation_time,
            aggregation_strategy=self.last_aggregation_strategy,
            rounds_completed=self.current_round
        )


# Global server state
server_state: Optional[ServerState] = None


# ==============================================================================
# Lifespan Management
# ==============================================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage server startup and shutdown."""
    global server_state
    print("[Server] Starting Federated Learning Server...")
    server_state = ServerState()
    print(f"[Server] Model initialized: input_dim={server_state.input_dim}, output_dim={server_state.output_dim}")
    print(f"[Server] Ready to accept clients")
    yield
    print("[Server] Shutting down...")


# ==============================================================================
# FastAPI App
# ==============================================================================

app = FastAPI(
    title="Federated Learning Server",
    description="""
    ## 🚀 Production-Ready Federated Learning Server
    
    This server implements a complete Federated Learning system with:
    
    - **Web Dashboard**: Access `/dashboard` for a modern control panel
    - **Multiple Aggregation Strategies**: FedAvg, FedProx, Median, Trimmed Mean, Krum
    - **Real-time Metrics**: Track client performance across rounds
    - **Model Evaluation**: Built-in evaluation with ROC-AUC, confusion matrix, and more
    """,
    version="2.1.0",
    lifespan=lifespan
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ==============================================================================
# Health & Status Endpoints
# ==============================================================================

@app.get("/", include_in_schema=False, tags=["Health"])
async def root():
    """Redirect root to dashboard."""
    from fastapi.responses import RedirectResponse
    return RedirectResponse(url="/dashboard")


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """Health check endpoint."""
    return HealthResponse()

@app.get("/favicon.ico", include_in_schema=False)
async def favicon():
    """Serve the favicon."""
    return FileResponse(os.path.join(FRONTEND_DIR, "favicon.svg"))


@app.get("/stats", response_model=ServerStats, tags=["Health"])
async def get_server_stats():
    """Get comprehensive server statistics."""
    return ServerStats(
        total_clients=len(server_state.registered_clients),
        active_clients=sum(
            1 for c in server_state.registered_clients.values()
            if c.status != ClientStatus.DISCONNECTED
        ),
        current_round=server_state.current_round,
        total_rounds_completed=server_state.current_round,
        total_aggregations=server_state.total_aggregations,
        uptime_seconds=time.time() - server_state.start_time,
        best_accuracy=server_state.best_accuracy,
        best_round=server_state.best_round,
        model_info=server_state.get_model_info()
    )


# ==============================================================================
# Client Management Endpoints
# ==============================================================================

@app.post("/register_client", response_model=MessageResponse, tags=["Clients"])
async def register_client(registration: ClientRegistration):
    """Register a new client with the server."""
    client_id = registration.client_id
    
    server_state.registered_clients[client_id] = ClientInfo(
        client_id=client_id,
        status=ClientStatus.CONNECTED,
        dataset_size=registration.dataset_size,
        last_seen=datetime.now(),
        rounds_completed=0
    )
    
    if registration.dataset_size:
        server_state.client_dataset_sizes[client_id] = registration.dataset_size
    
    print(f"[Server] Client registered: {client_id}")
    
    return MessageResponse(
        message=f"Client {client_id} registered successfully",
        details={"total_clients": len(server_state.registered_clients)}
    )


@app.get("/clients", response_model=ClientsListResponse, tags=["Clients"])
async def list_clients():
    """List all registered clients."""
    clients = list(server_state.registered_clients.values())
    active = sum(1 for c in clients if c.status != ClientStatus.DISCONNECTED)
    
    return ClientsListResponse(
        clients=clients,
        total_clients=len(clients),
        active_clients=active
    )


# ==============================================================================
# Model Endpoints
# ==============================================================================

@app.get("/get_model", tags=["Model"])
async def get_model(version: str = "best"):
    """
    Download the global model for training.
    - **version="best"**: Best performing model found so far (default per research policy)
    - **version="latest"**: Most recent aggregated model
    """
    # Prefer best, fallback to latest if best doesn't exist yet (e.g., Round 0/1)
    path = BEST_MODEL_PATH if version == "best" else MODEL_PATH
    if version == "best" and not os.path.exists(path):
        path = MODEL_PATH
        
    filename = "best_model.pth" if version == "best" else "global_model.pth"
    
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="No global model available on server yet")
    
    return FileResponse(
        path,
        media_type="application/octet-stream",
        filename=filename
    )


@app.get("/model_info", response_model=ModelInfo, tags=["Model"])
async def get_model_info():
    """Get information about the global model."""
    return server_state.get_model_info()


# ==============================================================================
# Weight Upload & Aggregation Endpoints
# ==============================================================================

@app.post("/upload_weights", response_model=MessageResponse, tags=["Training"])
async def upload_weights(file: UploadFile = File(...)):
    """
    Upload trained model weights from a client.
    
    The file should be a PyTorch .pth file containing the model state_dict.
    Received weights are stored in memory to prevent disk redundancy.
    """
    try:
        # Read file content into memory
        content = await file.read()
        buffer = io.BytesIO(content)
        
        # Load weights directly from memory buffer
        # map_location='cpu' ensures we don't assume GPU availability
        state_dict = torch.load(buffer, map_location='cpu')
        
        # Verify it's a valid state dict
        if not isinstance(state_dict, dict):
             raise HTTPException(status_code=400, detail="Invalid model file format")
             
        server_state.client_weights_list.append(state_dict)
        
        print(f"[Server] Received weights: {file.filename} (in-memory)")
        
        return MessageResponse(
            message=f"Weights received: {file.filename}",
            details={
                "pending_aggregation": len(server_state.client_weights_list)
            }
        )
        
    except Exception as e:
        print(f"[Error] Weight upload failed: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to process weights: {str(e)}")


@app.post("/aggregate", response_model=AggregationResponse, tags=["Training"])
async def aggregate_model(request: AggregationRequest = AggregationRequest()):
    """
    Aggregate uploaded client weights using the specified strategy.
    
    Available strategies:
    - **fedavg**: Standard Federated Averaging (weighted by dataset size)
    - **fedprox**: FedProx with proximal term for heterogeneous data
    - **median**: Coordinate-wise median (Byzantine-tolerant)
    - **trimmed_mean**: Trimmed mean (outlier-robust)
    - **krum**: Krum selection (Byzantine-resilient)
    """
    if not server_state.client_weights_list:
        raise HTTPException(status_code=400, detail="No weights to aggregate")
    
    try:
        # Prepare weights based on dataset sizes
        weights = None
        if request.use_weights and server_state.client_dataset_sizes:
            weights = list(server_state.client_dataset_sizes.values())
        
        # Prepare strategy-specific kwargs
        kwargs = {}
        if request.strategy == AggregationStrategyEnum.FEDPROX:
            kwargs['mu'] = request.fedprox_mu
            kwargs['global_state'] = server_state.global_model.state_dict()
        elif request.strategy == AggregationStrategyEnum.TRIMMED_MEAN:
            kwargs['trim_ratio'] = request.trim_ratio
        
        # Perform aggregation
        new_state, info = aggregate_models(
            server_state.client_weights_list,
            strategy=request.strategy.value,
            weights=weights,
            **kwargs
        )
        
        # Update global model
        server_state.global_model.load_state_dict(new_state)
        torch.save(server_state.global_model.state_dict(), MODEL_PATH)
        
        # Update server state
        num_clients = len(server_state.client_weights_list)
        server_state.client_weights_list.clear()
        server_state.current_round += 1
        server_state.total_aggregations += 1
        server_state.last_aggregation_time = datetime.now()
        server_state.last_aggregation_strategy = info['strategy']
        
        print(f"[Server] Aggregation complete using {info['strategy']} with {num_clients} clients")
        
        # Automatic Evaluation after each round
        try:
            print(f"[Server] Triggering automatic evaluation of the aggregated model for Round {server_state.current_round}...")
            eval_result = await evaluate_model_endpoint(round_num=server_state.current_round)
            
            # Update best model if accuracy improved
            if eval_result.accuracy > server_state.best_accuracy:
                server_state.best_accuracy = eval_result.accuracy
                server_state.best_round = server_state.current_round
                torch.save(server_state.global_model.state_dict(), BEST_MODEL_PATH)
                print(f"[Server] ⭐ New best model found! Round {server_state.best_round} | Accuracy: {server_state.best_accuracy:.4f}")
                
        except Exception as eval_err:
            print(f"[Warning] Automatic evaluation failed: {eval_err}")
            
        return AggregationResponse(
            message="Aggregation successful",
            success=True,
            strategy=info['strategy'],
            num_clients=num_clients,
            round_num=server_state.current_round,
            model_path=MODEL_PATH
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Aggregation failed: {str(e)}")


# ==============================================================================
# Metrics Endpoints
# ==============================================================================

@app.post("/upload_metrics", response_model=MessageResponse, tags=["Metrics"])
async def upload_metrics(metrics: MetricsUpload):
    """Upload training metrics from a client."""
    server_state.metrics_log.append(metrics.model_dump())
    
    # Update client info
    if metrics.client_id in server_state.registered_clients:
        client = server_state.registered_clients[metrics.client_id]
        client.last_seen = datetime.now()
        client.rounds_completed = max(client.rounds_completed, metrics.round)
    
    print(f"[Server] Metrics from {metrics.client_id} | Round {metrics.round} | "
          f"Accuracy: {metrics.accuracy:.4f} | Loss: {metrics.loss:.4f}")
    
    return MessageResponse(
        message="Metrics received",
        details={"total_metrics": len(server_state.metrics_log)}
    )


@app.get("/metrics", tags=["Metrics"])
async def get_all_metrics():
    """Get all collected metrics."""
    if not server_state.metrics_log:
        return {"metrics": [], "total": 0}
    
    # Calculate statistics
    accuracies = [m.get('accuracy', 0) for m in server_state.metrics_log]
    losses = [m.get('loss', 0) for m in server_state.metrics_log]
    precisions = [m.get('precision', 0) for m in server_state.metrics_log if m.get('precision') is not None]
    recalls = [m.get('recall', 0) for m in server_state.metrics_log if m.get('recall') is not None]
    f1s = [m.get('f1_score', 0) for m in server_state.metrics_log if m.get('f1_score') is not None]
    
    return {
        "metrics": server_state.metrics_log,
        "global_metrics": server_state.global_metrics_log,
        "total": len(server_state.metrics_log),
        "best_accuracy": server_state.best_accuracy,
        "best_round": server_state.best_round,
        "statistics": {
            "best_accuracy": max(accuracies) if accuracies else 0,
            "avg_accuracy": sum(accuracies) / len(accuracies) if accuracies else 0,
            "avg_precision": sum(precisions) / len(precisions) if precisions else 0,
            "avg_recall": sum(recalls) / len(recalls) if recalls else 0,
            "avg_f1": sum(f1s) / len(f1s) if f1s else 0,
            "latest_loss": losses[-1] if losses else 0,
            "avg_loss": sum(losses) / len(losses) if losses else 0
        }
    }


@app.get("/print_metrics", tags=["Metrics"])
async def print_metrics():
    """Print and return all metrics (legacy endpoint)."""
    print("\n[Server] Performance Metrics Log:")
    for entry in server_state.metrics_log:
        print(f"  Client {entry.get('client_id')} | Round {entry.get('round')} | "
              f"Accuracy: {entry.get('accuracy', 0):.4f} | Loss: {entry.get('loss', 0):.4f}")
    
    return server_state.metrics_log


# ==============================================================================
# Round Status Endpoints
# ==============================================================================

@app.get("/round_status", response_model=RoundStatusResponse, tags=["Training"])
async def get_round_status(round_num: int = Query(None, ge=1)):
    """Get status of a specific training round."""
    if round_num is None:
        round_num = server_state.current_round
    
    # Count clients that uploaded for this round
    clients_uploaded = sum(
        1 for m in server_state.metrics_log
        if m.get('round') == round_num
    )
    
    total_clients = len(server_state.registered_clients)
    aggregated = round_num <= server_state.current_round and round_num > 0
    
    return RoundStatusResponse(
        round_num=round_num,
        clients_uploaded=clients_uploaded,
        total_clients=total_clients,
        aggregated=aggregated,
        ready_for_next_round=aggregated
    )


# ==============================================================================
# Evaluation Endpoints
# ==============================================================================

@app.get("/evaluate", response_model=EvaluationResult, tags=["Evaluation"])
async def evaluate_model_endpoint(
    test_data_path: Optional[str] = None,
    round_num: Optional[int] = None,
    version: str = "latest"
):
    """
    Evaluate the global model on test data.
    
    - **version="latest"**: Current model in memory
    - **version="best"**: Best performing model saved on disk
    """
    from sklearn.metrics import (
        accuracy_score, precision_score, recall_score, f1_score,
        roc_auc_score, confusion_matrix, classification_report
    )
    from sklearn.preprocessing import LabelEncoder
    
    start_time = time.time()
    
    try:
        # Load test data
        test_path = test_data_path or DATA_PATH
        if not os.path.exists(test_path):
            raise HTTPException(status_code=404, detail=f"Test data not found: {test_path}")
        
        # Determine which model to evaluate
        model_to_eval = server_state.global_model
        if version == "best":
            if not os.path.exists(BEST_MODEL_PATH):
                raise HTTPException(status_code=404, detail="Best model not found on disk")
            # Load best model weights into a temporary model instance
            model_to_eval = build_model(
                server_state.input_dim,
                get_settings().model.hidden_layers_list,
                server_state.output_dim,
                get_settings().model.activations_list,
                get_settings().model.output_activation,
                get_settings().model.dropout_rate
            )
            model_to_eval.load_state_dict(torch.load(BEST_MODEL_PATH, map_location='cpu'))
        
        from sklearn.preprocessing import StandardScaler
        
        df = pd.read_csv(test_path)
        X_numpy = df.iloc[:, :-1].values
        
        # Normalize features to match client training
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_numpy)
        
        X = torch.tensor(X_scaled, dtype=torch.float32)
        
        labels = df.iloc[:, -1]
        if labels.dtype == object:
            encoder = LabelEncoder()
            y = encoder.fit_transform(labels)
        else:
            y = labels.values
        
        y_tensor = torch.tensor(y, dtype=torch.long)
        
        # Evaluate model
        model_to_eval.eval()
        criterion = torch.nn.CrossEntropyLoss()
        with torch.no_grad():
            outputs = model_to_eval(X)
            test_loss = criterion(outputs, y_tensor).item()
            probs = torch.softmax(outputs, dim=1).numpy()
            predictions = np.argmax(probs, axis=1)
        
        # Calculate metrics
        accuracy = accuracy_score(y, predictions)
        precision = precision_score(y, predictions, average='weighted', zero_division=0)
        recall = recall_score(y, predictions, average='weighted', zero_division=0)
        f1 = f1_score(y, predictions, average='weighted', zero_division=0)
        
        # ROC-AUC for binary classification
        roc_auc = None
        if len(np.unique(y)) == 2:
            try:
                roc_auc = roc_auc_score(y, probs[:, 1])
            except Exception:
                pass
        
        # Confusion matrix
        cm = confusion_matrix(y, predictions).tolist()
        
        # Classification report
        report = classification_report(y, predictions, output_dict=True, zero_division=0)
        
        eval_time = time.time() - start_time
        
        result = EvaluationResult(
            accuracy=accuracy,
            loss=test_loss,
            precision=precision,
            recall=recall,
            f1_score=f1,
            roc_auc=roc_auc,
            confusion_matrix=cm,
            classification_report=report,
            num_test_samples=len(y),
            evaluation_time=eval_time
        )
        
        # Cache for analysis dashboard
        server_state.last_evaluation = result.model_dump()
        
        # If this is a per-round evaluation, store it in history
        if round_num is not None:
            global_entry = result.model_dump()
            global_entry['round'] = round_num
            server_state.global_metrics_log.append(global_entry)
            print(f"[Server] Global metrics stored for round {round_num}")
        
        return result
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Evaluation failed: {str(e)}")


# ==============================================================================
# Administration & Backend API (For Dashboard)
# ==============================================================================

@app.get("/api/config", tags=["Admin"])
async def get_config():
    """Retrieve all configurable environment variables."""
    settings = get_settings()
    # Mask sensitive data if any (none currently)
    return {
        "training": settings.training.model_dump(),
        "model": settings.model.model_dump(),
        "aggregation": settings.aggregation.model_dump(),
        "server": settings.server.model_dump()
    }

@app.post("/api/config", tags=["Admin"])
async def update_config(updates: Dict[str, Any]):
    """Update .env file and reload settings."""
    env_path = os.path.join(ROOT_DIR, '.env')
    
    try:
        # Load current .env
        env_config = dotenv.dotenv_values(env_path)
        
        # Mapping frontend keys to ENV keys (usually prepending FL_)
        for key, value in updates.items():
            # If key doesn't start with FL_, we should probably handle it
            env_key = key if key.startswith("FL_") else f"FL_{key.upper()}"
            env_config[env_key] = str(value)
            os.environ[env_key] = str(value) # Update current process too
            
        # Write back to .env
        with open(env_path, 'w') as f:
            for k, v in env_config.items():
                f.write(f"{k}={v}\n")
        
        # Clear cache to reload settings
        clear_settings_cache()
        
        return {"message": "Configuration updated successfully. Some changes may require server restart."}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/experiment/run", tags=["Admin"])
async def run_experiment_task(background_tasks: BackgroundTasks):
    """Start an FL experiment as a background task."""
    try:
        from server.experiment_runner import run_federated_experiment
        settings = get_settings()
        
        print(f"[Server] Starting background experiment task...")
        # Start experiment in background so we don't block the API
        background_tasks.add_task(run_federated_experiment, settings)
        
        return {"message": "Experiment started in background. Monitor progress on the dashboard."}
    except Exception as e:
        print(f"[Server] Error starting experiment: {e}")
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/datasets", tags=["Admin"])
async def list_datasets():
    """List all CSV datasets in the client_datasets folder."""
    data_dir = os.path.join(ROOT_DIR, 'dataset', 'client_datasets')
    if not os.path.exists(data_dir):
        return []
    
    files = [f for f in os.listdir(data_dir) if f.endswith('.csv')]
    datasets = []
    
    for filename in files:
        path = os.path.join(data_dir, filename)
        df = pd.read_csv(path, nrows=5)
        datasets.append({
            "name": filename,
            "samples": len(pd.read_csv(path)),
            "features": df.shape[1] - 1,
            "columns": list(df.columns)
        })
    
    return datasets

@app.post("/api/datasets/upload", tags=["Admin"])
async def upload_dataset(file: UploadFile = File(...)):
    """Upload a new dataset CSV file."""
    if not file.filename.endswith('.csv'):
        raise HTTPException(status_code=400, detail="Only CSV files are allowed")
        
    data_dir = os.path.join(ROOT_DIR, 'dataset', 'client_datasets')
    os.makedirs(data_dir, exist_ok=True)
    
    save_path = os.path.join(data_dir, file.filename)
    
    try:
        with open(save_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        # Validate CSV structure
        df = pd.read_csv(save_path)
        return {
            "message": f"Dataset {file.filename} uploaded successfully",
            "info": {
                "samples": len(df),
                "features": df.shape[1] - 1
            }
        }
    except Exception as e:
        if os.path.exists(save_path):
            os.remove(save_path)
        raise HTTPException(status_code=500, detail=str(e))

# Static File Mounting (MUST BE LAST)
FRONTEND_DIR = os.path.join(BASE_DIR, 'frontend')
os.makedirs(FRONTEND_DIR, exist_ok=True)

app.mount("/dashboard", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")

@app.get("/dashboard", tags=["Admin"])
async def get_dashboard():
    """Redirect to the dashboard index."""
    return FileResponse(os.path.join(FRONTEND_DIR, "index.html"))


# ==============================================================================
# Aggregation Strategy Info
# ==============================================================================

@app.get("/strategies", tags=["Information"])
async def list_aggregation_strategies():
    """List all available aggregation strategies with descriptions."""
    return {
        "strategies": [
            {
                "name": "fedavg",
                "description": "Federated Averaging - Standard weighted averaging of model parameters",
                "reference": "McMahan et al., 2017"
            },
            {
                "name": "fedprox",
                "description": "FedProx - Adds proximal term to handle data heterogeneity",
                "reference": "Li et al., 2020",
                "parameters": {"mu": "Proximal coefficient (default: 0.01)"}
            },
            {
                "name": "median",
                "description": "Coordinate-wise Median - Byzantine-fault tolerant aggregation",
                "reference": "Yin et al., 2018"
            },
            {
                "name": "trimmed_mean",
                "description": "Trimmed Mean - Removes outliers before averaging",
                "reference": "Yin et al., 2018",
                "parameters": {"trim_ratio": "Fraction to trim from each end (default: 0.1)"}
            },
            {
                "name": "krum",
                "description": "Krum - Selects model closest to others, Byzantine-resilient",
                "reference": "Blanchard et al., 2017"
            }
        ]
    }


@app.get("/api/export/csv", tags=["Analytics"])
async def export_metrics_csv():
    """Export all metrics to a research-ready CSV format."""
    if not server_state.metrics_log and not server_state.global_metrics_log:
        raise HTTPException(status_code=404, detail="No data available to export")
    
    import csv
    output = io.StringIO()
    writer = csv.writer(output)
    
    # Header
    writer.writerow([
        "Timestamp", "Type", "ID/Round", "Round", "Accuracy", "Loss", 
        "Precision", "Recall", "F1-Score", "ROC-AUC", "Dataset Size"
    ])
    
    # Client Metrics
    for m in server_state.metrics_log:
        writer.writerow([
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"), # Placeholder or logged time if added
            "Client",
            m.get('client_id'),
            m.get('round'),
            f"{m.get('accuracy'):.4f}",
            f"{m.get('loss'):.4f}",
            f"{m.get('precision', 0):.4f}",
            f"{m.get('recall', 0):.4f}",
            f"{m.get('f1_score', 0):.4f}",
            f"{m.get('roc_auc', 0) or 0:.4f}",
            m.get('dataset_size', 'N/A')
        ])
        
    # Global Metrics
    for m in server_state.global_metrics_log:
        writer.writerow([
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "Global Aggregated",
            f"Round {m.get('round')}",
            m.get('round'),
            f"{m.get('accuracy'):.4f}",
            f"{m.get('loss'):.4f}",
            f"{m.get('precision', 0):.4f}",
            f"{m.get('recall', 0):.4f}",
            f"{m.get('f1_score', 0):.4f}",
            f"{m.get('roc_auc', 0) or 0:.4f}",
            m.get('num_test_samples', 'N/A')
        ])
        
    output.seek(0)
    return StreamingResponse(
        iter([output.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename=FL_Research_Report_{datetime.now().strftime('%Y%m%d_%H%M')}.csv"}
    )


@app.get("/api/analysis", tags=["Analytics"])
async def get_academic_analysis():
    """Provides detailed academic analysis of the FL system."""
    if not server_state.metrics_log:
        return {"message": "No metrics available for analysis"}
    
    # Group metrics by round
    round_analysis = {}
    for entry in server_state.metrics_log:
        r = entry['round']
        if r not in round_analysis:
            round_analysis[r] = []
        round_analysis[r].append(entry)
    
    # Prepare comparison data
    summary = []
    for r, metrics in sorted(round_analysis.items()):
        accs = [m['accuracy'] for m in metrics]
        losses = [m['loss'] for m in metrics]
        f1s = [m.get('f1_score', 0) for m in metrics if m.get('f1_score') is not None]
        
        summary.append({
            "round": r,
            "avg_accuracy": sum(accs) / len(accs),
            "max_accuracy": max(accs),
            "min_accuracy": min(accs),
            "accuracy_variance": pd.Series(accs).var() if len(accs) > 1 else 0,
            "avg_loss": sum(losses) / len(losses),
            "avg_f1": sum(f1s) / len(f1s) if f1s else 0,
            "participation": len(metrics)
        })
    
    # Calculate heterogeneity (Client spread)
    latest_round = max(round_analysis.keys()) if round_analysis else 0
    latest_metrics = round_analysis.get(latest_round, [])
    
    return {
        "summary": summary,
        "latest_round_analysis": {
            "round": latest_round,
            "clients": latest_metrics,
            "heterogeneity_score": float(pd.Series([m['accuracy'] for m in latest_metrics]).std()) if len(latest_metrics) > 1 else 0
        },
        "global_model_evaluation": server_state.last_evaluation,
        "model_architecture": server_state.get_model_info()
    }


# ==============================================================================
# Main Entry Point
# ==============================================================================

def main():
    """Run the FastAPI server."""
    print("=" * 60)
    print("FEDERATED LEARNING SERVER - FastAPI Edition")
    print("=" * 60)
    
    uvicorn.run(
        "server.fastapi_server:app",
        host="127.0.0.1",
        port=10000,
        reload=False,
        log_level="info"
    )


if __name__ == "__main__":
    main()
