# System Architecture 🏗️

## Overview
The Federated Learning system follows a client-server architecture using **HTTP/REST** for communication.

```mermaid
graph TD
    Server[FastAPI Server]
    Client1[FL Client 1]
    Client2[FL Client 2]
    Client3[FL Client 3]
    DB[(File System & Logs)]
    
    Client1 <-->|HTTP| Server
    Client2 <-->|HTTP| Server
    Client3 <-->|HTTP| Server
    Server --> DB
```

## Components

### 1. FastAPI Server (`server/fastapi_server.py`)
- **Role**: Center coordinator.
- **Responsibilities**:
  - Maintains global model.
  - Receives client weights.
  - Aggregates weights using strategy pattern.
  - Serves API docs and metrics.
- **Tech Stack**: FastAPI, Uvicorn, Pydantic.

### 2. Aggregation Module (`server/aggregation_strategies.py`)
- **Pattern**: Strategy Pattern.
- **Strategies**:
  - `FedAvg`: Weighted mean.
  - `FedProx`: Heterogeneity aware.
  - `Median`: Robust statistics.
  - `Trimmed Mean`: Anti-outlier.
  - `Krum`: Euclidean distance based selection.

### 3. Clients (`clients/fl_client.py`)
- **Role**: Data owners / Edge devices.
- **Responsibilities**:
  - Store local privacy-sensitive data.
  - Train local model (SGD).
  - Compute performance metrics.
  - Upload updates to server.

### 4. Configuration (`settings.py`)
- **Role**: Single source of truth.
- **Implementation**: `pydantic-settings`.
- **Sources**: Environment variables (`.env`) > Defaults.

## Data Flow (Round)

1. **Initialization**: Server initializes global model weights.
2. **Distribution**: Clients poll `/get_model` to download latest weights.
3. **Training**: Clients train locally for $E$ epochs using local data.
4. **Upload**: Clients upload weights to `/upload_weights` and metrics to `/upload_metrics`.
5. **Aggregation**: Server triggers aggregation when enough clients have uploaded.
6. **Update**: Global model is updated with aggregated weights.
7. **loop**: Repeat for $R$ rounds.
