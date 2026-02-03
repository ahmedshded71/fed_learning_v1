# API Documentation 🔌

## Base URL
`http://127.0.0.1:10000`

## Interactive Documentation
- **Swagger UI**: `/docs`
- **ReDoc**: `/redoc`

---

## Endpoints

### 🩺 Health & Status

#### `GET /health`
Check if the server is running.
- **Response**: `200 OK` `{"status": "healthy"}`

#### `GET /stats`
Get comprehensive server statistics.
- **Response**: `200 OK`
```json
{
  "total_clients": 3,
  "current_round": 5,
  "model_info": { "total_parameters": 42000 }
}
```

### 👥 Client Management

#### `POST /register_client`
Register a client with the server.
- **Body**:
```json
{
  "client_id": "client_1",
  "dataset_size": 1000
}
```

### 🧠 Model Operations

#### `GET /get_model`
Download the global model state dictionary (PyTorch .pth file).
- **Response**: Binary file stream

#### `POST /upload_weights`
Upload trained weights after local training.
- **Body**: Multipart form data with file `file`

### 🔄 Aggregation

#### `POST /aggregate`
Trigger aggregation of uploaded weights.
- **Query Params**:
  - `strategy` (optional): `fedavg`, `fedprox`, `median`
  - `use_weights`: `true`/`false`
- **Response**:
```json
{
  "success": true,
  "strategy": "fedavg",
  "round_num": 2
}
```

### 📈 Metrics & Evaluation

#### `POST /upload_metrics`
Upload local training metrics.
- **Body**:
```json
{
  "client_id": "client_1",
  "round": 1,
  "accuracy": 0.85,
  "loss": 0.45
}
```

#### `GET /evaluate`
Run evaluation on the server's test dataset.
- **Response**:
```json
{
  "accuracy": 0.92,
  "f1_score": 0.91,
  "confusion_matrix": [[50, 2], [5, 43]]
}
```
