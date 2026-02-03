# User Guide 📖

## Command Line Interface (CLI)

The `main.py` script is the single entry point for all operations.

### 1. Server Mode
Starts the central aggregation server.
```powershell
python main.py server --host 0.0.0.0 --port 10000
```
**Flags:**
- `--host`: Bind address (default: 127.0.0.1)
- `--port`: Port number (default: 10000)
- `--debug`: Enable hot-reload

### 2. Experiment Mode
Runs an automated simulation (Server + N Clients).
```powershell
python main.py experiment --clients 3 --rounds 10 --strategy fedprox
```
**Flags:**
- `--clients`: Number of participating clients.
- `--rounds`: Number of FL rounds.
- `--strategy`: Aggregation strategy (`fedavg`, `fedprox`, `median`, `krum`).

### 3. Client Mode
Runs a single client instance manually.
```powershell
python main.py client --id client_1
```
**Flags:**
- `--id`: Unique client ID (must match a dataset file in `dataset/client_datasets/`).

### 4. Evaluation Mode
Evaluates the current global model state.
```powershell
python main.py evaluate
```
Outputs standard classification metrics.

### 5. Configuration Mode
Displays the currently loaded configuration.
```powershell
python main.py config
```

---

## Configuration (`.env`)

Modify `.env` to change system behavior without code changes.

### Essential Settings
- `FL_NUM_ROUNDS`: Total rounds (e.g., 50).
- `FL_LEARNING_RATE`: Local optimizer LR (e.g., 0.01).
- `FL_AGGREGATION_STRATEGY`: Algorithm selection.

### Aggregation Parameters
- For **FedProx**: Set `FL_FEDPROX_MU` (e.g., 0.01).
- For **Trimmed Mean**: Set `FL_TRIM_RATIO` (e.g., 0.1 for 10% trim).

### Model Architecture
- `FL_HIDDEN_LAYERS`: Comma-separated sizes (e.g., "256,128,64").
- `FL_DROPOUT_RATE`: Regularization strength.
- `FL_USE_BATCH_NORM`: `true` or `false`.
