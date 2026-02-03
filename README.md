# 🩺 Medical Federated Learning System v2.1
## Production-Ready FastAPI & PyTorch Implementation

A robust, production-grade Federated Learning (FL) system designed for privacy-preserving distributed training on medical data. This system leverages **FastAPI** for high-performance asynchronous communication and **PyTorch** for dynamic deep learning models.

![Status](https://img.shields.io/badge/Status-Production%20Ready-brightgreen)
![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-0.109%2B-teal)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-orange)
![License](https://img.shields.io/badge/License-MIT-green)

---

## 🌟 Key Features

### 🚀 Core Infrastructure
- **FastAPI Server**: Modern, async implementation with automatic Swagger UI (`/docs`).
- **Unified CLI**: Single entry point (`main.py`) for all operations (server, client, experiment).
- **In-Memory Operations**: Zero-disk I/O for model uploads/downloads using `io.BytesIO`, ensuring speed and reliability.
- **Docker Ready**: Full `Dockerfile` and `docker-compose.yml` for containerized deployment.

### 🧠 Advanced Model & Training
- **Dynamic Model Builder**: Configurable neural network architecture (Hidden layers, Activations, Dropout).
- **Stabilized Training**: Supports **Batch Normalization** and **Residual Connections** (ResNet-style) for deep networks.
- **Optimized Convergence**: SGD with Momentum and Feature Normalization (`StandardScaler`) standard.
- **Performance**: Capable of achieving **~99% ROI-AUC and Accuracy** on breast cancer diagnosis datasets.

### 🛡️ Aggregation Strategies (Pluggable)
The system supports multiple aggregation algorithms to handle heterogeneity and adversarial attacks:
1.  **FedAvg**: Standard weighted averaging (The baseline).
2.  **FedProx**: Handles non-IID data with a proximal regularization term.
3.  **Median**: Coordinate-wise median, robust to Byzantine (malicious) participants.
4.  **Trimmed Mean**: Robust against outliers by trimming extreme values.
5.  **Krum**: Selects the one honest model that is closest to the geometric center.

---

## 🚀 Quick Start

### 1. Installation
```powershell
# Create environment (Recommended)
conda create -n fl_system python=3.10
conda activate fl_system

# Install dependencies
pip install -r requirements.txt
```

### 2. Configuration (`.env`)
The system uses `pydantic-settings` to manage configuration via a `.env` file.
```ini
# Server Config
FL_SERVER_HOST=127.0.0.1
FL_SERVER_PORT=10000

# Training Config
FL_NUM_ROUNDS=10
FL_EPOCHS=10
FL_BATCH_SIZE=16
FL_LEARNING_RATE=0.01

# Model Config (Performance Critical)
FL_USE_BATCH_NORM=true
FL_USE_RESIDUAL=false
FL_HIDDEN_LAYERS=256,128,64,32
```

### 3. Running with One-Click Script
For Windows users, `run_local_demo.ps1` runs a full experiment automatically:
- Starts the server
- Runs 3 concurrent clients
- Aggregates weights
- Evaluates the final model

```powershell
.\run_local_demo.ps1
```

### 4. Manual Usage (Unified CLI)

**Start the Server:**
```powershell
python main.py server
```
*Docs available at: http://127.0.0.1:10000/docs*

**Run an Experiment:**
```powershell
# Run with 3 clients for 10 rounds
python main.py experiment --clients 3 --rounds 10
```

**Evaluate the Model:**
```powershell
python main.py evaluate
```

---

## 📁 Project Structure

```
paper 3/
├── main.py                     # 🚀 Unified Entry Point (CLI)
├── settings.py                 # ⚙️ Pydantic Configuration
├── run_local_demo.ps1          # ⚡ Automation Script
├── docker-compose.yml          # 🐳 Container Orchestration
│
├── server/
│   ├── fastapi_server.py       # core Server Logic
│   ├── aggregation_strategies.py # FedAvg, FedProx, etc.
│   ├── model_builder.py        # Dynamic PyTorch Model
│   └── schemas.py              # API Data Models
│
├── clients/
│   ├── client_base.py          # FL Client Logic (Training Loop)
│   └── fl_client.py            # Implementation
│
├── utils/
│   └── data_utils.py           # Data Loading & Normalization
│
└── docs/                       # Detailed Documentation
    ├── API.md
    ├── ARCHITECTURE.md
    └── USAGE.md
```

---

## 📊 Performance & Evaluation

The system automatically tracks metrics during training. After the experiment, use the `/evaluate` endpoint to get comprehensive results:

| Metric | Typical Performance |
|--------|---------------------|
| **Accuracy** | ~98.9% |
| **ROC-AUC** | ~0.999 |
| **Precision** | > 98% |

*(Results based on the WDBC dataset with 10 rounds of FedAvg)*

---

## 📚 Documentation
- [**API Reference**](docs/API.md): Detailed endpoint definitions.
- [**Architecture**](docs/ARCHITECTURE.md): System design and component interaction.
- [**Production Guide**](production_guide.md): Deployment instructions.

---

## 📝 References
- **FedAvg**: McMahan et al., "Communication-Efficient Learning of Deep Networks from Decentralized Data", AISTATS 2017.
- **FedProx**: Li et al., "Federated Optimization in Heterogeneous Networks", MLSys 2020.
- **Krum**: Blanchard et al., "Machine Learning with Adversaries: Byzantine Tolerant Gradient Descent", NIPS 2017.
