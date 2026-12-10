# DriftGuard — Self-Healing Real-Time MLOps Platform

**DriftGuard** is an end-to-end, production-style MLOps platform for **real-time digital payment fraud detection**. Beyond serving low-latency predictions, it continuously monitors live feature distributions for **data drift** (PSI & Kolmogorov-Smirnov tests), orchestrates a **5-stage Continuous Training (CT) pipeline**, gates new candidates via **Champion-Challenger evaluation**, and performs **zero-downtime hot-swaps and instant rollbacks** through a versioned model registry.

---

## Architecture

```mermaid
flowchart LR
    A[Live Payment Traffic] --> B[FastAPI Inference API]
    B --> C[DRY Feature Engineer]
    C --> D[Active Champion Model]
    D --> E[Risk Verdict + Explainability]
    D --> F[SQLite Telemetry Store]
    F --> G[PSI & KS Drift Detector]
    G -->|DRIFT_DETECTED & Auto-Heal| H[5-Stage CT Pipeline]
    H --> I[Data Validator]
    I --> J[Multi-Model Tournament]
    J --> K[Champion-Challenger Gate]
    K -->|Promoted| L[SQLite + Joblib Registry]
    L -->|Zero-Downtime Hot-Swap| D
```

---

## Key MLOps Capabilities

- **Zero Training-Serving Skew (DRY)**: A single `FeatureEngineer` transforms raw transaction payloads identically during training, validation, and live inference.
- **Data Quality Gate**: `DataValidator` enforces required schema columns, numeric validity (no NaN/Inf), domain bounds, and class-balance checks before training starts.
- **Statistical Drift Detection**: Pure-NumPy **Population Stability Index (PSI)** and **Two-Sample Kolmogorov-Smirnov (KS)** tests compare live inference windows against the active Champion's baseline profile.
- **Multi-Model Tournament & Champion-Challenger Gate**: Trains `LogisticRegression`, `RandomForest`, and `GradientBoosting` via pluggable `IModelTrainer` strategies, then compares the winner against the incumbent Champion on the same stratified holdout before promoting.
- **Self-Healing Auto-Retrain**: When enabled, severe distribution drift (`PSI >= 0.25`) automatically triggers retraining on replay-blended data and hot-swaps the newly promoted Champion into memory.
- **Versioned Model Registry & Instant Rollback**: Stores versioned artifacts (`v1`, `v2`, ...) with dataset hashes, metrics, and reference stats in SQLite + Joblib, supporting one-click rollback.
- **Offline-Ready Control Plane & Observability**: Self-contained dashboard (zero external CDN dependencies) plus Prometheus `/metrics` and OpenAPI `/docs`.

---

## SOLID & DRY Engineering Design

| Principle | Implementation in DriftGuard |
|---|---|
| **Single Responsibility (SRP)** | `DataValidator`, `FeatureEngineer`, `StatisticalDriftDetector`, `ModelEvaluator`, `PromotionGate`, and `SQLiteModelRegistry` each own one cohesive responsibility. |
| **Open/Closed (OCP)** | Add new ML algorithms by implementing `IModelTrainer` and registering in `TrainerFactory` without modifying pipeline orchestration. |
| **Liskov Substitution (LSP)** | Every `IModelTrainer` (`LogisticRegression`, `RandomForest`, `GradientBoosting`) is seamlessly interchangeable inside `PipelineService` and `InferenceService`. |
| **Interface Segregation (ISP)** | Focused ABC contracts in `src/driftguard/domain/interfaces.py` (`IDataValidator`, `IFeatureEngineer`, `IModelTrainer`, `IDriftDetector`, `IModelRegistry`, `IInferenceStore`). |
| **Dependency Inversion (DIP)** | Services depend on abstract interfaces wired through `ServiceContainer`, enabling isolated unit tests with temporary storage. |
| **Don't Repeat Yourself (DRY)** | Centralized `Settings` config, single `FeatureEngineer` for training + serving, and shared `SQLiteDatabase` connection/schema manager. |

---

## Quickstart (Local)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

PYTHONPATH=src uvicorn driftguard.api.app:app --host 0.0.0.0 --port 8000
```

Open **http://localhost:8000** for the live MLOps Control Plane, **http://localhost:8000/docs** for Swagger UI, and **http://localhost:8000/metrics** for Prometheus metrics.

Run automated tests:
```bash
PYTHONPATH=src pytest -v
```

---

## Live Demo Walkthrough (3 Minutes)

1. **Baseline Health**: Open the dashboard — Champion `v1` is active (`HEALTHY`, PSI `0.000`). Click **Normal Traffic (+25)** and inspect **Drift & Telemetry Monitor**; PSI remains `< 0.10`.
2. **Real-Time Inference & Explainability**: Use the presets (`Safe UPI Coffee`, `Suspicious Night Transfer`, `Velocity Attack Burst`) to see live probability gauge, verdict (`SAFE`/`REVIEW`/`FRAUD`), latency, and per-feature risk drivers.
3. **Simulate Concept/Data Drift**: Click **Inject Drift (+40)** to simulate a festive micro-structuring velocity attack shift. Watch the header pill turn **`DRIFT DETECTED`** (`PSI >= 0.25`) with feature-level alerts.
4. **Self-Healing Continuous Training**: Toggle **Auto-Heal** ON (or click **Trigger Retrain**) to execute the 5-stage CT pipeline, compare all 3 candidate models, promote `v2` through the Champion-Challenger gate, and hot-swap live serving.
5. **Instant Rollback**: Open **Model Registry & Rollback** and promote `v1` back to `CHAMPION` with zero downtime.

---

## API Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/api/v1/health` | Service health & active Champion info |
| `GET` | `/api/v1/overview` | Unified KPI, telemetry, and drift snapshot |
| `POST` | `/api/v1/predict` | Real-time fraud prediction + feature attributions |
| `POST` | `/api/v1/predict/batch` | Batch scoring (up to 100 transactions) |
| `GET` | `/api/v1/drift` | Current PSI & KS-test drift report |
| `POST` | `/api/v1/simulate` | Inject `baseline` or `drifted` traffic batch |
| `POST` | `/api/v1/auto-heal` | Enable or disable automated drift retraining |
| `POST` | `/api/v1/pipeline/retrain` | Trigger 5-stage Continuous Training pipeline |
| `GET` | `/api/v1/models` | List all registered model versions |
| `POST` | `/api/v1/models/{version}/promote` | Promote or roll back a model version |
| `GET` | `/metrics` | Prometheus-compatible plain-text metrics |

---

## Deploying to Production (Custom Domain)

### Docker
```bash
docker build -t driftguard .
docker run -p 8000:8000 driftguard
```

### Render (One-Click Blueprint + Custom Domain)
1. Push this repository to GitHub and connect it in Render as a **Blueprint** (`render.yaml`).
2. Render builds the `Dockerfile` and verifies `/api/v1/health`.
3. Under **Settings -> Custom Domains**, add your domain (e.g., `driftguard.yourdomain.com`) and point your DNS `CNAME` record to the Render service URL for automatic TLS.
