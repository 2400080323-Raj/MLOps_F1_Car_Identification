# F1 Video Analytics with MLOps

A computer-vision pipeline for detecting and tracking Formula 1 cars in race footage. The project combines model training, experiment tracking, model serving, containerization, and monitoring.

## Project pipeline

Video or image input → OpenCV → YOLOv8 detection → ByteTrack tracking → annotated output and analytics.

MLOps components:
- DVC for dataset versioning
- MLflow for experiment tracking and model registration
- FastAPI for model inference endpoints
- Streamlit for an interactive video-analysis interface
- Docker Compose for local service orchestration
- Kubernetes manifests for deployment and horizontal pod autoscaling
- Prometheus and Grafana for metrics and monitoring

## Dataset

The fine-tuned model uses the **Formula One Car Detection** dataset from Roboflow Universe.

- Classes: Ferrari, McLaren, Mercedes, Redbull
- Dataset split: 2,219 training images, 633 validation images, 317 test images
- Total: 3,169 images
- License: CC BY 4.0 (credit the dataset source when redistributing or presenting derived work)

The dataset files are versioned with DVC. The repository contains the DVC pointer at `data/raw/F1_new_check.dvc`, not the full image dataset.

### Getting the dataset

The original DVC remote used during development is a local OneDrive directory and is not accessible to other users. To reproduce training, configure a shared DVC remote and upload the dataset from the original machine, or obtain the dataset directly from its Roboflow source and place the exported folder at:

```
data/raw/F1_new_check/
  data.yaml
  train/
  valid/
  test/
```

Check the dataset YAML paths before training. They should resolve to the train, validation, and test image directories.

## Model and evaluation

The committed trained weights are:

```
weights/f1-four-team-best.pt
```

Reported test-set metrics from the training run:

| Metric | Result |
|---|---:|
| Precision | 0.8658 |
| Recall | 0.9349 |
| mAP@0.50 | 0.9411 |
| mAP@0.50:0.95 | 0.6946 |

These metrics describe object detection on the held-out dataset. Video throughput depends on the input video, image size, tracking overhead, and hardware.

## Setup (Windows PowerShell)

Use Python 3.10 or 3.11 where possible, then create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run the Streamlit interface

From the repository root:

```powershell
streamlit run app.py
```

The app loads `weights/f1-four-team-best.pt` by default. You can upload a race video, configure confidence and image size, and run detection and tracking.

## Run video detection and tracking from the command line

```powershell
python src/detect_track.py --source path\to\race_video.mp4 --max-frames 300
```

Use `--max-frames 0` or omit the limit as supported by the script to process a longer clip. Check `python src/detect_track.py --help` for the available options.

## Train and evaluate

After placing the dataset in `data/raw/F1_new_check/`:

```powershell
python src/train.py --data data/raw/F1_new_check/data.yaml --epochs 10 --imgsz 416 --batch 8 --device cpu
```

The training script logs parameters, training metrics, evaluation metrics, model artifacts, and the model registry entry to MLflow. It writes the selected weights and evaluation output to the configured output paths.

To open the MLflow UI:

```powershell
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Then visit http://127.0.0.1:5000.

## API service

Run the FastAPI service:

```powershell
uvicorn src.serve:app --host 127.0.0.1 --port 8000
```

Common endpoints:
- `GET /health` for service and model status
- `GET /metrics` for Prometheus metrics
- `POST /predict` for image inference

Open http://127.0.0.1:8000/docs for interactive API documentation.

## Docker Compose and monitoring

With Docker Desktop running:

```powershell
docker compose up --build
```

Services and local endpoints:
- API: http://localhost:8000
- Prometheus: http://localhost:9090
- Grafana: http://localhost:3000

Check container status with `docker compose ps`. Prometheus should show the application target as UP, and Grafana includes the provisioned F1 analytics dashboard.

## Kubernetes

The manifests are in `k8s/`. With Docker and Minikube installed:

```powershell
minikube start --driver=docker
minikube addons enable metrics-server
kubectl apply -f k8s/
kubectl get pods,svc,hpa
```

If the deployment expects a locally built image, build it first and load it into Minikube according to the image name in the Kubernetes manifest.

## Repository layout

- `app.py`: Streamlit frontend
- `src/detect_track.py`: video detection and tracking
- `src/train.py`: YOLO training, evaluation, and MLflow logging
- `src/eval_utils.py`: detection metric evaluation
- `src/serve.py`: FastAPI inference service
- `weights/`: trained model weights
- `dvc.yaml`, `*.dvc`: DVC pipeline and data-version pointers
- `docker-compose.yml`, `Dockerfile`: container setup
- `k8s/`: Kubernetes resources
- `prometheus/`, `grafana/`: monitoring configuration

## Important reproducibility details

- The full dataset is not stored in Git. Restore it through DVC or the dataset provider.
- The original DVC remote is local-only. Configure a shared remote before expecting another machine to run `dvc pull`.
- MLflow's local database and run artifacts are excluded from Git. Re-run training or configure a shared MLflow tracking server to reproduce experiment tracking.
- Race footage may be subject to broadcast or third-party usage restrictions. Use footage you have permission to process and share.
