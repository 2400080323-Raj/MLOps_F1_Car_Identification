# F1 Real-Time Video Analytics with MLOps

```
F1 video -> OpenCV -> YOLO (detect) -> ByteTrack (track) -> analytics
   DVC (data)  ·  MLflow (experiments, registry)  ·  Docker  ·  Kubernetes  ·  Prometheus + Grafana
```

Runs on a CPU-only laptop (e.g. Intel Iris Xe). Commands are for PowerShell/bash; where they differ it says so.

## Files
| Path | What it is |
|---|---|
| `src/detect_track.py` | Phase 1: detect + track on a video, writes annotated video |
| `src/prepare_dataset.py` | frames from clips -> YOLO dataset (time-based train/val/test split, optional auto-labels) |
| `src/eval_utils.py` | precision / recall / mAP evaluator (same code for baseline and fine-tuned) |
| `src/train.py` | baseline eval -> fine-tune -> fine-tuned eval, all logged to MLflow, model registered |
| `src/serve.py` | FastAPI service with Prometheus metrics and a background stream worker |
| `Dockerfile`, `docker-compose.yml` | app + Prometheus + Grafana (dashboard provisioned) |
| `k8s/` | ConfigMap, Deployment, Service, HPA |
| `dvc.yaml`, `params.yaml` | training stage + hyper-parameters |
| `tests/` | unit tests for the evaluator and the split logic |

## Step 0 - setup (once)
```bash
python -m venv .venv
.venv\Scripts\activate            # Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
git init                          # needed for DVC and for MLflow's git_commit tag
```

## Step 1 - get clips
Create `data/raw/` (`mkdir data\raw`) and put 3-5 clips (30-90 s each, ideally onboard or a steady camera) in it.
Copy one short clip to `data/sample/demo.mp4` (the Docker/Kubernetes service plays it in a loop).
Use footage for educational purposes only and do not publish it.

## Step 2 - Phase 1 check (screenshot: annotated frame + terminal summary)
```bash
python src/detect_track.py --source data/raw/<clip>.mp4 --max-frames 300
```

## Step 3 - build the dataset
```bash
python src/prepare_dataset.py --clips data/raw --out dataset --clean
```
- Frames are sampled every 0.5 s and split **in time** per clip: first 70 % train, next 20 % val, last 10 % test (with a 2 s gap), so almost-identical neighbouring frames never leak across splits.
- Labels are **pseudo-labels** from a pretrained COCO model (car/truck -> `f1_car`). Look at `dataset/preview/*.jpg` to check them.
- **Fix the test labels by hand.** If the test labels come from a COCO model and you then score a COCO model against them, the result just measures agreement with itself. Open `dataset/images/test` + `dataset/labels/test` in CVAT, Label Studio, Roboflow or labelImg (YOLO format, one class `f1_car`), correct or add boxes, and save back into `dataset/labels/test`. A test split of 30-50 images takes ~20-30 min. State this in the report: *train labels auto-generated and reviewed, test labels manually corrected*.
- `dataset/stats.json` has the numbers for the report (clips, images per split, boxes).
- Prefer a public F1 car dataset in YOLO format? Put its images/labels into `dataset/images|labels/{train,val,test}` and use the same `dataset/data.yaml`.

## Step 4 - version data with DVC (screenshot: `dvc push` output)
```bash
dvc init
dvc remote add -d storage ../dvc-storage        # any local folder works as a remote
dvc add data/raw dataset
git add data/raw.dvc dataset.dvc .gitignore .dvc dvc.yaml params.yaml src README.md
git commit -m "dataset v1"
dvc push
```
If you later change labels: `dvc add dataset`, commit the changed `dataset.dvc` -> that is dataset v2.

## Step 5 - train + evaluate + log to MLflow (screenshots: terminal table, MLflow UI)
Smoke test first (a few minutes):
```bash
python src/train.py --epochs 2 --eval-max-images 10 --run-name smoke
```
Real run (roughly 15-40 min on a laptop CPU, depends on image count):
```bash
python src/train.py --epochs 10 --imgsz 416 --batch 8
mlflow ui --backend-store-uri sqlite:///mlflow.db        # http://127.0.0.1:5000
```
At the end it prints the baseline-vs-fine-tuned table (precision, recall, mAP, latency, FPS) -> copy into Table 2 of the report. `outputs/metrics.json` has the same numbers; `weights/best.pt` is the model the service will load.
If the numbers look odd, first check the test labels (step 3). If training is too slow: `--epochs 5 --imgsz 320`.

## Step 6 - Docker + monitoring (screenshots: containers running, Grafana dashboard)
Docker Desktop must be running.
```bash
docker compose up --build
```
- app: http://localhost:8000/health , http://localhost:8000/metrics , http://localhost:8000/latest.jpg
- Prometheus: http://localhost:9090 (Status -> Targets should show `f1-analytics` UP)
- Grafana: http://localhost:3000 -> Dashboards -> "F1 Video Analytics" (let it run 2-3 minutes first)
- Try the API: `curl -F "file=@dataset/images/test/<some>.jpg" http://localhost:8000/predict`
Screenshot `docker compose ps` too.

## Step 7 - Kubernetes (screenshot: `kubectl get pods,svc,hpa`)
```bash
minikube start --driver=docker
minikube addons enable metrics-server
minikube image load f1-analytics:latest         # image built by step 6
kubectl apply -f k8s/
kubectl get pods,svc,hpa
minikube service f1-analytics --url             # open <url>/health
```
Optional (shows autoscaling): watch `kubectl get hpa -w`; the stream worker keeps the CPU busy, so replicas may rise toward 3 (limited by your laptop).
Alternative to minikube: kind (`kind load docker-image f1-analytics:latest`).

## Step 8 - fill the report
Highlighted yellow items in the Word file: dataset counts (`dataset/stats.json`), results table (`outputs/metrics.json`), screenshots from steps 2-7, hardware (your CPU).

## Tests
`python -m pytest -q tests` (the evaluator is plain numpy; no GPU or model needed).

## Troubleshooting
- **Docker build fails with "weights"/"data/sample" not found:** the folders must exist (`mkdir weights data\sample`); they are in this repo with `.gitkeep`.
- **`dvc add` complains a path is git-ignored:** the `.gitignore` here deliberately does not ignore `data/raw`, `dataset` or `weights`; DVC adds its own ignore entries.
- **Container says best.pt not found:** it falls back to `yolov8n.pt`; run step 5 first so `weights/best.pt` exists, then rebuild.
- **Windows data-loader errors during training:** keep `--workers 0` (default).
- **Out of memory:** `--batch 4` and/or `--imgsz 320`.
- **MLflow registry warning:** the run is still logged; the model is also in `weights/best.pt`.
- **Grafana empty:** wait for Prometheus to scrape (Status -> Targets), check the time range (last 15 min).
