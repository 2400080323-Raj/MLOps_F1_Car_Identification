"""Fine-tune YOLO on the F1 dataset, evaluate against the baseline, log everything to MLflow.

What this script does
  1. evaluates the COCO-pretrained BASELINE on the test split (cars+trucks mapped to f1_car)
  2. fine-tunes YOLO on the training split (CPU is fine: yolov8n, small images)
  3. evaluates the FINE-TUNED model on the same test split with the same evaluator
  4. logs parameters, per-epoch metrics, final metrics, weights and plots to MLflow
  5. registers the model in the MLflow Model Registry and copies it to weights/best.pt
  6. writes outputs/metrics.json (tracked by DVC) and prints a table for the report

Usage (CPU laptop):
    python src/train.py --data dataset/data.yaml --epochs 10 --imgsz 416 --batch 8
View results:
    mlflow ui --backend-store-uri sqlite:///mlflow.db        ->  http://127.0.0.1:5000
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import mlflow
import yaml

from eval_utils import evaluate_model

TRACKING_URI = "sqlite:///mlflow.db"
REGISTERED_MODEL = "f1-team-detector"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="data/raw/F1.v1i.yolov8/data.yaml")
    p.add_argument("--model", default="yolov8n.pt", help="starting weights for fine-tuning")
    p.add_argument("--baseline", default="yolov8n.pt", help="weights evaluated as the baseline")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--imgsz", type=int, default=416)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--lr0", type=float, default=0.005)
    p.add_argument("--device", default="cpu")
    p.add_argument("--workers", type=int, default=0, help="0 is safest on Windows")
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--experiment", default="f1-video-analytics")
    p.add_argument("--run-name", default="")
    p.add_argument("--op-conf", type=float, default=0.25, help="confidence used for precision/recall")
    p.add_argument("--eval-max-images", type=int, default=0, help="limit test images (0 = all)")
    p.add_argument("--baseline-classes", type=int, nargs="+", default=[2, 7], help="COCO car/truck ids")
    p.add_argument("--out-weights", default="weights/best.pt")
    p.add_argument("--metrics-out", default="outputs/metrics.json")
    return p.parse_args()


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return "unknown"


def runtime_data_yaml(data_yaml: str) -> tuple[str, Path]:
    """Return a data yaml whose `path` points at the dataset folder as it is right now."""
    src = Path(data_yaml).resolve()
    cfg = yaml.safe_load(src.read_text())
    cfg["path"] = src.parent.as_posix()
    dst = Path("runs") / "data.runtime.yaml"   # outside the dataset folder so DVC never sees it change
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return str(dst.resolve()), src.parent


def dataset_fingerprint(ds_dir: Path) -> str:
    """Generate a fingerprint for the complete train/valid/test dataset."""
    h = hashlib.md5()

    for split in ("train", "valid", "test"):
        for folder in ("images", "labels"):
            directory = ds_dir / split / folder

            if not directory.exists():
                continue

            for p in sorted(directory.rglob("*")):
                if p.is_file():
                    h.update(str(p.relative_to(ds_dir)).encode())
                    h.update(p.read_bytes())

    return h.hexdigest()[:12]

def main():
    args = parse_args()
    # we log to MLflow ourselves; switch off Ultralytics' own MLflow hook to avoid duplicate runs
    from ultralytics import YOLO, settings
    settings.update({"mlflow": False})

    data_yaml, ds_dir = runtime_data_yaml(args.data)
    test_images = ds_dir / "test" / "images"
    test_labels = ds_dir / "test" / "labels"
    for d in (test_images, test_labels):
        if not d.exists() or not any(d.iterdir()):
            raise SystemExit(f"Missing/empty {d}. Run prepare_dataset.py and label the test split first.")

    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(args.experiment)
    run_name = args.run_name or f"{Path(args.model).stem}-e{args.epochs}-img{args.imgsz}"

    with mlflow.start_run(run_name=run_name) as run:
        stats_file = ds_dir / "stats.json"
        mlflow.log_params({
            "model": args.model, "baseline": args.baseline, "epochs": args.epochs, "imgsz": args.imgsz,
            "batch": args.batch, "lr0": args.lr0, "device": args.device, "patience": args.patience,
            "op_conf": args.op_conf, "dataset_fingerprint": dataset_fingerprint(ds_dir),
        })
        mlflow.set_tags({"git_commit": git_commit(), "task": "f1-team-detection"})
        if stats_file.exists():
            stats = json.loads(stats_file.read_text())
            mlflow.log_params({"n_train_images": stats["splits"]["train"]["images"],
                               "n_val_images": stats["splits"]["val"]["images"],
                               "n_test_images": stats["splits"]["test"]["images"],
                               "n_boxes_total": stats["total_boxes"], "label_source": stats["labels"]})
            mlflow.log_artifact(str(stats_file), "dataset")
        mlflow.log_artifact(args.data, "dataset")

        # Training and evaluation use the same three-class F1 dataset.
        print("\n[1/2] Preparing three-class F1 model ...")

        # 2) fine-tune --------------------------------------------------------
        print("\n[1/2] Fine-tuning ...")
        model = YOLO(args.model)
        project = Path("runs").resolve()
        model.train(data=data_yaml, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch, lr0=args.lr0,
                    device=args.device, workers=args.workers, patience=args.patience, project=str(project),
                    name=run_name, exist_ok=True, plots=True, verbose=True)
        run_dir = project / run_name
        best = run_dir / "weights" / "best.pt"
        if not best.exists():
            raise SystemExit(f"Training finished but {best} not found")

        results_csv = run_dir / "results.csv"
        if results_csv.exists():
            with open(results_csv, newline="") as f:
                for step, row in enumerate(csv.DictReader(f)):
                    for k, v in row.items():
                        k = k.strip()
                        try:
                            mlflow.log_metric(k.replace("(", "_").replace(")", "").replace("/", "_"), float(v), step=step)
                        except (TypeError, ValueError):
                            pass

        # 3) fine-tuned model on the same test set ----------------------------
        print("\n[2/2] Evaluating fine-tuned model on the test split ...")
        ft = evaluate_model(str(best), str(test_images), str(test_labels), classes=None, imgsz=args.imgsz,
                            device=args.device, op_conf=args.op_conf, max_images=args.eval_max_images)
        mlflow.log_metrics({f"finetuned_{k}": v for k, v in ft.items() if isinstance(v, float)})

        # artifacts + registry ------------------------------------------------
        mlflow.log_artifact(str(best), "weights")
        for name in ("results.csv", "results.png", "confusion_matrix.png", "PR_curve.png", "args.yaml"):
            if (run_dir / name).exists():
                mlflow.log_artifact(str(run_dir / name), "training")
        try:
            mv = mlflow.register_model(f"runs:/{run.info.run_id}/weights/best.pt", REGISTERED_MODEL)
            print(f"Registered model '{REGISTERED_MODEL}' version {mv.version}")
            mlflow.set_tag("registered_version", str(mv.version))
        except Exception as e:  # registry is a nice-to-have; never lose a finished training run
            print(f"WARNING: model registry step failed ({e}); the run itself is logged.")

        out_w = Path(args.out_weights)
        out_w.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best, out_w)

        metrics = {
            "finetuned": ft,
            "run_id": run.info.run_id,
            "n_test_images": ft["n_images"],
            "n_test_boxes": ft["n_gt_boxes"]
        }
        Path(args.metrics_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.metrics_out).write_text(json.dumps(metrics, indent=2))
        mlflow.log_artifact(args.metrics_out, "results")

    # summary table for the report -------------------------------------------
        print("\n" + "=" * 55)
    print("F1 TEAM DETECTION RESULTS")
    print("=" * 55)
    print(f"Precision:          {ft['precision']:.3f}")
    print(f"Recall:             {ft['recall']:.3f}")
    print(f"mAP@0.5:            {ft['mAP50']:.3f}")
    print(f"mAP@0.5:0.95:       {ft['mAP50_95']:.3f}")
    print(f"Latency (ms/frame): {ft['latency_ms']:.1f}")
    print(f"FPS:                {ft['fps']:.1f}")
    print("=" * 55)
    print(f"Test images: {ft['n_images']}")
    print(f"Test boxes:  {ft['n_gt_boxes']}")
    print(f"Weights:     {out_w}")
    print(f"Metrics:     {args.metrics_out}")
    print("MLflow UI: mlflow ui --backend-store-uri sqlite:///mlflow.db")


if __name__ == "__main__":
    main()
