"""Phase 1: F1 car detection + tracking with a pretrained YOLO model.

Reads a video file / webcam / RTSP stream, runs YOLO + ByteTrack frame by
frame, draws boxes, persistent track IDs, motion trails and an FPS overlay,
and writes an annotated video.

Usage:
    python src/detect_track.py --source data/raw/clip.mp4
    python src/detect_track.py --source data/raw/clip.mp4 --show
    python src/detect_track.py --source 0                      # webcam
    python src/detect_track.py --source rtsp://host/stream
"""

import argparse
import time
from collections import defaultdict, deque
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

# COCO class ids: 2 = car, 7 = truck. F1 cars are sometimes labelled "truck"
# by the generic COCO model, so both are kept by default. Fine-tuning in
# Phase 2 replaces this with a single `f1_car` class.
DEFAULT_CLASSES = [2, 7]
TRAIL_LENGTH = 30


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="F1 car detection + tracking (Phase 1)")
    p.add_argument("--source", required=True, help="video path, webcam index, or stream URL")
    p.add_argument("--model", default="yolov8n.pt", help="YOLO weights (auto-downloaded if missing)")
    p.add_argument("--tracker", default="bytetrack.yaml", help="bytetrack.yaml or botsort.yaml")
    p.add_argument("--conf", type=float, default=0.25, help="confidence threshold")
    p.add_argument("--iou", type=float, default=0.5, help="NMS IoU threshold")
    p.add_argument("--imgsz", type=int, default=640, help="inference image size")
    p.add_argument("--classes", type=int, nargs="+", default=DEFAULT_CLASSES, help="COCO class ids to keep")
    p.add_argument("--device", default=None, help="e.g. 'cpu', '0' (first GPU); default = auto")
    p.add_argument("--output", default="outputs/annotated.mp4", help="annotated video path")
    p.add_argument("--show", action="store_true", help="show a live preview window (press q to quit)")
    p.add_argument("--max-frames", type=int, default=0, help="stop after N frames (0 = whole video)")
    return p.parse_args()


def open_source(source: str) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(int(source) if source.isdigit() else source)
    if not cap.isOpened():
        raise SystemExit(f"Could not open source: {source}")
    return cap


def color_for_id(track_id: int) -> tuple:
    """Stable, bright BGR color per track id."""
    rng = np.random.default_rng(track_id)
    return tuple(int(c) for c in rng.integers(64, 255, size=3))


def draw_detection(frame, box, track_id, conf, label):
    x1, y1, x2, y2 = box
    color = color_for_id(track_id)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    text = f"#{track_id} {label} {conf:.2f}"
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    cv2.rectangle(frame, (x1, y1 - th - 6), (x1 + tw + 4, y1), color, -1)
    cv2.putText(frame, text, (x1 + 2, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)


def draw_trail(frame, points, track_id):
    if len(points) < 2:
        return
    pts = np.array(points, dtype=np.int32).reshape(-1, 1, 2)
    cv2.polylines(frame, [pts], isClosed=False, color=color_for_id(track_id), thickness=2)


def main() -> None:
    args = parse_args()

    model = YOLO(args.model)
    cap = open_source(args.source)

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), src_fps, (width, height))

    trails = defaultdict(lambda: deque(maxlen=TRAIL_LENGTH))
    seen_ids = set()
    frame_count = 0
    smoothed_fps = 0.0
    t_start = time.perf_counter()

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            t0 = time.perf_counter()
            result = model.track(
                frame,
                persist=True,  # keep tracker state between frames
                tracker=args.tracker,
                conf=args.conf,
                iou=args.iou,
                imgsz=args.imgsz,
                classes=args.classes,
                device=args.device,
                verbose=False,
            )[0]
            infer_ms = (time.perf_counter() - t0) * 1000

            n_tracked = 0
            boxes = result.boxes
            # boxes.id is None until the tracker confirms at least one track
            if boxes is not None and boxes.id is not None:
                xyxy = boxes.xyxy.cpu().numpy().astype(int)
                ids = boxes.id.cpu().numpy().astype(int)
                confs = boxes.conf.cpu().numpy()
                clss = boxes.cls.cpu().numpy().astype(int)

                for box, tid, conf, cls in zip(xyxy, ids, confs, clss):
                    x1, y1, x2, y2 = box
                    trails[tid].append((int((x1 + x2) / 2), int((y1 + y2) / 2)))
                    draw_trail(frame, trails[tid], tid)
                    draw_detection(frame, box, int(tid), float(conf), result.names[int(cls)])
                    seen_ids.add(int(tid))
                    n_tracked += 1

            # Overlay: smoothed end-to-end FPS, inference latency, cars in frame
            loop_fps = 1000.0 / max(infer_ms, 1e-6)
            smoothed_fps = loop_fps if smoothed_fps == 0 else 0.9 * smoothed_fps + 0.1 * loop_fps
            hud = f"FPS {smoothed_fps:5.1f} | infer {infer_ms:5.1f} ms | cars {n_tracked} | unique {len(seen_ids)}"
            cv2.putText(frame, hud, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(frame, hud, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)

            writer.write(frame)
            frame_count += 1

            if args.show:
                cv2.imshow("F1 detection + tracking", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            if args.max_frames and frame_count >= args.max_frames:
                break
    finally:
        cap.release()
        writer.release()
        cv2.destroyAllWindows()

    elapsed = time.perf_counter() - t_start
    print(f"Frames processed : {frame_count}")
    print(f"Unique track IDs : {len(seen_ids)}")
    print(f"Average FPS      : {frame_count / max(elapsed, 1e-6):.1f}")
    print(f"Saved video      : {out_path}")


if __name__ == "__main__":
    main()
