"""Build a YOLO-format dataset from F1 video clips.

Steps
  1. sample frames from every clip in --clips (one frame every --every-sec seconds)
  2. split each clip *in time* into train / val / test (70/20/10 by default) with a
     small gap between segments, so near-identical neighbouring frames never end up
     in different splits (no leakage)
  3. optionally auto-label the frames with a pretrained COCO detector ("pseudo-labels"):
     keep COCO classes car/truck, write them as a single class `f1_car`
  4. write dataset/data.yaml, dataset/manifest.csv and dataset/stats.json

IMPORTANT: pseudo-labels are only as good as the labeler. Use them for the training
split, but correct the TEST labels by hand (CVAT, Label Studio, Roboflow or labelImg),
otherwise the evaluation just measures agreement with the labeler.

Usage
    python src/prepare_dataset.py --clips data/raw --out dataset
    python src/prepare_dataset.py --clips data/raw --out dataset --no-autolabel   # frames only
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path

import cv2

VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
SPLITS = ("train", "val", "test")


def assign_split(t: float, duration: float, ratios=(0.7, 0.2, 0.1), gap: float = 2.0):
    """Return 'train' | 'val' | 'test' for time t (s) in a clip, or None inside a gap."""
    b1 = duration * ratios[0]
    b2 = duration * (ratios[0] + ratios[1])
    half = gap / 2.0
    if t < b1 - half:
        return "train"
    if b1 + half <= t < b2 - half:
        return "val"
    if t >= b2 + half:
        return "test"
    return None


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--clips", default="data/raw", help="folder with video clips")
    p.add_argument("--out", default="dataset", help="output dataset folder")
    p.add_argument("--every-sec", type=float, default=0.5, help="sample one frame every N seconds")
    p.add_argument("--max-width", type=int, default=960, help="resize frames wider than this")
    p.add_argument("--split", type=float, nargs=3, default=(0.7, 0.2, 0.1), metavar=("TRAIN", "VAL", "TEST"))
    p.add_argument("--gap-sec", type=float, default=2.0, help="gap between segments (seconds)")
    p.add_argument("--no-autolabel", action="store_true", help="only extract frames (label them yourself)")
    p.add_argument("--labeler", default="yolov8s.pt", help="COCO detector used for pseudo-labels")
    p.add_argument("--label-conf", type=float, default=0.35)
    p.add_argument("--label-classes", type=int, nargs="+", default=[2, 7], help="COCO ids: 2=car 7=truck")
    p.add_argument("--min-area", type=float, default=0.0005, help="drop boxes smaller than this fraction of the image")
    p.add_argument("--device", default="cpu")
    p.add_argument("--preview", type=int, default=12, help="save N preview images with drawn labels")
    p.add_argument("--clean", action="store_true", help="delete the output folder first")
    return p.parse_args()


def main():
    args = parse_args()
    clips_dir, out = Path(args.clips), Path(args.out)
    clips = sorted(p for p in clips_dir.iterdir() if p.suffix.lower() in VIDEO_EXTS) if clips_dir.exists() else []
    if not clips:
        raise SystemExit(f"No video clips found in {clips_dir}. Put .mp4 files there first.")
    if abs(sum(args.split) - 1.0) > 1e-6:
        raise SystemExit("--split must sum to 1.0")
    if args.clean and out.exists():
        shutil.rmtree(out)
    for s in SPLITS:
        (out / "images" / s).mkdir(parents=True, exist_ok=True)
        (out / "labels" / s).mkdir(parents=True, exist_ok=True)

    labeler = None
    if not args.no_autolabel:
        from ultralytics import YOLO
        labeler = YOLO(args.labeler)

    rows, stats = [], {s: {"images": 0, "boxes": 0} for s in SPLITS}
    previews = 0
    for clip in clips:
        cap = cv2.VideoCapture(str(clip))
        if not cap.isOpened():
            print(f"skip (cannot open): {clip}")
            continue
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = n_frames / fps
        step = max(1, round(args.every_sec * fps))
        print(f"{clip.name}: {duration:.1f}s, {fps:.1f} fps, sampling every {step} frames")

        idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % step == 0:
                t = idx / fps
                split = assign_split(t, duration, tuple(args.split), args.gap_sec)
                if split:
                    h, w = frame.shape[:2]
                    if w > args.max_width:
                        frame = cv2.resize(frame, (args.max_width, int(h * args.max_width / w)))
                        h, w = frame.shape[:2]
                    name = f"{clip.stem}_{idx:06d}"
                    img_path = out / "images" / split / f"{name}.jpg"
                    cv2.imwrite(str(img_path), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])

                    n_boxes = 0
                    if labeler is not None:
                        res = labeler.predict(frame, conf=args.label_conf, classes=args.label_classes,
                                              device=args.device, verbose=False)[0]
                        lines, kept = [], []
                        for (x1, y1, x2, y2) in res.boxes.xyxy.cpu().numpy():
                            bw, bh = (x2 - x1) / w, (y2 - y1) / h
                            if bw * bh < args.min_area:
                                continue
                            lines.append(f"0 {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {bw:.6f} {bh:.6f}")
                            kept.append((int(x1), int(y1), int(x2), int(y2)))
                        (out / "labels" / split / f"{name}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
                        n_boxes = len(lines)
                        if previews < args.preview and kept:
                            vis = frame.copy()
                            for (a, b, c, d) in kept:
                                cv2.rectangle(vis, (a, b), (c, d), (0, 255, 0), 2)
                            (out / "preview").mkdir(exist_ok=True)
                            cv2.imwrite(str(out / "preview" / f"{name}.jpg"), vis)
                            previews += 1

                    stats[split]["images"] += 1
                    stats[split]["boxes"] += n_boxes
                    rows.append([split, img_path.name, clip.name, f"{t:.2f}", n_boxes])
            idx += 1
        cap.release()

    with open(out / "manifest.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["split", "image", "clip", "t_sec", "n_boxes"])
        wr.writerows(rows)

    (out / "data.yaml").write_text(
        f"path: {out.resolve().as_posix()}\n"
        "train: images/train\nval: images/val\ntest: images/test\n"
        "names:\n  0: f1_car\n"
    )
    summary = {"clips": len(clips), "labels": "none (frames only)" if labeler is None else f"pseudo-labels from {args.labeler}",
               "split_ratio": list(args.split), "splits": stats,
               "total_images": sum(v["images"] for v in stats.values()),
               "total_boxes": sum(v["boxes"] for v in stats.values())}
    (out / "stats.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    if labeler is not None:
        print("\nNext: look at dataset/preview/*.jpg, and correct the TEST labels by hand "
              "(see README, step 3) so the evaluation is honest.")


if __name__ == "__main__":
    main()
