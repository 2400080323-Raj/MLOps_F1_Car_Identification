
"""Class-aware detection metrics for multi-class YOLO datasets."""

from pathlib import Path

import numpy as np

IOU_THRESHOLDS = np.arange(0.5, 0.96, 0.05)
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def iou_matrix(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float64)

    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])

    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter

    return inter / np.maximum(union, 1e-9)


def match_image(pred_boxes, pred_conf, pred_cls, gt_boxes, gt_cls, iou_thr):
    order = np.argsort(-pred_conf)
    tp = np.zeros(len(pred_boxes), dtype=bool)

    if len(pred_boxes) == 0 or len(gt_boxes) == 0:
        return tp

    ious = iou_matrix(pred_boxes, gt_boxes)
    used = np.zeros(len(gt_boxes), dtype=bool)

    for i in order:
        candidates = np.where(
            (~used) &
            (ious[i] >= iou_thr) &
            (gt_cls == pred_cls[i])
        )[0]

        if len(candidates):
            j = candidates[np.argmax(ious[i, candidates])]
            used[j] = True
            tp[i] = True

    return tp


def average_precision(conf, tp, n_gt):
    if n_gt == 0:
        return float("nan")
    if len(conf) == 0:
        return 0.0

    order = np.argsort(-conf)
    tp_sorted = tp[order].astype(np.float64)
    fp_sorted = 1.0 - tp_sorted

    tp_cum = np.cumsum(tp_sorted)
    fp_cum = np.cumsum(fp_sorted)

    recall = tp_cum / n_gt
    precision = tp_cum / np.maximum(tp_cum + fp_cum, 1e-9)

    for i in range(len(precision) - 2, -1, -1):
        precision[i] = max(precision[i], precision[i + 1])

    rec_pts = np.linspace(0, 1, 101)
    idx = np.searchsorted(recall, rec_pts, side="left")

    q = np.zeros_like(rec_pts)
    valid = idx < len(precision)
    q[valid] = precision[idx[valid]]

    return float(q.mean())



def compute_metrics(preds, gts, op_conf=0.25, class_names=None):
    # Backward-compatible single-class and multi-class evaluation.
    normalized_preds = []
    normalized_gts = []

    for pred in preds:
        if len(pred) == 2:
            boxes, conf = pred
            cls = np.zeros(len(conf), dtype=int)
        else:
            boxes, conf, cls = pred

        normalized_preds.append((boxes, conf, cls))

    for gt in gts:
        if isinstance(gt, tuple):
            boxes, cls = gt
        else:
            boxes = gt
            cls = np.zeros(len(boxes), dtype=int)

        normalized_gts.append((boxes, cls))

    classes = sorted({
        int(c)
        for _, _, pc in normalized_preds for c in pc
    } | {
        int(c)
        for _, gc in normalized_gts for c in gc
    })

    if not classes:
        classes = [0]

    results = {}
    class_aps = []

    for cls in classes:
        aps = []
        n_gt = sum(
            int(np.sum(gc == cls))
            for _, gc in normalized_gts
        )

        for threshold in IOU_THRESHOLDS:
            all_conf, all_tp = [], []

            for (pb, pc, pcl), (gb, gcl) in zip(
                normalized_preds, normalized_gts
            ):
                pm = pcl == cls
                gm = gcl == cls

                pboxes, pconf = pb[pm], pc[pm]
                gboxes, gclasses = gb[gm], gcl[gm]

                all_conf.append(pconf)
                all_tp.append(
                    match_image(
                        pboxes,
                        pconf,
                        np.full(len(pconf), cls),
                        gboxes,
                        gclasses,
                        threshold
                    )
                )

            conf = np.concatenate(all_conf) if all_conf else np.zeros(0)
            tp = np.concatenate(all_tp) if all_tp else np.zeros(0, dtype=bool)

            aps.append(average_precision(conf, tp, n_gt))

        name = (
            class_names.get(cls, str(cls))
            if class_names else str(cls)
        )

        results[f"{name}_AP50"] = aps[0]
        results[f"{name}_AP50_95"] = float(np.nanmean(aps))
        class_aps.append(aps)

    # Overall precision and recall at IoU 0.5.
    tp_total = fp_total = gt_total = 0

    for (pb, pc, pcl), (gb, gcl) in zip(
        normalized_preds, normalized_gts
    ):
        keep = pc >= op_conf

        tp = match_image(
            pb[keep], pc[keep], pcl[keep],
            gb, gcl, 0.5
        )

        tp_total += int(tp.sum())
        fp_total += int((~tp).sum())
        gt_total += len(gb)

    results["precision"] = tp_total / max(tp_total + fp_total, 1)
    results["recall"] = tp_total / max(gt_total, 1)
    results["mAP50"] = float(np.nanmean([x[0] for x in class_aps]))
    results["mAP50_95"] = float(np.nanmean([
        np.nanmean(x) for x in class_aps
    ]))
    results["n_images"] = len(normalized_gts)
    results["n_gt_boxes"] = gt_total

    return results


def load_yolo_labels(label_path, w, h, return_classes=False):
    if not label_path.exists():
        boxes = np.zeros((0, 4))
        classes = np.zeros(0, dtype=int)
        return (boxes, classes) if return_classes else boxes

    boxes = []
    classes = []

    for line in label_path.read_text().splitlines():
        parts = line.split()

        if len(parts) < 5:
            continue

        cls, cx, cy, bw, bh = map(float, parts[:5])

        boxes.append([
            (cx - bw / 2) * w,
            (cy - bh / 2) * h,
            (cx + bw / 2) * w,
            (cy + bh / 2) * h
        ])
        classes.append(int(cls))

    boxes = np.array(boxes, dtype=np.float64).reshape(-1, 4)
    classes = np.array(classes, dtype=int)

    return (boxes, classes) if return_classes else boxes

def evaluate_model(
    model_path,
    images_dir,
    labels_dir,
    classes=None,
    imgsz=416,
    device="cpu",
    op_conf=0.25,
    iou_nms=0.6,
    max_images=0,
):
    import cv2
    from ultralytics import YOLO

    model = YOLO(model_path)
    imgs = sorted(
        p for p in Path(images_dir).iterdir()
        if p.suffix.lower() in IMG_EXTS
    )

    if max_images:
        imgs = imgs[:max_images]

    if not imgs:
        raise SystemExit(f"No images found in {images_dir}")

    preds, gts, times = [], [], []

    for p in imgs:
        img = cv2.imread(str(p))

        if img is None:
            continue

        h, w = img.shape[:2]

        result = model.predict(
            img,
            imgsz=imgsz,
            conf=0.001,
            iou=iou_nms,
            classes=classes,
            device=device,
            verbose=False
        )[0]

        boxes = result.boxes

        preds.append((
            boxes.xyxy.cpu().numpy().astype(np.float64),
            boxes.conf.cpu().numpy().astype(np.float64),
            boxes.cls.cpu().numpy().astype(int)
        ))

        gt_boxes, gt_classes = load_yolo_labels(
            Path(labels_dir) / f"{p.stem}.txt",
            w, h,
            return_classes=True
        )

        gts.append((gt_boxes, gt_classes))

        speed = result.speed
        times.append(
            speed["preprocess"] +
            speed["inference"] +
            speed["postprocess"]
        )

    if not preds:
        raise SystemExit("No readable images found.")

    names = model.names
    if isinstance(names, list):
        names = dict(enumerate(names))

    metrics = compute_metrics(
        preds, gts,
        op_conf=op_conf,
        class_names=names
    )

    elapsed = np.array(times[1:] if len(times) > 1 else times)
    metrics["latency_ms"] = float(elapsed.mean())
    metrics["fps"] = float(1000 / elapsed.mean())

    return metrics
