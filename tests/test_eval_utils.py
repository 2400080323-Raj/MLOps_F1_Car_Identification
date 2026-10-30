import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from eval_utils import compute_metrics, iou_matrix, load_yolo_labels  # noqa: E402


def boxes(*rows):
    return np.array(rows, dtype=float).reshape(-1, 4)


def test_iou_identical_and_disjoint():
    a = boxes([0, 0, 10, 10])
    assert iou_matrix(a, a)[0, 0] == 1.0
    assert iou_matrix(a, boxes([20, 20, 30, 30]))[0, 0] == 0.0


def test_perfect_predictions():
    gts = [boxes([0, 0, 10, 10], [20, 20, 40, 40]), boxes([5, 5, 15, 15])]
    preds = [(g.copy(), np.array([0.9] * len(g))) for g in gts]
    m = compute_metrics(preds, gts)
    assert m["precision"] == 1.0 and m["recall"] == 1.0
    assert abs(m["mAP50"] - 1.0) < 1e-9 and abs(m["mAP50_95"] - 1.0) < 1e-9


def test_no_predictions():
    gts = [boxes([0, 0, 10, 10])]
    m = compute_metrics([(boxes(), np.zeros(0))], gts)
    assert m["recall"] == 0.0 and m["mAP50"] == 0.0


def test_false_positive_lowers_precision_not_recall():
    gts = [boxes([0, 0, 10, 10])]
    preds = [(boxes([0, 0, 10, 10], [50, 50, 60, 60]), np.array([0.9, 0.8]))]
    m = compute_metrics(preds, gts)
    assert m["recall"] == 1.0 and abs(m["precision"] - 0.5) < 1e-9


def test_loose_boxes_hurt_strict_map_more():
    gts = [boxes([0, 0, 100, 100])]
    preds = [(boxes([8, 8, 108, 108]), np.array([0.9]))]  # IoU ~0.72
    m = compute_metrics(preds, gts)
    assert m["mAP50"] == 1.0 and m["mAP50_95"] < 1.0


def test_low_confidence_prediction_ignored_at_operating_point():
    gts = [boxes([0, 0, 10, 10])]
    preds = [(boxes([0, 0, 10, 10]), np.array([0.1]))]
    m = compute_metrics(preds, gts, op_conf=0.25)
    assert m["recall"] == 0.0 and m["mAP50"] == 1.0


def test_load_yolo_labels(tmp_path):
    f = tmp_path / "a.txt"
    f.write_text("0 0.5 0.5 0.2 0.4\n")
    b = load_yolo_labels(f, 100, 200)
    assert np.allclose(b, [[40, 60, 60, 140]])
    assert load_yolo_labels(tmp_path / "missing.txt", 10, 10).shape == (0, 4)


def test_assign_split_is_temporal_with_gaps():
    from prepare_dataset import assign_split
    dur = 100.0
    seq = [assign_split(t, dur, (0.7, 0.2, 0.1), 2.0) for t in range(0, 100)]
    assert seq[0] == "train" and seq[50] == "train"
    assert seq[80] == "val" and seq[95] == "test"
    assert None in seq                       # gap frames exist
    # order is train -> val -> test, never interleaved
    order = [s for s in seq if s]
    assert order == sorted(order, key=["train", "val", "test"].index)
