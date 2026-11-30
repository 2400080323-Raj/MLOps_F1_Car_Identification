import json

with open("outputs/f1-four-team-metrics.json") as f:
    data = json.load(f)

m = data["finetuned"]

print("FINE-TUNED MODEL EVALUATION")
print("Test images:", data["n_test_images"])
print("Ground-truth boxes:", data["n_test_boxes"])
print(f"Precision: {m['precision']:.4f}")
print(f"Recall: {m['recall']:.4f}")
print(f"mAP@50: {m['mAP50']:.4f}")
print(f"mAP@50-95: {m['mAP50_95']:.4f}")
print(f"Latency: {m['latency_ms']:.2f} ms")
print(f"FPS: {m['fps']:.2f}")