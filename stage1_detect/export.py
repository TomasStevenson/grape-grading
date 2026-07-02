"""Phase 2 — Stage 1: export the trained detector for deployment.

Exports the best checkpoint to ONNX (portable / Hailo path) and NCNN (Pi CPU
fallback), then does a parity sanity check: run the PyTorch and ONNX models on
one test image and compare detection counts.

Usage:
    python stage1_detect/export.py                 # ONNX + NCNN, imgsz 640
    python stage1_detect/export.py --formats onnx  # ONNX only
"""
import argparse
from pathlib import Path

from ultralytics import YOLO

REPO = Path(__file__).resolve().parent.parent
DATASET = REPO / "data" / "detect" / "grape-detection-cyt-v4"
RUNS = REPO / "runs" / "detect"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="grape_y11n")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--formats", nargs="+", default=["onnx", "ncnn"])
    args = ap.parse_args()

    weights = RUNS / args.name / "weights" / "best.pt"
    if not weights.exists():
        raise SystemExit(f"No weights at {weights} — train first (stage1_detect/train.py).")

    model = YOLO(str(weights))
    exported = {}
    for fmt in args.formats:
        print(f"\n=== Exporting {fmt} ===")
        path = model.export(format=fmt, imgsz=args.imgsz, simplify=True)
        exported[fmt] = path
        print(f"  -> {path}")

    # Parity sanity check: PyTorch vs ONNX on one test image.
    sample = next((DATASET / "test" / "images").glob("*.jpg"), None)
    if sample and "onnx" in exported:
        # Force CPU: exporting NCNN/pnnx in-process can invalidate the CUDA
        # device state, so a CUDA predict here would raise "Invalid device id".
        n_pt = len(YOLO(str(weights)).predict(str(sample), device="cpu", verbose=False)[0].boxes)
        n_onnx = len(YOLO(exported["onnx"]).predict(str(sample), device="cpu", verbose=False)[0].boxes)
        print(f"\n=== Parity check on {sample.name} ===")
        print(f"  PyTorch detections: {n_pt}")
        print(f"  ONNX    detections: {n_onnx}")
        print(f"  {'OK — match' if n_pt == n_onnx else 'DIFF — inspect thresholds/NMS'}")

    print("\nExported:")
    for fmt, path in exported.items():
        print(f"  {fmt:6s}: {path}")


if __name__ == "__main__":
    main()
