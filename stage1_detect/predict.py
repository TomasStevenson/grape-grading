"""Phase 2 — Stage 1: run the trained detector and visualize results.

Loads the best checkpoint from a training run, predicts on the test images,
saves annotated images, and prints a per-image bunch count summary. This is the
"show me results" script — annotated images land in runs/detect/<name>_pred/.

Usage:
    python stage1_detect/predict.py                     # default run + test split
    python stage1_detect/predict.py --conf 0.4          # higher confidence gate
    python stage1_detect/predict.py --source path/to/img_or_dir
"""
import argparse
from pathlib import Path

from ultralytics import YOLO

REPO = Path(__file__).resolve().parent.parent
DATASET = REPO / "data" / "detect" / "grape-detection-cyt-v4"
RUNS = REPO / "runs" / "detect"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="grape_y11n", help="training run name under runs/detect/")
    ap.add_argument("--source", default=None, help="image or dir (default: test split)")
    ap.add_argument("--conf", type=float, default=0.25)
    args = ap.parse_args()

    weights = RUNS / args.name / "weights" / "best.pt"
    if not weights.exists():
        raise SystemExit(f"No weights at {weights} — train first (stage1_detect/train.py).")

    source = args.source or str(DATASET / "test" / "images")
    model = YOLO(str(weights))
    results = model.predict(
        source=source,
        conf=args.conf,
        save=True,
        project=str(RUNS),
        name=f"{args.name}_pred",
        exist_ok=True,
    )

    print(f"\n=== Per-image bunch counts (conf>={args.conf}) ===")
    total = 0
    for r in results:
        n = len(r.boxes)
        total += n
        print(f"  {Path(r.path).name:45s} bunches={n}")
    n_imgs = len(results)
    print(f"\nImages: {n_imgs} | total detections: {total} | mean/img: {total / max(n_imgs, 1):.2f}")
    print(f"Annotated images saved to: {RUNS / (args.name + '_pred')}")


if __name__ == "__main__":
    main()
