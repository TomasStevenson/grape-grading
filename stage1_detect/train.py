"""Phase 2 — Stage 1: train the YOLO11n grape/bunch detector.

Trains from COCO-pretrained YOLO11n on the Roboflow grape-detection-cyt v4 set.
Tuned for a 4 GB laptop GPU (RTX 3050 Ti): 640 px, small batch, RAM cache.

Usage:
    python stage1_detect/train.py                       # train with defaults
    python stage1_detect/train.py --epochs 2 --name smoke   # quick smoke test
    python stage1_detect/train.py --epochs 150 --batch 16   # longer / bigger batch
"""
import argparse
from pathlib import Path

import yaml
from ultralytics import YOLO

REPO = Path(__file__).resolve().parent.parent
DATASET = REPO / "data" / "detect" / "grape-detection-cyt-v4"
RUNS = REPO / "runs" / "detect"


def make_data_yaml() -> Path:
    """Write a data.yaml with absolute split paths.

    Roboflow exports relative paths (``../train/images``) that ultralytics
    resolves against the dataset root, landing one directory too high. We pin
    absolute paths to remove the ambiguity. Written inside the (gitignored)
    dataset folder so it never lands in git.
    """
    src = yaml.safe_load((DATASET / "data.yaml").read_text())
    cfg = {
        "path": str(DATASET),
        "train": str(DATASET / "train" / "images"),
        "val": str(DATASET / "valid" / "images"),
        "test": str(DATASET / "test" / "images"),
        "nc": src["nc"],
        "names": src["names"],
    }
    out = DATASET / "data_local.yaml"
    out.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--model", default="yolo11n.pt")
    ap.add_argument("--name", default="grape_y11n")
    args = ap.parse_args()

    data = make_data_yaml()
    print(f"Using data config: {data}")

    model = YOLO(args.model)
    model.train(
        data=str(data),
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        device=0,
        cache="ram",
        workers=4,
        project=str(RUNS),
        name=args.name,
        patience=30,
        plots=True,
        exist_ok=True,
    )

    # Final evaluation on the held-out test split.
    metrics = model.val(
        data=str(data),
        split="test",
        project=str(RUNS),
        name=f"{args.name}_test",
        plots=True,
        exist_ok=True,
    )
    print(f"\n=== Test split ===")
    print(f"mAP50-95 : {metrics.box.map:.4f}")
    print(f"mAP50    : {metrics.box.map50:.4f}")
    print(f"mAP75    : {metrics.box.map75:.4f}")
    for i, name in metrics.names.items():
        print(f"  class {name:>8s}: AP50={metrics.box.ap50[i]:.4f}" if i < len(metrics.box.ap50) else "")


if __name__ == "__main__":
    main()
