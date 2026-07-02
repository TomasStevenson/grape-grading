"""Assemble presentation figures into reports/figures/ (committed, not gitignored).

Copies the key auto-generated run figures under clean names and generates two
composites that don't exist yet:
  * stage2_confusion.png     — Stage-2 classifier confusion matrix (re-evaluated)
  * fusion_demo_montage.jpg  — A | B | reject fusion overlays side by side

Run after training Stages 1-2 and the in-domain fusion pass. Prints model param
counts / sizes for the results write-up.

Usage:
    python reports/make_figures.py
"""
import shutil
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import timm
import torch
from PIL import Image
from timm.data import create_transform, resolve_model_data_config
from torchvision.datasets import ImageFolder

REPO = Path(__file__).resolve().parent.parent
RUNS = REPO / "runs"
FIG = REPO / "reports" / "figures"

# (source under runs/, clean dest name)
COPY = [
    ("detect/grape_y11n/results.png", "stage1_training_curves.png"),
    ("detect/grape_y11n/BoxPR_curve.png", "stage1_pr_curve.png"),
    ("detect/grape_y11n/confusion_matrix.png", "stage1_confusion.png"),
    ("detect/grape_y11n_test/val_batch0_pred.jpg", "stage1_predictions.jpg"),
]

FUSION = RUNS / "fusion" / "grade_indomain"
MONTAGE = [  # (filename, tag)
    ("IMG_6475_JPG.rf.b8e3a6b8f0c0e12c93f33f83bc0e56ac.jpg", "A"),
    ("IMG_7146_JPG.rf.68023da0b232fed7441e506e42b1b29d.jpg", "B"),
    ("IMG_7071_JPG.rf.4c06455516c15c41827e327241c455fc.jpg", "reject"),
]

CLS_CKPT = RUNS / "classify" / "grape_defect_mnv3" / "best.pt"
CROPS_TEST = REPO / "data" / "defect" / "crops" / "test"


def copy_existing() -> None:
    for src, dst in COPY:
        s = RUNS / src
        if s.exists():
            shutil.copy2(s, FIG / dst)
            print(f"copied  {dst}")
        else:
            print(f"MISSING {src} (skip)")


def fusion_montage() -> None:
    imgs = []
    for fname, _ in MONTAGE:
        p = FUSION / fname
        if not p.exists():
            print(f"MISSING fusion {fname} (skip montage)")
            return
        im = cv2.imread(str(p))
        h = 460
        im = cv2.resize(im, (int(im.shape[1] * h / im.shape[0]), h))
        imgs.append(im)
    sep = np.full((imgs[0].shape[0], 6, 3), 255, np.uint8)
    row = imgs[0]
    for im in imgs[1:]:
        row = np.hstack([row, sep, im])
    cv2.imwrite(str(FIG / "fusion_demo_montage.jpg"), row)
    print("built   fusion_demo_montage.jpg")


@torch.no_grad()
def stage2_confusion() -> None:
    if not CLS_CKPT.exists():
        print("MISSING classifier checkpoint (skip confusion)")
        return
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(CLS_CKPT, map_location=device, weights_only=False)
    classes = ckpt["classes"]  # ['defect', 'good']
    model = timm.create_model(ckpt["model"], pretrained=False, num_classes=len(classes))
    model.load_state_dict(ckpt["state_dict"])
    model.eval().to(device)
    tf = create_transform(**resolve_model_data_config(model), is_training=False)

    ds = ImageFolder(CROPS_TEST, transform=tf)  # ImageFolder sorts -> ['defect','good']
    cm = np.zeros((2, 2), int)  # rows=true, cols=pred
    for path, y in ds.samples:
        x = tf(Image.open(path).convert("RGB")).unsqueeze(0).to(device)
        p = model(x).argmax(1).item()
        cm[y, p] += 1

    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    im = ax.imshow(cm, cmap="Greens")
    ax.set_xticks([0, 1], labels=ds.classes)
    ax.set_yticks([0, 1], labels=ds.classes)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title("Stage 2 — defect classifier (test)")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=14)
    fig.colorbar(im, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(FIG / "stage2_confusion.png", dpi=140)
    plt.close(fig)
    print("built   stage2_confusion.png")

    n_params = sum(p.numel() for p in model.parameters())
    print(f"\nStage-2 classifier params: {n_params:,}")
    print(f"Stage-2 test confusion (true x pred, classes={ds.classes}):\n{cm}")


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    copy_existing()
    fusion_montage()
    stage2_confusion()
    print(f"\nFigures in: {FIG}")


if __name__ == "__main__":
    main()
