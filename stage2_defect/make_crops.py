"""Phase 3 — Stage 2: build good/defect crops from the detection dataset.

Crops every labelled box out of grapes-dataset-v6 and sorts it into a binary
classification tree the classifier trains on:
    defect = {Rotten_Grapes, Spotted_Grapes}
    good   = {Ripe_Grapes, unripe_Grapes}
    (Picking Point is ignored — it marks a stem cut point, not grape condition.)

The dataset's own splits are extremely train-heavy (392/17/16 images), so by
default we IGNORE them and re-split at the IMAGE level (no crop from one image
straddles splits → no leakage) into 70/15/15. Pass --keep-splits to use the
Roboflow splits instead.

Output: data/defect/crops/<train|val|test>/<good|defect>/<img>_<i>.jpg

Usage:
    python stage2_defect/make_crops.py
    python stage2_defect/make_crops.py --min-px 24 --keep-splits
"""
import argparse
import random
from pathlib import Path

import cv2

REPO = Path(__file__).resolve().parent.parent
SRC = REPO / "data" / "defect" / "grapes-dataset-v6"
OUT = REPO / "data" / "defect" / "crops"

# class index (data.yaml order) -> binary label; missing = ignore
LABEL_MAP = {1: "good", 4: "good", 2: "defect", 3: "defect"}  # 0 = Picking Point


def crop_image(img_path: Path, lbl_path: Path, min_px: int):
    """Yield (binary_label, crop) for each usable box in one image."""
    img = cv2.imread(str(img_path))
    if img is None or not lbl_path.exists():
        return
    h, w = img.shape[:2]
    for line in lbl_path.read_text().splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        cls = int(float(parts[0]))
        if cls not in LABEL_MAP:
            continue
        cx, cy, bw, bh = (float(x) for x in parts[1:5])
        x1 = int((cx - bw / 2) * w); y1 = int((cy - bh / 2) * h)
        x2 = int((cx + bw / 2) * w); y2 = int((cy + bh / 2) * h)
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        if x2 - x1 < min_px or y2 - y1 < min_px:
            continue
        yield LABEL_MAP[cls], img[y1:y2, x1:x2]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-px", type=int, default=20, help="drop boxes smaller than this")
    ap.add_argument("--keep-splits", action="store_true", help="use Roboflow splits as-is")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    # Gather every (image, label) pair across the source splits.
    pairs = []
    for split in ("train", "valid", "test"):
        idir, ldir = SRC / split / "images", SRC / split / "labels"
        for img in sorted(idir.glob("*.jpg")):
            pairs.append((split, img, ldir / f"{img.stem}.txt"))

    # Assign each source image to an output split (image-level → no leakage).
    rng = random.Random(args.seed)
    if args.keep_splits:
        split_of = {img: ("val" if s == "valid" else s) for s, img, _ in pairs}
    else:
        imgs = [img for _, img, _ in pairs]
        rng.shuffle(imgs)
        n = len(imgs)
        n_tr, n_va = int(0.70 * n), int(0.15 * n)
        split_of = {}
        for i, img in enumerate(imgs):
            split_of[img] = "train" if i < n_tr else "val" if i < n_tr + n_va else "test"

    for split in ("train", "val", "test"):
        for cls in ("good", "defect"):
            (OUT / split / cls).mkdir(parents=True, exist_ok=True)

    counts = {s: {"good": 0, "defect": 0} for s in ("train", "val", "test")}
    for _, img, lbl in pairs:
        split = split_of[img]
        for i, (label, crop) in enumerate(crop_image(img, lbl, args.min_px)):
            cv2.imwrite(str(OUT / split / label / f"{img.stem}_{i}.jpg"), crop)
            counts[split][label] += 1

    print(f"Crops written to {OUT}")
    print(f"{'split':6s} {'good':>6s} {'defect':>7s} {'total':>7s}")
    for s in ("train", "val", "test"):
        g, d = counts[s]["good"], counts[s]["defect"]
        print(f"{s:6s} {g:6d} {d:7d} {g + d:7d}")
    tot_g = sum(counts[s]["good"] for s in counts)
    tot_d = sum(counts[s]["defect"] for s in counts)
    print(f"{'ALL':6s} {tot_g:6d} {tot_d:7d} {tot_g + tot_d:7d}  (defect ratio {tot_d/(tot_g+tot_d):.2%})")


if __name__ == "__main__":
    main()
