"""Phase 4 — Fusion: end-to-end grape grading (detect -> classify -> grade).

Runs the full pipeline on an image (or folder):
  1. Stage 1  YOLO11n detects bunches           (runs/detect/grape_y11n)
  2. crop     each bunch box out of the image
  3. Stage 2  MobileNetV3 classifies good/defect (runs/classify/grape_defect_mnv3)
  4. fuse     defect fraction + count -> A / B / reject grade (rule-based)
  5. draw     per-bunch boxes (green=good, red=defect) + a grade banner

Grade rules (rule-based first pass; tune per commercial spec in Phase 6):
  reject : defect_fraction >= --reject-thr   (default 0.30)
  A      : defect_fraction <= --a-thr        (default 0.10)  and count >= --min-count
  B      : everything else
Size/absolute-mm grading is deferred — it needs a scale reference (ArUco) that
these public images lack; count is reported but only gates A vs B softly.

Outputs: runs/fusion/<name>/<img> (overlay) + grades.csv summary.

Usage:
    python fusion/grade.py                          # grade Stage-1 test images
    python fusion/grade.py --source path/to/imgs    # grade your own images
    python fusion/grade.py --reject-thr 0.25 --a-thr 0.05
"""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
import timm
import torch
from PIL import Image
from timm.data import create_transform, resolve_model_data_config
from ultralytics import YOLO

REPO = Path(__file__).resolve().parent.parent
DET_WEIGHTS = REPO / "runs" / "detect" / "grape_y11n" / "weights" / "best.pt"
CLS_CKPT = REPO / "runs" / "classify" / "grape_defect_mnv3" / "best.pt"
DEFAULT_SRC = REPO / "data" / "detect" / "grape-detection-cyt-v4" / "test" / "images"
OUT = REPO / "runs" / "fusion"

GRADE_COLOR = {"A": (0, 170, 0), "B": (0, 170, 255), "reject": (0, 0, 220)}  # BGR


class DefectClassifier:
    """Wraps the Stage-2 MobileNetV3 checkpoint for crop inference."""

    def __init__(self, ckpt_path: Path, device: str):
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        self.classes = ckpt["classes"]              # ['defect', 'good']
        self.defect_idx = self.classes.index("defect")
        self.device = device
        self.model = timm.create_model(ckpt["model"], pretrained=False, num_classes=len(self.classes))
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval().to(device)
        cfg = resolve_model_data_config(self.model)
        self.tf = create_transform(**cfg, is_training=False)

    @torch.no_grad()
    def is_defect(self, crop_bgr: np.ndarray) -> tuple[bool, float]:
        """Return (is_defect, defect_probability) for one BGR crop."""
        rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        x = self.tf(Image.fromarray(rgb)).unsqueeze(0).to(self.device)
        prob = self.model(x).softmax(1)[0, self.defect_idx].item()
        return prob >= 0.5, prob


def decide_grade(n: int, n_defect: int, reject_thr: float, a_thr: float, min_count: int) -> str:
    if n == 0:
        return "reject"  # nothing gradable in frame
    frac = n_defect / n
    if frac >= reject_thr:
        return "reject"
    if frac <= a_thr and n >= min_count:
        return "A"
    return "B"


def draw_overlay(img, boxes, flags, grade, frac, n):
    out = img.copy()
    for (x1, y1, x2, y2), is_def in zip(boxes, flags):
        color = (0, 0, 220) if is_def else (0, 170, 0)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
    # Banner.
    h, w = out.shape[:2]
    bar = max(34, h // 18)
    cv2.rectangle(out, (0, 0), (w, bar), GRADE_COLOR[grade], -1)
    txt = f"GRADE {grade.upper()}  |  bunches {n}  defect {frac:.0%}"
    cv2.putText(out, txt, (8, int(bar * 0.72)), cv2.FONT_HERSHEY_SIMPLEX,
                bar / 42, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default=None, help="image or dir (default: Stage-1 test split)")
    ap.add_argument("--name", default="grade_test")
    ap.add_argument("--conf", type=float, default=0.25, help="detector confidence gate")
    ap.add_argument("--reject-thr", type=float, default=0.30)
    ap.add_argument("--a-thr", type=float, default=0.10)
    ap.add_argument("--min-count", type=int, default=1)
    args = ap.parse_args()

    for p in (DET_WEIGHTS, CLS_CKPT):
        if not p.exists():
            raise SystemExit(f"Missing model: {p} — train Stage 1/2 first.")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    source = args.source or str(DEFAULT_SRC)

    detector = YOLO(str(DET_WEIGHTS))
    classifier = DefectClassifier(CLS_CKPT, device)
    out_dir = OUT / args.name
    out_dir.mkdir(parents=True, exist_ok=True)

    results = detector.predict(source=source, conf=args.conf, verbose=False)
    rows, tally = [], {"A": 0, "B": 0, "reject": 0}
    for r in results:
        img = r.orig_img
        h, w = img.shape[:2]
        boxes, flags, probs = [], [], []
        xyxy = r.boxes.xyxy.cpu().numpy() if len(r.boxes) else np.empty((0, 4))
        for b in xyxy:
            x1, y1, x2, y2 = (int(round(v)) for v in b)
            x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
            if x2 - x1 < 4 or y2 - y1 < 4:
                continue
            is_def, p = classifier.is_defect(img[y1:y2, x1:x2])
            boxes.append((x1, y1, x2, y2)); flags.append(is_def); probs.append(p)

        n = len(boxes)
        n_def = sum(flags)
        frac = n_def / n if n else 0.0
        grade = decide_grade(n, n_def, args.reject_thr, args.a_thr, args.min_count)
        tally[grade] += 1

        name = Path(r.path).name
        cv2.imwrite(str(out_dir / name), draw_overlay(img, boxes, flags, grade, frac, n))
        rows.append({"image": name, "bunches": n, "defect": n_def,
                     "defect_frac": round(frac, 3),
                     "mean_defect_prob": round(float(np.mean(probs)), 3) if probs else 0.0,
                     "grade": grade})

    with (out_dir / "grades.csv").open("w", newline="") as f:
        wtr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wtr.writeheader()
        wtr.writerows(rows)

    n_img = len(rows)
    print(f"=== Fusion grading over {n_img} images (conf>={args.conf}) ===")
    print(f"rules: reject>={args.reject_thr:.0%} defect | A<={args.a_thr:.0%} defect & >={args.min_count} bunches | else B")
    for g in ("A", "B", "reject"):
        print(f"  grade {g:6s}: {tally[g]:3d}  ({tally[g]/n_img:.0%})")
    print(f"total bunches graded: {sum(r['bunches'] for r in rows)} "
          f"({sum(r['defect'] for r in rows)} defect)")
    print(f"\nOverlays + grades.csv -> {out_dir}")


if __name__ == "__main__":
    main()
