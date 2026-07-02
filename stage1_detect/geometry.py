"""Phase 2 — Stage 1: size / count / density geometry from detections.

Turns the bunch detector's boxes into the numbers the size/bunch-quality grade
needs:
  * count          — bunches per image
  * size           — per-bunch box width/height/area (px, and mm if scaled)
  * density        — fraction of the frame covered by bunches (union of boxes)
  * relative grade — S/M/L per bunch by area tertile (demo; real thresholds land
                     in Phase 4 fusion once a scale reference is fixed)

Scale reference (px -> mm), in priority order:
  1. --mm-per-px FLOAT        explicit override
  2. --aruco-mm SIDE_MM       detect an ArUco marker in the frame; scale from its
                              known physical side length
  3. none                    report pixels + image-relative metrics only

Note: this detector is single-class (bunch/racimo). Per-berry size/count and true
intra-bunch compactness need a berry detector or a seg model — out of scope here.

Usage:
    python stage1_detect/geometry.py                      # test split, px metrics
    python stage1_detect/geometry.py --aruco-mm 50        # 50 mm ArUco for scale
    python stage1_detect/geometry.py --mm-per-px 0.12     # manual scale
"""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

REPO = Path(__file__).resolve().parent.parent
DATASET = REPO / "data" / "detect" / "grape-detection-cyt-v4"
RUNS = REPO / "runs" / "detect"


def aruco_mm_per_px(img: np.ndarray, side_mm: float) -> float | None:
    """Return mm-per-px from the first ArUco marker found, or None."""
    aruco = cv2.aruco
    for dict_id in (aruco.DICT_4X4_50, aruco.DICT_5X5_100, aruco.DICT_6X6_250):
        detector = aruco.ArucoDetector(aruco.getPredefinedDictionary(dict_id),
                                       aruco.DetectorParameters())
        corners, ids, _ = detector.detectMarkers(img)
        if ids is not None and len(corners) > 0:
            c = corners[0].reshape(4, 2)
            side_px = float(np.mean([np.linalg.norm(c[i] - c[(i + 1) % 4]) for i in range(4)]))
            if side_px > 0:
                return side_mm / side_px
    return None


def grade_by_area(areas: list[float]) -> list[str]:
    """Relative S/M/L by area tertile within an image (demo grade)."""
    if not areas:
        return []
    lo, hi = np.quantile(areas, [1 / 3, 2 / 3])
    return ["L" if a >= hi else "S" if a < lo else "M" for a in areas]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="grape_y11n")
    ap.add_argument("--source", default=None, help="image or dir (default: test split)")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--mm-per-px", type=float, default=None)
    ap.add_argument("--aruco-mm", type=float, default=None, help="ArUco marker side in mm")
    args = ap.parse_args()

    weights = RUNS / args.name / "weights" / "best.pt"
    if not weights.exists():
        raise SystemExit(f"No weights at {weights} — train first (stage1_detect/train.py).")
    source = args.source or str(DATASET / "test" / "images")

    out_dir = RUNS / f"{args.name}_geom"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows_path = out_dir / "bunch_metrics.csv"
    img_path = out_dir / "image_summary.csv"

    model = YOLO(str(weights))
    results = model.predict(source=source, conf=args.conf, verbose=False)

    bunch_rows, img_rows = [], []
    for r in results:
        img = r.orig_img
        h, w = img.shape[:2]
        name = Path(r.path).name

        mm_per_px = args.mm_per_px
        if mm_per_px is None and args.aruco_mm:
            mm_per_px = aruco_mm_per_px(img, args.aruco_mm)

        xyxy = r.boxes.xyxy.cpu().numpy() if len(r.boxes) else np.empty((0, 4))
        areas_px = [(b[2] - b[0]) * (b[3] - b[1]) for b in xyxy]
        grades = grade_by_area(areas_px)

        # Union coverage (density): rasterize boxes so overlaps aren't double-counted.
        mask = np.zeros((h, w), dtype=np.uint8)
        for b in xyxy:
            x1, y1, x2, y2 = (int(round(v)) for v in b)
            mask[max(0, y1):y2, max(0, x1):x2] = 1
        coverage = float(mask.sum()) / (h * w)

        for b, a_px, g in zip(xyxy, areas_px, grades):
            bw, bh = b[2] - b[0], b[3] - b[1]
            row = {
                "image": name, "conf_gate": args.conf,
                "w_px": round(bw, 1), "h_px": round(bh, 1), "area_px": round(a_px, 1),
                "area_frac": round(a_px / (h * w), 4),
                "aspect_hw": round(bh / bw, 3) if bw else 0,
                "size_grade": g,
            }
            if mm_per_px:
                row |= {
                    "w_mm": round(bw * mm_per_px, 1),
                    "h_mm": round(bh * mm_per_px, 1),
                    "area_mm2": round(a_px * mm_per_px ** 2, 1),
                }
            bunch_rows.append(row)

        img_rows.append({
            "image": name, "bunch_count": len(xyxy),
            "coverage_frac": round(coverage, 4),
            "mean_area_px": round(float(np.mean(areas_px)), 1) if areas_px else 0,
            "scale_mm_per_px": round(mm_per_px, 5) if mm_per_px else "",
        })

    # Write CSVs.
    if bunch_rows:
        keys = list({k for row in bunch_rows for k in row})
        order = ["image", "conf_gate", "w_px", "h_px", "area_px", "area_frac", "aspect_hw",
                 "size_grade", "w_mm", "h_mm", "area_mm2"]
        keys = [k for k in order if k in keys]
        with rows_path.open("w", newline="") as f:
            wtr = csv.DictWriter(f, fieldnames=keys)
            wtr.writeheader()
            wtr.writerows(bunch_rows)
    with img_path.open("w", newline="") as f:
        wtr = csv.DictWriter(f, fieldnames=list(img_rows[0].keys()))
        wtr.writeheader()
        wtr.writerows(img_rows)

    # Summary.
    counts = [r["bunch_count"] for r in img_rows]
    covs = [r["coverage_frac"] for r in img_rows]
    print(f"=== Stage-1 geometry over {len(img_rows)} images (conf>={args.conf}) ===")
    print(f"bunches/image : mean {np.mean(counts):.2f}  min {min(counts)}  max {max(counts)}")
    print(f"frame coverage: mean {np.mean(covs) * 100:.1f}%  (union of bunch boxes)")
    print(f"total bunches : {sum(counts)}")
    if bunch_rows and "area_mm2" not in bunch_rows[0]:
        print("scale         : none (pixel + relative metrics only; pass --aruco-mm or --mm-per-px)")
    print(f"\nPer-bunch CSV : {rows_path}")
    print(f"Per-image CSV : {img_path}")


if __name__ == "__main__":
    main()
