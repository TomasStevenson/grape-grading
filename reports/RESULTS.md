# Grape Grading — Results

A two-stage RGB computer-vision pipeline that grades **table grapes** from a single photo into
**A / B / reject**. Built for edge deployment (Raspberry Pi 5); developed and evaluated on an
NVIDIA RTX 3050 Ti (4 GB). *Snapshot: 2026-07-01.*

```
  image ─▶ Stage 1: detect bunches (YOLO11n) ─▶ crop each bunch
                                                     │
                                                     ▼
        grade ◀─ Stage 2: classify good/defect (MobileNetV3-Small)
        (rules)
```

**Model footprint (edge-friendly).** Detector 2.58 M params (ONNX 10.1 MB / NCNN 10.0 MB);
classifier 1.52 M params (ONNX 5.8 MB). ~6.5 ms/image detector inference on the dev GPU.

---

## Stage 1 — Bunch detector (YOLO11n)

Fine-tuned from COCO-pretrained weights on the Roboflow `grape-detection-cyt` v4 set (313 images,
train/val/test = 218/62/33). The set is effectively **single-class** — the second class had 1
instance in the whole dataset — so it is a **bunch (`racimo`) detector** and we report `racimo` AP.

| Split | mAP@50 | mAP@50-95 | Precision | Recall |
|---|---|---|---|---|
| Validation | 0.740 | 0.423 | 0.733 | 0.659 |
| **Test (held-out)** | **0.735** | **0.439** | 0.763 | 0.657 |

Val≈test → no overfitting. Mean 6.8 bunches detected per test image.

![Stage 1 predictions](figures/stage1_predictions.jpg)

<sub>Predicted bunches on held-out test images (confidence shown per box).</sub>

| Training curves | Precision–Recall | Confusion |
|---|---|---|
| ![curves](figures/stage1_training_curves.png) | ![pr](figures/stage1_pr_curve.png) | ![cm](figures/stage1_confusion.png) |

---

## Stage 2 — Defect classifier (MobileNetV3-Small)

The on-domain table-grape defect dataset (arXiv 2412.12949) is release-on-request, so we used a
**Roboflow proxy** (`grapes-xpaom/grapes-dataset` v6): its labelled boxes were cropped into a binary
set — **defect** = {rotten, spotted}, **good** = {ripe, unripe} — giving 2,275 crops
(train/val/test = 1576/362/337, 20.5 % defect). Class imbalance handled with inverse-frequency
weights; evaluated with imbalance-aware metrics.

| Metric (test, *defect* = positive) | Value |
|---|---|
| **Balanced accuracy** | **0.954** |
| **Defect F1** | **0.932** (P 0.932 / R 0.932) |
| Overall accuracy | 0.964 |
| Confusion | TP 82 · FP 6 · TN 243 · FN 6 |

Two independent training runs both landed at ≈0.95 balanced accuracy → the result is robust.

![Stage 2 confusion](figures/stage2_confusion.png)

---

## End-to-end grading (fusion)

`fusion/grade.py` chains both models and applies a rule-based grade:

> **reject** if defect fraction ≥ 30 % · **A** if ≤ 10 % (and ≥ 1 bunch) · **B** otherwise

On in-domain test images the grader produces a realistic spread — **62 % A · 12 % B · 25 % reject** —
with correct calls: clean bunches grade A, visibly rotten bunches grade reject.

![Fusion demo](figures/fusion_demo_montage.jpg)

<sub>End-to-end output: green = good bunch, red = defect; banner = final grade.</sub>

---

## Reproduce

```bash
conda activate grape
# Stage 1
python stage1_detect/download_data.py --download
python stage1_detect/train.py            # -> runs/detect/grape_y11n
python stage1_detect/export.py           # ONNX + NCNN (parity-checked)
# Stage 2
python stage2_defect/download_data.py --download
python stage2_defect/make_crops.py       # -> data/defect/crops
python stage2_defect/train_classifier.py # -> runs/classify/grape_defect_mnv3
# End-to-end + figures
python fusion/grade.py --source data/defect/grapes-dataset-v6/test/images --name grade_indomain
python reports/make_figures.py           # regenerate everything in reports/figures
```

---

## Limitations & next steps

- **Cross-domain gap (known).** Applying the table-grape defect classifier to the *vineyard* detection
  images (green wine grapes, a different visual domain) over-rejects — every image grades reject. The
  pipeline is mechanically correct; grade *quality* needs domain-matched data. The two public datasets
  simply come from different domains.
- **No absolute size grade yet.** Size/count geometry is implemented (`stage1_detect/geometry.py`) with
  an ArUco scale hook, but the public images carry no scale marker, so only pixel/relative size is
  available. Absolute mm sizing needs a marker or fixed camera geometry.
- **Next:** (1) collect + label **own table-grape photos** to close the domain gap and recalibrate grade
  thresholds; (2) **Raspberry Pi** deployment — port the ONNX/NCNN models, wire camera→inference→grade,
  benchmark latency; (3) optionally compare an EfficientAD anomaly route for defects.
