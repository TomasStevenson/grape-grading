# grape-grading

Grade **table grapes** from RGB images with a CNN, for deployment on a **Raspberry Pi 5** (+ AI
accelerator). Development and testing happen on a computer (NVIDIA GPU) first.

Grades two quality dimensions:
1. **Cosmetic defects** — mold, rot, bruising, insect/pest damage.
2. **Size / bunch quality** — berry size, count, bunch compactness.

## Architecture (two-stage)

1. **Stage 1 — detect** berries/bunches with YOLO11-nano → count + size geometry (scale via ArUco
   marker or fixed camera distance).
2. **Stage 2 — classify** each crop for defects (MobileNetV3-Small, or EfficientAD anomaly detection).
3. **Fusion** — rules combine defect + size into a final grade (A / B / reject).

## Layout

| Folder | Purpose |
|---|---|
| `data/` | datasets (gitignored) |
| `stage1_detect/` | YOLO detector training + size/count geometry |
| `stage2_defect/` | defect classifier / anomaly detector |
| `fusion/` | end-to-end grading logic |
| `deploy_pi/` | Raspberry Pi 5 runtime (NCNN/ONNX/Hailo) |
| `notebooks/` | experiments |

## Environment

Conda env `grape` (Python 3.11) with CUDA PyTorch. Recreate with:

```bash
conda create -n grape python=3.11 -y
conda activate grape
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

## Status / plan

Tracked in the knowledge vault: `Projects/Grape Grading Execution Plan.md` (phases 0–6, executed
serially). This repo is the code; the vault is the status/plan of record.
