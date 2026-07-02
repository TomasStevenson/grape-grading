"""Phase 3 — Stage 2: train the good-vs-defect grape classifier.

MobileNetV3-Small (timm, ImageNet-pretrained) fine-tuned on the good/defect
crops from make_crops.py. Handles the ~1:4 class imbalance with inverse-frequency
class weights and reports imbalance-aware metrics (balanced accuracy + defect F1).
Saves the best checkpoint and exports ONNX.

Usage:
    python stage2_defect/train_classifier.py                 # defaults
    python stage2_defect/train_classifier.py --epochs 40 --batch 32
"""
import argparse
from pathlib import Path

import timm
import torch
import torch.nn as nn
from timm.data import create_transform, resolve_model_data_config
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

REPO = Path(__file__).resolve().parent.parent
CROPS = REPO / "data" / "defect" / "crops"
OUT = REPO / "runs" / "classify" / "grape_defect_mnv3"


@torch.no_grad()
def evaluate(model, loader, device, pos_idx):
    """Return (balanced_acc, defect_F1, precision, recall, acc, confusion)."""
    model.eval()
    tp = fp = tn = fn = 0
    for x, y in loader:
        pred = model(x.to(device)).argmax(1).cpu()
        for p, t in zip(pred, y):
            pos_p, pos_t = (p.item() == pos_idx), (t.item() == pos_idx)
            tp += pos_p and pos_t
            fp += pos_p and not pos_t
            fn += (not pos_p) and pos_t
            tn += (not pos_p) and not pos_t
    recall = tp / (tp + fn) if tp + fn else 0.0          # defect recall (TPR)
    spec = tn / (tn + fp) if tn + fp else 0.0            # good recall (TNR)
    prec = tp / (tp + fp) if tp + fp else 0.0
    f1 = 2 * prec * recall / (prec + recall) if prec + recall else 0.0
    bal_acc = (recall + spec) / 2
    acc = (tp + tn) / (tp + tn + fp + fn)
    return bal_acc, f1, prec, recall, acc, (tp, fp, tn, fn)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--model", default="mobilenetv3_small_100")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    OUT.mkdir(parents=True, exist_ok=True)

    model = timm.create_model(args.model, pretrained=True, num_classes=2).to(device)
    cfg = resolve_model_data_config(model)
    train_tf = create_transform(**cfg, is_training=True)
    eval_tf = create_transform(**cfg, is_training=False)

    train_ds = ImageFolder(CROPS / "train", transform=train_tf)
    val_ds = ImageFolder(CROPS / "val", transform=eval_tf)
    test_ds = ImageFolder(CROPS / "test", transform=eval_tf)
    classes = train_ds.classes  # sorted: ['defect', 'good']
    pos_idx = classes.index("defect")
    print(f"classes={classes} (positive='defect' idx={pos_idx})  device={device}")

    train_dl = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=2)
    val_dl = DataLoader(val_ds, batch_size=args.batch, num_workers=2)
    test_dl = DataLoader(test_ds, batch_size=args.batch, num_workers=2)

    # Inverse-frequency class weights for the imbalance.
    counts = [0, 0]
    for _, y in train_ds.samples:
        counts[y] += 1
    w = torch.tensor([sum(counts) / (2 * c) for c in counts], dtype=torch.float32, device=device)
    print(f"train class counts={dict(zip(classes, counts))}  weights={w.tolist()}")

    crit = nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    best_bal, best_path = 0.0, OUT / "best.pt"
    for ep in range(1, args.epochs + 1):
        model.train()
        run = 0.0
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = crit(model(x), y)
            loss.backward()
            opt.step()
            run += loss.item() * x.size(0)
        sched.step()
        bal, f1, prec, rec, acc, _ = evaluate(model, val_dl, device, pos_idx)
        flag = ""
        if bal > best_bal:
            best_bal = bal
            torch.save({"model": args.model, "state_dict": model.state_dict(),
                        "classes": classes}, best_path)
            flag = " *best"
        print(f"ep{ep:02d} loss={run/len(train_ds):.3f} | val bal_acc={bal:.3f} "
              f"F1={f1:.3f} P={prec:.3f} R={rec:.3f} acc={acc:.3f}{flag}")

    # Final test with the best checkpoint.
    ckpt = torch.load(best_path, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    bal, f1, prec, rec, acc, cm = evaluate(model, test_dl, device, pos_idx)
    tp, fp, tn, fn = cm
    print(f"\n=== TEST (best val model, balanced_acc={best_bal:.3f}) ===")
    print(f"balanced accuracy : {bal:.3f}")
    print(f"defect F1         : {f1:.3f}  (P={prec:.3f} R={rec:.3f})")
    print(f"overall accuracy  : {acc:.3f}")
    print(f"confusion (defect=pos): TP={tp} FP={fp} TN={tn} FN={fn}")

    # Export ONNX.
    onnx_path = OUT / "best.onnx"
    model.eval()
    dummy = torch.randn(1, 3, cfg["input_size"][1], cfg["input_size"][2], device=device)
    torch.onnx.export(model, dummy, str(onnx_path), opset_version=13,
                      input_names=["input"], output_names=["logits"],
                      dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}})
    print(f"\nSaved best checkpoint: {best_path}")
    print(f"Exported ONNX        : {onnx_path}")


if __name__ == "__main__":
    main()
