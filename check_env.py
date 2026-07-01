"""Phase 0 sanity check: confirm the training stack + GPU are ready."""
import importlib


def main() -> None:
    import torch

    print(f"torch            : {torch.__version__}")
    print(f"CUDA available   : {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU              : {torch.cuda.get_device_name(0)}")
        print(f"CUDA (torch)     : {torch.version.cuda}")
        vram = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"VRAM             : {vram:.1f} GB")

    for mod in ("torchvision", "ultralytics", "cv2", "timm", "albumentations", "onnxruntime"):
        try:
            m = importlib.import_module(mod)
            print(f"{mod:16s} : {getattr(m, '__version__', 'ok')}")
        except Exception as e:  # noqa: BLE001
            print(f"{mod:16s} : MISSING ({e})")


if __name__ == "__main__":
    main()
