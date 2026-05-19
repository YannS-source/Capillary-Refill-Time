"""Resume YOLO fine-tuning from last checkpoint after a crash."""
from pathlib import Path
from ultralytics import YOLO

# Expects last.pt in runs/segment/fingernail_ds2/weights/ next to this script.
CKPT = Path(__file__).resolve().parent / "runs" / "segment" / "fingernail_ds2" / "weights" / "last.pt"


def main():
    if not CKPT.exists():
        raise FileNotFoundError(CKPT)

    print(f"[resume] loading {CKPT}")
    model = YOLO(str(CKPT))
    model.train(resume=True)

    print("[val] running final validation on val split")
    val_metrics = model.val(split="val")
    print(f"  mask mAP50    = {val_metrics.seg.map50:.4f}")
    print(f"  mask mAP50-95 = {val_metrics.seg.map:.4f}")

    print("[test] running on test split")
    test_metrics = model.val(split="test")
    print(f"  mask mAP50    = {test_metrics.seg.map50:.4f}")
    print(f"  mask mAP50-95 = {test_metrics.seg.map:.4f}")


if __name__ == "__main__":
    main()
