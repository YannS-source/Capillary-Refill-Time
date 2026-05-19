"""
Fine-tune YOLO11 segmentation on the fingernail dataset for CRT measurement.

USAGE:
  python train_yolo.py                   # default: ds2 (CC0, 234 MB, recommended)
  python train_yolo.py --dataset ds1     # use the larger MIT-licensed dataset
  python train_yolo.py --epochs 100 --imgsz 640 --batch 16

OUTPUTS:
  runs/segment/fingernail_<dataset>/weights/best.pt   <- fine-tuned weights
"""
import argparse
from pathlib import Path
from ultralytics import YOLO

# Default dataset root: ./data next to this script. Override with --data-root.
DEFAULT_DATA_ROOT = Path(__file__).resolve().parent / "data"

def yamls(root: Path) -> dict:
    return {
        "ds1": root / "dataset1_roboflow_yolo"   / "data.yaml",
        "ds2": root / "dataset2_masks_converted" / "data.yaml",
    }

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=["ds1", "ds2"], default="ds2")
    p.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT,
                   help="Folder containing dataset1_roboflow_yolo/ and/or dataset2_masks_converted/")
    p.add_argument("--model",   default="yolo11n-seg.pt", help="base weights (n/s/m/l/x)")
    p.add_argument("--epochs",  type=int, default=50)
    p.add_argument("--imgsz",   type=int, default=640)
    p.add_argument("--batch",   type=int, default=16)
    p.add_argument("--device",  default=0, help="GPU id or 'cpu'")
    args = p.parse_args()

    data_yaml = yamls(args.data_root)[args.dataset]
    if not data_yaml.exists():
        raise FileNotFoundError(
            f"{data_yaml} not found. Run Public_Data/download_datasets.py first."
        )

    print(f"[train] base={args.model}  data={data_yaml}  epochs={args.epochs}")
    model = YOLO(args.model)
    model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project="runs/segment",
        name=f"fingernail_{args.dataset}",
        patience=20,
    )
    metrics = model.val()
    print(f"[done] mAP50-95 (mask): {metrics.seg.map:.4f}")

if __name__ == "__main__":
    main()
