r"""
Download public fingernail segmentation datasets for YOLO fine-tuning (CRT project).

DATASETS:
  1. khithtrn/nail-segmentation (Kaggle)
     - Source: Roboflow (tutututu/nail_segmentation-jc9vy), MIT license
     - Already in YOLO segmentation format (data.yaml + labels/*.txt)
     - ~76k files / 1.36 GB (includes augmented splits)

  2. muhammadhammad261/nail-segmentation-dataset (Kaggle)
     - Source: Roboflow nails_segmentation, CC0 license
     - Binary PNG masks → converted to YOLO polygon format by this script
     - 7 012 images (5 620 train / 690 val / 702 test), ~234 MB

REQUIREMENTS:
  pip install kaggle opencv-python numpy tqdm

SETUP (one-time):
  1. Go to https://www.kaggle.com/settings → Account → API → Create New Token
  2. Place the downloaded kaggle.json at:
       Windows: C:\Users\<you>\.kaggle\kaggle.json
     OR set env vars:  KAGGLE_USERNAME  and  KAGGLE_KEY

RUN:
  python download_datasets.py
"""

import os
import sys
import json
import shutil
import zipfile
import argparse
from pathlib import Path

# ──────────────────────────────────────────────────────────────────────────────
# CONFIG
# ──────────────────────────────────────────────────────────────────────────────

SCRIPT_DIR  = Path(__file__).parent.resolve()
# Datasets are downloaded into ../data/ next to the training scripts.
# Override with --root if you want them somewhere else (e.g. a big external drive).
ROOT_DIR    = (SCRIPT_DIR.parent / "data").resolve()
DS1_DIR     = ROOT_DIR / "dataset1_roboflow_yolo"      # already YOLO
DS2_DIR     = ROOT_DIR / "dataset2_masks_converted"    # binary masks → YOLO

KAGGLE_DS1  = "khithtrn/nail-segmentation"
KAGGLE_DS2  = "muhammadhammad261/nail-segmentation-dataset"

SPLITS = ["train", "valid", "test"]   # DS1 uses "valid"; DS2 uses "val"

# ──────────────────────────────────────────────────────────────────────────────
# HELPERS
# ──────────────────────────────────────────────────────────────────────────────

def _kaggle_exe() -> str:
    """Locate the kaggle CLI executable (sibling of python.exe in the venv)."""
    exe = Path(sys.executable).parent / "kaggle.exe"
    return str(exe) if exe.exists() else "kaggle"


def _check_kaggle_credentials():
    """Check Kaggle authentication; print guidance and exit if not configured."""
    import subprocess
    result = subprocess.run(
        [_kaggle_exe(), "datasets", "list", "--max-size", "1"],
        capture_output=True, text=True
    )
    if result.returncode != 0:
        print(
            "\n[ERROR] Kaggle is not authenticated.\n"
            "  Run in your terminal:  kaggle auth login\n"
            f"\nstderr:\n{result.stderr}\n"
        )
        sys.exit(1)


def _download_kaggle(dataset_slug: str, dest_dir: Path):
    """Download and unzip a Kaggle dataset into dest_dir using the kaggle CLI."""
    import subprocess

    dest_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n[↓] Downloading  {dataset_slug}  →  {dest_dir}")

    cmd = [
        _kaggle_exe(),
        "datasets", "download",
        "-d", dataset_slug,
        "-p", str(dest_dir),
        "--unzip",
    ]
    result = subprocess.run(cmd, text=True)
    if result.returncode != 0:
        print(f"[ERROR] kaggle download failed for {dataset_slug}")
        sys.exit(1)
    print(f"[✓] Done: {dataset_slug}")


# ──────────────────────────────────────────────────────────────────────────────
# DATASET 1  —  already in YOLO format
# ──────────────────────────────────────────────────────────────────────────────

def download_ds1():
    """Download the Roboflow-exported YOLO-format dataset."""
    if DS1_DIR.exists() and any(DS1_DIR.iterdir()):
        print(f"[skip] {DS1_DIR} already populated.")
        return
    _download_kaggle(KAGGLE_DS1, DS1_DIR)

    # Fix data.yaml paths to be absolute so YOLO can find them
    yaml_path = DS1_DIR / "data.yaml"
    if yaml_path.exists():
        _fix_yaml_paths(yaml_path, DS1_DIR)
    print(f"[DS1] data.yaml: {yaml_path}")


def _fix_yaml_paths(yaml_path: Path, root: Path):
    """Rewrite relative paths in data.yaml to absolute paths."""
    import re
    text = yaml_path.read_text()
    # Replace  train: ../train/images  →  train: <abs_path>/train/images
    def _abs(m):
        rel = m.group(1)
        # resolve relative to root
        abs_p = (root / rel).resolve()
        return f": {abs_p}"
    text = re.sub(r":\s+(\.\./[^\n]+)", _abs, text)
    yaml_path.write_text(text)


# ──────────────────────────────────────────────────────────────────────────────
# DATASET 2  —  binary masks → YOLO polygon labels
# ──────────────────────────────────────────────────────────────────────────────

def download_ds2():
    """Download the binary-mask dataset and convert to YOLO segmentation format."""
    raw_dir = DS2_DIR / "_raw"
    if raw_dir.exists() and any(raw_dir.iterdir()):
        print(f"[skip] {raw_dir} already populated; proceeding to conversion.")
    else:
        _download_kaggle(KAGGLE_DS2, raw_dir)

    # The Kaggle archive nests data under NailSegmentationDatasetV2/
    nested = raw_dir / "NailSegmentationDatasetV2"
    data_root = nested if nested.exists() else raw_dir

    print("\n[~] Converting binary masks → YOLO polygon labels …")
    _convert_masks_to_yolo(data_root, DS2_DIR)
    _write_ds2_yaml(DS2_DIR)
    print(f"[DS2] Conversion complete.  data.yaml: {DS2_DIR / 'data.yaml'}")


def _convert_masks_to_yolo(raw_dir: Path, out_dir: Path):
    """
    Convert binary PNG masks to YOLO segmentation .txt label files.

    Input layout (after Kaggle download):
        raw_dir/train/images/*.jpg   raw_dir/train/masks/*.png
        raw_dir/val/images/*.jpg     raw_dir/val/masks/*.png
        raw_dir/test/images/*.jpg    raw_dir/test/masks/*.png

    Output layout:
        out_dir/train/images/   out_dir/train/labels/
        out_dir/val/images/     out_dir/val/labels/
        out_dir/test/images/    out_dir/test/labels/
    """
    import cv2
    import numpy as np
    from tqdm import tqdm

    CLASS_ID = 0  # single class: fingernail

    for split in ["train", "val", "test"]:
        img_src  = raw_dir / split / "images"
        mask_src = raw_dir / split / "masks"

        img_dst  = out_dir / split / "images"
        lbl_dst  = out_dir / split / "labels"

        if not img_src.exists():
            print(f"  [warn] {img_src} not found — skipping split '{split}'")
            continue

        img_dst.mkdir(parents=True, exist_ok=True)
        lbl_dst.mkdir(parents=True, exist_ok=True)

        images = sorted(img_src.glob("*.jpg")) + sorted(img_src.glob("*.png"))
        print(f"  Processing {split}: {len(images)} images …")

        for img_path in tqdm(images, desc=f"  {split}", leave=False):
            stem      = img_path.stem
            mask_path = mask_src / f"{stem}.png"

            # Copy image
            dst_img = img_dst / img_path.name
            if not dst_img.exists():
                shutil.copy2(img_path, dst_img)

            # Convert mask → YOLO polygon
            lbl_path = lbl_dst / f"{stem}.txt"
            if lbl_path.exists():
                continue

            if not mask_path.exists():
                # Try alternate extensions
                alts = list(mask_src.glob(f"{stem}.*"))
                if alts:
                    mask_path = alts[0]
                else:
                    lbl_path.write_text("")   # empty label (no nail visible)
                    continue

            mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            if mask is None:
                lbl_path.write_text("")
                continue

            H, W = mask.shape
            # Threshold: mask pixels > 127 → nail
            binary = (mask > 127).astype(np.uint8) * 255

            contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            lines = []
            for cnt in contours:
                if cv2.contourArea(cnt) < 10:   # skip tiny noise
                    continue
                # Simplify contour slightly
                eps   = 0.002 * cv2.arcLength(cnt, True)
                cnt   = cv2.approxPolyDP(cnt, eps, True)
                pts   = cnt.reshape(-1, 2)
                if len(pts) < 3:
                    continue
                # Normalize to [0, 1]
                coords = []
                for x, y in pts:
                    coords.extend([f"{x / W:.6f}", f"{y / H:.6f}"])
                lines.append(f"{CLASS_ID} " + " ".join(coords))

            lbl_path.write_text("\n".join(lines))


def _write_ds2_yaml(out_dir: Path):
    """Write a data.yaml for YOLO training."""
    yaml_content = f"""# Fingernail segmentation — converted from binary masks (CC0)
# Source: https://www.kaggle.com/datasets/muhammadhammad261/nail-segmentation-dataset

path: {out_dir.resolve()}
train: train/images
val:   val/images
test:  test/images

nc: 1
names:
  0: fingernail
"""
    (out_dir / "data.yaml").write_text(yaml_content)


# ──────────────────────────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Download public fingernail datasets for YOLO")
    parser.add_argument("--ds1", action="store_true", help="Download dataset 1 (YOLO-format, 1.36 GB)")
    parser.add_argument("--ds2", action="store_true", help="Download dataset 2 (binary masks → YOLO, 234 MB)")
    parser.add_argument("--all", action="store_true", help="Download both datasets")
    args = parser.parse_args()

    if not (args.ds1 or args.ds2 or args.all):
        # Default: download both
        args.all = True

    _check_kaggle_credentials()

    if args.all or args.ds2:
        download_ds2()   # smaller / cleaner — do first

    if args.all or args.ds1:
        download_ds1()   # larger YOLO-format dataset

    print("\n══════════════════════════════════════════════════════")
    print("  All done!  Dataset locations:")
    if args.all or args.ds2:
        print(f"    DS2 (converted): {DS2_DIR}")
        print(f"             YAML : {DS2_DIR / 'data.yaml'}")
    if args.all or args.ds1:
        print(f"    DS1 (YOLO fmt): {DS1_DIR}")
        print(f"             YAML : {DS1_DIR / 'data.yaml'}")
    print("\n  To train YOLO:")
    print("    yolo task=segment mode=train model=yolo11n-seg.pt data=<path/to/data.yaml> epochs=50")
    print("══════════════════════════════════════════════════════\n")


if __name__ == "__main__":
    main()
