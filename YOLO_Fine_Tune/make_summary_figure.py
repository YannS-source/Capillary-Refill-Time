"""Build a simple figure summarising fine-tuning results.

Reads results.csv (Ultralytics training history) from ./weights/ and writes
grant_summary.png next to it.

Layout (1 x 3):
    [ Validation mAP | Train/val losses | Held-out test metrics ]
"""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

WEIGHTS_DIR = Path(__file__).resolve().parent / "weights"
CSV         = WEIGHTS_DIR / "results.csv"
OUT         = WEIGHTS_DIR / "grant_summary.png"

# ---- Training history ----
df = pd.read_csv(CSV)

# Final held-out test-set metrics (from `yolo val ... split=test`)
TEST_METRICS = {
    "Box mAP@50":      0.975,
    "Box mAP@50-95":   0.752,
    "Mask mAP@50":     0.971,
    "Mask mAP@50-95":  0.692,
    "Box Precision":   0.963,
    "Box Recall":      0.945,
}

# ---- Figure ----
fig, axes = plt.subplots(1, 3, figsize=(18, 5), constrained_layout=True)

# mAP curves
ax = axes[0]
ax.plot(df["epoch"], df["metrics/mAP50(B)"],    label="Box mAP@50",     lw=2, color="#1f77b4")
ax.plot(df["epoch"], df["metrics/mAP50-95(B)"], label="Box mAP@50-95",  lw=2, color="#1f77b4", ls="--")
ax.plot(df["epoch"], df["metrics/mAP50(M)"],    label="Mask mAP@50",    lw=2, color="#ff7f0e")
ax.plot(df["epoch"], df["metrics/mAP50-95(M)"], label="Mask mAP@50-95", lw=2, color="#ff7f0e", ls="--")
ax.set_xlabel("Epoch"); ax.set_ylabel("mAP")
ax.set_title("Validation mAP over training")
ax.set_ylim(0.4, 1.0); ax.grid(alpha=0.3)
ax.legend(fontsize=9, loc="lower right")

# Losses
ax = axes[1]
ax.plot(df["epoch"], df["train/box_loss"], label="train box",  lw=2, color="#1f77b4")
ax.plot(df["epoch"], df["train/seg_loss"], label="train seg",  lw=2, color="#ff7f0e")
ax.plot(df["epoch"], df["val/box_loss"],   label="val box",    lw=2, color="#1f77b4", ls="--")
ax.plot(df["epoch"], df["val/seg_loss"],   label="val seg",    lw=2, color="#ff7f0e", ls="--")
ax.set_xlabel("Epoch"); ax.set_ylabel("Loss")
ax.set_title("Training & validation losses")
ax.grid(alpha=0.3); ax.legend(fontsize=9)

# Held-out test metrics
ax = axes[2]
names  = list(TEST_METRICS.keys())[::-1]
values = [TEST_METRICS[n] for n in names]
colors = ["#2ca02c" if "Precision" in n or "Recall" in n
          else "#ff7f0e" if "Mask" in n else "#1f77b4" for n in names]
bars   = ax.barh(names, values, color=colors)
for b, v in zip(bars, values):
    ax.text(v + 0.01, b.get_y() + b.get_height() / 2, f"{v:.3f}",
            va="center", fontsize=10)
ax.set_xlim(0, 1.05); ax.set_xlabel("Score")
ax.set_title("Held-out test set  (702 images)")
ax.grid(alpha=0.3, axis="x")

fig.suptitle(
    "YOLO11n-seg fine-tuned for fingernail segmentation (CRT pipeline)",
    fontsize=13, fontweight="bold"
)

fig.savefig(OUT, dpi=200, bbox_inches="tight")
print(f"Saved: {OUT}")

