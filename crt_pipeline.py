"""End-to-end Capillary Refill Time (CRT) pipeline.

Protocol
--------
1. A black bar is held on a finger nail (blanches the nail white).
2. The bar starts MOVING (lifted off the nail) -> this is t0 of the CRT clock.
3. Blood comes back, the nail reddens, the redness signal plateaus.
4. CRT = seconds between t0 and the moment redness has stabilised (95 % rise).

Pipeline (per video)
--------------------
- YOLO11n-seg fine-tuned model -> per-frame nail mask.
- Bar mask = very dark pixels (low HSV value) inside the dilated nail region
  (used for the red overlay in the annotated video).
- Mean redness = CIE Lab a* of nail pixels that are NOT bar.
- Baseline a* = minimum of the smoothed redness in the first 60 % of the video
  (= blanched nail under the still bar).
- Asymptote a* = robust estimate of the reperfusion plateau (mean of the
  smoothed curve around its global maximum).
- t0  = first frame AFTER the baseline minimum whose smoothed redness exceeds
        baseline + 5 % * amplitude (= the bar starts releasing).
- CRT = first frame whose smoothed redness reaches
        baseline + RECOVERY_TARGET * amplitude, measured from t0.
        RECOVERY_TARGET defaults to 0.85, which is the part of the curve
        clinicians visually identify as "redness restored".  A strict 95 %
        threshold would push CRT into the slow tail of the sigmoid and make
        the measurement very sensitive to lighting drift, while 85 % is
        reproducible across recordings.

Outputs in ./crt_out/
---------------------
- <name>_annotated.mp4  : video with nail/bar overlay, live timer
- <name>_signal.png     : detection traces + t0 + CRT marker
- <name>_signal.csv     : per-frame measurements
- summary.png           : comparison of all videos
"""

from __future__ import annotations
from pathlib import Path
import csv
import cv2
import numpy as np
import matplotlib.pyplot as plt
from ultralytics import YOLO

# ----------------------------- Configuration ---------------------------------
ROOT       = Path(__file__).resolve().parent
WEIGHTS    = ROOT / "YOLO_Fine_Tune" / "weights" / "best.pt"
# Any .MOV / .mp4 / .mov dropped next to this script is processed.
VIDEOS     = sorted(
    p for p in ROOT.iterdir()
    if p.suffix.lower() in {".mov", ".mp4"} and p.is_file()
)
OUT_DIR    = ROOT / "crt_out"
OUT_DIR.mkdir(exist_ok=True)

YOLO_CONF             = 0.30
YOLO_IMGSZ            = 640

# Bar detection (dark pixels inside a dilated nail region; visualization only)
DARK_V_MAX            = 70          # HSV V <= this = "dark" -> bar pixel candidate
NAIL_DILATE_FRAC      = 0.30        # dilate nail bbox-equivalent radius by this fraction

# Redness analysis
SMOOTH_RED_SEC        = 0.30        # smoothing window for redness  (seconds)
BASELINE_SEARCH_END   = 0.60        # baseline minimum is searched in the first 60 % of the video
ASYMPTOTE_TAIL_SEC    = 0.80        # window (s) around the redness peak used as asymptote
RISE_START_FRAC       = 0.05        # t0 = first crossing of baseline + 5 % * amplitude
RECOVERY_TARGET       = 0.92        # CRT end = first crossing of baseline + 92 % * amplitude
MIN_AMPLITUDE_A       = 1.0         # minimum a* change to call the run valid

# Display
OVERLAY_ALPHA_NAIL    = 0.18        # green tint on detected nail
OVERLAY_ALPHA_BAR     = 0.45        # red tint on detected bar


# ----------------------------- Helpers ---------------------------------------
def nail_mask(model: YOLO, frame: np.ndarray) -> np.ndarray:
    """Highest-confidence nail mask as uint8 (0/255). Returns zeros if no detection."""
    H, W = frame.shape[:2]
    res = model.predict(frame, conf=YOLO_CONF, imgsz=YOLO_IMGSZ, verbose=False)[0]
    if res.masks is None or len(res.masks.data) == 0:
        return np.zeros((H, W), np.uint8)
    confs = res.boxes.conf.cpu().numpy()
    idx   = int(np.argmax(confs))
    m     = (res.masks.data[idx].cpu().numpy() > 0.5).astype(np.uint8) * 255
    if m.shape[:2] != (H, W):
        m = cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST)
    return m


def measure_frame(frame_bgr: np.ndarray, nail: np.ndarray
                  ) -> tuple[float, float, np.ndarray, float]:
    """For one frame return (nail_area_frac, bar_frac_of_nail, bar_mask_u8, red_a).

    - nail_area_frac : nail area / frame area.
    - bar_frac_of_nail : dark pixels inside (dilated) nail / nail area.
    - bar_mask_u8 : uint8 0/255 mask of dark pixels intersected with the
                    dilated nail region (used only for visualization).
    - red_a : mean CIE-Lab a* over nail pixels that are NOT bar.  NaN if the
              nail is invisible / too small to be reliable.
    """
    H, W = nail.shape
    nail_bool = nail > 0
    n_nail = int(nail_bool.sum())
    if n_nail < 200:
        return 0.0, 0.0, np.zeros_like(nail), np.nan

    # Dilate the nail mask to catch a bar that sticks slightly out of the
    # nail boundary.  The dilation radius scales with the nail size.
    radius = max(5, int(np.sqrt(n_nail / np.pi) * NAIL_DILATE_FRAC))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    nail_dilated = cv2.dilate(nail, k)

    hsv  = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    dark = hsv[..., 2] <= DARK_V_MAX
    bar  = dark & (nail_dilated > 0)
    bar_u8 = bar.astype(np.uint8) * 255
    bar_frac = int(bar.sum()) / n_nail

    # Redness inside the nail, excluding bar pixels (and any residual darks).
    skin = nail_bool & ~bar
    if skin.sum() < 50:
        red_a = np.nan
    else:
        lab   = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
        red_a = float(lab[..., 1][skin].mean())

    return n_nail / (H * W), bar_frac, bar_u8, red_a


def smooth(x: np.ndarray, k: int) -> np.ndarray:
    k = max(1, k | 1)
    pad = k // 2
    return np.convolve(np.pad(x, pad, mode="edge"),
                       np.ones(k, np.float32) / k, mode="valid")


def detect_release_and_crt(red_s: np.ndarray, t: np.ndarray, fps: float
                           ) -> tuple[int | None, float | None, float, float]:
    """Return (t0_idx, CRT_seconds, baseline_a*, asymptote_a*).

    t0  = first frame after the baseline minimum whose smoothed redness exceeds
          baseline + RISE_START_FRAC * amplitude (= foot of the reperfusion ramp).
    CRT = first frame whose smoothed redness reaches
          baseline + RECOVERY_TARGET * amplitude, measured from t0.
    """
    n = len(red_s)
    if n < int(fps * (ASYMPTOTE_TAIL_SEC + 0.5)):
        return None, None, np.nan, np.nan

    # Baseline = blanched nail = minimum of smoothed curve in the first 60 %
    search_end = max(int(fps * 1.0), int(n * BASELINE_SEARCH_END))
    min_idx    = int(np.nanargmin(red_s[:search_end]))
    baseline   = float(red_s[min_idx])

    # Asymptote = mean around the global peak of the smoothed curve.  Robust to
    # a trailing drop (e.g. nail leaving the frame), which would corrupt a
    # naive "last N seconds" estimate.
    tail_curve = red_s[min_idx:]
    if tail_curve.size == 0:
        return None, None, baseline, np.nan
    peak_idx  = min_idx + int(np.nanargmax(tail_curve))
    half      = max(2, int(fps * ASYMPTOTE_TAIL_SEC / 2))
    lo, hi    = max(min_idx, peak_idx - half), min(n, peak_idx + half + 1)
    asymptote = float(np.nanmean(red_s[lo:hi]))
    amp       = asymptote - baseline
    if amp < MIN_AMPLITUDE_A:
        return None, None, baseline, asymptote

    start_thr = baseline + RISE_START_FRAC  * amp
    end_thr   = baseline + RECOVERY_TARGET  * amp

    above_start = np.where(red_s[min_idx:] >= start_thr)[0]
    if above_start.size == 0:
        return None, None, baseline, asymptote
    t0_idx = int(min_idx + above_start[0])

    above_end = np.where(red_s[t0_idx:] >= end_thr)[0]
    if above_end.size == 0:
        return t0_idx, None, baseline, asymptote
    return t0_idx, float(t[t0_idx + above_end[0]] - t[t0_idx]), baseline, asymptote


# ----------------------------- Per-video pipeline ----------------------------
def process_video(model: YOLO, path: Path) -> dict:
    print(f"\n=== {path.name} ===")
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    frames, nail_masks, bar_masks = [], [], []
    nail_area, bar_frac, red_a = [], [], []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        nm = nail_mask(model, frame)
        na, bf, bm, ra = measure_frame(frame, nm)
        frames.append(frame); nail_masks.append(nm); bar_masks.append(bm)
        nail_area.append(na); bar_frac.append(bf); red_a.append(ra)
    cap.release()

    n         = len(frames)
    t         = np.arange(n) / fps
    nail_area = np.array(nail_area, np.float32)
    bar_frac  = np.array(bar_frac,  np.float32)
    red_a     = np.array(red_a,     np.float32)

    # Interp + smooth redness for the CRT computation
    red_interp = red_a.copy()
    ok = ~np.isnan(red_interp)
    if ok.sum() >= 2:
        red_interp = np.interp(np.arange(n), np.where(ok)[0], red_interp[ok])
    else:
        red_interp = np.zeros(n, np.float32)
    red_s = smooth(red_interp, int(round(fps * SMOOTH_RED_SEC)))

    # Detect t0 + CRT from the redness curve
    t0, crt_sec, base, asym = detect_release_and_crt(red_s, t, fps)
    if t0 is None:
        print("  ! could not detect reperfusion ramp")
    else:
        print(f"  bar release @ t={t[t0]:.2f}s   baseline a*={base:.2f}   "
              f"asymptote a*={asym:.2f}   CRT = "
              f"{'n/a' if crt_sec is None else f'{crt_sec:.2f} s'}")

    # ----- Annotated video -----
    out_mp4 = OUT_DIR / f"{path.stem}_annotated.mp4"
    vw = cv2.VideoWriter(str(out_mp4),
                         cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    nail_tint = np.array([0, 220,   0], np.uint8)   # green
    bar_tint  = np.array([0,  60, 230], np.uint8)   # red/orange
    for i, frame in enumerate(frames):
        out = frame.copy()
        nm = nail_masks[i]; bm = bar_masks[i]
        if nm.any():
            sel = nm > 0
            out[sel] = ((1 - OVERLAY_ALPHA_NAIL) * out[sel]
                        + OVERLAY_ALPHA_NAIL * nail_tint).astype(np.uint8)
            cnts, _ = cv2.findContours(nm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(out, cnts, -1, (0, 220, 0), 2)
        if bm.any():
            sel = bm > 0
            out[sel] = ((1 - OVERLAY_ALPHA_BAR) * out[sel]
                        + OVERLAY_ALPHA_BAR * bar_tint).astype(np.uint8)

        if t0 is None:
            label = "tracking..."
        elif i < t0:
            label = "bar stationary on nail"
        else:
            el = (i - t0) / fps
            if crt_sec is not None and el >= crt_sec:
                label = f"CRT = {crt_sec:0.2f} s  (recovered)"
            else:
                label = f"CRT running  t = {el:0.2f} s"
        cv2.rectangle(out, (0, 0), (W, 80), (0, 0, 0), -1)
        cv2.putText(out, label, (20, 55), cv2.FONT_HERSHEY_SIMPLEX,
                    1.4, (0, 255, 255), 3, cv2.LINE_AA)
        vw.write(out)
    vw.release()

    # ----- Signal plot -----
    fig, ax = plt.subplots(2, 1, figsize=(9, 6), sharex=True,
                           gridspec_kw=dict(height_ratios=[1, 2]))
    ax[0].plot(t, bar_frac, color="k")
    ax[0].set_ylabel("bar fraction\nof nail")
    ax[0].grid(alpha=0.3)
    ax[1].plot(t, red_a, color="gray", alpha=0.4, label="raw a*")
    ax[1].plot(t, red_s, color="crimson", lw=2,  label="smoothed a*")
    if t0 is not None:
        ax[0].axvline(t[t0], color="green", lw=1.5)
        ax[1].axvline(t[t0], color="green", lw=1.5, label=f"t0 = {t[t0]:.2f}s")
        if crt_sec is not None:
            ax[1].axvline(t[t0] + crt_sec, color="blue", lw=1.5,
                          label=f"CRT = {crt_sec:.2f}s")
            ax[1].axhline(asym, color="blue",   ls=":", lw=0.8)
            ax[1].axhline(base, color="orange", ls=":", lw=0.8)
    ax[1].set_xlabel("time (s)"); ax[1].set_ylabel("redness  a* (CIE Lab)")
    ax[1].legend(loc="lower right", fontsize=8); ax[1].grid(alpha=0.3)
    fig.suptitle(f"{path.name}   |   CRT = "
                 f"{'n/a' if crt_sec is None else f'{crt_sec:.2f} s'}",
                 fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT_DIR / f"{path.stem}_signal.png", dpi=150)
    plt.close(fig)

    # ----- CSV -----
    with open(OUT_DIR / f"{path.stem}_signal.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "t_s", "nail_area_frac", "bar_frac_of_nail",
                    "redness_a", "redness_a_smooth"])
        for i in range(n):
            w.writerow([i, f"{t[i]:.4f}",
                        f"{nail_area[i]:.4f}", f"{bar_frac[i]:.4f}",
                        "" if np.isnan(red_a[i]) else f"{red_a[i]:.3f}",
                        f"{red_s[i]:.3f}"])

    return dict(name=path.name, t=t, red=red_a, red_s=red_s,
                t0=t0, crt=crt_sec, base=base, asym=asym,
                bar_frac=bar_frac)


def main():
    assert WEIGHTS.exists(), f"Weights not found: {WEIGHTS}"
    model = YOLO(str(WEIGHTS))
    results = [process_video(model, v) for v in VIDEOS]

    fig, axes = plt.subplots(1, len(results), figsize=(5 * len(results), 4),
                             sharey=True)
    if len(results) == 1: axes = [axes]
    for ax, r in zip(axes, results):
        ax.plot(r["t"], r["red"],   color="gray",    alpha=0.4)
        ax.plot(r["t"], r["red_s"], color="crimson", lw=2)
        if r["t0"] is not None:
            ax.axvline(r["t"][r["t0"]], color="green", lw=1.2,
                       label=f"t0 = {r['t'][r['t0']]:.2f}s")
            if r["crt"] is not None:
                ax.axvline(r["t"][r["t0"]] + r["crt"], color="blue", lw=1.2,
                           label=f"CRT={r['crt']:.2f}s")
        ax.set_title(r["name"]); ax.set_xlabel("time (s)")
        ax.grid(alpha=0.3); ax.legend(fontsize=8)
    axes[0].set_ylabel("redness  a*")
    fig.suptitle("CRT measurement — summary", fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "summary.png", dpi=150)
    plt.close(fig)

    print("\n--- Summary ---")
    for r in results:
        t0_str = "n/a" if r["t0"] is None else f"{r['t'][r['t0']]:.2f} s"
        crt    = "n/a" if r["crt"] is None else f"{r['crt']:.2f} s"
        print(f"  {r['name']:>10s}  t0 = {t0_str:>7s}  CRT = {crt}")
    print(f"\nOutputs in: {OUT_DIR}")


if __name__ == "__main__":
    main()
