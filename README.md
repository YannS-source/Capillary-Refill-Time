# Capillary Refill Time

Contact-free measurement of **Capillary Refill Time (CRT)** from a short
smartphone video. A clinician presses a black bar onto a fingernail to blanch
it, then lifts it; CRT is the time the nail takes to recover its normal
redness.

## Pipeline

1. **YOLO11n-seg** (fine-tuned on a public fingernail dataset) segments the
   nail in every frame.
2. **`crt_pipeline.py`** converts the nail region to CIE-Lab `a*` (redness),
   detects the bar-release instant `t0`, and reports CRT as the time to
   recover 92 % of the blanch → reperfusion amplitude.

## Install

```bash
pip install -r requirements.txt
```

## Run on your own videos

Drop one or more `.MOV` / `.mp4` files into the repo root, then:

```bash
python crt_pipeline.py
```

For each video, `crt_out/` gets:

| File                    | Content                                          |
|-------------------------|--------------------------------------------------|
| `<name>_annotated.mp4`  | original video + nail/bar overlay + live timer   |
| `<name>_signal.png`     | redness trace with `t0` and CRT markers          |
| `<name>_signal.csv`     | per-frame measurements                           |
| `summary.png`           | side-by-side of all processed videos             |

Example output:

![summary](crt_out/summary.png)

The fine-tuned weights ship with the repo at
`YOLO_Fine_Tune/weights/best.pt`, so the pipeline runs out of the box.

## Re-train the nail segmenter (optional)

```bash
# 1. download the public dataset (needs a Kaggle API token in ~/.kaggle/kaggle.json)
python YOLO_Fine_Tune/Public_Data/download_datasets.py --ds2

# 2. fine-tune
python YOLO_Fine_Tune/train_yolo.py --epochs 50

# 3. plot
python YOLO_Fine_Tune/make_summary_figure.py
```

## Method

We fine-tuned **YOLO11n-seg** from its COCO checkpoint on the public
**Nail Segmentation Dataset** by *muhammadhammad261* on Kaggle (CC0 license,
7 012 images: 5 620 train / 690 val / 702 test). The dataset ships as binary
PNG masks; `download_datasets.py` downloads it and converts each mask into
YOLO polygon labels via OpenCV contour extraction
(`cv2.findContours` + `approxPolyDP`). Training ran for 50 epochs at
640 × 640 with default Ultralytics augmentations.

**Held-out test-set accuracy:** Box mAP@50 = 0.975, Mask mAP@50 = 0.971,
Box precision = 0.963, Box recall = 0.945.

![training](YOLO_Fine_Tune/weights/grant_summary.png)

At inference, `crt_pipeline.py` does the following per video:

1. **Nail mask** — highest-confidence YOLO prediction per frame.
2. **Bar mask** — dark pixels (HSV V ≤ 70) inside a dilated nail region;
   used only for the red overlay in the annotated video.
3. **Redness signal** — mean CIE-Lab `a*` over nail pixels that are *not* bar,
   smoothed with a 0.30 s moving average.
4. **Baseline** = minimum of the smoothed signal across the first 60 % of
   the *signal samples* (blanched nail under the still bar).
5. **Asymptote** = mean of the curve around its global maximum
   (robust to a trailing drop, e.g. the nail leaving the frame).
6. **`t0`** = first frame after the baseline minimum where the signal crosses
   `baseline + 5 % × amplitude` — the instant the bar starts releasing.
7. **CRT** = time from `t0` until the signal reaches
   `baseline + 92 % × amplitude`. 92 % (rather than 95 %) avoids the slow
   sigmoid tail dominated by lighting drift, while still matching the moment
   a clinician would visually call the nail “refilled”.

All thresholds are named constants at the top of `crt_pipeline.py`.

## License

MIT — see [`LICENSE`](LICENSE).
