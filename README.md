# Paddy Field Flood Extent Mapping

Pixel-wise binary flood mapping from Sentinel-1 backscatter features.

The requested ML technique is **Pixel-wise Binary Classification**. This project trains a **Random Forest** classifier that labels each valid pixel as flooded or non-flooded using backscatter intensity features and 3 x 3 local window statistics.

## Dataset

The quick-build dataset is **Sen1Floods11**, a public Sentinel-1 flood mapping benchmark with hand-labeled flood masks.

It is not paddy-only. It was selected because it is public, fast to download in small scene chips, contains Sentinel-1 backscatter and pixel flood labels, and supports held-out scene evaluation. The same pipeline can be reused for paddy-only SAR flood labels if available later.

Source:

`https://storage.googleapis.com/sen1floods11/`

## Features

For each labeled pixel:

- `VV`
- `VH`
- `VV_mean_3x3`
- `VV_std_3x3`
- `VH_mean_3x3`
- `VH_std_3x3`

Labels:

- `0`: non-flooded
- `1`: flooded
- `-1`: invalid/unlabeled, excluded from training and testing

## Run

```bash
python -m pip install -r requirements.txt
python download_data.py
python train_rf_classifier.py
```

## Outputs

The training script writes results to `outputs/`:

- `REPORT.md`
- `metrics.csv`
- `per_scene_metrics.csv`
- `confusion_matrix.csv`
- `feature_importance.csv`
- `feature_importance.png`
- `random_forest_flood_classifier.joblib`
- one held-out prediction map PNG

## Evaluation

The scene IDs are split chronologically/alphabetically into training and held-out test scenes. Metrics are computed on all valid labeled pixels from held-out scenes:

- Overall accuracy
- Cohen's Kappa

This avoids evaluating on pixels from the same scenes used for training.

Current quick-run result on 14 downloaded scenes:

- Overall accuracy: `0.9402`
- Cohen's Kappa: `0.7305`
- Train scenes: `10`
- Held-out scenes: `4`
