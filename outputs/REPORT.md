# Paddy Field Flood Extent Mapping Report

## Dataset

This quick build uses the public Sen1Floods11 hand-labeled Sentinel-1 flood mapping dataset from Cloud to Street. The original assignment says paddy field flood mapping; Sen1Floods11 is the closest fast public SAR flood benchmark found for the requested binary flooded/non-flooded pixel classifier. The same workflow can be transferred to a paddy-only AOI dataset when one is available.

Source bucket:

`https://storage.googleapis.com/sen1floods11/`

Downloaded subset:

- 14 paired Sentinel-1 and hand-label scenes
- Train scenes: 10
- Held-out test scenes: 4

## Method

Each 512 x 512 scene has two Sentinel-1 backscatter bands:

- VV
- VH

For each pixel, the classifier uses:

- raw VV and VH intensity
- 3 x 3 local mean for VV and VH
- 3 x 3 local standard deviation for VV and VH

Invalid labels are removed. The label mapping is:

- `0`: non-flooded
- `1`: flooded
- `-1`: invalid or unlabeled

The model is a pixel-wise binary Random Forest classifier trained on sampled pixels from training scenes and evaluated on every valid labeled pixel from held-out scenes.

## Random Forest Parameters

- `n_estimators=100`
- `max_depth=18`
- `max_features="sqrt"`
- `min_samples_leaf=2`
- `class_weight="balanced_subsample"`
- `random_state=42`
- `n_jobs=-1`

## Held-Out Scene Results

- Overall accuracy: **0.9402**
- Cohen's Kappa: **0.7305**

Confusion matrix rows are actual classes and columns are predicted classes:

| | Pred non-flood | Pred flood |
|---|---:|---:|
| Actual non-flood | 725403 | 39006 |
| Actual flood | 12461 | 83368 |

## Outputs

- `outputs/random_forest_flood_classifier.joblib`
- `outputs/metrics.csv`
- `outputs/per_scene_metrics.csv`
- `outputs/confusion_matrix.csv`
- `outputs/feature_importance.csv`
- `outputs/feature_importance.png`
- `outputs/*_prediction_map.png`
