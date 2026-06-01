from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from scipy.ndimage import uniform_filter
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix


RANDOM_STATE = 42
TRAIN_PIXEL_CAP_PER_CLASS_PER_SCENE = 6000
TEST_SCENE_FRACTION = 0.3
FEATURE_NAMES = [
    "VV",
    "VH",
    "VV_mean_3x3",
    "VV_std_3x3",
    "VH_mean_3x3",
    "VH_std_3x3",
]


def window_mean_std(image):
    finite = np.isfinite(image)
    filled = np.where(finite, image, 0.0).astype("float32")
    weights = finite.astype("float32")
    count = uniform_filter(weights, size=3, mode="nearest") * 9.0
    summed = uniform_filter(filled, size=3, mode="nearest") * 9.0
    summed_sq = uniform_filter(filled * filled, size=3, mode="nearest") * 9.0
    mean = summed / np.maximum(count, 1.0)
    variance = summed_sq / np.maximum(count, 1.0) - mean * mean
    std = np.sqrt(np.maximum(variance, 0.0))
    mean[count == 0] = np.nan
    std[count == 0] = np.nan
    return mean, std


def read_scene(scene_id):
    s1_path = Path("data/raw/S1Hand") / f"{scene_id}_S1Hand.tif"
    label_path = Path("data/raw/LabelHand") / f"{scene_id}_LabelHand.tif"
    with rasterio.open(s1_path) as source:
        s1 = source.read().astype("float32")
        profile = source.profile
    with rasterio.open(label_path) as source:
        labels = source.read(1).astype("int16")
    vv, vh = s1[0], s1[1]
    vv_mean, vv_std = window_mean_std(vv)
    vh_mean, vh_std = window_mean_std(vh)
    features = np.stack([vv, vh, vv_mean, vv_std, vh_mean, vh_std], axis=-1)
    valid = np.isfinite(features).all(axis=-1) & np.isin(labels, [0, 1])
    return features, labels, valid, profile


def sample_scene_pixels(features, labels, valid, rng):
    x_parts = []
    y_parts = []
    for cls in [0, 1]:
        rows, cols = np.where(valid & (labels == cls))
        if len(rows) == 0:
            continue
        take = min(TRAIN_PIXEL_CAP_PER_CLASS_PER_SCENE, len(rows))
        choice = rng.choice(len(rows), size=take, replace=False)
        x_parts.append(features[rows[choice], cols[choice]])
        y_parts.append(labels[rows[choice], cols[choice]])
    if not x_parts:
        return np.empty((0, len(FEATURE_NAMES))), np.empty((0,), dtype="int16")
    return np.vstack(x_parts), np.concatenate(y_parts)


def split_scenes(scene_ids):
    ordered = sorted(scene_ids)
    test_count = max(2, round(len(ordered) * TEST_SCENE_FRACTION))
    return ordered[:-test_count], ordered[-test_count:]


def save_prediction_map(scene_id, labels, valid, prediction):
    output = np.full(labels.shape, -1, dtype="int16")
    output[valid] = prediction
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    axes[0].imshow(np.ma.masked_where(labels < 0, labels), cmap="Blues", vmin=0, vmax=1)
    axes[0].set_title("Reference")
    axes[1].imshow(np.ma.masked_where(output < 0, output), cmap="Blues", vmin=0, vmax=1)
    axes[1].set_title("RF prediction")
    for axis in axes:
        axis.axis("off")
    fig.suptitle(scene_id)
    Path("outputs").mkdir(exist_ok=True)
    fig.tight_layout()
    fig.savefig(Path("outputs") / f"{scene_id}_prediction_map.png", dpi=160)
    plt.close(fig)


def main():
    rng = np.random.default_rng(RANDOM_STATE)
    scene_ids = [
        line.strip()
        for line in Path("data/scene_ids.txt").read_text().splitlines()
        if line.strip()
    ]
    train_scenes, test_scenes = split_scenes(scene_ids)
    x_train_parts = []
    y_train_parts = []
    scene_rows = []
    for scene_id in train_scenes:
        features, labels, valid, _ = read_scene(scene_id)
        x_scene, y_scene = sample_scene_pixels(features, labels, valid, rng)
        x_train_parts.append(x_scene)
        y_train_parts.append(y_scene)
        scene_rows.append(
            {
                "scene": scene_id,
                "split": "train",
                "valid_pixels": int(valid.sum()),
                "flood_pixels": int(((labels == 1) & valid).sum()),
                "non_flood_pixels": int(((labels == 0) & valid).sum()),
                "sampled_pixels": int(len(y_scene)),
            }
        )
    x_train = np.vstack(x_train_parts)
    y_train = np.concatenate(y_train_parts)
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=18,
        max_features="sqrt",
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )
    model.fit(x_train, y_train)
    all_true = []
    all_pred = []
    per_scene = []
    for index, scene_id in enumerate(test_scenes):
        features, labels, valid, _ = read_scene(scene_id)
        x_test = features[valid]
        y_test = labels[valid]
        pred = model.predict(x_test)
        all_true.append(y_test)
        all_pred.append(pred)
        acc = accuracy_score(y_test, pred)
        kappa = cohen_kappa_score(y_test, pred)
        per_scene.append(
            {
                "scene": scene_id,
                "split": "test",
                "valid_pixels": int(valid.sum()),
                "flood_pixels": int(((labels == 1) & valid).sum()),
                "non_flood_pixels": int(((labels == 0) & valid).sum()),
                "overall_accuracy": acc,
                "kappa": kappa,
            }
        )
        scene_rows.append(
            {
                "scene": scene_id,
                "split": "test",
                "valid_pixels": int(valid.sum()),
                "flood_pixels": int(((labels == 1) & valid).sum()),
                "non_flood_pixels": int(((labels == 0) & valid).sum()),
                "sampled_pixels": int(valid.sum()),
            }
        )
        if index == 0:
            save_prediction_map(scene_id, labels, valid, pred)
    y_true = np.concatenate(all_true)
    y_pred = np.concatenate(all_pred)
    overall_accuracy = accuracy_score(y_true, y_pred)
    kappa = cohen_kappa_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    output_dir = Path("outputs")
    output_dir.mkdir(exist_ok=True)
    joblib.dump(model, output_dir / "random_forest_flood_classifier.joblib", compress=3)
    pd.DataFrame(scene_rows).to_csv(output_dir / "scene_summary.csv", index=False)
    pd.DataFrame(per_scene).to_csv(output_dir / "per_scene_metrics.csv", index=False)
    pd.DataFrame(
        {
            "metric": ["overall_accuracy", "kappa"],
            "value": [overall_accuracy, kappa],
        }
    ).to_csv(output_dir / "metrics.csv", index=False)
    pd.DataFrame(
        cm,
        index=["actual_non_flood", "actual_flood"],
        columns=["pred_non_flood", "pred_flood"],
    ).to_csv(output_dir / "confusion_matrix.csv")
    importances = pd.DataFrame(
        {"feature": FEATURE_NAMES, "importance": model.feature_importances_}
    ).sort_values("importance", ascending=False)
    importances.to_csv(output_dir / "feature_importance.csv", index=False)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(importances["feature"], importances["importance"])
    ax.set_ylabel("Random Forest importance")
    ax.set_title("Backscatter window features")
    ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    fig.savefig(output_dir / "feature_importance.png", dpi=160)
    plt.close(fig)
    report = f"""# Paddy Field Flood Extent Mapping Report

## Dataset

This quick build uses the public Sen1Floods11 hand-labeled Sentinel-1 flood mapping dataset from Cloud to Street. The original assignment says paddy field flood mapping; Sen1Floods11 is the closest fast public SAR flood benchmark found for the requested binary flooded/non-flooded pixel classifier. The same workflow can be transferred to a paddy-only AOI dataset when one is available.

Source bucket:

`https://storage.googleapis.com/sen1floods11/`

Downloaded subset:

- {len(scene_ids)} paired Sentinel-1 and hand-label scenes
- Train scenes: {len(train_scenes)}
- Held-out test scenes: {len(test_scenes)}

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

- Overall accuracy: **{overall_accuracy:.4f}**
- Cohen's Kappa: **{kappa:.4f}**

Confusion matrix rows are actual classes and columns are predicted classes:

| | Pred non-flood | Pred flood |
|---|---:|---:|
| Actual non-flood | {cm[0, 0]} | {cm[0, 1]} |
| Actual flood | {cm[1, 0]} | {cm[1, 1]} |

## Outputs

- `outputs/random_forest_flood_classifier.joblib`
- `outputs/metrics.csv`
- `outputs/per_scene_metrics.csv`
- `outputs/confusion_matrix.csv`
- `outputs/feature_importance.csv`
- `outputs/feature_importance.png`
- `outputs/*_prediction_map.png`
"""
    (output_dir / "REPORT.md").write_text(report)
    print(report)


if __name__ == "__main__":
    main()
