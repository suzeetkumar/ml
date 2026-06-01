from pathlib import Path

import pandas as pd
import streamlit as st


ROOT = Path(__file__).parent
OUTPUTS = ROOT / "outputs"

st.set_page_config(page_title="Paddy Flood Mapping", layout="wide")

st.title("Paddy Field Flood Extent Mapping")
st.caption("Pixel-wise binary classification using Sentinel-1 backscatter features")

metrics_path = OUTPUTS / "metrics.csv"
per_scene_path = OUTPUTS / "per_scene_metrics.csv"
confusion_path = OUTPUTS / "confusion_matrix.csv"
importance_path = OUTPUTS / "feature_importance.csv"
report_path = OUTPUTS / "REPORT.md"

if not metrics_path.exists():
    st.error("Outputs not found. Run `python download_data.py` and `python train_rf_classifier.py` first.")
    st.stop()

metrics = pd.read_csv(metrics_path).set_index("metric")["value"]
per_scene = pd.read_csv(per_scene_path)
confusion = pd.read_csv(confusion_path, index_col=0)
importance = pd.read_csv(importance_path)

col1, col2, col3 = st.columns(3)
col1.metric("Overall Accuracy", f"{metrics['overall_accuracy']:.4f}")
col2.metric("Cohen's Kappa", f"{metrics['kappa']:.4f}")
col3.metric("Held-out Scenes", str(len(per_scene)))

tab1, tab2, tab3, tab4 = st.tabs(
    ["Results", "Prediction Map", "Feature Importance", "Report"]
)

with tab1:
    st.subheader("Held-out scene metrics")
    st.dataframe(
        per_scene.style.format(
            {
                "overall_accuracy": "{:.4f}",
                "kappa": "{:.4f}",
            }
        ),
        width="stretch",
        hide_index=True,
    )
    st.subheader("Confusion matrix")
    st.dataframe(confusion, width="stretch")

with tab2:
    st.subheader("Reference vs Random Forest prediction")
    maps = sorted(OUTPUTS.glob("*_prediction_map.png"))
    if maps:
        st.image(str(maps[0]), width="stretch")
    else:
        st.info("No prediction map PNG found in outputs.")

with tab3:
    st.subheader("Random Forest feature importance")
    st.bar_chart(importance.set_index("feature")["importance"], horizontal=True)
    feature_png = OUTPUTS / "feature_importance.png"
    if feature_png.exists():
        st.image(str(feature_png), width="stretch")

with tab4:
    st.markdown(report_path.read_text())
