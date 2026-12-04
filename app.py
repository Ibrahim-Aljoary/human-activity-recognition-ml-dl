"""Browse held-out sensor windows and compare model predictions."""
import json
from pathlib import Path

import joblib
import numpy as np
import streamlit as st
import torch

from har import summary_features
from model import ActivityCNN

RESULTS = Path(__file__).resolve().parent / "results"
st.set_page_config(page_title="Phone Activity Recognition", layout="centered")
st.title("Phone Activity Recognition")
st.write("Compare two classifiers on smartphone sensor recordings from held-out participants.")

if not all((RESULTS / name).exists() for name in ("demo.npz", "metrics.json", "forest.joblib", "cnn.pt")):
    st.info("Run python har.py and python train.py to generate the demo results.")
    st.stop()

report = json.loads((RESULTS / "metrics.json").read_text(encoding="utf-8"))
labels = report["labels"]


@st.cache_resource
def load_models():
    forest = joblib.load(RESULTS / "forest.joblib")
    cnn = ActivityCNN()
    cnn.load_state_dict(torch.load(RESULTS / "cnn.pt", map_location="cpu", weights_only=True))
    return forest, cnn.eval()


with np.load(RESULTS / "demo.npz") as data:
    actual, signals, mean, std = (data[key] for key in ("actual", "signals", "mean", "std"))
activity = st.selectbox("Activity", labels)
choices = np.flatnonzero(actual == labels.index(activity))
sample = st.selectbox("Held-out example", range(len(choices)), format_func=lambda i: f"Recording {i + 1}")
index = choices[sample]
forest, cnn = load_models()
window = signals[index:index + 1]
forest_label = forest.predict(summary_features(window))[0]
with torch.inference_mode():
    cnn_label = cnn(torch.from_numpy((window - mean) / std)).argmax(dim=1).item()
columns = st.columns(3)
for column, title, value in zip(columns, ("Actual activity", "Random Forest", "1D CNN"),
                                (actual[index], forest_label, cnn_label)):
    column.markdown(f"**{title}**")
    column.write(labels[value])

sensor = st.selectbox("Sensor signal", ("Total acceleration", "Body acceleration", "Body gyroscope"))
offset = ("Total acceleration", "Body acceleration", "Body gyroscope").index(sensor) * 3
unit = "rad/s" if sensor == "Body gyroscope" else "g"
chart = {axis: signals[index, offset + channel] for channel, axis in enumerate("XYZ")}
chart["Time (s)"] = np.arange(window.shape[-1]) / 50
st.line_chart(chart, x="Time (s)", y=list("XYZ"), y_label=unit)

st.subheader("Held-out test results")
st.table([{"Model": name, "Accuracy": f"{metrics['accuracy']:.2%}",
           "Macro-F1": f"{metrics['macro_f1']:.4f}"}
          for name, metrics in report["models"].items()])
model = st.selectbox("Confusion matrix", list(report["models"]))
matrix = report["models"][model]["confusion_matrix"]
st.caption("Rows are actual classes and columns are model predictions.")
st.table([{"Actual": label, **dict(zip(labels, counts))} for label, counts in zip(labels, matrix)])
