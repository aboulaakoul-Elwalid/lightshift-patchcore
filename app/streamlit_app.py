"""Testing page: score several images at once under a chosen lighting.

A thin client of the FastAPI demo (app/main.py), so no second copy of the model is loaded.

Run (API on :8023 first):  streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import base64
import os
from pathlib import Path

import requests
import streamlit as st

API = os.environ.get("LIGHTSHIFT_API", "http://127.0.0.1:8023")
SAMPLES = Path(__file__).resolve().parent / "static" / "samples"
PIPES = {"vanilla": "Vanilla", "b3": "B3 (new threshold)", "b2_b3": "B2 + B3"}

st.set_page_config(page_title="LightShift test bench", layout="wide")


def call(method: str, path: str, **kw) -> dict:
    try:
        r = requests.request(method, API + path, timeout=180, **kw)
        r.raise_for_status()
        out = r.json()
    except (requests.RequestException, ValueError) as e:
        st.error(f"The scoring service did not answer: {e}")
        st.stop()
    if "error" in out:
        st.error(out["error"])
        st.stop()
    return out


def png(data_url: str) -> bytes:
    return base64.b64decode(data_url.split(",", 1)[1])


meta = call("GET", "/api/meta")

st.title("LightShift test bench")
st.caption("Calibrate on normal photos of a new lighting, then compare the three pipelines on as many images as you like.")

with st.sidebar:
    st.header("1. Part and lighting")
    category = st.selectbox("Category", meta["categories"])
    family = st.selectbox("Simulated lighting", ["none", *meta["families"]], index=2)
    severity = st.slider("Severity", 1, 5, 4, disabled=family == "none")
    st.header("2. Calibration")
    source = st.radio("Normal photos", ["Built-in", "Upload my own"])
    own = []
    if source == "Built-in":
        k = st.slider("How many (k)", 2, meta["builtin_normals"][category], 10)
    else:
        own = st.file_uploader("Defect-free photos only", type=["png", "jpg", "jpeg"], accept_multiple_files=True) or []
        k = len(own)
    if k < 9:
        st.warning("Below 9 photos the 10% false-alarm guarantee does not hold.")

st.subheader("Images to test")
samples = sorted(p.name for p in SAMPLES.glob(f"{category}_*.png"))
picked = st.multiselect("Samples", samples, default=samples, key=f"samples_{category}")
uploads = st.file_uploader("Or add your own", type=["png", "jpg", "jpeg"], accept_multiple_files=True, key="tests") or []

if st.button("Run test", type="primary"):
    images = [(n, (SAMPLES / n).read_bytes()) for n in picked] + [(u.name, u.getvalue()) for u in uploads]
    if not images:
        st.warning("Choose at least one image.")
        st.stop()
    if source == "Upload my own" and len(own) < 2:
        st.warning("Upload at least 2 normal photos.")
        st.stop()
    condition = {"category": category, "family": family, "severity": severity}
    with st.spinner("Calibrating..."):
        cal = call(
            "POST", "/api/calibrate",
            data={**condition, "k": k, "use_builtin": source == "Built-in"},
            files=[("files", (u.name, u.getvalue())) for u in own] or None,
        )

    st.subheader("Thresholds")
    a, b, c = st.columns(3)
    a.metric("Original", f"{cal['threshold_source']:.3f}")
    b.metric("B3", f"{cal['threshold_b3']:.3f}")
    c.metric("B2 + B3", f"{cal['threshold_b2b3']:.3f}")
    st.caption(f"n = {cal['n']} calibration photos, rank k = {cal['rank_k']}, feature drift = {cal['drift']:.3f}")

    rows, details = [], []
    bar = st.progress(0.0, "Scoring...")
    for i, (name, blob) in enumerate(images):
        res = call("POST", "/api/predict", data={**condition, "calib_id": cal["calib_id"]}, files={"file": (name, blob)})
        row = {"image": name}
        for key, label in PIPES.items():
            p = res["pipelines"][key]
            row[label] = f"{p['verdict'].upper()}  {p['score']:.3f}"
        rows.append(row)
        details.append((name, res))
        bar.progress((i + 1) / len(images), f"Scored {i + 1} of {len(images)}")
    bar.empty()

    st.subheader("Verdicts")
    st.dataframe(rows, hide_index=True, width="stretch")
    st.caption("Each cell is the verdict and the image score; the score is compared with that pipeline's threshold.")

    st.subheader("Heatmaps")
    for name, res in details:
        with st.expander(name, expanded=len(details) <= 3):
            x, y, z = st.columns(3)
            x.image(png(res["shifted_png"]), caption="Image under this lighting")
            y.image(png(res["pipelines"]["vanilla"]["overlay_png"]), caption="Vanilla heatmap")
            z.image(png(res["pipelines"]["b2_b3"]["overlay_png"]), caption="B2 aligned heatmap")
