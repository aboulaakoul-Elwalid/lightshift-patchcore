""""Test d'images" tab: score several images at once under a chosen lighting.

A thin client of the FastAPI demo (app/main.py), so no second copy of the model is loaded.

Loaded by src/dashboard.py (the API on :8023 must be running).
"""
from __future__ import annotations

import base64
import os
from pathlib import Path

import requests
import streamlit as st

API = os.environ.get("LIGHTSHIFT_API", "http://127.0.0.1:8023")
SAMPLES = Path(__file__).resolve().parent / "static" / "samples"
PIPES = {"vanilla": "Vanilla", "b3": "B3 (nouveau seuil)", "b2_b3": "B2 + B3"}
VERDICTS = {"anomaly": "ANOMALIE", "normal": "NORMAL"}


def call(method: str, path: str, **kw) -> dict:
    try:
        r = requests.request(method, API + path, timeout=180, **kw)
        r.raise_for_status()
        out = r.json()
    except (requests.RequestException, ValueError) as e:
        st.error(f"Le service de scoring ne répond pas : {e}")
        st.stop()
    if "error" in out:
        st.error(out["error"])
        st.stop()
    return out


def png(data_url: str) -> bytes:
    return base64.b64decode(data_url.split(",", 1)[1])


meta = call("GET", "/api/meta")

st.title("Test d'images")
st.caption("Calibrez sur des photos normales du nouvel éclairage, puis comparez les trois pipelines sur vos images.")

with st.sidebar:
    st.header("1. Pièce et éclairage")
    category = st.selectbox("Catégorie", meta["categories"])
    family = st.selectbox("Éclairage simulé", ["none", *meta["families"]], index=2)
    severity = st.slider("Sévérité", 1, 5, 4, disabled=family == "none")
    st.header("2. Calibration")
    source = st.radio("Photos normales", ["Intégrées", "Mes photos"])
    own = []
    if source == "Intégrées":
        k = st.slider("Nombre (k)", 2, meta["builtin_normals"][category], 10)
    else:
        own = st.file_uploader("Photos sans défaut uniquement", type=["png", "jpg", "jpeg"], accept_multiple_files=True) or []
        k = len(own)
    if k < 9:
        st.warning("En dessous de 9 photos, la garantie de 10 % de fausses alarmes ne tient pas.")

st.subheader("Images à tester")
samples = sorted(p.name for p in SAMPLES.glob(f"{category}_*.png"))
picked = st.multiselect("Exemples", samples, default=samples, key=f"samples_{category}")
uploads = st.file_uploader("Ou ajoutez les vôtres", type=["png", "jpg", "jpeg"], accept_multiple_files=True, key="tests") or []

if st.button("Lancer le test", type="primary"):
    images = [(n, (SAMPLES / n).read_bytes()) for n in picked] + [(u.name, u.getvalue()) for u in uploads]
    if not images:
        st.warning("Choisissez au moins une image.")
        st.stop()
    if source == "Mes photos" and len(own) < 2:
        st.warning("Ajoutez au moins 2 photos normales.")
        st.stop()
    condition = {"category": category, "family": family, "severity": severity}
    with st.spinner("Calibration..."):
        cal = call(
            "POST", "/api/calibrate",
            data={**condition, "k": k, "use_builtin": source == "Intégrées"},
            files=[("files", (u.name, u.getvalue())) for u in own] or None,
        )

    st.subheader("Seuils")
    a, b, c = st.columns(3)
    a.metric("Origine", f"{cal['threshold_source']:.3f}")
    b.metric("B3", f"{cal['threshold_b3']:.3f}")
    c.metric("B2 + B3", f"{cal['threshold_b2b3']:.3f}")
    st.caption(f"n = {cal['n']} photos de calibration, rang k = {cal['rank_k']}, dérive des caractéristiques = {cal['drift']:.3f}")

    rows, details = [], []
    bar = st.progress(0.0, "Scoring...")
    for i, (name, blob) in enumerate(images):
        res = call("POST", "/api/predict", data={**condition, "calib_id": cal["calib_id"]}, files={"file": (name, blob)})
        row = {"image": name}
        for key, label in PIPES.items():
            p = res["pipelines"][key]
            row[label] = f"{VERDICTS[p['verdict']]}  {p['score']:.3f}"
        rows.append(row)
        details.append((name, res))
        bar.progress((i + 1) / len(images), f"{i + 1} / {len(images)} images")
    bar.empty()

    st.subheader("Verdicts")
    st.dataframe(rows, hide_index=True, width="stretch")
    st.caption("Chaque case donne le verdict et le score de l'image, comparé au seuil du pipeline.")

    st.subheader("Cartes de chaleur")
    for name, res in details:
        with st.expander(name, expanded=len(details) <= 3):
            x, y, z = st.columns(3)
            x.image(png(res["shifted_png"]), caption="Image sous cet éclairage")
            y.image(png(res["pipelines"]["vanilla"]["overlay_png"]), caption="Carte vanilla")
            z.image(png(res["pipelines"]["b2_b3"]["overlay_png"]), caption="Carte après alignement B2")
