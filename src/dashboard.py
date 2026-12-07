"""Tableau de bord MLOps avec Streamlit : suivi du modèle LightShift-PatchCore.

Visualise l'évolution des métriques (data/metrics_history.csv, produit par src/periodic_metrics.py)
et détecte la dérive. Le second onglet teste des images une à une.

    streamlit run src/dashboard.py
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

HERE = Path(__file__).resolve().parent
# dépôt : src/dashboard.py ; serveur : tout est à côté de dashboard.py
CSV = next((p for p in (HERE.parent / "data" / "metrics_history.csv", HERE / "data" / "metrics_history.csv") if p.exists()),
           HERE.parent / "data" / "metrics_history.csv")
TEST_PAGE = next((p for p in (HERE / "streamlit_app.py", HERE.parent / "app" / "streamlit_app.py") if p.exists()))

SERIES = [("accuracy", "Accuracy", "blue"), ("precision", "Précision", "green"),
          ("recall", "Rappel", "orange"), ("f1_score", "F1-score", "red")]

st.set_page_config(page_title="Monitoring ML - Tableau de bord", page_icon="📊", layout="wide",
                   initial_sidebar_state="expanded")


@st.cache_data(ttl=10)
def load_metrics(path: str) -> pd.DataFrame:
    """Charge l'historique et convertit la colonne timestamp."""
    df = pd.read_csv(path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df.sort_values(["timestamp", "batch"])


def evolution(df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    for col, name, color in SERIES:
        fig.add_trace(go.Scatter(x=df["timestamp"], y=df[col], mode="lines+markers", name=name,
                                 line=dict(color=color, width=2), marker=dict(size=6)))
    shifted = df[df["severity"] > 0]
    if not shifted.empty:
        fig.add_vline(x=shifted["timestamp"].iloc[0], line_dash="dash", line_color="gray")
        fig.add_annotation(x=shifted["timestamp"].iloc[0], y=0.04, text="début de la dérive d'éclairage",
                           showarrow=False, xanchor="left", font=dict(color="gray"))
    fig.update_layout(title="Performance du modèle au fil des lots", xaxis_title="Date et heure",
                      yaxis_title="Score", yaxis=dict(range=[0, 1.02], tickformat=".2f"), hovermode="x unified",
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                      template="plotly_white")
    return fig


def confusion(df: pd.DataFrame) -> go.Figure:
    """Exercice 1 : matrice de confusion au fil du temps."""
    fig = go.Figure()
    for col, name, color in (("tn", "Vrais négatifs", "#2e7d32"), ("tp", "Vrais positifs", "#1565c0"),
                             ("fp", "Fausses alarmes", "#ef6c00"), ("fn", "Défauts manqués", "#c62828")):
        fig.add_trace(go.Bar(x=df["timestamp"], y=df[col], name=name, marker_color=color))
    fig.update_layout(barmode="stack", yaxis_title="Images par lot", hovermode="x unified", template="plotly_white",
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))
    return fig


def monitoring() -> None:
    st.title("📊 Tableau de bord MLOps : suivi des performances du modèle")
    st.markdown("Évolution des métriques d'un détecteur d'anomalies **PatchCore** (MVTec AD). Une dérive "
                "d'éclairage **artificielle** est introduite à partir du 9ᵉ lot pour simuler une dégradation.")

    st.sidebar.header("Paramètres")
    auto = st.sidebar.checkbox("Actualisation automatique (toutes les 10 s)", value=False)
    if not CSV.exists():
        st.error("Fichier data/metrics_history.csv introuvable. Exécutez d'abord src/periodic_metrics.py.")
        st.stop()
    full = load_metrics(str(CSV))
    category = st.sidebar.selectbox("Catégorie", sorted(full["category"].unique()))
    pipeline = st.sidebar.radio("Pipeline", ["Vanilla", "B3", "B2 + B3"],
                                help="Vanilla : seuil d'origine. B3 : seuil recalibré sur 10 photos normales. "
                                     "B2 + B3 : alignement des caractéristiques puis recalibrage.")

    st.sidebar.subheader("Filtrage temporel")
    lo, hi = full["timestamp"].min().to_pydatetime(), full["timestamp"].max().to_pydatetime()
    period = st.sidebar.slider("Période d'affichage", min_value=lo, max_value=hi, value=(lo, hi),
                               format="DD/MM HH:mm")
    window = st.sidebar.slider("Fenêtre de détection (nb de mesures)", min_value=2, max_value=10, value=5)

    @st.fragment(run_every="10s" if auto else None)
    def body() -> None:
        df = load_metrics(str(CSV))
        df = df[(df["category"] == category) & (df["pipeline"] == pipeline)]
        if df.empty:
            st.warning("Aucune donnée disponible.")
            return

        st.subheader("Dernières métriques enregistrées")
        last = df.iloc[-1]
        for column, (col, name, _) in zip(st.columns(4), SERIES):
            column.metric(name, f"{last[col]:.3f}", border=True)

        # la dernière borne suit les nouveaux lots tant que le curseur est au maximum
        view = df[df["timestamp"] >= period[0]]
        if period[1] < hi:
            view = view[view["timestamp"] <= period[1]]
        if view.empty:
            st.warning("Aucune donnée dans la plage sélectionnée.")
            return

        st.subheader("Évolution des métriques dans le temps")
        st.plotly_chart(evolution(view), width="stretch")

        st.subheader("Alerte de dérive")
        if len(df) >= window:
            drop = df["accuracy"].iloc[:window].mean() - df["accuracy"].iloc[-window:].mean()
            if drop > 0.1:
                st.error(f"Dérive critique détectée : l'exactitude a baissé de {drop:.2f} par rapport aux "
                         f"{window} premières mesures.", icon="🚨")
            elif drop > 0.05:
                st.warning(f"Attention : baisse de l'exactitude de {drop:.2f}.", icon="⚠️")
            else:
                st.success(f"Pas de dérive significative. Variation : {drop:.3f}.", icon="✅")
        else:
            st.info(f"Pas assez de données pour détecter une dérive (minimum {window} mesures).")

        st.subheader("Matrice de confusion au fil du temps")
        st.plotly_chart(confusion(view), width="stretch")

        with st.expander("Voir les données historiques détaillées"):
            st.dataframe(df, hide_index=True, width="stretch")
            st.download_button("Télécharger le CSV", data=df.to_csv(index=False).encode("utf-8"),
                               file_name="metrics_history.csv", mime="text/csv")

    body()
    st.markdown("---")
    st.caption("Streamlit et Plotly. Images de test réelles (MVTec AD), 20 par lot dont 5 défectueuses ; "
               "chronologie et dérive de luminosité simulées. B3 suppose 10 photos normales reprises à chaque "
               "nouvel éclairage.")


st.navigation([st.Page(monitoring, title="Monitoring", icon="📈", default=True),
               st.Page(TEST_PAGE, title="Test d'images", icon="🔎", url_path="images")],
              position="top").run()
