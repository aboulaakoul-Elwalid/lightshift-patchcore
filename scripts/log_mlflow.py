"""Log the experiment results (results/*) to MLflow: one run per experiment, parameters + headline metrics + the files as artifacts.

    uv run python scripts/log_mlflow.py            # SQLite store ./mlflow.db, then:  mlflow ui --backend-store-uri sqlite:///mlflow.db
Needs `pip install mlflow` (or mlflow-skinny).
"""
import json
import sys
from pathlib import Path

import mlflow
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
R = REPO / "results"
mlflow.set_tracking_uri(f"sqlite:///{REPO / 'mlflow.db'}")
mlflow.set_experiment("lightshift-patchcore")


def run(name, params, metrics, artifacts):
    with mlflow.start_run(run_name=name):
        mlflow.log_params(params)
        for k, v in metrics.items():
            if v == v and v is not None:  # skip NaN
                mlflow.log_metric(k, float(v))
        for a in artifacts:
            if Path(a).exists():
                mlflow.log_artifact(str(a))
        print("logged", name)


def main():
    p = R / "qr4" / "qr4_rows.csv"
    if p.exists():
        d = pd.read_csv(p)
        for (variant, k), x in d[d["shift"] != "clean"].groupby(["variant", "k"]):
            run(f"qr4/{variant}/k={k}", {"experiment": "qr4", "variant": variant, "k": int(k)},
                {"auroc": x.auroc.mean(), "fpr_src": x.fpr_src.mean(), "fpr_tgt": x.fpr_tgt.mean() if "fpr_tgt" in x else float("nan"),
                 "tpr_tgt": x.tpr_tgt.mean() if "tpr_tgt" in x else float("nan")}, [p])
    p = R / "b4" / "rows.csv"
    if p.exists():
        d = pd.read_csv(p)
        for variant, x in d[d["shift"] != "clean"].groupby("variant"):
            run(f"b4/padim/{variant}", {"experiment": "b4", "scorer": "padim", "variant": variant, "k": 10},
                {m: x[m].mean() for m in ("auroc", "fpr_src", "tpr_src", "fpr_b3", "tpr_b3")}, [p])
    p = R / "grid" / "summary.json"
    if p.exists():
        j = json.loads(p.read_text())
        for label, v in j["main"].items():
            run(f"grid/{label}", {"experiment": "grid", "variant": label, "cells": v["cells"]},
                {m: v[m][0] for m in ("auroc", "fpr", "tpr", "f1")} | {"ap": v["ap"]}, [p])
    p = R / "contamination" / "rows.csv"
    if p.exists():
        d = pd.read_csv(p)
        for (variant, m), x in d.groupby(["variant", "m"]):
            run(f"contamination/{variant}/m={m}", {"experiment": "contamination", "variant": variant, "m_defective": int(m), "k": 10},
                {"fpr": x.fpr.mean(), "tpr": x.tpr.mean(), "threshold": x.thr.mean()}, [p])


if __name__ == "__main__":
    sys.exit(main())
