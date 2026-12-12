"""Metricas, validacao cruzada e quality gates."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import average_precision_score, brier_score_loss, precision_recall_curve, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold


def expected_calibration_error(y_true, proba, bins: int = 10) -> float:
    q = pd.qcut(proba, bins, duplicates="drop")
    g = pd.DataFrame({"y": y_true, "p": proba, "q": q}).groupby("q", observed=True).agg(
        y=("y", "mean"), p=("p", "mean"), n=("y", "size"))
    return float((g["n"] * (g["y"] - g["p"]).abs()).sum() / g["n"].sum())


def threshold_at_recall(y_true, proba, recall_floor: float) -> tuple[float, float]:
    """Maior limiar que ainda captura >= recall_floor dos positivos e a precisao nesse ponto."""
    pr, rc, th = precision_recall_curve(y_true, proba)
    idx = np.where(rc[:-1] >= recall_floor)[0][-1]
    return float(th[idx]), float(pr[idx])


def score_all(y_true, proba, recall_floor: float = 0.80) -> dict:
    y_true = np.asarray(y_true)
    _, prec = threshold_at_recall(y_true, proba, recall_floor)
    return {
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "average_precision": float(average_precision_score(y_true, proba)),
        "precision_at_recall": prec,
        "brier": float(brier_score_loss(y_true, proba)),
        "ece": expected_calibration_error(y_true, proba),
    }


def cross_validate_scores(pipeline, X, y, n_splits: int, n_repeats: int, seed: int, recall_floor: float) -> tuple[dict, dict]:
    """CV estratificada repetida. Retorna (resumo media/desvio por metrica, limiar OOF no recall alvo).

    O limiar vem das previsoes out-of-fold da primiera repeticao (cada linha prevista uma vez, sem ver o proprio rotulo).
    """
    rcv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    rows, oof = [], np.full(len(y), np.nan)
    y_arr = np.asarray(y)
    for i, (tr, te) in enumerate(rcv.split(X, y)):
        model = clone(pipeline).fit(X.iloc[tr], y.iloc[tr])
        proba = model.predict_proba(X.iloc[te])[:, 1]
        rows.append(score_all(y_arr[te], proba, recall_floor))
        if i < n_splits:
            oof[te] = proba
    df = pd.DataFrame(rows)
    summary = {f"{c}_{stat}": float(getattr(df[c], stat)()) for c in df.columns for stat in ("mean", "std")}
    summary["n_folds"] = int(len(df))
    thr, prec = threshold_at_recall(y_arr, oof, recall_floor)
    return summary, {"threshold": thr, "precision_at_threshold": prec, "recall_floor": recall_floor}


def check_gates(metrics: dict, gates: dict) -> list[str]:
    """Retorna a lista de gates reprovados (vazia = aprovado)."""
    rules = {
        "min_roc_auc": ("roc_auc", lambda v, t: v >= t),
        "min_average_precision": ("average_precision", lambda v, t: v >= t),
        "min_precision_at_recall": ("precision_at_recall", lambda v, t: v >= t),
        "max_ece": ("ece", lambda v, t: v <= t),
        "max_brier": ("brier", lambda v, t: v <= t),
    }
    failed = []
    for gate, threshold in gates.items():
        metric, ok = rules[gate]
        if not ok(metrics[metric], threshold):
            failed.append(f"{gate}: {metric}={metrics[metric]:.4f} (exigido {'>=' if gate.startswith('min') else '<='} {threshold})")
    return failed
