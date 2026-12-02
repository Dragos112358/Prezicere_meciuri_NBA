#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Grafice si matrice de confuzie pentru predictorul NBA HOME_WIN.

Ruleaza din radacina proiectului sau direct din PyCharm:
    python analysis/error_visualizations.py

Citeste aceleasi artefacte create de analysis/models.py:
    results/models_optimized/tables/predictions.csv
    results/models_optimized/tables/metrics.csv
    results/models_optimized/selected_model.json

Nu reantreneaza modelul si nu modifica pragul. Pragul selectat este citit din
selected_model.json (estimat din OOF TRAIN). Curbele de prag sunt generate
DOAR pentru validation; testul este afisat separat, ca audit out-of-time.
"""
from __future__ import annotations

import argparse
import json
import math
import warnings
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

EPS = 1e-8


def read_csv(path: Path, **kwargs) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Nu gasesc fisierul: {path}")
    try:
        return pd.read_csv(path, encoding="utf-8-sig", **kwargs)
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="utf-8", **kwargs)


def clean_id(series: pd.Series) -> pd.Series:
    return series.astype("string").str.strip().str.replace(r"\.0$", "", regex=True)


def safe_div(a: float, b: float) -> float:
    return float(a / b) if b else float("nan")


def confusion_counts(y: np.ndarray, p: np.ndarray, threshold: float) -> dict[str, int]:
    actual = np.asarray(y, dtype=int)
    predicted = (np.asarray(p, dtype=float) >= threshold).astype(int)
    return {
        "TN": int(((actual == 0) & (predicted == 0)).sum()),
        "FP": int(((actual == 0) & (predicted == 1)).sum()),
        "FN": int(((actual == 1) & (predicted == 0)).sum()),
        "TP": int(((actual == 1) & (predicted == 1)).sum()),
    }


def classification_metrics(y: np.ndarray, p: np.ndarray, threshold: float) -> dict[str, float | int]:
    y = np.asarray(y, dtype=int)
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    cm = confusion_counts(y, p, threshold)
    tn, fp, fn, tp = cm["TN"], cm["FP"], cm["FN"], cm["TP"]
    pred = (p >= threshold).astype(int)
    accuracy = float((pred == y).mean())
    recall_home = safe_div(tp, tp + fn)
    recall_away = safe_div(tn, tn + fp)
    precision_home = safe_div(tp, tp + fp)
    f1_home = safe_div(2 * precision_home * recall_home,
                       precision_home + recall_home) if np.isfinite(precision_home + recall_home) else float("nan")
    brier = float(np.mean((p - y) ** 2))
    logloss = float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
    auc = float(roc_auc_score(y, p)) if np.unique(y).size == 2 else float("nan")
    denom = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = safe_div(tp * tn - fp * fn, denom)
    return {
        "games": int(len(y)), "threshold": float(threshold),
        "accuracy": accuracy, "balanced_accuracy": float(np.nanmean([recall_home, recall_away])),
        "recall_home_win": recall_home, "recall_away_win": recall_away,
        "precision_home_win": precision_home, "f1_home_win": f1_home,
        "AUC": auc, "logloss": logloss, "brier": brier, "MCC": mcc,
        **cm,
    }


def get_model_choice(pred_path: Path, selected_path: Path, metrics_path: Path,
                     candidate_arg: str | None, threshold_arg: float | None) -> tuple[str, float, dict[str, Any]]:
    payload: dict[str, Any] = {}
    if selected_path.exists():
        try:
            payload = json.loads(selected_path.read_text(encoding="utf-8"))
        except Exception as exc:
            warnings.warn(f"Nu pot citi {selected_path}: {exc}")

    candidate = candidate_arg or payload.get("selected_candidate")
    threshold = threshold_arg
    if threshold is None:
        value = payload.get("selected_threshold_from_train_oof")
        if value is not None:
            threshold = float(value)

    if candidate is None and metrics_path.exists():
        metrics = read_csv(metrics_path)
        if {"split", "candidate"}.issubset(metrics.columns):
            val = metrics[metrics["split"].astype(str).eq("val")].copy()
            if not val.empty and "accuracy" in val:
                val = val.sort_values(["accuracy", "AUC", "logloss"],
                                      ascending=[False, False, True], na_position="last")
                candidate = str(val.iloc[0]["candidate"])
                if threshold is None and "threshold" in val:
                    threshold = float(val.iloc[0]["threshold"])

    if candidate is None:
        pred = read_csv(pred_path, nrows=2)
        choices = [c for c in pred.columns if c.endswith("_raw") or c.endswith("_platt")]
        if not choices:
            raise ValueError("Nu pot identifica automat coloana candidat; foloseste --candidate.")
        candidate = choices[0]

    if threshold is None and metrics_path.exists():
        metrics = read_csv(metrics_path)
        if {"split", "candidate", "threshold"}.issubset(metrics.columns):
            val = metrics[(metrics["split"].astype(str) == "val") & (metrics["candidate"] == candidate)]
            if not val.empty:
                threshold = float(val.iloc[0]["threshold"])
    threshold = 0.5 if threshold is None else float(threshold)
    if not 0 < threshold < 1:
        raise ValueError(f"Prag invalid: {threshold}. Trebuie sa fie strict intre 0 si 1.")
    return str(candidate), threshold, payload


def save_confusion_plot(y: np.ndarray, p: np.ndarray, threshold: float, out: Path,
                        split: str, suffix: str) -> dict[str, int]:
    cm = confusion_counts(y, p, threshold)
    matrix = np.array([[cm["TN"], cm["FP"]], [cm["FN"], cm["TP"]]], dtype=int)
    row_sum = matrix.sum(axis=1, keepdims=True)
    normalized = np.divide(matrix, row_sum, out=np.zeros_like(matrix, dtype=float), where=row_sum != 0)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    for ax, values, title, fmt in [
        (axes[0], matrix, "Numar de meciuri", "d"),
        (axes[1], normalized, "Normalizata pe rezultatul real", ".1%"),
    ]:
        im = ax.imshow(values, interpolation="nearest", cmap="Blues")
        ax.set_title(title)
        ax.set_xlabel("Predictie")
        ax.set_ylabel("Rezultat real")
        ax.set_xticks([0, 1], labels=["AWAY_WIN (0)", "HOME_WIN (1)"])
        ax.set_yticks([0, 1], labels=["AWAY_WIN (0)", "HOME_WIN (1)"])
        ax.set_xlim(-0.5, 1.5)
        ax.set_ylim(1.5, -0.5)
        for i in range(2):
            for j in range(2):
                text = format(values[i, j], fmt) if fmt == "d" else format(values[i, j], fmt)
                ax.text(j, i, text, ha="center", va="center", fontsize=12,
                        color="white" if values[i, j] > (values.max() * .55) else "black")
        fig.colorbar(im, ax=ax, fraction=.046, pad=.04)
    fig.suptitle(f"Matrice de confuzie – {split} – prag {threshold:.3f} ({suffix})")
    fig.tight_layout()
    fig.savefig(out / f"01_confusion_matrix_{split}_{suffix}.png", dpi=170, bbox_inches="tight")
    plt.close(fig)
    return cm


def calibration_points(y: np.ndarray, p: np.ndarray, bins: int = 10) -> pd.DataFrame:
    frame = pd.DataFrame({"probability": p, "actual": y})
    try:
        frame["bin"] = pd.qcut(frame["probability"], q=min(bins, max(2, len(frame) // 10)),
                               duplicates="drop")
    except ValueError:
        frame["bin"] = pd.cut(frame["probability"], bins=min(bins, 5), duplicates="drop")
    result = frame.groupby("bin", observed=True).agg(
        games=("actual", "size"), mean_predicted_probability=("probability", "mean"),
        observed_home_win_rate=("actual", "mean"), min_probability=("probability", "min"),
        max_probability=("probability", "max"),
    ).reset_index()
    result["calibration_gap"] = result["mean_predicted_probability"] - result["observed_home_win_rate"]
    return result


def plot_roc_pr(y: np.ndarray, p: np.ndarray, out: Path, split: str, candidate: str):
    if np.unique(y).size < 2:
        return float("nan"), float("nan")
    fpr, tpr, _ = roc_curve(y, p)
    auc = float(roc_auc_score(y, p))
    fig, ax = plt.subplots(figsize=(6.3, 5.7))
    ax.plot(fpr, tpr, label=f"{candidate} (AUC={auc:.3f})", linewidth=2)
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Aleator")
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="False Positive Rate", ylabel="True Positive Rate",
           title=f"ROC – {split}")
    ax.grid(alpha=.25); ax.legend(loc="lower right"); fig.tight_layout()
    fig.savefig(out / f"02_roc_curve_{split}.png", dpi=170, bbox_inches="tight"); plt.close(fig)

    precision, recall, _ = precision_recall_curve(y, p)
    ap = float(average_precision_score(y, p))
    prevalence = float(np.mean(y))
    fig, ax = plt.subplots(figsize=(6.3, 5.7))
    ax.plot(recall, precision, label=f"{candidate} (AP={ap:.3f})", linewidth=2)
    ax.axhline(prevalence, linestyle="--", color="black", linewidth=1,
               label=f"Baseline rata HOME_WIN={prevalence:.3f}")
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Recall pentru HOME_WIN", ylabel="Precision pentru HOME_WIN",
           title=f"Precision–Recall – {split}")
    ax.grid(alpha=.25); ax.legend(loc="best"); fig.tight_layout()
    fig.savefig(out / f"03_precision_recall_{split}.png", dpi=170, bbox_inches="tight"); plt.close(fig)
    return auc, ap


def plot_calibration(y: np.ndarray, p: np.ndarray, out: Path, split: str, candidate: str) -> pd.DataFrame:
    points = calibration_points(y, p)
    fig, ax = plt.subplots(figsize=(6.3, 5.8))
    ax.plot([0, 1], [0, 1], "k--", label="Calibrare perfecta")
    sizes = np.maximum(25, points["games"].to_numpy() * 2)
    ax.scatter(points["mean_predicted_probability"], points["observed_home_win_rate"],
               s=sizes, label=candidate)
    ax.plot(points["mean_predicted_probability"], points["observed_home_win_rate"], alpha=.7)
    for _, row in points.iterrows():
        ax.annotate(f"n={int(row['games'])}",
                    (row["mean_predicted_probability"], row["observed_home_win_rate"]),
                    xytext=(4, 4), textcoords="offset points", fontsize=7)
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Probabilitate medie prezisa",
           ylabel="Frecventa observata HOME_WIN", title=f"Calibrare – {split}")
    ax.grid(alpha=.25); ax.legend(); fig.tight_layout()
    fig.savefig(out / f"04_calibration_{split}.png", dpi=170, bbox_inches="tight"); plt.close(fig)
    return points


def plot_probability_distributions(y: np.ndarray, p: np.ndarray, threshold: float,
                                   out: Path, split: str):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(p[y == 0], bins=np.linspace(0, 1, 26), alpha=.65,
            label="Rezultat real AWAY_WIN (0)")
    ax.hist(p[y == 1], bins=np.linspace(0, 1, 26), alpha=.65,
            label="Rezultat real HOME_WIN (1)")
    ax.axvline(.5, linestyle=":", color="black", linewidth=1, label="Prag 0.500")
    ax.axvline(threshold, linestyle="--", color="black", linewidth=1.5,
               label=f"Prag selectat {threshold:.3f}")
    ax.set(xlim=(0, 1), xlabel="Probabilitate prezisa HOME_WIN", ylabel="Numar meciuri",
           title=f"Distributia probabilitatilor dupa rezultatul real – {split}")
    ax.legend(); ax.grid(alpha=.2); fig.tight_layout()
    fig.savefig(out / f"05_probability_distribution_{split}.png", dpi=170, bbox_inches="tight"); plt.close(fig)


def threshold_sweep(y: np.ndarray, p: np.ndarray) -> pd.DataFrame:
    rows = []
    for threshold in np.round(np.arange(.30, .701, .005), 3):
        row = classification_metrics(y, p, float(threshold))
        rows.append(row)
    return pd.DataFrame(rows)


def plot_threshold_sweep(sweep: pd.DataFrame, selected_threshold: float, out: Path):
    fig, ax = plt.subplots(figsize=(9, 5.3))
    for metric in ["accuracy", "balanced_accuracy", "precision_home_win", "recall_home_win"]:
        ax.plot(sweep["threshold"], sweep[metric], label=metric.replace("_", " "))
    ax.axvline(selected_threshold, linestyle="--", color="black", linewidth=1.4,
               label=f"Prag ales din OOF TRAIN = {selected_threshold:.3f}")
    ax.axvline(.5, linestyle=":", color="black", linewidth=1, label="Prag 0.500")
    ax.set(xlabel="Prag de clasificare", ylabel="Scor", ylim=(0, 1),
           title="Sensibilitatea metricilor la prag – VALIDATION")
    ax.grid(alpha=.25); ax.legend(fontsize=8, ncol=2); fig.tight_layout()
    fig.savefig(out / "06_threshold_sensitivity_validation.png", dpi=170, bbox_inches="tight"); plt.close(fig)


def add_season_metrics(frame: pd.DataFrame, threshold: float) -> pd.DataFrame:
    if "SEASON" not in frame or frame["SEASON"].isna().all():
        return pd.DataFrame()
    rows = []
    for season, g in frame.groupby("SEASON", dropna=False, sort=True):
        m = classification_metrics(g["HOME_WIN"].to_numpy(int), g["p"].to_numpy(float), threshold)
        rows.append({"season": str(season), **m})
    return pd.DataFrame(rows)


def plot_season_accuracy(tab: pd.DataFrame, split: str, out: Path):
    if tab.empty:
        return
    tab = tab.sort_values("season")
    fig, ax = plt.subplots(figsize=(max(8, len(tab) * .65), 4.8))
    ax.bar(tab["season"], tab["accuracy"])
    global_acc = float(tab["TP"].sum() + tab["TN"].sum()) / max(1, int(tab["games"].sum()))
    ax.axhline(global_acc, linestyle="--", color="black", label=f"Global={global_acc:.3f}")
    for i, row in tab.reset_index(drop=True).iterrows():
        ax.text(i, row["accuracy"] + .012, str(int(row["games"])), ha="center", fontsize=7)
    ax.set_ylim(0, 1); ax.set_ylabel("Accuracy"); ax.set_xlabel("Sezon")
    ax.set_title(f"Accuracy pe sezoane – {split}"); ax.tick_params(axis="x", rotation=45)
    ax.legend(); ax.grid(axis="y", alpha=.2); fig.tight_layout()
    fig.savefig(out / f"07_accuracy_by_season_{split}.png", dpi=170, bbox_inches="tight"); plt.close(fig)


def rolling_diagnostics(frame: pd.DataFrame, threshold: float, window: int = 100) -> pd.DataFrame:
    g = frame.copy()
    if "GAME_DATE" in g and g["GAME_DATE"].notna().any():
        g = g.sort_values(["GAME_DATE", "GAME_ID"] if "GAME_ID" in g else ["GAME_DATE"])
    else:
        g = g.reset_index(drop=True)
    y = g["HOME_WIN"].to_numpy(dtype=int)
    p = g["p"].to_numpy(dtype=float)
    pred = p >= threshold
    true_prob = np.where(y == 1, p, 1 - p)
    g["correct"] = (pred == y).astype(float)
    g["logloss_i"] = -np.log(np.clip(true_prob, EPS, 1))
    min_periods = max(20, window // 2)
    g["rolling_accuracy"] = g["correct"].rolling(window, min_periods=min_periods).mean()
    g["rolling_logloss"] = g["logloss_i"].rolling(window, min_periods=min_periods).mean()
    g["game_order"] = np.arange(1, len(g) + 1)
    return g


def plot_rolling(rolling: pd.DataFrame, split: str, threshold: float, out: Path, window: int):
    if rolling.empty:
        return
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    axes[0].plot(rolling["game_order"], rolling["rolling_accuracy"], label=f"Rolling accuracy ({window} meciuri)")
    axes[0].axhline(float(rolling["correct"].mean()), linestyle="--", color="black", label="Media globala")
    axes[0].set_ylim(0, 1); axes[0].set_ylabel("Accuracy"); axes[0].legend(); axes[0].grid(alpha=.2)
    axes[1].plot(rolling["game_order"], rolling["rolling_logloss"], label=f"Rolling log-loss ({window} meciuri)")
    axes[1].axhline(float(rolling["logloss_i"].mean()), linestyle="--", color="black", label="Media globala")
    axes[1].set_xlabel("Ordinea cronologica a meciurilor"); axes[1].set_ylabel("Log-loss")
    axes[1].legend(); axes[1].grid(alpha=.2)
    fig.suptitle(f"Performanta in timp – {split} – prag {threshold:.3f}")
    fig.tight_layout(); fig.savefig(out / f"08_rolling_performance_{split}.png", dpi=170, bbox_inches="tight"); plt.close(fig)


def plot_margin_buckets(frame: pd.DataFrame, threshold: float, split: str, out: Path) -> pd.DataFrame:
    if "MARGIN" not in frame:
        return pd.DataFrame()
    g = frame.copy()
    margin = pd.to_numeric(g["MARGIN"], errors="coerce").abs()
    g["absolute_margin_bucket"] = pd.cut(margin, [-np.inf, 4, 9, 19, np.inf],
                                          labels=["0-4 puncte", "5-9 puncte", "10-19 puncte", "20+ puncte"])
    rows = []
    for bucket, part in g.dropna(subset=["absolute_margin_bucket"]).groupby("absolute_margin_bucket", observed=True):
        m = classification_metrics(part["HOME_WIN"].to_numpy(int), part["p"].to_numpy(float), threshold)
        rows.append({"absolute_margin_bucket": str(bucket), **m})
    tab = pd.DataFrame(rows)
    if not tab.empty:
        fig, ax = plt.subplots(figsize=(8, 4.7))
        ax.bar(tab["absolute_margin_bucket"], tab["accuracy"])
        ax.set_ylim(0, 1); ax.set_ylabel("Accuracy")
        ax.set_xlabel("Diferenta finala |MARGIN| – informatie post-meci")
        ax.set_title(f"Performanta dupa cat de strans a fost meciul – {split}")
        ax.grid(axis="y", alpha=.2); fig.tight_layout()
        fig.savefig(out / f"09_accuracy_by_final_margin_{split}.png", dpi=170, bbox_inches="tight"); plt.close(fig)
    return tab


def plot_candidate_comparison(metrics_path: Path, selected_candidate: str, out: Path) -> pd.DataFrame:
    if not metrics_path.exists():
        return pd.DataFrame()
    m = read_csv(metrics_path)
    required = {"split", "candidate", "accuracy", "AUC", "logloss"}
    if not required.issubset(m.columns):
        return pd.DataFrame()
    val = m[m["split"].astype(str).eq("val")].copy()
    if val.empty:
        return pd.DataFrame()
    val = val.sort_values("accuracy", ascending=False).reset_index(drop=True)
    val.to_csv(out / "candidate_comparison_validation.csv", index=False, encoding="utf-8-sig")
    shown = val.head(15).copy()
    fig, ax = plt.subplots(figsize=(10, max(5, len(shown) * .34)))
    y_pos = np.arange(len(shown))
    ax.barh(y_pos, shown["accuracy"])
    ax.set_yticks(y_pos, labels=shown["candidate"])
    ax.invert_yaxis(); ax.set_xlim(0, 1); ax.set_xlabel("Accuracy – validation")
    ax.set_title("Top candidati dupa accuracy pe VALIDATION (nu dupa TEST)")
    for i, row in shown.iterrows():
        if row["candidate"] == selected_candidate:
            ax.text(row["accuracy"] + .002, i, "SELECTAT", va="center", fontsize=8)
    ax.grid(axis="x", alpha=.2); fig.tight_layout()
    fig.savefig(out / "10_candidate_comparison_validation.png", dpi=170, bbox_inches="tight"); plt.close(fig)
    return val


def frame_to_markdown(frame: pd.DataFrame) -> str:
    if frame is None or frame.empty:
        return "Nu exista date disponibile."
    columns = list(frame.columns)
    lines = ["| " + " | ".join(columns) + " |", "|" + "|".join(["---"] * len(columns)) + "|"]
    for _, row in frame.iterrows():
        cells = []
        for value in row.tolist():
            if pd.isna(value):
                cells.append("")
            elif isinstance(value, (float, np.floating)):
                cells.append(f"{float(value):.4f}")
            else:
                cells.append(str(value).replace("|", "/"))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def make_markdown(candidate: str, threshold: float, metrics_df: pd.DataFrame,
                  confusion_df: pd.DataFrame, output: Path, has_val_sweep: bool):
    lines = [
        "# NBA – diagrame si matrice de confuzie", "",
        f"- Candidat: **{candidate}**", f"- Prag citit din OOF TRAIN: **{threshold:.3f}**", "",
        "> Matricele pentru TEST sunt raportare out-of-time. Nu ajusta pragul, features sau modelul pe baza curbelor TEST. Curba de sensibilitate a pragului este produsa numai pentru VALIDATION.", "",
        "## Metrici pe split", "",
        frame_to_markdown(metrics_df.round(4)) if not metrics_df.empty else "Nu exista metrici.", "",
        "## Matrice de confuzie", "",
        frame_to_markdown(confusion_df) if not confusion_df.empty else "Nu exista matrice.", "",
        "## Grafice generate", "",
        "- Matrice de confuzie bruta si normalizata la pragul OOF selectat, plus matrice la pragul 0.50.",
        "- Curbe ROC si Precision–Recall.",
        "- Reliability/calibration diagram si distributia probabilitatilor pe clase reale.",
        "- Sensibilitatea accuracy, balanced accuracy, precision si recall la praguri diferite pe VALIDATION.",
        "- Accuracy pe sezoane si performanta rolling cronologica.",
        "- Comparatia candidatilor pe VALIDATION, daca metrics.csv este disponibil.",
        "- Accuracy in functie de marja finala, doar ca diagnostic descriptiv post-meci.",
        "",
        "## Cum se interpreteaza matricea", "",
        "- TN: modelul a prezis AWAY_WIN, iar echipa oaspete a castigat.",
        "- FP: modelul a prezis HOME_WIN, dar a castigat echipa oaspete.",
        "- FN: modelul a prezis AWAY_WIN, dar a castigat echipa gazda.",
        "- TP: modelul a prezis HOME_WIN, iar echipa gazda a castigat.",
        "- Recall HOME_WIN arata cate victorii ale gazdelor au fost detectate; recall AWAY_WIN arata cate victorii ale oaspetilor au fost detectate.",
        "- Matricea normalizata pe randuri arata procentul de predictii pe fiecare rezultat real.",
        "",
        "## Nota metodologica", "",
        "Pragul de 0.535 (sau valoarea din selected_model.json) a fost estimat din predicțiile OOF TRAIN în timpul rularii models.py. Scriptul nu cauta alt prag. Comparatia cu 0.50 este doar un reper. Nu folosi testul pentru alegerea pragului sau pentru noi modificari ale modelului.",
        "",
    ]
    (output / "visual_diagnostics_report.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Grafice si matrice de confuzie pentru modelele NBA")
    parser.add_argument("--predictions", type=Path, default=None)
    parser.add_argument("--metrics", type=Path, default=None)
    parser.add_argument("--selected-model-json", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--candidate", type=str, default=None)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--split", choices=["both", "val", "test"], default="both")
    parser.add_argument("--rolling-window", type=int, default=100)
    parser.add_argument("--no-threshold-sweep", action="store_true")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    model_out = root / "results" / "models_optimized"
    pred_path = args.predictions or model_out / "tables" / "predictions.csv"
    metrics_path = args.metrics or model_out / "tables" / "metrics.csv"
    selected_path = args.selected_model_json or model_out / "selected_model.json"
    output = args.output or root / "results" / "error_visualizations"
    output.mkdir(parents=True, exist_ok=True)

    candidate, threshold, _ = get_model_choice(pred_path, selected_path, metrics_path,
                                               args.candidate, args.threshold)
    print("=" * 82)
    print("NBA MODEL VISUAL DIAGNOSTICS – confusion matrices, ROC, PR, calibration")
    print("=" * 82)
    print(f"Candidat: {candidate} | prag OOF TRAIN: {threshold:.3f}")
    print(f"Predictii: {pred_path}")

    pred = read_csv(pred_path, dtype={"GAME_ID": "string"})
    required = {"SPLIT", "HOME_WIN", candidate}
    missing = required - set(pred.columns)
    if missing:
        raise SystemExit(f"Lipsesc coloane din predictions.csv: {sorted(missing)}")
    pred["HOME_WIN"] = pd.to_numeric(pred["HOME_WIN"], errors="coerce")
    pred[candidate] = pd.to_numeric(pred[candidate], errors="coerce")
    if "GAME_DATE" in pred:
        pred["GAME_DATE"] = pd.to_datetime(pred["GAME_DATE"], errors="coerce")
    pred = pred.dropna(subset=["HOME_WIN", candidate]).copy()
    pred = pred[pred["HOME_WIN"].isin([0, 1]) & pred[candidate].between(0, 1)].copy()
    if "GAME_ID" in pred:
        pred["GAME_ID"] = clean_id(pred["GAME_ID"])
        if pred["GAME_ID"].duplicated().any():
            raise SystemExit("Exista GAME_ID duplicate in predictions.csv; opresc analiza.")

    requested_splits = ["val", "test"] if args.split == "both" else [args.split]
    pred = pred[pred["SPLIT"].astype(str).isin(requested_splits)].copy()
    if pred.empty:
        raise SystemExit(f"Nu exista predictii pentru split={args.split}.")

    all_metrics, all_confusions, all_calibration, all_seasons, all_margins, rolling_frames = [], [], [], [], [], []
    for split, raw in pred.groupby("SPLIT", sort=True):
        frame = raw.copy().reset_index(drop=True)
        y = frame["HOME_WIN"].to_numpy(dtype=int)
        p = frame[candidate].to_numpy(dtype=float)
        frame["p"] = p
        if len(y) == 0:
            continue
        metric = classification_metrics(y, p, threshold)
        all_metrics.append({"split": str(split), **metric})

        for threshold_label, threshold_value in [("selected", threshold), ("0_50", .5)]:
            cm = save_confusion_plot(y, p, threshold_value, output, str(split), threshold_label)
            all_confusions.append({"split": str(split), "threshold_label": threshold_label,
                                   "threshold": threshold_value, **cm})

        auc, ap = plot_roc_pr(y, p, output, str(split), candidate)
        cal = plot_calibration(y, p, output, str(split), candidate)
        cal.insert(0, "split", str(split)); all_calibration.append(cal)
        plot_probability_distributions(y, p, threshold, output, str(split))

        seasons = add_season_metrics(frame, threshold)
        if not seasons.empty:
            seasons.insert(0, "split", str(split)); all_seasons.append(seasons)
            plot_season_accuracy(seasons, str(split), output)

        rolling = rolling_diagnostics(frame, threshold, max(20, args.rolling_window))
        if not rolling.empty:
            rolling.insert(0, "split", str(split)); rolling_frames.append(rolling)
            plot_rolling(rolling, str(split), threshold, output, max(20, args.rolling_window))

        margin_tab = plot_margin_buckets(frame, threshold, str(split), output)
        if not margin_tab.empty:
            margin_tab.insert(0, "split", str(split)); all_margins.append(margin_tab)

        print(f"{split}: n={len(y):,} | accuracy={metric['accuracy']:.4f} "
              f"| balanced_acc={metric['balanced_accuracy']:.4f} | AUC={metric['AUC']:.4f} "
              f"| logloss={metric['logloss']:.4f} | AP={ap:.4f}")

    metrics_df = pd.DataFrame(all_metrics)
    metrics_df.to_csv(output / "visual_metrics_by_split.csv", index=False, encoding="utf-8-sig")
    conf_df = pd.DataFrame(all_confusions)
    conf_df.to_csv(output / "confusion_matrices.csv", index=False, encoding="utf-8-sig")
    if all_calibration:
        pd.concat(all_calibration, ignore_index=True).to_csv(
            output / "calibration_points.csv", index=False, encoding="utf-8-sig")
    if all_seasons:
        pd.concat(all_seasons, ignore_index=True).to_csv(
            output / "season_metrics.csv", index=False, encoding="utf-8-sig")
    if rolling_frames:
        pd.concat(rolling_frames, ignore_index=True).to_csv(
            output / "rolling_metrics.csv", index=False, encoding="utf-8-sig")
    if all_margins:
        pd.concat(all_margins, ignore_index=True).to_csv(
            output / "final_margin_diagnostics.csv", index=False, encoding="utf-8-sig")

    has_sweep = False
    if not args.no_threshold_sweep and "val" in requested_splits:
        val = pred[pred["SPLIT"].astype(str).eq("val")]
        if not val.empty:
            sweep = threshold_sweep(val["HOME_WIN"].to_numpy(int), val[candidate].to_numpy(float))
            sweep.to_csv(output / "threshold_sensitivity_validation.csv", index=False, encoding="utf-8-sig")
            plot_threshold_sweep(sweep, threshold, output)
            has_sweep = True

    candidate_comparison = plot_candidate_comparison(metrics_path, candidate, output)
    make_markdown(candidate, threshold, metrics_df, conf_df, output, has_sweep)

    print("\n" + "=" * 82)
    print(f"Gata. Grafice si rapoarte: {output}")
    print(f"Raport: {output / 'visual_diagnostics_report.md'}")
    print(f"Matrice de confuzie: {output / 'confusion_matrices.csv'}")
    print(f"Grafice PNG: {len(list(output.glob('*.png')))}")


if __name__ == "__main__":
    main()
