#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Analiza detaliata a erorilor pentru proiectul NBA HOME_WIN.

Ruleaza din radacina proiectului:
    python analysis/error_analysis.py

Optiuni utile:
    python analysis/error_analysis.py --split val
    python analysis/error_analysis.py --candidate torch_logreg_raw
    python analysis/error_analysis.py --top-errors 100 --min-group-games 15

Input implicit:
    results/models_optimized/tables/predictions.csv
    results/models_optimized/tables/metrics.csv
    results/models_optimized/selected_model.json
    data/processed/games_clean2.csv

Analiza este descriptiva. VALIDATION este folosita pentru investigatii si iteratii;
TEST este raportat separat si nu trebuie folosit pentru alegerea de noi features,
praguri sau hiperparametri. In proiectul curent, testul a fost deja inspectat in EDA.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import warnings
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RANDOM_STATE = 42
EPS = 1e-6
IDENTITY_COLS = [
    "H_TEAM_NAME", "A_TEAM_NAME", "H_TEAM_ABBREVIATION", "A_TEAM_ABBREVIATION",
    "H_TEAM_ID", "A_TEAM_ID",
]
FEATURE_PROBES = [
    "D_ELO", "D_R5_NET_RTG", "D_R10_NET_RTG", "D_EW5_NET_RTG", "D_EW15_NET_RTG",
    "D_SEASON_NET_RTG", "D_PREV_SRS", "D_R5_WIN_PCT", "D_R10_WIN_PCT",
    "D_SEASON_WIN_PCT", "D_REST_DAYS", "D_B2B", "D_GAMES_PLAYED",
]


def clean_game_id(s: pd.Series) -> pd.Series:
    out = s.astype("string").str.strip()
    # Evita mismatch-ul frecvent dintre ID CSV string si numeric citit ca 123.0.
    out = out.str.replace(r"\.0$", "", regex=True)
    return out


def read_csv_safely(path: Path, **kwargs) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Nu gasesc fisierul: {path}")
    # utf-8-sig acopera CSV-urile exportate de pandas pe Windows.
    try:
        return pd.read_csv(path, encoding="utf-8-sig", **kwargs)
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="utf-8", **kwargs)


def safe_auc(y: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y, dtype=int)
    if np.unique(y).size < 2:
        return float("nan")
    order = np.argsort(p, kind="mergesort")
    ranks = np.empty(len(p), dtype=float)
    sorted_p = p[order]
    i = 0
    while i < len(p):
        j = i + 1
        while j < len(p) and sorted_p[j] == sorted_p[i]:
            j += 1
        ranks[order[i:j]] = (i + 1 + j) / 2.0
        i = j
    n1 = int(y.sum())
    n0 = len(y) - n1
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def ece(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    if len(y) == 0:
        return float("nan")
    edges = np.unique(np.quantile(p, np.linspace(0, 1, bins + 1)))
    if len(edges) <= 1:
        return float(abs(np.mean(y) - np.mean(p)))
    ids = np.clip(np.digitize(p, edges[1:-1], right=True), 0, len(edges) - 2)
    result = 0.0
    for b in range(len(edges) - 1):
        m = ids == b
        if m.any():
            result += m.mean() * abs(float(y[m].mean() - p[m].mean()))
    return float(result)


def bootstrap_ci(y: np.ndarray, p: np.ndarray, threshold: float, n_boot: int = 800) -> dict[str, str]:
    if len(y) < 30:
        return {"accuracy_95ci": "", "logloss_95ci": ""}
    rng = np.random.default_rng(RANDOM_STATE)
    n = len(y)
    accs = np.empty(n_boot, dtype=float)
    losses = np.empty(n_boot, dtype=float)
    yy = y.astype(int)
    pp = np.clip(p, EPS, 1 - EPS)
    ll_i = -(yy * np.log(pp) + (1 - yy) * np.log(1 - pp))
    pred = pp >= threshold
    correct = pred == yy
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        accs[b] = correct[idx].mean()
        losses[b] = ll_i[idx].mean()
    return {
        "accuracy_95ci": f"{np.quantile(accs, .025):.3f}-{np.quantile(accs, .975):.3f}",
        "logloss_95ci": f"{np.quantile(losses, .025):.3f}-{np.quantile(losses, .975):.3f}",
    }


def calc_metrics(frame: pd.DataFrame, threshold: float, do_bootstrap: bool = True) -> dict[str, Any]:
    y = frame["HOME_WIN"].to_numpy(dtype=int)
    p = np.clip(frame["p_selected"].to_numpy(dtype=float), EPS, 1 - EPS)
    pred = (p >= threshold).astype(int)
    correct = pred == y
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tp = int(((pred == 1) & (y == 1)).sum())
    specificity = tn / (tn + fp) if tn + fp else np.nan
    sensitivity = tp / (tp + fn) if tp + fn else np.nan
    precision = tp / (tp + fp) if tp + fp else np.nan
    balanced = np.nanmean([sensitivity, specificity])
    denom = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = ((tp * tn - fp * fn) / denom) if denom else np.nan
    actual_prob = np.where(y == 1, p, 1 - p)
    ll = -np.log(actual_prob)
    brier = float(np.mean((p - y) ** 2))
    ci = bootstrap_ci(y, p, threshold) if do_bootstrap else {"accuracy_95ci": "", "logloss_95ci": ""}
    return {
        "split": str(frame["SPLIT"].iloc[0]) if "SPLIT" in frame and len(frame) else "",
        "games": int(len(frame)), "threshold": float(threshold),
        "accuracy": float(correct.mean()), "accuracy_95ci": ci["accuracy_95ci"],
        "accuracy_at_0_50": float(((p >= .5).astype(int) == y).mean()),
        "balanced_accuracy": float(balanced), "sensitivity_home": float(sensitivity),
        "specificity_away": float(specificity), "precision_home": float(precision),
        "AUC": safe_auc(y, p), "logloss": float(ll.mean()),
        "logloss_95ci": ci["logloss_95ci"], "brier": brier, "ECE": ece(y, p),
        "MCC": float(mcc), "TN": tn, "FP": fp, "FN": fn, "TP": tp,
        "actual_home_win_rate": float(y.mean()), "mean_predicted_home_win_probability": float(p.mean()),
        "calibration_gap_pp": float((p.mean() - y.mean()) * 100),
        "mean_predicted_side_probability": float(np.where(pred == 1, p, 1 - p).mean()),
        "wrong_predictions": int((~correct).sum()),
        "high_confidence_wrong_p_le_0_20": int((actual_prob <= .20).sum()),
        "very_high_confidence_wrong_p_le_0_10": int((actual_prob <= .10).sum()),
    }


def attach_game_metadata(pred: pd.DataFrame, data_path: Path | None) -> tuple[pd.DataFrame, list[str], dict[str, Any]]:
    report: dict[str, Any] = {"dataset_joined": False, "unmatched_prediction_games": None,
                              "split_mismatches": None, "outcome_mismatches": None}
    if data_path is None or not data_path.exists():
        warnings.warn("Datasetul de meciuri nu este disponibil; analiza va folosi doar predictions.csv.")
        return pred, [], report

    header = pd.read_csv(data_path, nrows=0, encoding="utf-8-sig").columns.tolist()
    feature_cols = [c for c in header if c.startswith("D_") and not c.startswith("D_INJ_")]
    meta_cols = [c for c in IDENTITY_COLS if c in header]
    injury_meta = [c for c in ["INJ_BOTH_TEAMS_SUBMITTED", "INJ_REPORT_FILE_FOUND", "INJ_GAME_FOUND"] if c in header]
    useful = [c for c in ["GAME_ID", "SPLIT", "HOME_WIN", "MARGIN", "GAME_DATE", "SEASON"] if c in header]
    usecols = list(dict.fromkeys(useful + meta_cols + feature_cols + injury_meta))
    data = read_csv_safely(data_path, usecols=usecols, dtype={"GAME_ID": "string"}, low_memory=False)
    data["GAME_ID"] = clean_game_id(data["GAME_ID"])
    if data["GAME_ID"].duplicated().any():
        dup = int(data["GAME_ID"].duplicated().sum())
        raise ValueError(f"Datasetul are {dup} GAME_ID-uri duplicate; join-ul nu este sigur.")

    pred = pred.copy()
    pred["GAME_ID"] = clean_game_id(pred["GAME_ID"])
    pred_rows = len(pred)
    merged = pred.merge(data, on="GAME_ID", how="left", suffixes=("", "_data"), validate="many_to_one", indicator=True)
    unmatched = int((merged["_merge"] != "both").sum())
    report["unmatched_prediction_games"] = unmatched
    report["dataset_joined"] = True
    if "SPLIT_data" in merged and "SPLIT" in merged:
        report["split_mismatches"] = int((merged["SPLIT"].astype(str) != merged["SPLIT_data"].astype(str)).sum())
    if "HOME_WIN_data" in merged and "HOME_WIN" in merged:
        left = pd.to_numeric(merged["HOME_WIN"], errors="coerce")
        right = pd.to_numeric(merged["HOME_WIN_data"], errors="coerce")
        report["outcome_mismatches"] = int((left.notna() & right.notna() & (left != right)).sum())
    for col in ["GAME_DATE", "SEASON", "SPLIT", "HOME_WIN", "MARGIN"]:
        data_col = f"{col}_data"
        if data_col in merged:
            if col not in merged or merged[col].isna().all():
                merged[col] = merged[data_col]
            merged.drop(columns=[data_col], inplace=True)
    merged.drop(columns=["_merge"], inplace=True)
    # D_ columns should be numeric; keep only the non-injury pre-game differences.
    for col in feature_cols:
        merged[col] = pd.to_numeric(merged[col], errors="coerce")
    return merged, feature_cols, report


def get_threshold_and_candidate(args: argparse.Namespace, pred_path: Path) -> tuple[str | None, float | None, dict[str, Any]]:
    selected_json = args.selected_model_json or pred_path.parent.parent / "selected_model.json"
    payload: dict[str, Any] = {}
    if selected_json.exists():
        try:
            payload = json.loads(selected_json.read_text(encoding="utf-8"))
        except Exception as exc:
            print(f"[AVERTISMENT] Nu pot citi {selected_json}: {exc}")
    candidate = args.candidate or payload.get("selected_candidate")
    threshold = args.threshold
    if threshold is None:
        val = payload.get("selected_threshold_from_train_oof")
        if val is not None:
            threshold = float(val)
    return candidate, threshold, payload


def calibrate_table(df: pd.DataFrame, candidate: str, split: str, bins: int = 10) -> pd.DataFrame:
    p = df[candidate].to_numpy(dtype=float)
    y = df["HOME_WIN"].to_numpy(dtype=int)
    work = pd.DataFrame({"p": p, "y": y})
    try:
        work["bin"] = pd.qcut(work["p"], q=min(bins, max(2, len(work) // 5)), duplicates="drop")
        out = work.groupby("bin", observed=False).agg(
            games=("y", "size"), mean_predicted_probability=("p", "mean"),
            observed_home_win_rate=("y", "mean"),
            min_probability=("p", "min"), max_probability=("p", "max"),
        ).reset_index()
    except Exception:
        work["bin"] = pd.cut(work["p"], bins=5, duplicates="drop")
        out = work.groupby("bin", observed=False).agg(
            games=("y", "size"), mean_predicted_probability=("p", "mean"),
            observed_home_win_rate=("y", "mean"),
            min_probability=("p", "min"), max_probability=("p", "max"),
        ).reset_index()
    out.insert(0, "split", split)
    out["calibration_gap_pp"] = (out["mean_predicted_probability"] - out["observed_home_win_rate"]) * 100
    return out


def make_case_table(df: pd.DataFrame, threshold: float, top_n: int) -> pd.DataFrame:
    out = df.copy()
    p = out["p_selected"].to_numpy(dtype=float)
    y = out["HOME_WIN"].to_numpy(dtype=int)
    pred = (p >= threshold).astype(int)
    p_true = np.where(y == 1, p, 1 - p)
    p_pred_side = np.where(pred == 1, p, 1 - p)
    out["PRED_HOME_WIN"] = pred
    out["PREDICTION"] = np.where(pred == 1, "HOME_WIN", "AWAY_WIN")
    out["ACTUAL"] = np.where(y == 1, "HOME_WIN", "AWAY_WIN")
    out["CORRECT"] = pred == y
    out["P_TRUE_OUTCOME"] = p_true
    out["PREDICTED_SIDE_PROBABILITY"] = p_pred_side
    out["ABS_DISTANCE_FROM_THRESHOLD"] = abs(p - threshold)
    out["LOGLOSS_CONTRIBUTION"] = -np.log(np.clip(p_true, EPS, 1 - EPS))
    out["ABS_ACTUAL_MARGIN"] = pd.to_numeric(out.get("MARGIN", np.nan), errors="coerce").abs()
    # Compact, interpretable table first; include a few key diagnostics if present.
    wanted = [
        "GAME_ID", "GAME_DATE", "SEASON", "SPLIT", "H_TEAM_ABBREVIATION", "A_TEAM_ABBREVIATION",
        "H_TEAM_NAME", "A_TEAM_NAME", "HOME_WIN", "MARGIN", "PREDICTION", "ACTUAL", "CORRECT",
        "p_selected", "PREDICTED_SIDE_PROBABILITY", "P_TRUE_OUTCOME", "LOGLOSS_CONTRIBUTION",
        "ABS_DISTANCE_FROM_THRESHOLD", "ABS_ACTUAL_MARGIN", "D_ELO", "D_R10_NET_RTG", "D_R5_NET_RTG",
        "D_REST_DAYS", "D_B2B", "INJ_BOTH_TEAMS_SUBMITTED",
    ]
    columns = [c for c in wanted if c in out.columns]
    errors = out.loc[~out["CORRECT"]].sort_values("LOGLOSS_CONTRIBUTION", ascending=False)
    return errors[columns].head(top_n).copy()


def group_metrics(df: pd.DataFrame, group: str, threshold: float, min_n: int = 1) -> pd.DataFrame:
    if group not in df or df[group].isna().all():
        return pd.DataFrame()
    rows = []
    for value, g in df.groupby(group, dropna=False, observed=False):
        if len(g) < min_n:
            continue
        p = g["p_selected"].to_numpy(dtype=float)
        y = g["HOME_WIN"].to_numpy(dtype=int)
        pred = p >= threshold
        rows.append({
            "segment": str(value), "games": len(g),
            "accuracy": float((pred == y).mean()),
            "error_rate": float(1 - (pred == y).mean()),
            "logloss": float(-np.log(np.clip(np.where(y == 1, p, 1 - p), EPS, 1)).mean()),
            "brier": float(np.mean((p - y) ** 2)),
            "actual_home_win_rate": float(y.mean()),
            "mean_predicted_home_win_probability": float(p.mean()),
            "calibration_gap_pp": float((p.mean() - y.mean()) * 100),
            "mean_abs_margin": float(pd.to_numeric(g.get("MARGIN", np.nan), errors="coerce").abs().mean()),
        })
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values(["logloss", "games"], ascending=[False, False]).reset_index(drop=True)


def create_feature_buckets(df: pd.DataFrame, features: list[str], threshold: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    bucket_frames = []
    y = df["HOME_WIN"].to_numpy(dtype=int)
    p = df["p_selected"].to_numpy(dtype=float)
    pred = p >= threshold
    correct = (pred == y).astype(int)
    assoc_rows = []
    for col in features:
        x = pd.to_numeric(df[col], errors="coerce")
        valid = x.notna()
        if valid.sum() < 50 or x[valid].nunique() < 2:
            continue
        xv = x[valid].to_numpy(dtype=float)
        cv = correct[valid.to_numpy()]
        wrong_x = xv[cv == 0]
        right_x = xv[cv == 1]
        if len(wrong_x) < 5 or len(right_x) < 5:
            continue
        pooled = math.sqrt((np.var(wrong_x, ddof=1) + np.var(right_x, ddof=1)) / 2) if len(wrong_x) > 1 and len(right_x) > 1 else np.nan
        smd = (float(np.mean(wrong_x)) - float(np.mean(right_x))) / pooled if pooled and np.isfinite(pooled) else np.nan
        assoc_rows.append({
            "feature": col, "games_non_missing": int(valid.sum()), "missing_rate": float(1 - valid.mean()),
            "mean_when_wrong": float(np.mean(wrong_x)), "mean_when_correct": float(np.mean(right_x)),
            "standardized_mean_difference_wrong_minus_correct": float(smd),
            "abs_standardized_difference": abs(float(smd)) if np.isfinite(smd) else np.nan,
            "median_when_wrong": float(np.median(wrong_x)), "median_when_correct": float(np.median(right_x)),
        })
        try:
            q = min(5, int(x[valid].nunique()))
            bins = pd.qcut(x[valid], q=q, duplicates="drop")
            temp = df.loc[valid, ["p_selected", "HOME_WIN"]].copy()
            temp["feature_bucket"] = bins.astype(str).to_numpy()
            temp["feature"] = col
            for b, g in temp.groupby("feature_bucket", observed=False):
                pp = g["p_selected"].to_numpy(dtype=float)
                yy = g["HOME_WIN"].to_numpy(dtype=int)
                bucket_frames.append({
                    "feature": col, "feature_bucket": str(b), "games": len(g),
                    "accuracy": float(((pp >= threshold).astype(int) == yy).mean()),
                    "logloss": float(-np.log(np.clip(np.where(yy == 1, pp, 1 - pp), EPS, 1)).mean()),
                    "actual_home_win_rate": float(yy.mean()), "mean_predicted_probability": float(pp.mean()),
                    "mean_feature_value": float(pd.to_numeric(df.loc[g.index, col], errors="coerce").mean()),
                })
        except Exception:
            pass
    associations = pd.DataFrame(assoc_rows)
    if not associations.empty:
        associations = associations.sort_values("abs_standardized_difference", ascending=False)
    buckets = pd.DataFrame(bucket_frames)
    return associations, buckets


def candidate_comparison(pred: pd.DataFrame, metrics_path: Path | None, candidate: str,
                         selected_threshold: float, splits: list[str]) -> pd.DataFrame:
    if metrics_path is not None and metrics_path.exists():
        metrics = read_csv_safely(metrics_path)
        if {"split", "candidate"}.issubset(metrics.columns):
            return metrics[metrics["split"].isin(splits)].sort_values(
                ["split", "accuracy", "logloss"], ascending=[True, False, True]
            ).copy()
    rows = []
    candidates = [c for c in pred.columns if c.endswith("_raw") or c.endswith("_platt") or c.startswith("ensemble_")]
    for split, g in pred.groupby("SPLIT"):
        if split not in splits:
            continue
        for c in candidates:
            if c not in g:
                continue
            t = selected_threshold if c == candidate else .5
            tmp = g.copy()
            tmp["p_selected"] = pd.to_numeric(tmp[c], errors="coerce")
            tmp = tmp.dropna(subset=["p_selected", "HOME_WIN"])
            if len(tmp):
                m = calc_metrics(tmp, t)
                rows.append({"split": split, "candidate": c, **m})
    return pd.DataFrame(rows)


def markdown_table(df: pd.DataFrame, max_rows: int = 25) -> str:
    if df is None or df.empty:
        return "_Nu sunt date disponibile._"
    d = df.head(max_rows).copy()
    cols = list(d.columns)
    def fmt(v):
        if pd.isna(v):
            return ""
        if isinstance(v, (float, np.floating)):
            return f"{float(v):.4f}"
        return str(v).replace("|", "/")
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, row in d.iterrows():
        lines.append("| " + " | ".join(fmt(row[c]) for c in cols) + " |")
    return "\n".join(lines)


def save_plots(df: pd.DataFrame, out: Path, candidate: str, threshold: float, split: str):
    p = df["p_selected"].to_numpy(dtype=float)
    y = df["HOME_WIN"].to_numpy(dtype=int)
    pred = p >= threshold
    correct = pred == y
    # 1. Predictii corecte vs gresite.
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(p[correct], bins=np.linspace(0, 1, 21), alpha=.65, label="Corecte")
    if (~correct).any():
        ax.hist(p[~correct], bins=np.linspace(0, 1, 21), alpha=.65, label="Gresite")
    ax.axvline(threshold, color="black", linestyle="--", linewidth=1, label=f"Prag {threshold:.3f}")
    ax.set(xlabel="Probabilitate prezisa HOME_WIN", ylabel="Numar meciuri",
           title=f"Distributia predictiilor – {split} – {candidate}")
    ax.legend(); ax.grid(alpha=.2); fig.tight_layout()
    fig.savefig(out / f"01_probability_distribution_{split}.png", dpi=150); plt.close(fig)

    # 2. Reliability plot.
    cal = calibrate_table(df, "p_selected", split)
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], "k--", label="Calibrare perfecta")
    ax.plot(cal["mean_predicted_probability"], cal["observed_home_win_rate"], marker="o", label=candidate)
    for _, r in cal.iterrows():
        ax.annotate(str(int(r["games"])), (r["mean_predicted_probability"], r["observed_home_win_rate"]), fontsize=7)
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Probabilitate medie prezisa", ylabel="Rata observata HOME_WIN",
           title=f"Calibrare – {split}")
    ax.legend(); ax.grid(alpha=.2); fig.tight_layout()
    fig.savefig(out / f"02_reliability_{split}.png", dpi=150); plt.close(fig)

    # 3. Accuracy per confidence bucket (symmetric confidence around 0.5).
    conf = np.maximum(p, 1 - p)
    tmp = pd.DataFrame({"confidence": conf, "correct": correct.astype(int)})
    tmp["bucket"] = pd.cut(tmp["confidence"], [0.5, .55, .60, .65, .70, .75, .80, .90, 1.000001],
                           include_lowest=True, right=False)
    grp = tmp.groupby("bucket", observed=False).agg(games=("correct", "size"), accuracy=("correct", "mean")).reset_index()
    fig, ax = plt.subplots(figsize=(8, 4.5))
    g = grp[grp["games"] > 0]
    ax.bar(g["bucket"].astype(str), g["accuracy"])
    ax.set_ylim(0, 1); ax.set_ylabel("Accuracy la pragul selectat")
    ax.set_xlabel("Incredere = max(p, 1-p)"); ax.set_title(f"Acuratete dupa increderea probabilitatii – {split}")
    ax.tick_params(axis="x", rotation=35); ax.grid(axis="y", alpha=.2); fig.tight_layout()
    fig.savefig(out / f"03_accuracy_by_confidence_{split}.png", dpi=150); plt.close(fig)

    # 4. Accuracy by season.
    if "SEASON" in df:
        tab = group_metrics(df, "SEASON", threshold, 1).sort_values("segment")
        if not tab.empty:
            fig, ax = plt.subplots(figsize=(max(8, len(tab) * .65), 4.5))
            ax.bar(tab["segment"], tab["accuracy"])
            ax.axhline(float(correct.mean()), linestyle="--", color="black", linewidth=1, label="Global")
            ax.set_ylim(0, 1); ax.set_ylabel("Accuracy"); ax.set_title(f"Accuracy pe sezoane – {split}")
            ax.tick_params(axis="x", rotation=45); ax.legend(); ax.grid(axis="y", alpha=.2); fig.tight_layout()
            fig.savefig(out / f"04_accuracy_by_season_{split}.png", dpi=150); plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Analiza erorilor predictiilor NBA")
    parser.add_argument("--predictions", type=Path, default=None, help="predictions.csv din models.py")
    parser.add_argument("--metrics", type=Path, default=None, help="metrics.csv produs de models.py")
    parser.add_argument("--selected-model-json", type=Path, default=None, help="selected_model.json")
    parser.add_argument("--data", type=Path, default=None, help="games_clean2.csv pentru matchup-uri si D_* features")
    parser.add_argument("--output", type=Path, default=None, help="director de iesire")
    parser.add_argument("--candidate", type=str, default=None, help="candidat, ex. torch_logreg_raw")
    parser.add_argument("--threshold", type=float, default=None, help="prag; implicit din selected_model.json")
    parser.add_argument("--split", choices=["both", "val", "test"], default="both")
    parser.add_argument("--top-errors", type=int, default=75)
    parser.add_argument("--min-group-games", type=int, default=20)
    parser.add_argument("--no-bootstrap", action="store_true", help="dezactiveaza IC bootstrap")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    model_out = root / "results" / "models_optimized"
    pred_path = args.predictions or model_out / "tables" / "predictions.csv"
    metrics_path = args.metrics or model_out / "tables" / "metrics.csv"
    data_path = args.data or root / "data" / "processed" / "games_clean2.csv"
    out = args.output or root / "results" / "error_analysis"
    out.mkdir(parents=True, exist_ok=True)

    candidate, threshold, selected_payload = get_threshold_and_candidate(args, pred_path)
    print("=" * 82)
    print("NBA ERROR ANALYSIS – diagnostic pe validation si test")
    print("=" * 82)
    print(f"Predictions: {pred_path}")
    pred = read_csv_safely(pred_path, dtype={"GAME_ID": "string"})
    required = {"GAME_ID", "SPLIT", "HOME_WIN"}
    miss = required - set(pred.columns)
    if miss:
        raise SystemExit(f"predictions.csv nu contine coloanele obligatorii: {sorted(miss)}")
    pred["GAME_ID"] = clean_game_id(pred["GAME_ID"])
    pred["GAME_DATE"] = pd.to_datetime(pred.get("GAME_DATE"), errors="coerce")
    pred["HOME_WIN"] = pd.to_numeric(pred["HOME_WIN"], errors="coerce")
    pred = pred[pred["SPLIT"].astype(str).isin(["val", "test"])].copy()
    pred = pred.dropna(subset=["GAME_ID", "HOME_WIN"])
    if pred["GAME_ID"].duplicated().any():
        raise SystemExit("predictions.csv contine GAME_ID duplicate; opresc analiza ca sa evit dublarea meciurilor.")

    pred, features, join_report = attach_game_metadata(pred, data_path)
    if candidate is None:
        candidate_cols = [c for c in pred.columns if c.endswith("_raw") or c.endswith("_platt")]
        if not candidate_cols:
            raise SystemExit("Nu pot identifica automat candidatul. Specifica --candidate.")
        # Prefer the highest validation accuracy if metrics are present, otherwise first candidate.
        if metrics_path.exists():
            mm = read_csv_safely(metrics_path)
            vv = mm[(mm.get("split") == "val") & mm.get("candidate", pd.Series(dtype=str)).isin(candidate_cols)]
            if not vv.empty and "accuracy" in vv:
                candidate = str(vv.sort_values(["accuracy", "balanced_accuracy"], ascending=False).iloc[0]["candidate"])
        candidate = candidate or candidate_cols[0]
    if candidate not in pred.columns:
        raise SystemExit(f"Candidatul '{candidate}' nu exista in predictions.csv. Coloane candidate: "
                         + ", ".join(c for c in pred.columns if c.endswith("_raw") or c.endswith("_platt")))
    if threshold is None and metrics_path.exists():
        mm = read_csv_safely(metrics_path)
        vv = mm[(mm["split"] == "val") & (mm["candidate"] == candidate)] if {"split", "candidate"}.issubset(mm.columns) else pd.DataFrame()
        if not vv.empty and "threshold" in vv:
            threshold = float(vv.iloc[0]["threshold"])
    threshold = .5 if threshold is None else float(threshold)
    if not 0 < threshold < 1:
        raise SystemExit("Pragul trebuie sa fie intre 0 si 1.")
    pred[candidate] = pd.to_numeric(pred[candidate], errors="coerce")
    pred = pred.dropna(subset=[candidate, "HOME_WIN"])
    pred = pred[pred[candidate].between(0, 1)].copy()
    pred["p_selected"] = pred[candidate].astype(float)
    pred["HOME_WIN"] = pred["HOME_WIN"].astype(int)
    if not set(pred["HOME_WIN"].unique()).issubset({0, 1}):
        raise SystemExit("HOME_WIN trebuie sa contina numai 0/1.")

    requested_splits = ["val", "test"] if args.split == "both" else [args.split]
    pred = pred[pred["SPLIT"].astype(str).isin(requested_splits)].copy()
    if pred.empty:
        raise SystemExit(f"Nu exista predictii pentru split={args.split}.")

    # Save join/data integrity audit.
    (out / "data_join_audit.json").write_text(json.dumps(join_report, indent=2, ensure_ascii=False), encoding="utf-8")
    all_metrics, all_calibration, all_cases = [], [], []
    all_overconfident_errors, all_near_threshold_errors = [], []
    all_segment_frames: dict[str, list[pd.DataFrame]] = {}
    all_feature_associations, all_feature_buckets = [], []
    split_summaries = []

    for split, g0 in pred.groupby("SPLIT", sort=True):
        g = g0.copy().reset_index(drop=True)
        threshold_split = threshold
        g["p_selected"] = g[candidate].to_numpy(dtype=float)
        # Derived columns used consistently by all diagnostics.
        p = g["p_selected"].to_numpy(dtype=float)
        y = g["HOME_WIN"].to_numpy(dtype=int)
        pred_y = (p >= threshold_split).astype(int)
        g["PRED_HOME_WIN"] = pred_y
        g["CORRECT"] = pred_y == y
        g["P_TRUE_OUTCOME"] = np.where(y == 1, p, 1 - p)
        g["LOGLOSS_CONTRIBUTION"] = -np.log(np.clip(g["P_TRUE_OUTCOME"], EPS, 1 - EPS))
        g["PREDICTED_SIDE_PROBABILITY"] = np.where(pred_y == 1, p, 1 - p)
        g["PROBABILITY_CONFIDENCE"] = np.maximum(p, 1 - p)
        g["ABS_DISTANCE_FROM_THRESHOLD"] = np.abs(p - threshold_split)
        g["ABS_ACTUAL_MARGIN"] = pd.to_numeric(g.get("MARGIN", np.nan), errors="coerce").abs()
        g["MARGIN_BUCKET"] = pd.cut(g["ABS_ACTUAL_MARGIN"], [-np.inf, 3, 7, 14, np.inf],
                                     labels=["0-3 puncte", "4-7 puncte", "8-14 puncte", "15+ puncte"])
        if "GAME_DATE" in g:
            g["MONTH"] = g["GAME_DATE"].dt.month
            g["DAY_OF_WEEK"] = g["GAME_DATE"].dt.day_name()
        m = calc_metrics(g, threshold_split, do_bootstrap=not args.no_bootstrap)
        m["candidate"] = candidate
        all_metrics.append(m)
        all_calibration.append(calibrate_table(g, "p_selected", str(split)))
        cases = make_case_table(g, threshold_split, args.top_errors)
        cases.insert(0, "analysis_split", str(split))
        all_cases.append(cases)
        wrong_games = g.loc[~g["CORRECT"]].copy()
        if not wrong_games.empty:
            overconf = wrong_games[wrong_games["P_TRUE_OUTCOME"] <= 0.20].copy()
            near = wrong_games[wrong_games["ABS_DISTANCE_FROM_THRESHOLD"] <= 0.03].copy()
            if not overconf.empty:
                overconf.insert(0, "analysis_split", str(split))
                all_overconfident_errors.append(overconf)
            if not near.empty:
                near.insert(0, "analysis_split", str(split))
                all_near_threshold_errors.append(near)

        # All games, including correct ones, for reproducibility and filtering.
        g.to_csv(out / f"game_level_diagnostics_{split}.csv", index=False, encoding="utf-8-sig")
        split_summaries.append({"split": split, "games": len(g), "accuracy": m["accuracy"],
                                "logloss": m["logloss"], "wrong": m["wrong_predictions"]})

        for group, label in [("SEASON", "season"), ("MONTH", "month"), ("DAY_OF_WEEK", "day_of_week"),
                             ("MARGIN_BUCKET", "actual_margin_bucket"), ("H_TEAM_ABBREVIATION", "home_team"),
                             ("A_TEAM_ABBREVIATION", "away_team")]:
            if group in g:
                tab = group_metrics(g, group, threshold_split, args.min_group_games if "team" in label else 1)
                if not tab.empty:
                    tab.insert(0, "split", str(split))
                    all_segment_frames.setdefault(label, []).append(tab)

        # Probability confidence buckets, based on the symmetric p vs 1-p confidence.
        confidence = g["PROBABILITY_CONFIDENCE"]
        g["CONFIDENCE_BUCKET"] = pd.cut(confidence, [0.5, .55, .60, .65, .70, .75, .80, .90, 1.000001],
                                        include_lowest=True, right=False)
        conf_tab = group_metrics(g, "CONFIDENCE_BUCKET", threshold_split, 1)
        if not conf_tab.empty:
            conf_tab.insert(0, "split", str(split))
            all_segment_frames.setdefault("confidence", []).append(conf_tab)

        # Pregame feature segmentations and wrong-vs-correct association diagnostics.
        present_features = [c for c in FEATURE_PROBES if c in g.columns]
        present_features += [c for c in features if c in g.columns and c not in present_features]
        if present_features:
            assoc, buckets = create_feature_buckets(g, present_features, threshold_split)
            if not assoc.empty:
                assoc.insert(0, "split", str(split)); all_feature_associations.append(assoc)
            if not buckets.empty:
                buckets.insert(0, "split", str(split)); all_feature_buckets.append(buckets)

        save_plots(g, out, candidate, threshold_split, str(split))
        print(f"{split}: n={len(g):,} | accuracy={m['accuracy']:.4f} | AUC={m['AUC']:.4f} "
              f"| logloss={m['logloss']:.4f} | gresite={m['wrong_predictions']}")

    metrics_df = pd.DataFrame(all_metrics)
    metrics_df.to_csv(out / "selected_candidate_metrics.csv", index=False, encoding="utf-8-sig")
    calibration_df = pd.concat(all_calibration, ignore_index=True) if all_calibration else pd.DataFrame()
    calibration_df.to_csv(out / "reliability_by_probability_bin.csv", index=False, encoding="utf-8-sig")
    cases_df = pd.concat(all_cases, ignore_index=True) if all_cases else pd.DataFrame()
    cases_df.to_csv(out / "highest_loss_errors.csv", index=False, encoding="utf-8-sig")
    if all_overconfident_errors:
        pd.concat(all_overconfident_errors, ignore_index=True).to_csv(
            out / "overconfident_wrong_predictions.csv", index=False, encoding="utf-8-sig")
    else:
        pd.DataFrame().to_csv(out / "overconfident_wrong_predictions.csv", index=False, encoding="utf-8-sig")
    if all_near_threshold_errors:
        pd.concat(all_near_threshold_errors, ignore_index=True).to_csv(
            out / "wrong_predictions_near_threshold.csv", index=False, encoding="utf-8-sig")
    else:
        pd.DataFrame().to_csv(out / "wrong_predictions_near_threshold.csv", index=False, encoding="utf-8-sig")

    for name, frames in all_segment_frames.items():
        pd.concat(frames, ignore_index=True).to_csv(out / f"segments_{name}.csv", index=False, encoding="utf-8-sig")
    if all_feature_associations:
        pd.concat(all_feature_associations, ignore_index=True).to_csv(
            out / "feature_error_associations.csv", index=False, encoding="utf-8-sig")
    if all_feature_buckets:
        pd.concat(all_feature_buckets, ignore_index=True).to_csv(
            out / "feature_error_buckets.csv", index=False, encoding="utf-8-sig")

    # Candidate-level comparison copied from the modeling metrics, not used to select anew.
    comp = candidate_comparison(pred, metrics_path if metrics_path.exists() else None, candidate,
                                threshold, requested_splits)
    if not comp.empty:
        comp.to_csv(out / "candidate_comparison_from_model_run.csv", index=False, encoding="utf-8-sig")

    # Report in Romanian, with test caveat.
    lines = [
        "# NBA – analiza erorilor",
        "",
        f"- Candidat analizat: **{candidate}**",
        f"- Prag aplicat: **{threshold:.3f}** (preluat din `selected_model.json` / `metrics.csv`; nu este reoptimizat aici)",
        f"- Dataset pentru context: `{data_path}`; join pe `GAME_ID`.",
        f"- Meciuri neasociate la dataset: **{join_report.get('unmatched_prediction_games')}**",
        f"- Nealiniere SPLIT / rezultat fata de dataset: **{join_report.get('split_mismatches')} / {join_report.get('outcome_mismatches')}**",
        "",
        "> Analiza nu schimba modelul si nu cauta un prag nou. Foloseste VALIDATION pentru investigatii; TEST este prezentat separat ca audit out-of-time. In proiect, testul 2025–26 a fost deja consultat in EDA, deci nu mai este un holdout complet neatins.",
        "",
        "## Performanta candidatului",
        "",
        markdown_table(metrics_df.round(4)),
        "",
        "## Interpretare rapida",
        "",
        "- `highest_loss_errors.csv` contine meciurile clasificate gresit, ordonate dupa contributia la log-loss. Primele randuri sunt cazurile in care modelul a atribuit probabilitate mica rezultatului care s-a produs.",
        "- `overconfident_wrong_predictions.csv` contine erorile unde probabilitatea atribuita rezultatului real a fost cel mult 20%.",
        "- `wrong_predictions_near_threshold.csv` contine erorile aflate la maximum 0.03 de pragul de decizie; acestea sunt cazurile incerte, nu neaparat cele mai costisitoare.",
        "- `game_level_diagnostics_<split>.csv` contine toate meciurile si campurile derivate: predictie, corectitudine, probabilitatea rezultatului real, incredere si contributia individuala la log-loss.",
        "- `reliability_by_probability_bin.csv` verifica daca probabilitatile prezise corespund frecventelor observate.",
        "- `segments_*.csv` arata in ce sezoane, echipe, categorii de incredere si categorii de diferenta finala de scor creste rata de eroare.",
        "- `feature_error_associations.csv` compara valorile feature-urilor pre-meci in meciurile gresite fata de cele corecte. Diferentele sunt descriptive, nu cauzale si nu reprezinta importanta feature-urilor.",
        "- `feature_error_buckets.csv` arata performanta in quintilele feature-urilor pre-meci disponibile.",
        "- `candidate_comparison_from_model_run.csv` pastreaza comparatia candidatilor din rularea models.py; nu selecteaza un nou candidat pe TEST.",
        "",
        "## Indicatori pe segmente",
        "",
    ]
    for name, frames in all_segment_frames.items():
        tab = pd.concat(frames, ignore_index=True)
        lines.extend([f"### {name}", "", markdown_table(tab.round(4), 35), ""])
    if all_feature_associations:
        assoc_all = pd.concat(all_feature_associations, ignore_index=True)
        for split in requested_splits:
            sub = assoc_all[assoc_all["split"] == split].head(15)
            if not sub.empty:
                lines.extend([f"### Feature-uri asociate descriptiv cu erorile – {split}", "",
                              markdown_table(sub.round(4), 15), ""])
    lines.extend([
        "## Grafice",
        "",
        "Pentru fiecare split sunt generate distributia probabilitatilor corecte/gresite, reliability diagram, accuracy in functie de incredere si accuracy pe sezoane.",
        "",
        "## Fisiere generate",
        "",
        "- `selected_candidate_metrics.csv`",
        "- `highest_loss_errors.csv`, `overconfident_wrong_predictions.csv`, `wrong_predictions_near_threshold.csv`",
        "- `game_level_diagnostics_val.csv` / `game_level_diagnostics_test.csv`",
        "- `reliability_by_probability_bin.csv`",
        "- `segments_*.csv`",
        "- `feature_error_associations.csv` si `feature_error_buckets.csv`",
        "- `candidate_comparison_from_model_run.csv`",
        "- `data_join_audit.json` si grafice PNG",
        "",
        "## Cum se foloseste analiza pentru imbunatatiri",
        "",
        "1. Verifica mai intai ca `data_join_audit.json` arata zero mismatch-uri si aproape zero meciuri neasociate.",
        "2. Foloseste VALIDATION pentru a formula o singura ipoteza clara (de exemplu, modelul subperformeaza la diferente mici de ELO sau la back-to-back).",
        "3. Modifica feature engineering/modelul si confirma castigul in walk-forward; nu introduce reguli bazate pe identitatea meciurilor gresite din validation.",
        "4. Dupa ce metodologia este inghetata, foloseste TEST doar ca evaluare finala. Nu alege feature-uri sau praguri dupa rezultate pe TEST.",
        "",
    ])
    (out / "error_analysis_report.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n" + "=" * 82)
    print(f"Analiza terminata. Raport: {out / 'error_analysis_report.md'}")
    print(f"Candidat: {candidate} | prag: {threshold:.3f}")
    print("".join(f"{r['split']}: {r['wrong']} predictii gresite din {r['games']} (acc={r['accuracy']:.4f})\n" for r in split_summaries))


if __name__ == "__main__":
    main()
