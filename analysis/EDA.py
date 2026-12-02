#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Exploratory Data Analysis complet pentru datasetul de predictie NBA.

Compatibil cu Build_dataset.py din proiect:
  - o linie per meci;
  - coloane H_*, A_*, D_* pentru variabile pre-meci;
  - target HOME_WIN si MARGIN;
  - split cronologic train / val / test;
  - injury metadata: INJ_REPORT_FILE_FOUND, INJ_GAME_FOUND,
    INJ_BOTH_TEAMS_SUBMITTED, H_/A_INJ_TEAM_SUBMITTED.

Rulare din radacina repository-ului:
    python analysis/EDA.py

Optiuni:
    python analysis/EDA.py --data data/processed/games_clean2.csv
    python analysis/EDA.py --data data/processed/games.csv --output results/eda
    python analysis/EDA.py --no-models

Scriptul NU modifica datasetul sursa si NU scrie peste games_clean2.csv.
Toata imputarea/scalarea modelelor de diagnostic este fitata exclusiv pe TRAIN.
Setul TEST este raportat ca evaluare finala descriptiva; nu este folosit la
selectia feature-urilor sau la ajustarea modelelor.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError as exc:  # pragma: no cover
    raise SystemExit("Lipseste matplotlib. Instaleaza cu: pip install matplotlib") from exc

try:
    from scipy import stats
except ImportError as exc:  # pragma: no cover
    raise SystemExit("Lipseste scipy. Instaleaza cu: pip install scipy") from exc

try:
    from sklearn.feature_selection import mutual_info_classif
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import (
        accuracy_score,
        brier_score_loss,
        log_loss,
        roc_auc_score,
    )
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
except ImportError as exc:  # pragma: no cover
    raise SystemExit("Lipseste scikit-learn. Instaleaza cu: pip install scikit-learn") from exc

warnings.filterwarnings("ignore", category=RuntimeWarning)

# ---------------------------------------------------------------------------
# CONFIGURARE
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_CANDIDATES = [
    ROOT / "data" / "processed" / "games_clean2.csv",
    ROOT / "data" / "processed" / "games.csv",
    ROOT / "data" / "processed" / "games_clean.csv",
]
DEFAULT_OUTPUT = ROOT / "results" / "eda"
SPLITS = ["train", "val", "test"]
RANDOM_STATE = 42
BOOTSTRAP_REPS = 300
MI_MAX_ROWS = 20000
CORRELATION_THRESHOLD = 0.95
ELO_HFA = 100.0  # aceeasi constanta din Build_dataset.py; diagnostic, nu feature antrenat
RECENCY_HALF_LIFE = 8.0

ID_COLUMNS = {
    "GAME_ID", "GAME_DATE", "SEASON", "SPLIT",
    "H_TEAM_ID", "A_TEAM_ID", "H_TEAM_ABBREVIATION", "A_TEAM_ABBREVIATION",
    "H_TEAM_NAME", "A_TEAM_NAME",
}
TARGET_COLUMNS = {"HOME_WIN", "MARGIN"}
GAME_INJURY_METADATA = {
    "INJ_REPORT_FILE_FOUND", "INJ_GAME_FOUND", "INJ_REPORT_AGE_DAYS",
    "INJ_REPORT_DATE", "INJ_BOTH_TEAMS_SUBMITTED",
}

# Sezoane cu program oficial scurtat. Pentru 2019-20, sezonul a fost intrerupt
# de COVID; valoarea de 82 reprezinta programul initial, iar diferenta este
# descrisa ca sezon incomplet, nu ca eroare automata a extractorului.
TEAM_GAMES_BY_SEASON = {
    "1998-99": 50,
    "2011-12": 66,
    "2020-21": 72,
}
COVID_PARTIAL_SEASONS = {"2019-20"}

COLORS = {
    "train": "#2c6e91",
    "val": "#e0a030",
    "test": "#c0392b",
    "blue": "#2c6e91",
    "red": "#c0392b",
    "gray": "#666666",
}


# ---------------------------------------------------------------------------
# UTILITARE
# ---------------------------------------------------------------------------
def first_existing_data_path() -> Path:
    for path in DEFAULT_DATA_CANDIDATES:
        if path.exists():
            return path
    searched = "\n".join(f"  - {p}" for p in DEFAULT_DATA_CANDIDATES)
    raise SystemExit(
        "Nu am gasit CSV-ul rezultat din Build_dataset.py. Am cautat:\n"
        f"{searched}\nRuleaza mai intai extraction/Build_dataset.py sau foloseste --data."
    )


def as_float_series(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def safe_float(value: Any) -> float:
    try:
        v = float(value)
        return v if np.isfinite(v) else np.nan
    except (TypeError, ValueError):
        return np.nan


def season_start_year(season: Any) -> int:
    try:
        return int(str(season)[:4])
    except (TypeError, ValueError):
        return -1


def family_of(base: str) -> str:
    if base.startswith("R5_"):
        return "R5"
    if base.startswith("R10_"):
        return "R10"
    if base.startswith("EW"):
        return "EW"
    if base == "ELO" or base.startswith("ELO_"):
        return "ELO"
    if base.startswith("SCHED_"):
        return "SCHED"
    if base.startswith("PREV_"):
        return "PREV"
    if base.startswith("SEASON_"):
        return "SEASON"
    if base in {"REST_DAYS", "B2B", "GAMES_PLAYED"}:
        return "REST / CONTEXT"
    if base.startswith("INJ_"):
        return "INJURY"
    return "OTHER"


def wilson_interval(successes: np.ndarray | pd.Series | int,
                    total: np.ndarray | pd.Series | int,
                    z: float = 1.959963984540054) -> tuple[np.ndarray, np.ndarray]:
    k = np.asarray(successes, dtype=float)
    n = np.asarray(total, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        p = k / n
        den = 1 + z * z / n
        centre = (p + z * z / (2 * n)) / den
        half = z * np.sqrt((p * (1 - p) / n) + (z * z / (4 * n * n))) / den
    lo = np.where(n > 0, centre - half, np.nan)
    hi = np.where(n > 0, centre + half, np.nan)
    return lo, hi


def oriented_auc(y: pd.Series | np.ndarray, x: pd.Series | np.ndarray) -> tuple[float, int]:
    """AUC in directia train; returns (AUC, direction), direction in {-1,+1}."""
    yv = np.asarray(y, dtype=int)
    xv = np.asarray(x, dtype=float)
    valid = np.isfinite(xv) & np.isfinite(yv)
    if valid.sum() < 20 or np.unique(yv[valid]).size < 2 or np.nanstd(xv[valid]) == 0:
        return np.nan, 1
    auc = float(roc_auc_score(yv[valid], xv[valid]))
    direction = 1 if auc >= 0.5 else -1
    return max(auc, 1.0 - auc), direction


def bootstrap_auc_ci(y: np.ndarray, p: np.ndarray, reps: int | None = None) -> str:
    if reps is None:
        reps = BOOTSTRAP_REPS
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    valid = np.isfinite(p) & np.isfinite(y)
    y, p = y[valid], p[valid]
    if len(y) < 30 or np.unique(y).size < 2:
        return ""
    rng = np.random.default_rng(RANDOM_STATE)
    scores: list[float] = []
    for _ in range(reps):
        ix = rng.integers(0, len(y), size=len(y))
        if np.unique(y[ix]).size < 2:
            continue
        scores.append(float(roc_auc_score(y[ix], p[ix])))
    if len(scores) < 20:
        return ""
    lo, hi = np.percentile(scores, [2.5, 97.5])
    return f"{lo:.3f}–{hi:.3f}"


def season_ticks(ax: plt.Axes, seasons: list[str], step: int = 4) -> None:
    if not seasons:
        return
    ix = list(range(0, len(seasons), max(step, 1)))
    ax.set_xticks(ix)
    ax.set_xticklabels([seasons[i] for i in ix], rotation=50, ha="right", fontsize=8)


def save_figure(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def save_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    out = df.copy()
    if isinstance(out.index, pd.MultiIndex) or out.index.name is not None:
        out = out.reset_index()
    out.to_csv(path, index=False, encoding="utf-8-sig")


class Report:
    """Raport Markdown + print in consola; tabelele integrale se salveaza separat in CSV."""

    def __init__(self, path: Path, table_dir: Path):
        self.path = path
        self.table_dir = table_dir
        self.lines: list[str] = []

    def title(self, text: str) -> None:
        self.lines.extend([f"# {text}", ""])
        print(f"\n{'=' * 88}\n{text}\n{'=' * 88}")

    def section(self, text: str, level: int = 2) -> None:
        self.lines.extend(["", f"{'#' * level} {text}", ""])
        print(f"\n{'-' * 88}\n{text}\n{'-' * 88}")

    def text(self, text: str = "") -> None:
        self.lines.append(str(text))
        print(text)

    def table(self, frame: pd.DataFrame, name: str, max_rows: int = 25,
              digits: int = 4, save: bool = True) -> None:
        df = frame.copy()
        if save:
            save_csv(df, self.table_dir / f"{name}.csv")
        if df.empty:
            shown = "(tabel gol)"
        else:
            shown = df.head(max_rows).round(digits).to_string(index=False)
        self.lines.extend(["", "```text", shown, "```", ""])
        print(shown)
        if len(df) > max_rows:
            note = f"... {len(df) - max_rows} randuri suplimentare in tables/{name}.csv"
            self.lines.append(note)
            print(note)

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text("\n".join(self.lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# INCARCARE + DETECTAREA FEATURE-URILOR
# ---------------------------------------------------------------------------
def load_data(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise SystemExit(f"Nu exista fisierul: {path}")
    df = pd.read_csv(path, low_memory=False)
    required = ["GAME_ID", "GAME_DATE", "SEASON", "SPLIT", "HOME_WIN", "MARGIN"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise SystemExit(f"Dataset incompatibil. Lipsesc coloanele obligatorii: {missing}")

    df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"], errors="coerce")
    df["SEASON"] = df["SEASON"].astype("string").str.strip()
    df["SPLIT"] = df["SPLIT"].astype("string").str.strip().str.lower()
    df["HOME_WIN"] = as_float_series(df["HOME_WIN"])
    df["MARGIN"] = as_float_series(df["MARGIN"])

    # Convertim numai coloanele de features H_/A_/D_.
    # Numele si prescurtarile echipelor au aceleasi prefixe, dar sunt
    # identificatori textuali si NU trebuie convertiti numeric.
    textual_team_columns = {
        "H_TEAM_NAME", "A_TEAM_NAME",
        "H_TEAM_ABBREVIATION", "A_TEAM_ABBREVIATION",
    }
    for col in df.columns:
        if col.startswith(("H_", "A_", "D_")) and col not in textual_team_columns:
            df[col] = as_float_series(df[col])

    # Pastram explicit identitatea echipelor ca text.
    for col in textual_team_columns.intersection(df.columns):
        df[col] = df[col].astype("string").str.strip()
    if "INJ_REPORT_FILE_FOUND" in df:
        df["INJ_REPORT_FILE_FOUND"] = as_float_series(df["INJ_REPORT_FILE_FOUND"])
    if "INJ_GAME_FOUND" in df:
        df["INJ_GAME_FOUND"] = as_float_series(df["INJ_GAME_FOUND"])
    if "INJ_BOTH_TEAMS_SUBMITTED" in df:
        df["INJ_BOTH_TEAMS_SUBMITTED"] = as_float_series(df["INJ_BOTH_TEAMS_SUBMITTED"])
    if "INJ_REPORT_AGE_DAYS" in df:
        df["INJ_REPORT_AGE_DAYS"] = as_float_series(df["INJ_REPORT_AGE_DAYS"])

    df = df.sort_values(["GAME_DATE", "GAME_ID"], na_position="last").reset_index(drop=True)
    return df


def detect_feature_bases(df: pd.DataFrame) -> list[str]:
    """Returneaza doar bazele D_* care au H_ si A_ corespunzatoare."""
    bases = []
    for col in df.columns:
        if not col.startswith("D_"):
            continue
        base = col[2:]
        if f"H_{base}" not in df.columns or f"A_{base}" not in df.columns:
            continue
        if not pd.api.types.is_numeric_dtype(df[col]):
            continue
        if not (pd.api.types.is_numeric_dtype(df[f"H_{base}"]) and
                pd.api.types.is_numeric_dtype(df[f"A_{base}"])):
            continue
        bases.append(base)
    return sorted(set(bases))


def feature_columns(bases: list[str]) -> list[str]:
    return [f"D_{b}" for b in bases]


def build_feature_inventory(df: pd.DataFrame, bases: list[str]) -> pd.DataFrame:
    rows = []
    for base in bases:
        for side in ("H", "A", "D"):
            col = f"{side}_{base}"
            s = as_float_series(df[col])
            valid = s.dropna()
            rows.append({
                "column": col,
                "base_feature": base,
                "family": family_of(base),
                "role": {"H": "home team level", "A": "away team level", "D": "home minus away"}[side],
                "dtype": str(df[col].dtype),
                "missing_n": int(s.isna().sum()),
                "missing_pct": float(s.isna().mean() * 100),
                "unique_nonmissing": int(valid.nunique()),
                "mean": safe_float(valid.mean()),
                "std": safe_float(valid.std()),
            })
    for col in sorted(GAME_INJURY_METADATA.intersection(df.columns)):
        s = df[col]
        rows.append({
            "column": col, "base_feature": col, "family": "INJURY METADATA",
            "role": "game-level diagnostic (not a team-strength difference)",
            "dtype": str(s.dtype), "missing_n": int(s.isna().sum()),
            "missing_pct": float(s.isna().mean() * 100),
            "unique_nonmissing": int(s.nunique(dropna=True)),
            "mean": safe_float(as_float_series(s).mean()),
            "std": safe_float(as_float_series(s).std()),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 1. STRUCTURA DATASETULUI + INTEGRITATE
# ---------------------------------------------------------------------------
def dataset_overview(df: pd.DataFrame, bases: list[str], table_dir: Path,
                     figure_dir: Path, rep: Report) -> pd.DataFrame:
    rep.section("1. Prezentare generala a datasetului")
    numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
    overview = pd.DataFrame([
        ("games", len(df)),
        ("columns", df.shape[1]),
        ("seasons", df["SEASON"].nunique(dropna=True)),
        ("paired_feature_bases", len(bases)),
        ("numeric_columns", len(numeric_cols)),
        ("date_start", str(df["GAME_DATE"].min().date()) if df["GAME_DATE"].notna().any() else "NA"),
        ("date_end", str(df["GAME_DATE"].max().date()) if df["GAME_DATE"].notna().any() else "NA"),
        ("home_win_rate", safe_float(df["HOME_WIN"].mean())),
        ("home_wins", int((df["HOME_WIN"] == 1).sum())),
        ("away_wins", int((df["HOME_WIN"] == 0).sum())),
        ("train_games", int((df["SPLIT"] == "train").sum())),
        ("validation_games", int((df["SPLIT"] == "val").sum())),
        ("test_games", int((df["SPLIT"] == "test").sum())),
    ], columns=["metric", "value"])
    rep.table(overview, "dataset_overview", max_rows=30)

    split_rows = []
    for split in SPLITS:
        g = df[df["SPLIT"] == split]
        if g.empty:
            continue
        split_rows.append({
            "split": split, "games": len(g), "date_start": g["GAME_DATE"].min(),
            "date_end": g["GAME_DATE"].max(), "seasons": g["SEASON"].nunique(),
            "home_win_rate": g["HOME_WIN"].mean(),
            "mean_margin": g["MARGIN"].mean(), "std_margin": g["MARGIN"].std(),
        })
    split_table = pd.DataFrame(split_rows)
    rep.text("Intervalele cronologice si distributia tintei pe split:")
    rep.table(split_table, "split_overview", max_rows=10)

    inventory = build_feature_inventory(df, bases)
    rep.text(f"Inventar: {len(bases)} baze de features, fiecare disponibila in H_/A_/D_ unde este definita.")
    rep.table(inventory.sort_values(["family", "role", "column"]), "feature_inventory", max_rows=35)

    seasons = sorted(df["SEASON"].dropna().astype(str).unique())
    season_rows = []
    for season in seasons:
        g = df[df["SEASON"].astype(str) == season]
        nteams = pd.concat([g.get("H_TEAM_ID", pd.Series(dtype=float)),
                            g.get("A_TEAM_ID", pd.Series(dtype=float))]).nunique(dropna=True)
        games_per_team = TEAM_GAMES_BY_SEASON.get(season, 82)
        expected = nteams * games_per_team / 2 if nteams else np.nan
        season_rows.append({
            "season": season, "split": g["SPLIT"].mode().iat[0] if not g["SPLIT"].mode().empty else "unknown",
            "games_in_dataset": len(g), "teams": int(nteams),
            "expected_games_reference": expected,
            "coverage_vs_reference_pct": 100 * len(g) / expected if expected else np.nan,
            "games_below_reference": expected - len(g) if expected else np.nan,
            "home_win_rate": g["HOME_WIN"].mean(),
            "mean_margin": g["MARGIN"].mean(),
            "date_start": g["GAME_DATE"].min(), "date_end": g["GAME_DATE"].max(),
            "known_shortened_or_interrupted": season in TEAM_GAMES_BY_SEASON or season in COVID_PARTIAL_SEASONS,
        })
    season_coverage = pd.DataFrame(season_rows)
    rep.text("Acoperirea pe sezon este un diagnostic orientativ: numarul de meciuri poate fi redus de sezonalitate speciala, meciuri fara istoric R5/R10 sau pierderi de extractie.")
    rep.table(season_coverage, "season_coverage", max_rows=30)

    fig, ax = plt.subplots(figsize=(13, 5))
    if not season_coverage.empty:
        colors = [COLORS.get(s, COLORS["gray"]) for s in season_coverage["split"]]
        ax.bar(season_coverage["season"], season_coverage["games_in_dataset"], color=colors)
        ax.set_title("Numarul de meciuri pastrate pe sezon (culoare = split)")
        ax.set_ylabel("Meciuri")
        ax.set_xlabel("Sezon")
        ax.tick_params(axis="x", rotation=60)
        ax.grid(axis="y", alpha=0.25)
        save_figure(fig, figure_dir / "01_games_per_season.png")
    else:
        plt.close(fig)
    return season_coverage


def integrity_checks(df: pd.DataFrame, bases: list[str], table_dir: Path,
                     rep: Report) -> pd.DataFrame:
    rep.section("2. Verificari de integritate si cronologie")
    checks: list[dict[str, Any]] = []

    def add(name: str, ok: bool | None, detail: str, severity: str = "info") -> None:
        checks.append({"check": name, "status": "PASS" if ok is True else "FAIL" if ok is False else "CHECK",
                       "severity": severity, "detail": detail})

    add("GAME_ID unic", bool(df["GAME_ID"].is_unique),
        f"duplicate={int(df['GAME_ID'].duplicated().sum())}", "high")
    for col in ["GAME_ID", "GAME_DATE", "SEASON", "SPLIT", "HOME_WIN", "MARGIN"]:
        n = int(df[col].isna().sum())
        add(f"fara valori lipsa: {col}", n == 0, f"missing={n}", "high")
    valid_target = df["HOME_WIN"].dropna().isin([0, 1]).all()
    add("HOME_WIN binar", bool(valid_target), f"valori={sorted(df['HOME_WIN'].dropna().unique().tolist())}", "high")
    target_valid = df[["HOME_WIN", "MARGIN"]].dropna()
    mismatch = int((((target_valid["MARGIN"] > 0).astype(int)) != target_valid["HOME_WIN"]).sum())
    add("HOME_WIN concorda cu MARGIN > 0", mismatch == 0,
        f"mismatch={mismatch}; MARGIN=0={int((target_valid['MARGIN'] == 0).sum())}", "high")
    add("fara egaluri", bool((target_valid["MARGIN"] != 0).all()),
        f"egaluri={int((target_valid['MARGIN'] == 0).sum())}", "medium")

    allowed_splits = set(SPLITS)
    actual_splits = set(df["SPLIT"].dropna().astype(str).unique())
    add("SPLIT doar train/val/test", actual_splits.issubset(allowed_splits),
        f"valori={sorted(actual_splits)}", "high")
    season_split_n = df.groupby("SEASON", dropna=False)["SPLIT"].nunique(dropna=False)
    mixed = int((season_split_n > 1).sum())
    add("fiecare sezon intr-un singur split", mixed == 0,
        f"sezoane impartite intre splituri={mixed}", "high")

    if {"H_TEAM_ID", "A_TEAM_ID"}.issubset(df.columns):
        same = int((df["H_TEAM_ID"] == df["A_TEAM_ID"]).sum())
        missing_ids = int(df[["H_TEAM_ID", "A_TEAM_ID"]].isna().any(axis=1).sum())
        add("home si away sunt echipe diferite", same == 0, f"aceeasi echipa={same}", "high")
        add("ID-uri home/away complete", missing_ids == 0, f"randuri fara ID={missing_ids}", "high")

    numeric = df.select_dtypes(include=np.number)
    inf_count = int(np.isinf(numeric.to_numpy(dtype=float, copy=False)).sum()) if len(numeric.columns) else 0
    add("fara valori infinite", inf_count == 0, f"infinite={inf_count}", "high")

    # Datele din splituri trebuie sa fie strict ordonate in timp.
    ranges = df.groupby("SPLIT")["GAME_DATE"].agg(date_min="min", date_max="max", games="size")
    order = [s for s in SPLITS if s in ranges.index]
    chronology_ok = True
    chronology_detail = []
    for left, right in zip(order, order[1:]):
        ok = bool(ranges.loc[left, "date_max"] < ranges.loc[right, "date_min"])
        chronology_ok &= ok
        chronology_detail.append(f"{left}.max < {right}.min: {ok}")
    add("splituri strict cronologice", chronology_ok, "; ".join(chronology_detail), "high")

    # D = H - A. Pentru injury diferenta este definita numai cand ambele echipe au trimis raport.
    both_submitted = None
    if {"H_INJ_TEAM_SUBMITTED", "A_INJ_TEAM_SUBMITTED"}.issubset(df.columns):
        both_submitted = (df["H_INJ_TEAM_SUBMITTED"].eq(1) & df["A_INJ_TEAM_SUBMITTED"].eq(1))
        if "INJ_BOTH_TEAMS_SUBMITTED" in df.columns:
            meta_match = int((df["INJ_BOTH_TEAMS_SUBMITTED"].fillna(0).astype(int) != both_submitted.astype(int)).sum())
            add("INJ_BOTH_TEAMS_SUBMITTED concorda cu H/A flags", meta_match == 0,
                f"mismatch={meta_match}", "medium")
        if "INJ_GAME_FOUND" in df.columns:
            exact = as_float_series(df["INJ_GAME_FOUND"]).fillna(0).eq(1)
            submitted_without_match = int((both_submitted & ~exact).sum())
            add("ambele echipe raportate numai dupa matchup exact", submitted_without_match == 0,
                f"both-submitted fara exact matchup={submitted_without_match}", "high")
        if "INJ_REPORT_FILE_FOUND" in df.columns and "INJ_GAME_FOUND" in df.columns:
            file_found = as_float_series(df["INJ_REPORT_FILE_FOUND"]).fillna(0).eq(1)
            exact = as_float_series(df["INJ_GAME_FOUND"]).fillna(0).eq(1)
            exact_without_file = int((exact & ~file_found).sum())
            add("matchup exact implica fisier D-1 gasit", exact_without_file == 0,
                f"exact matchup fara fisier={exact_without_file}", "high")

    d_checks = []
    for base in bases:
        h = as_float_series(df[f"H_{base}"])
        a = as_float_series(df[f"A_{base}"])
        d = as_float_series(df[f"D_{base}"])
        mask = h.notna() & a.notna() & d.notna()
        if base.startswith("INJ_") and both_submitted is not None:
            outside = int((d.notna() & ~both_submitted).sum())
            if outside:
                d_checks.append({"feature": base, "rows_checked": int(mask.sum()),
                                 "max_abs_error": np.nan, "non_null_without_both_reports": outside,
                                 "status": "FAIL"})
                continue
            mask &= both_submitted
        err = (d[mask] - (h[mask] - a[mask])).abs()
        max_err = float(err.max()) if len(err) else np.nan
        d_checks.append({"feature": base, "rows_checked": int(mask.sum()),
                         "max_abs_error": max_err, "non_null_without_both_reports": 0,
                         "status": "PASS" if (len(err) == 0 or max_err < 1e-6) else "FAIL"})
    dtab = pd.DataFrame(d_checks)
    if not dtab.empty:
        save_csv(dtab, table_dir / "difference_identity_checks.csv")
        fail_n = int((dtab["status"] == "FAIL").sum())
        add("D_* = H_* - A_*", fail_n == 0,
            f"features verificate={len(dtab)}, esecuri={fail_n}; detalii in difference_identity_checks.csv", "high")

    # Injury D_* de numar trebuie sa fie cunoscute cand ambele echipe au raportat.
    for col in ["D_INJ_OUT_N", "D_INJ_QD_N"]:
        if col in df.columns and both_submitted is not None:
            n_missing = int(df.loc[both_submitted, col].isna().sum())
            add(f"{col} disponibil cand ambele echipe raporteaza", n_missing == 0,
                f"missing in both-submitted games={n_missing}", "medium")

    if {"GAME_DATE", "INJ_REPORT_DATE", "INJ_REPORT_FILE_FOUND"}.issubset(df.columns):
        report_dates = pd.to_datetime(df["INJ_REPORT_DATE"], errors="coerce")
        game_dates = df["GAME_DATE"].dt.normalize()
        age = (game_dates - report_dates.dt.normalize()).dt.days
        known = df["INJ_REPORT_FILE_FOUND"].eq(1) & report_dates.notna()
        bad = int((age[known] != 1).sum())
        add("raportul injury este D-1", bad == 0,
            f"rapoarte verificate={int(known.sum())}, date diferite de D-1={bad}", "high")

    # Detectie de coloane post-meci in setul de features H/A/D. R5_PTS este istoric
    # si permis; H_PTS/A_PTS ori D_PTS (fara prefix rolling) ar fi suspecte.
    forbidden_bases = {"PTS", "PTS_OPP", "WIN", "WL", "MARGIN", "HOME_WIN", "FGM", "FGA",
                       "FG3M", "FG3A", "FTM", "FTA", "OREB", "DREB", "REB", "AST", "POSS",
                       "FG_PCT", "FG3_PCT", "FT_PCT"}
    leaked_names = [b for b in bases if b in forbidden_bases]
    add("nu apar box-score features din meciul curent", len(leaked_names) == 0,
        f"coloane suspecte={leaked_names or 'niciuna'}", "high")

    result = pd.DataFrame(checks)
    rep.table(result, "integrity_checks", max_rows=60)
    if (result["status"] == "FAIL").any():
        rep.text("ATENTIE: exista verificari esuate. Nu trece direct la modelare; investigheaza randurile/coloanele indicate.")
    else:
        rep.text("Nu au fost detectate esecuri in verificarile principale de integritate.")
    rep.table(ranges.reset_index(), "split_date_ranges", max_rows=10)
    return result


def team_timeline_checks(df: pd.DataFrame, table_dir: Path, rep: Report) -> pd.DataFrame:
    rep.section("3. Cronologia fiecarei echipe in fiecare sezon")
    need = {"GAME_ID", "GAME_DATE", "SEASON", "H_TEAM_ID", "A_TEAM_ID", "H_GAMES_PLAYED", "A_GAMES_PLAYED"}
    if not need.issubset(df.columns):
        rep.text(f"Sar peste verificarea GAMES_PLAYED; lipsesc coloane: {sorted(need - set(df.columns))}")
        return pd.DataFrame()
    cols = ["GAME_ID", "GAME_DATE", "SEASON"]
    home = df[cols + ["H_TEAM_ID", "H_GAMES_PLAYED"]].rename(columns={"H_TEAM_ID": "TEAM_ID", "H_GAMES_PLAYED": "GAMES_PLAYED"})
    away = df[cols + ["A_TEAM_ID", "A_GAMES_PLAYED"]].rename(columns={"A_TEAM_ID": "TEAM_ID", "A_GAMES_PLAYED": "GAMES_PLAYED"})
    long = pd.concat([home, away], ignore_index=True).sort_values(["TEAM_ID", "SEASON", "GAME_DATE", "GAME_ID"])
    same_day = int(long.duplicated(["TEAM_ID", "GAME_DATE"], keep=False).sum())
    long["GAMES_PLAYED"] = as_float_series(long["GAMES_PLAYED"])
    long["gp_step"] = long.groupby(["TEAM_ID", "SEASON"])["GAMES_PLAYED"].diff()
    rows = []
    for (team, season), g in long.groupby(["TEAM_ID", "SEASON"], dropna=False):
        steps = g["gp_step"].dropna()
        bad_steps = int((steps != 1).sum())
        rows.append({
            "TEAM_ID": team, "SEASON": season, "games_in_dataset": len(g),
            "first_games_played": safe_float(g["GAMES_PLAYED"].iloc[0]),
            "last_games_played": safe_float(g["GAMES_PLAYED"].iloc[-1]),
            "non_unit_gp_steps": bad_steps,
            "max_gp_step": safe_float(steps.max()) if len(steps) else np.nan,
        })
    table = pd.DataFrame(rows)
    save_csv(table, table_dir / "team_season_timeline.csv")
    summary = pd.DataFrame([
        {"metric": "team/date duplicates", "value": same_day,
         "interpretation": "O echipa apare de mai multe ori in aceeasi zi; verifica datele calendaristice."},
        {"metric": "team-season groups", "value": len(table),
         "interpretation": "Numar de serii echipa-sezon verificate."},
        {"metric": "groups with non-unit GP steps", "value": int((table["non_unit_gp_steps"] > 0).sum()),
         "interpretation": "Poate indica meciuri filtrate/lipsa; builder-ul elimina intentionat partide fara istoric R5/R10."},
        {"metric": "groups whose first GP is above zero", "value": int((table["first_games_played"] > 0).sum()),
         "interpretation": "Poate fi asteptat dupa filtrarea meciurilor initiale fara R5/R10; nu este singur dovada de leakage."},
    ])
    rep.table(summary, "team_timeline_summary", max_rows=10)
    rep.table(table.sort_values(["non_unit_gp_steps", "first_games_played"], ascending=False),
              "team_season_timeline_top_issues", max_rows=25)
    if same_day:
        rep.text(f"ATENTIE: {same_day} randuri apartin unor echipe cu mai multe meciuri in aceeasi zi.")
    return table


# ---------------------------------------------------------------------------
# 4. VALORI LIPSA + ACOPERIRE
# ---------------------------------------------------------------------------
def missingness_analysis(df: pd.DataFrame, bases: list[str], table_dir: Path,
                         figure_dir: Path, rep: Report) -> None:
    rep.section("4. Valori lipsa: global, pe split si pe sezon")
    miss = pd.DataFrame({
        "column": df.columns,
        "missing_n": df.isna().sum().values,
        "missing_pct": (df.isna().mean().values * 100),
        "dtype": [str(df[c].dtype) for c in df.columns],
    }).sort_values(["missing_pct", "missing_n"], ascending=False)
    rep.table(miss, "missingness_all_columns", max_rows=30)

    feature_cols = []
    for b in bases:
        feature_cols.extend([f"H_{b}", f"A_{b}", f"D_{b}"])
    feature_cols = [c for c in feature_cols if c in df.columns]
    by_split_rows = []
    for split, g in df.groupby("SPLIT", dropna=False):
        for col in feature_cols:
            by_split_rows.append({"split": split, "column": col, "missing_n": int(g[col].isna().sum()),
                                  "missing_pct": 100 * g[col].isna().mean()})
    by_split = pd.DataFrame(by_split_rows)
    save_csv(by_split, table_dir / "missingness_by_split.csv")

    by_season_rows = []
    for season, g in df.groupby("SEASON", dropna=False, sort=True):
        for col in feature_cols:
            by_season_rows.append({"season": season, "column": col, "missing_n": int(g[col].isna().sum()),
                                   "missing_pct": 100 * g[col].isna().mean(), "games": len(g)})
    by_season = pd.DataFrame(by_season_rows)
    save_csv(by_season, table_dir / "missingness_by_season.csv")

    family_rows = []
    for b in bases:
        cols = [f"H_{b}", f"A_{b}", f"D_{b}"]
        block = df[cols]
        family_rows.append({"feature": b, "family": family_of(b),
                            "home_missing_pct": 100 * block[f"H_{b}"].isna().mean(),
                            "away_missing_pct": 100 * block[f"A_{b}"].isna().mean(),
                            "difference_missing_pct": 100 * block[f"D_{b}"].isna().mean(),
                            "any_side_missing_pct": 100 * block[[f"H_{b}", f"A_{b}"]].isna().any(axis=1).mean()})
    family_missing = pd.DataFrame(family_rows).sort_values("difference_missing_pct", ascending=False)
    rep.table(family_missing, "missingness_by_feature_family", max_rows=40)

    feature_miss = miss[miss["column"].isin(feature_cols)].head(30).sort_values("missing_pct")
    if not feature_miss.empty:
        fig, ax = plt.subplots(figsize=(9, max(4, 0.28 * len(feature_miss))))
        ax.barh(feature_miss["column"], feature_miss["missing_pct"], color=COLORS["blue"])
        ax.set_xlabel("Valori lipsa (%)")
        ax.set_title("Top 30 coloane de features cu valori lipsa")
        ax.grid(axis="x", alpha=0.25)
        save_figure(fig, figure_dir / "02_missingness_top_features.png")

    # Explicit: injury NaN este structural atunci cand lipseste submit-ul, nu zero accidentari.
    injury_cols = [c for c in ["D_INJ_OUT_N", "D_INJ_QD_N", "D_INJ_OUT_PREV_MIN_SUM", "D_INJ_QD_PREV_MIN_SUM"] if c in df]
    if injury_cols and "INJ_BOTH_TEAMS_SUBMITTED" in df:
        both = df["INJ_BOTH_TEAMS_SUBMITTED"].eq(1)
        rows = []
        for col in injury_cols:
            rows.append({"feature": col,
                         "missing_when_both_submitted_pct": 100 * df.loc[both, col].isna().mean() if both.any() else np.nan,
                         "missing_when_not_both_submitted_pct": 100 * df.loc[~both, col].isna().mean() if (~both).any() else np.nan,
                         "n_both_submitted": int(both.sum()), "n_not_both_submitted": int((~both).sum())})
        rep.text("Lipsurile INJ_* sunt separate explicit: un raport neprezentat nu inseamna zero accidentari.")
        rep.table(pd.DataFrame(rows), "injury_missingness_mechanism", max_rows=10)


def injury_coverage_analysis(df: pd.DataFrame, table_dir: Path, figure_dir: Path,
                             rep: Report) -> None:
    rep.section("5. Acoperirea rapoartelor de accidentari D-1")
    needed = {"INJ_REPORT_FILE_FOUND", "INJ_GAME_FOUND", "INJ_BOTH_TEAMS_SUBMITTED",
              "H_INJ_TEAM_SUBMITTED", "A_INJ_TEAM_SUBMITTED"}
    if not needed.issubset(df.columns):
        rep.text(f"Nu pot rula complet analiza injury: lipsesc {sorted(needed - set(df.columns))}.")
        return

    data = df.copy()
    flags = ["INJ_REPORT_FILE_FOUND", "INJ_GAME_FOUND", "INJ_BOTH_TEAMS_SUBMITTED",
             "H_INJ_TEAM_SUBMITTED", "A_INJ_TEAM_SUBMITTED"]
    for c in flags:
        data[c] = as_float_series(data[c]).fillna(0)

    grouped = data.groupby("SEASON", sort=True).agg(
        games=("GAME_ID", "size"),
        report_file_games=("INJ_REPORT_FILE_FOUND", "sum"),
        exact_matchup_games=("INJ_GAME_FOUND", "sum"),
        both_teams_submitted_games=("INJ_BOTH_TEAMS_SUBMITTED", "sum"),
        home_submitted_games=("H_INJ_TEAM_SUBMITTED", "sum"),
        away_submitted_games=("A_INJ_TEAM_SUBMITTED", "sum"),
    ).reset_index()
    for numerator, suffix in [
        ("report_file_games", "report_file_coverage_pct"),
        ("exact_matchup_games", "exact_matchup_coverage_pct"),
        ("both_teams_submitted_games", "both_submitted_coverage_pct"),
        ("home_submitted_games", "home_submitted_coverage_pct"),
        ("away_submitted_games", "away_submitted_coverage_pct"),
    ]:
        grouped[suffix] = 100 * grouped[numerator] / grouped["games"]
    rep.table(grouped, "injury_coverage_by_season", max_rows=30)

    any_report_games = data.loc[data["INJ_REPORT_FILE_FOUND"].eq(1), "GAME_DATE"].dropna()
    if not any_report_games.empty:
        era_start = any_report_games.min()
        era = data[data["GAME_DATE"] >= era_start].copy()
        coverage = pd.DataFrame([
            {"period": "all dataset", "games": len(data),
             "D1_file_pct": 100 * data["INJ_REPORT_FILE_FOUND"].mean(),
             "exact_matchup_pct": 100 * data["INJ_GAME_FOUND"].mean(),
             "both_teams_submitted_pct": 100 * data["INJ_BOTH_TEAMS_SUBMITTED"].mean(),
             "home_team_submitted_pct": 100 * data["H_INJ_TEAM_SUBMITTED"].mean(),
             "away_team_submitted_pct": 100 * data["A_INJ_TEAM_SUBMITTED"].mean(),
             "period_start": data["GAME_DATE"].min()},
            {"period": "injury-report era", "games": len(era),
             "D1_file_pct": 100 * era["INJ_REPORT_FILE_FOUND"].mean(),
             "exact_matchup_pct": 100 * era["INJ_GAME_FOUND"].mean(),
             "both_teams_submitted_pct": 100 * era["INJ_BOTH_TEAMS_SUBMITTED"].mean(),
             "home_team_submitted_pct": 100 * era["H_INJ_TEAM_SUBMITTED"].mean(),
             "away_team_submitted_pct": 100 * era["A_INJ_TEAM_SUBMITTED"].mean(),
             "period_start": era_start},
        ])
        rep.text(f"Acoperirea in era rapoartelor incepe la primul meci cu fisier D-1: {era_start.date()}.")
        rep.table(coverage, "injury_coverage_period_comparison", max_rows=5)
    else:
        era_start = None
        rep.text("Nu exista niciun fisier D-1 identificat in dataset.")

    plot = grouped.set_index("SEASON")[["report_file_coverage_pct", "exact_matchup_coverage_pct", "both_submitted_coverage_pct"]]
    fig, ax = plt.subplots(figsize=(12, 5))
    if not plot.empty:
        for col, label in [("report_file_coverage_pct", "D-1 file found"),
                           ("exact_matchup_coverage_pct", "Exact matchup found"),
                           ("both_submitted_coverage_pct", "Both teams submitted")]:
            ax.plot(plot.index, plot[col], marker="o", ms=3, linewidth=1.5, label=label)
        ax.set_ylim(0, 105)
        ax.set_ylabel("Meciuri acoperite (%)")
        ax.set_title("Acoperirea rapoartelor de accidentari pe sezon")
        ax.tick_params(axis="x", rotation=60)
        ax.grid(alpha=0.25)
        ax.legend()
        save_figure(fig, figure_dir / "10_injury_coverage_by_season.png")
    else:
        plt.close(fig)

    if "INJ_REPORT_AGE_DAYS" in data.columns:
        ages = as_float_series(data.loc[data["INJ_REPORT_FILE_FOUND"].eq(1), "INJ_REPORT_AGE_DAYS"]).dropna()
        rep.table(pd.DataFrame([{
            "reports": len(ages), "mean_age_days": ages.mean() if len(ages) else np.nan,
            "min_age_days": ages.min() if len(ages) else np.nan,
            "max_age_days": ages.max() if len(ages) else np.nan,
            "not_one_day_old": int((ages != 1).sum()) if len(ages) else 0,
        }]), "injury_report_age_summary", max_rows=5)

    # Analiza severitatii numai unde ambele echipe au fost trimise explicit.
    both = data["INJ_BOTH_TEAMS_SUBMITTED"].eq(1)
    analysis_rows = []
    for feature in ["OUT_N", "QD_N", "OUT_PREV_MIN_SUM", "QD_PREV_MIN_SUM"]:
        col = f"D_INJ_{feature}"
        if col not in data:
            continue
        tmp = data.loc[both, ["HOME_WIN", "MARGIN", col]].copy()
        tmp[col] = as_float_series(tmp[col])
        tmp = tmp.dropna(subset=[col])
        if tmp.empty:
            continue
        tmp["injury_balance"] = pd.cut(tmp[col], [-np.inf, -0.5, 0.5, np.inf],
                                       labels=["Home fewer", "Equal", "Home more"])
        summary = tmp.groupby("injury_balance", observed=False).agg(
            games=("HOME_WIN", "size"), home_win_rate=("HOME_WIN", "mean"),
            mean_margin=("MARGIN", "mean"), mean_difference=(col, "mean"),
        ).reset_index()
        summary.insert(0, "feature", col)
        analysis_rows.extend(summary.to_dict("records"))
    if analysis_rows:
        injury_effect = pd.DataFrame(analysis_rows)
        rep.text("Asocierea descriptiva dintre dezechilibrul de absente si rezultat. Subsetul contine numai meciuri in care ambele echipe au trimis raport; nu este interpretare cauzala.")
        rep.table(injury_effect, "injury_imbalance_vs_outcome", max_rows=30)
        out_only = injury_effect[injury_effect["feature"] == "D_INJ_OUT_N"]
        if not out_only.empty:
            fig, ax = plt.subplots(figsize=(7, 4.5))
            ax.bar(out_only["injury_balance"].astype(str), 100 * out_only["home_win_rate"], color=COLORS["blue"])
            ax.set_ylabel("Home wins (%)")
            ax.set_title("Rata victoriilor gazdelor dupa diferenta de jucatori OUT")
            ax.grid(axis="y", alpha=0.25)
            save_figure(fig, figure_dir / "11_injury_imbalance_vs_home_win.png")
    else:
        rep.text("Nu exista suficiente date pentru analiza dezechilibrului injury (ambele echipe raportate).")


# ---------------------------------------------------------------------------
# 6. TARGET, ERE, DISTRIBUTII, CONTEXT
# ---------------------------------------------------------------------------
def target_analysis(df: pd.DataFrame, table_dir: Path, figure_dir: Path,
                    rep: Report) -> None:
    rep.section("6. Variabilele tinta: HOME_WIN si MARGIN")
    counts = df["HOME_WIN"].value_counts(dropna=True).reindex([0, 1], fill_value=0)
    target_dist = pd.DataFrame([
        {"class": "Away win (HOME_WIN=0)", "games": int(counts.loc[0]), "share_pct": 100 * counts.loc[0] / len(df)},
        {"class": "Home win (HOME_WIN=1)", "games": int(counts.loc[1]), "share_pct": 100 * counts.loc[1] / len(df)},
    ])
    rep.table(target_dist, "target_distribution", max_rows=5)

    by_split = df.groupby("SPLIT", sort=False).agg(
        games=("HOME_WIN", "size"), home_wins=("HOME_WIN", "sum"),
        home_win_rate=("HOME_WIN", "mean"), margin_mean=("MARGIN", "mean"),
        margin_median=("MARGIN", "median"), margin_std=("MARGIN", "std"),
        margin_q05=("MARGIN", lambda s: s.quantile(0.05)),
        margin_q95=("MARGIN", lambda s: s.quantile(0.95)),
    ).reindex(SPLITS).reset_index()
    rep.table(by_split, "target_by_split", max_rows=10)

    season = df.groupby("SEASON", sort=True).agg(
        games=("HOME_WIN", "size"), home_wins=("HOME_WIN", "sum"),
        home_win_rate=("HOME_WIN", "mean"), mean_margin=("MARGIN", "mean"),
        median_margin=("MARGIN", "median"), std_margin=("MARGIN", "std"),
    ).reset_index()
    lo, hi = wilson_interval(season["home_wins"], season["games"])
    season["home_win_ci95_low"] = lo
    season["home_win_ci95_high"] = hi
    rep.table(season, "target_by_season", max_rows=35)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    bars = ax.bar(target_dist["class"], target_dist["share_pct"], color=[COLORS["red"], COLORS["blue"]])
    ax.bar_label(bars, fmt="%.1f%%", padding=3)
    ax.set_ylim(0, max(65, float(target_dist["share_pct"].max()) + 8))
    ax.set_ylabel("Pondere (%)")
    ax.set_title("Distributia variabilei HOME_WIN")
    ax.grid(axis="y", alpha=0.25)
    save_figure(fig, figure_dir / "03_target_distribution.png")

    seasons = season["SEASON"].astype(str).tolist()
    x = np.arange(len(season))
    fig, ax = plt.subplots(figsize=(13, 5))
    ax.plot(x, 100 * season["home_win_rate"], marker="o", ms=3, color=COLORS["blue"])
    ax.fill_between(x, 100 * season["home_win_ci95_low"], 100 * season["home_win_ci95_high"], alpha=0.18)
    overall = 100 * df["HOME_WIN"].mean()
    ax.axhline(overall, color=COLORS["gray"], linestyle="--", linewidth=1, label=f"Overall = {overall:.1f}%")
    season_ticks(ax, seasons, 4)
    ax.set_ylabel("Home win rate (%)")
    ax.set_title("Avantajul terenului propriu pe sezon (IC 95% Wilson)")
    ax.grid(alpha=0.25)
    ax.legend()
    save_figure(fig, figure_dir / "04_home_advantage_by_season.png")

    train_margin = as_float_series(df.loc[df["SPLIT"] == "train", "MARGIN"]).dropna()
    if len(train_margin) > 10:
        sample = train_margin.sample(min(5000, len(train_margin)), random_state=RANDOM_STATE)
        margin_stats = pd.DataFrame([{
            "n": len(train_margin), "mean": train_margin.mean(), "std": train_margin.std(),
            "median": train_margin.median(), "skew": stats.skew(train_margin),
            "kurtosis_excess": stats.kurtosis(train_margin),
            "q01": train_margin.quantile(0.01), "q05": train_margin.quantile(0.05),
            "q95": train_margin.quantile(0.95), "q99": train_margin.quantile(0.99),
        }])
        rep.table(margin_stats, "margin_distribution_stats", max_rows=5)
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
        axes[0].hist(train_margin, bins=60, density=True, alpha=0.8, edgecolor="white")
        axes[0].set_title("Distributia MARGIN (train)")
        axes[0].set_xlabel("Puncte gazde - puncte oaspeti")
        axes[0].set_ylabel("Densitate")
        stats.probplot(sample, dist="norm", plot=axes[1])
        axes[1].set_title("QQ-plot MARGIN (train)")
        save_figure(fig, figure_dir / "05_margin_distribution.png")

    # Pe ere, pentru interpretare descriptiva.
    temp = df.copy()
    temp["season_start_year"] = temp["SEASON"].map(season_start_year)
    bins = [1900, 1990, 2000, 2010, 2020, 2100]
    labels = ["pana-1989", "1990-99", "2000-09", "2010-19", "2020+"]
    temp["era"] = pd.cut(temp["season_start_year"], bins=bins, labels=labels, right=False)
    era = temp.groupby("era", observed=False).agg(
        games=("HOME_WIN", "size"), home_win_rate=("HOME_WIN", "mean"),
        mean_margin=("MARGIN", "mean"), std_margin=("MARGIN", "std"),
    ).reset_index()
    rep.table(era, "home_advantage_by_era", max_rows=10)

    if season["SEASON"].nunique() >= 5:
        year = season["SEASON"].astype(str).str[:4].astype(int).to_numpy()
        rate = season["home_win_rate"].to_numpy()
        lr = stats.linregress(year, rate)
        rep.text(f"Trend liniar descriptiv al home-win-rate: {lr.slope * 10:+.4f} rata pe deceniu; p={lr.pvalue:.3g}, R²={lr.rvalue ** 2:.3f}. Nu este relatie cauzala si poate fi influentat de COVID si schimbari de reguli.")


def feature_distribution_analysis(df: pd.DataFrame, bases: list[str],
                                  table_dir: Path, figure_dir: Path,
                                  rep: Report) -> None:
    rep.section("7. Distributii, variabilitate si outlieri ai feature-urilor")
    rows = []
    for base in bases:
        col = f"D_{base}"
        x = as_float_series(df.loc[df["SPLIT"] == "train", col]).dropna()
        if x.empty:
            continue
        q1, q3 = x.quantile([0.25, 0.75])
        iqr = q3 - q1
        out_15 = float(((x < q1 - 1.5 * iqr) | (x > q3 + 1.5 * iqr)).mean() * 100) if iqr else 0.0
        out_3 = float(((x < q1 - 3 * iqr) | (x > q3 + 3 * iqr)).mean() * 100) if iqr else 0.0
        rows.append({
            "feature": col, "family": family_of(base), "n": len(x), "missing_train_pct": 100 * df.loc[df["SPLIT"] == "train", col].isna().mean(),
            "mean": x.mean(), "std": x.std(), "median": x.median(),
            "q01": x.quantile(0.01), "q05": x.quantile(0.05), "q95": x.quantile(0.95), "q99": x.quantile(0.99),
            "min": x.min(), "max": x.max(), "skew": stats.skew(x) if x.nunique() > 2 else 0.0,
            "kurtosis_excess": stats.kurtosis(x) if x.nunique() > 2 else 0.0,
            "pct_outside_1_5IQR": out_15, "pct_outside_3IQR": out_3,
            "pct_zero": 100 * (x == 0).mean(), "unique": x.nunique(),
        })
    table = pd.DataFrame(rows)
    if table.empty:
        rep.text("Nu exista suficiente features numerice pentru distributii.")
        return
    rep.table(table.sort_values("pct_outside_3IQR", ascending=False), "feature_distribution_stats", max_rows=30)

    preferred = [
        "ELO", "R5_NET_RTG", "R10_NET_RTG", "EW15_NET_RTG", "SEASON_NET_RTG",
        "SEASON_WIN_PCT", "PREV_SRS", "REST_DAYS", "B2B", "SCHED_GAMES_PREV7D",
        "SCHED_3IN4", "INJ_OUT_N", "INJ_QD_N", "INJ_OUT_PREV_MIN_SUM",
    ]
    chosen = [f"D_{b}" for b in preferred if b in bases]
    # Fill remaining slots using highest variance, while avoiding >12 charts.
    for b in table.sort_values("std", ascending=False)["feature"].tolist():
        if b not in chosen:
            chosen.append(b)
        if len(chosen) >= 12:
            break
    for col in chosen[:12]:
        x = as_float_series(df.loc[df["SPLIT"] == "train", col]).dropna()
        if x.empty:
            continue
        fig, ax = plt.subplots(figsize=(7, 4.3))
        ax.hist(x, bins=45, edgecolor="white", linewidth=0.35, alpha=0.85)
        ax.axvline(x.mean(), color=COLORS["red"], linestyle="--", label=f"Mean={x.mean():.2f}")
        ax.axvline(x.median(), color=COLORS["gray"], linestyle=":", label=f"Median={x.median():.2f}")
        ax.set_title(f"Distributia {col} (train)")
        ax.set_xlabel(col)
        ax.set_ylabel("Numar de meciuri")
        ax.grid(axis="y", alpha=0.2)
        ax.legend()
        save_figure(fig, figure_dir / f"feature_{col.lower()}_distribution.png")


def era_drift_analysis(df: pd.DataFrame, bases: list[str], figure_dir: Path,
                       table_dir: Path, rep: Report) -> None:
    rep.section("8. Evolutia jocului NBA si drift pe sezoane")
    candidates = [b for b in ["R10_PTS", "R10_FG3_PCT", "R10_POSS", "R10_EFG", "R10_TOV_RATE",
                               "R10_FT_RATE", "R10_NET_RTG", "R10_OFF_RTG", "R10_DEF_RTG"] if b in bases]
    if not candidates:
        rep.text("Nu exista coloanele R10_* necesare pentru analiza evolutiei jocului.")
        return
    grouped_rows = []
    for season, g in df.groupby("SEASON", sort=True):
        row: dict[str, Any] = {"SEASON": season, "games": len(g)}
        for b in candidates:
            # media H si A ponderata pe aparitii in meciuri; este descriptiva.
            vals = pd.concat([as_float_series(g[f"H_{b}"]), as_float_series(g[f"A_{b}"])], ignore_index=True)
            row[b] = vals.mean()
        grouped_rows.append(row)
    season_means = pd.DataFrame(grouped_rows)
    rep.table(season_means, "league_feature_trends", max_rows=35)

    ncols = 3
    nrows = int(math.ceil(len(candidates) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(14, 3.7 * nrows), squeeze=False)
    seasons = season_means["SEASON"].astype(str).tolist()
    for ax, b in zip(axes.ravel(), candidates):
        ax.plot(np.arange(len(seasons)), season_means[b], marker="o", ms=2.8, linewidth=1.3)
        season_ticks(ax, seasons, step=6)
        ax.set_title(f"{b} – media ligi")
        ax.grid(alpha=0.2)
    for ax in axes.ravel()[len(candidates):]:
        ax.axis("off")
    save_figure(fig, figure_dir / "12_nba_game_evolution.png")
    rep.text("Trendurile de volum/eficienta variaza intre ere. Distributiile din trecut nu sunt automat identice cu cele din sezonul test; evaluarea out-of-time este obligatorie.")


# ---------------------------------------------------------------------------
# 9. RELATIA CU TINTA, CORELAȚII, STABILITATE SI DRIFT
# ---------------------------------------------------------------------------
def feature_target_relationships(df: pd.DataFrame, bases: list[str],
                                 table_dir: Path, figure_dir: Path,
                                 rep: Report) -> pd.DataFrame:
    rep.section("9. Relatia dintre feature-uri si HOME_WIN / MARGIN (fit diagnostic pe TRAIN)")
    train = df[df["SPLIT"] == "train"].copy()
    rows = []
    usable = []
    for base in bases:
        col = f"D_{base}"
        x = as_float_series(train[col])
        mask = x.notna() & train["HOME_WIN"].notna() & train["MARGIN"].notna()
        if mask.sum() < 50 or x[mask].nunique() < 2:
            continue
        auc, direction = oriented_auc(train.loc[mask, "HOME_WIN"], x[mask])
        raw_auc = float(roc_auc_score(train.loc[mask, "HOME_WIN"], x[mask]))
        rows.append({
            "feature": col, "family": family_of(base), "n_nonmissing": int(mask.sum()),
            "coverage_train_pct": 100 * mask.mean(), "pearson_margin": x[mask].corr(train.loc[mask, "MARGIN"]),
            "spearman_margin": x[mask].corr(train.loc[mask, "MARGIN"], method="spearman"),
            "auc_raw": raw_auc, "auc_oriented": auc, "direction": direction,
            "auc_lift_over_random": auc - 0.5,
        })
        usable.append(col)
    relation = pd.DataFrame(rows)
    if relation.empty:
        rep.text("Nu exista suficiente observatii complete in train pentru analiza feature-target.")
        return relation

    # MI se calculeaza pe matrice imputata cu medianele TRAIN; medianele nu folosesc val/test.
    mi_cols = relation.sort_values("coverage_train_pct", ascending=False)["feature"].tolist()
    X = train[mi_cols].apply(pd.to_numeric, errors="coerce")
    medians = X.median()
    X = X.fillna(medians).fillna(0)
    y = train["HOME_WIN"].astype(int)
    if len(X) > MI_MAX_ROWS:
        sample = X.sample(MI_MAX_ROWS, random_state=RANDOM_STATE).index
        X_mi, y_mi = X.loc[sample], y.loc[sample]
    else:
        X_mi, y_mi = X, y
    if len(mi_cols) > 0:
        mi = mutual_info_classif(X_mi, y_mi, random_state=RANDOM_STATE)
        relation = relation.merge(pd.DataFrame({"feature": mi_cols, "mutual_information": mi}), on="feature", how="left")
    relation = relation.sort_values(["auc_lift_over_random", "n_nonmissing"], ascending=[False, False])
    rep.text("AUC univariat este orientat in directia favorabila (max(AUC, 1-AUC)); 0.50 = fara separare. AUC si MI sunt univariate, nu reprezinta performanta unui model multivariabil.")
    rep.table(relation, "feature_target_relationships", max_rows=30)

    family = relation.groupby("family").agg(
        features=("feature", "count"), best_auc=("auc_oriented", "max"),
        median_auc=("auc_oriented", "median"), best_mi=("mutual_information", "max"),
        median_coverage_pct=("coverage_train_pct", "median"),
    ).reset_index().sort_values("best_auc", ascending=False)
    rep.table(family, "feature_family_summary", max_rows=20)

    top = relation.head(20).sort_values("auc_oriented")
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(top["feature"], top["auc_oriented"], color=COLORS["blue"])
    ax.axvline(0.5, color="black", linewidth=0.8, linestyle="--")
    ax.set_xlim(0.45, min(1.0, max(0.75, top["auc_oriented"].max() + 0.03)))
    ax.set_xlabel("AUC univariat orientat")
    ax.set_title("Top 20 feature-uri dupa AUC univariat (train)")
    ax.grid(axis="x", alpha=0.2)
    save_figure(fig, figure_dir / "06_univariate_auc_train.png")

    top_features = relation.head(25)["feature"].tolist()
    if len(top_features) >= 2:
        corr = train[top_features].corr(method="spearman")
        save_csv(corr.reset_index().rename(columns={"index": "feature"}), table_dir / "top_feature_spearman_matrix.csv")
        fig, ax = plt.subplots(figsize=(11, 9))
        image = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
        ax.set_xticks(range(len(top_features)))
        ax.set_yticks(range(len(top_features)))
        ax.set_xticklabels([c.replace("D_", "") for c in top_features], rotation=90, fontsize=7)
        ax.set_yticklabels([c.replace("D_", "") for c in top_features], fontsize=7)
        fig.colorbar(image, ax=ax, shrink=0.8, label="Spearman r")
        ax.set_title("Corelatii Spearman intre top feature-uri – train")
        save_figure(fig, figure_dir / "07_feature_correlation_heatmap.png")

    # Perechi foarte coliniare (doar TRAIN); nu elimina automat niciun feature.
    corr_all = train[feature_columns(bases)].corr().abs()
    pairs = []
    for i, c1 in enumerate(corr_all.columns):
        for c2 in corr_all.columns[i + 1:]:
            r = corr_all.loc[c1, c2]
            if pd.notna(r) and r >= CORRELATION_THRESHOLD:
                pairs.append({"feature_1": c1, "feature_2": c2, "abs_pearson_r": r,
                              "family_1": family_of(c1[2:]), "family_2": family_of(c2[2:])})
    pairs_df = pd.DataFrame(pairs).sort_values("abs_pearson_r", ascending=False) if pairs else pd.DataFrame(
        columns=["feature_1", "feature_2", "abs_pearson_r", "family_1", "family_2"])
    rep.text(f"Perechi cu |Pearson r| >= {CORRELATION_THRESHOLD:.2f} in TRAIN: {len(pairs_df)}. Raportul este diagnostic; nu sterge automat variabile.")
    rep.table(pairs_df, "high_correlation_pairs", max_rows=35)
    return relation


def feature_stability(df: pd.DataFrame, relation: pd.DataFrame,
                      table_dir: Path, figure_dir: Path, rep: Report) -> None:
    rep.section("10. Stabilitatea semnalului pe train / validation / test")
    if relation.empty:
        return
    rows = []
    for row in relation.itertuples(index=False):
        col = row.feature
        direction = int(row.direction)
        record = {"feature": col, "family": row.family, "train_auc_oriented": row.auc_oriented}
        for split in SPLITS:
            g = df[df["SPLIT"] == split]
            x = as_float_series(g[col]) * direction
            mask = x.notna() & g["HOME_WIN"].notna()
            if mask.sum() >= 30 and g.loc[mask, "HOME_WIN"].nunique() == 2 and x[mask].nunique() > 1:
                record[f"{split}_auc_same_direction"] = roc_auc_score(g.loc[mask, "HOME_WIN"], x[mask])
                record[f"{split}_n"] = int(mask.sum())
            else:
                record[f"{split}_auc_same_direction"] = np.nan
                record[f"{split}_n"] = int(mask.sum())
        if pd.notna(record.get("test_auc_same_direction")):
            record["test_auc_delta_vs_train"] = record["test_auc_same_direction"] - record["train_auc_oriented"]
        rows.append(record)
    table = pd.DataFrame(rows).sort_values("train_auc_oriented", ascending=False)
    rep.text("AUC-urile din validation/test pastreaza directia invatata in TRAIN. O inversare de semnal este vizibila ca AUC sub 0.50.")
    rep.table(table, "feature_stability_by_split", max_rows=30)

    top = table.head(15)
    fig, ax = plt.subplots(figsize=(12, 5.5))
    x = np.arange(len(top))
    widths = 0.24
    for i, split in enumerate(SPLITS):
        col = f"{split}_auc_same_direction"
        if col in top:
            ax.bar(x + (i - 1) * widths, top[col], widths, label=split, color=COLORS[split])
    ax.axhline(0.5, color="black", linestyle="--", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(top["feature"].str.replace("D_", "", regex=False), rotation=60, ha="right", fontsize=8)
    ax.set_ylabel("AUC (directie fixata din train)")
    ax.set_title("Stabilitatea univariata a semnalului pe split-uri")
    ax.legend()
    ax.grid(axis="y", alpha=0.2)
    save_figure(fig, figure_dir / "08_feature_stability.png")


def population_stability_index(expected: np.ndarray, actual: np.ndarray, bins: np.ndarray) -> float:
    e = np.histogram(expected[np.isfinite(expected)], bins=bins)[0].astype(float)
    a = np.histogram(actual[np.isfinite(actual)], bins=bins)[0].astype(float)
    if e.sum() == 0 or a.sum() == 0:
        return np.nan
    e = np.clip(e / e.sum(), 1e-6, None)
    a = np.clip(a / a.sum(), 1e-6, None)
    return float(np.sum((a - e) * np.log(a / e)))


def feature_drift(df: pd.DataFrame, bases: list[str], table_dir: Path,
                  figure_dir: Path, rep: Report) -> None:
    rep.section("11. Drift train versus validation / test")
    train = df[df["SPLIT"] == "train"]
    summaries = []
    all_rows = []
    for split in ["val", "test"]:
        other = df[df["SPLIT"] == split]
        if other.empty:
            continue
        for base in bases:
            col = f"D_{base}"
            x = as_float_series(train[col])
            y = as_float_series(other[col])
            xm, ym = x.dropna().to_numpy(), y.dropna().to_numpy()
            if len(xm) < 30 or len(ym) < 20:
                ks_stat, ks_p, smd, std_ratio, psi = np.nan, np.nan, np.nan, np.nan, np.nan
            else:
                ks = stats.ks_2samp(xm, ym)
                ks_stat, ks_p = float(ks.statistic), float(ks.pvalue)
                sd = float(np.std(xm, ddof=1))
                smd = float((np.mean(ym) - np.mean(xm)) / (sd + 1e-12))
                std_ratio = float(np.std(ym, ddof=1) / (sd + 1e-12))
                q = np.unique(np.quantile(xm, np.linspace(0, 1, 11)))
                if len(q) < 3:
                    q = np.unique(np.linspace(np.min(xm), np.max(xm) + 1e-9, 6))
                bins = np.r_[-np.inf, q[1:-1], np.inf]
                psi = population_stability_index(xm, ym, bins)
            all_rows.append({
                "split": split, "feature": col, "family": family_of(base),
                "train_n": len(xm), "split_n": len(ym),
                "train_missing_pct": 100 * x.isna().mean(), "split_missing_pct": 100 * y.isna().mean(),
                "missing_rate_delta_pp": 100 * (y.isna().mean() - x.isna().mean()),
                "KS": ks_stat, "KS_p": ks_p, "SMD": smd, "STD_ratio": std_ratio, "PSI": psi,
            })
    drift = pd.DataFrame(all_rows)
    if drift.empty:
        rep.text("Nu exista date suficiente pentru drift.")
        return
    save_csv(drift, table_dir / "feature_drift_all.csv")
    for split, g in drift.groupby("split"):
        top = g.sort_values("KS", ascending=False).head(20)
        rep.text(f"Train versus {split}: top 20 dupa statistica KS.")
        rep.table(top, f"feature_drift_{split}", max_rows=20)
        summaries.append({
            "comparison": f"train_vs_{split}", "median_KS": g["KS"].median(),
            "mean_KS": g["KS"].mean(), "median_abs_SMD": g["SMD"].abs().median(),
            "median_STD_ratio": g["STD_ratio"].median(),
            "features_missing_rate_delta_gt_10pp": int((g["missing_rate_delta_pp"].abs() > 10).sum()),
        })
        if split == "test":
            plot = top.sort_values("KS")
            fig, ax = plt.subplots(figsize=(8, 6))
            ax.barh(plot["feature"], plot["KS"], color=COLORS["red"])
            ax.set_xlabel("KS statistic")
            ax.set_title("Top feature-uri cu drift TRAIN → TEST")
            ax.grid(axis="x", alpha=0.2)
            save_figure(fig, figure_dir / "09_feature_drift_test.png")
    rep.table(pd.DataFrame(summaries), "feature_drift_summary", max_rows=10)
    rep.text("Interpretare orientativa: KS masoara diferenta de distributie; SMD masoara schimbarea mediei in unitati de deviatie standard; PSI este un indicator suplimentar. P-value KS poate deveni foarte mic la volume mari, deci conteaza si marimea efectului.")


# ---------------------------------------------------------------------------
# 10. ELO, PROGRAM SI CONTEXT
# ---------------------------------------------------------------------------
def elo_analysis(df: pd.DataFrame, table_dir: Path, figure_dir: Path,
                 rep: Report) -> pd.DataFrame:
    rep.section("12. Diagnostic ELO si probabilitate directa")
    if not {"H_ELO", "A_ELO", "D_ELO"}.issubset(df.columns):
        rep.text("Nu exista toate coloanele H_ELO / A_ELO / D_ELO; sar peste ELO.")
        return pd.DataFrame()
    level = pd.concat([
        df[["SEASON", "H_ELO"]].rename(columns={"H_ELO": "ELO"}),
        df[["SEASON", "A_ELO"]].rename(columns={"A_ELO": "ELO"}),
    ], ignore_index=True)
    by_season = level.groupby("SEASON", sort=True)["ELO"].agg(
        mean="mean", std="std", min="min", median="median", max="max", n="count").reset_index()
    rep.table(by_season, "elo_distribution_by_season", max_rows=30)

    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.plot(by_season["SEASON"], by_season["std"], marker="o", ms=3)
    ax.set_title("Dispersia ratingurilor ELO pre-meci pe sezon")
    ax.set_ylabel("Deviatia standard ELO")
    ax.tick_params(axis="x", rotation=60)
    ax.grid(alpha=0.25)
    save_figure(fig, figure_dir / "13_elo_spread.png")

    p = 1 / (1 + 10 ** (-(as_float_series(df["D_ELO"]) + ELO_HFA) / 400))
    rows = []
    for split in SPLITS:
        mask = df["SPLIT"].eq(split) & p.notna() & df["HOME_WIN"].notna()
        if not mask.any():
            continue
        y = df.loc[mask, "HOME_WIN"].astype(int).to_numpy()
        prob = np.clip(p.loc[mask].to_numpy(), 1e-6, 1 - 1e-6)
        rows.append({
            "split": split, "games": len(y), "accuracy_at_0_5": accuracy_score(y, prob >= 0.5),
            "AUC": roc_auc_score(y, prob) if np.unique(y).size > 1 else np.nan,
            "logloss": log_loss(y, prob, labels=[0, 1]),
            "brier": brier_score_loss(y, prob), "mean_predicted_home_win": prob.mean(),
            "actual_home_win_rate": y.mean(),
        })
    metrics = pd.DataFrame(rows)
    rep.text(f"Probabilitate Elo directa: p = 1 / (1 + 10^(-(D_ELO + {ELO_HFA:.0f}) / 400)). ELO_HFA este constanta configurata in builder, nu este recalibrata aici.")
    rep.table(metrics, "elo_direct_metrics", max_rows=10)

    temp = pd.DataFrame({"p": p, "y": df["HOME_WIN"], "SPLIT": df["SPLIT"]}).dropna()
    temp["probability_bin"] = pd.cut(temp["p"], bins=np.linspace(0, 1, 11), include_lowest=True)
    cal = temp.groupby(["SPLIT", "probability_bin"], observed=False).agg(
        games=("y", "size"), mean_probability=("p", "mean"), actual_rate=("y", "mean")).reset_index()
    cal["probability_bin"] = cal["probability_bin"].astype(str)
    rep.table(cal, "elo_calibration_bins", max_rows=40)
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], "k--", linewidth=0.9, label="Perfect calibration")
    for split in SPLITS:
        g = cal[(cal["SPLIT"] == split) & (cal["games"] >= 15)]
        if not g.empty:
            ax.plot(g["mean_probability"], g["actual_rate"], marker="o", label=split, color=COLORS[split])
    ax.set_xlabel("Probabilitate prezisa")
    ax.set_ylabel("Rata reala a victoriei gazdelor")
    ax.set_title("Calibrarea probabilitatii ELO pe split")
    ax.grid(alpha=0.2)
    ax.legend()
    save_figure(fig, figure_dir / "14_elo_calibration.png")
    return metrics


def context_analysis(df: pd.DataFrame, table_dir: Path, figure_dir: Path,
                     rep: Report) -> None:
    rep.section("13. Context de program: odihna, back-to-back si aglomerarea calendarului")
    if {"H_B2B", "A_B2B"}.issubset(df.columns):
        tab = df.groupby(["H_B2B", "A_B2B"], dropna=False).agg(
            games=("HOME_WIN", "size"), home_win_rate=("HOME_WIN", "mean"),
            mean_margin=("MARGIN", "mean")).reset_index()
        rep.table(tab, "b2b_home_win_effect", max_rows=20)
        fig, ax = plt.subplots(figsize=(7, 4.5))
        labels = [f"H={int(h)}, A={int(a)}" for h, a in zip(tab["H_B2B"], tab["A_B2B"])]
        ax.bar(labels, 100 * tab["home_win_rate"], color=COLORS["blue"])
        ax.set_ylabel("Home wins (%)")
        ax.set_title("Rata victoriilor gazdelor in functie de B2B")
        ax.tick_params(axis="x", rotation=25)
        ax.grid(axis="y", alpha=0.2)
        save_figure(fig, figure_dir / "15_b2b_effect.png")

    if "D_REST_DAYS" in df.columns:
        temp = df[["D_REST_DAYS", "HOME_WIN", "MARGIN"]].copy()
        temp["D_REST_DAYS"] = as_float_series(temp["D_REST_DAYS"]).clip(-5, 5).round()
        tab = temp.groupby("D_REST_DAYS", dropna=False).agg(
            games=("HOME_WIN", "size"), home_win_rate=("HOME_WIN", "mean"),
            mean_margin=("MARGIN", "mean")).reset_index()
        rep.table(tab, "rest_difference_vs_outcome", max_rows=20)
        g = tab.dropna(subset=["D_REST_DAYS"])
        if not g.empty:
            fig, ax = plt.subplots(figsize=(7, 4.5))
            ax.plot(g["D_REST_DAYS"], 100 * g["home_win_rate"], marker="o")
            ax.set_xlabel("Zile de odihna: gazda minus oaspete (clipped [-5,5])")
            ax.set_ylabel("Home wins (%)")
            ax.set_title("Rata victoriei gazdei in functie de avantajul la odihna")
            ax.grid(alpha=0.25)
            save_figure(fig, figure_dir / "16_rest_effect.png")

    sched_cols = [c for c in ["D_SCHED_GAMES_PREV3D", "D_SCHED_GAMES_PREV7D", "D_SCHED_3IN4", "D_SCHED_ROAD_GAMES"] if c in df]
    sched_rows = []
    for col in sched_cols:
        x = as_float_series(df[col])
        temp = pd.DataFrame({"x": x, "HOME_WIN": df["HOME_WIN"], "MARGIN": df["MARGIN"]}).dropna()
        if temp.empty:
            continue
        if temp["x"].nunique() > 12:
            temp["bucket"] = pd.cut(temp["x"], bins=10, duplicates="drop")
        else:
            temp["bucket"] = temp["x"]
        grouped = temp.groupby("bucket", observed=False).agg(
            games=("HOME_WIN", "size"), home_win_rate=("HOME_WIN", "mean"), mean_margin=("MARGIN", "mean")).reset_index()
        grouped.insert(0, "feature", col)
        sched_rows.extend(grouped.to_dict("records"))
    if sched_rows:
        rep.table(pd.DataFrame(sched_rows), "schedule_features_vs_outcome", max_rows=40)
    rep.text("Efectele de odihna si program sunt descriptive si pot fi confundate cu forta echipelor, deplasarile si era NBA. Modelul trebuie sa le evalueze out-of-time.")


# ---------------------------------------------------------------------------
# 10b. SELECTIE DIAGNOSTICA + COLINEARITATE (doar TRAIN)
# ---------------------------------------------------------------------------
def feature_selection_diagnostics(df: pd.DataFrame, bases: list[str], table_dir: Path,
                                  rep: Report) -> dict[str, Any]:
    """Propune seturi full/reduced doar pe TRAIN; nu modifica datasetul si nu foloseste val/test."""
    rep.section("14. Diagnostic de selectie si coliniaritate (doar TRAIN)")
    train = df[df["SPLIT"] == "train"].copy()
    cols = feature_columns(bases)
    if train.empty or not cols:
        rep.text("Nu exista TRAIN sau features D_* pentru selectia diagnostica.")
        return {"candidate_features": cols, "corr_filtered": [], "vif_reduced": [], "drop_reasons": {}}

    raw = train[cols].apply(pd.to_numeric, errors="coerce")
    rows: list[dict[str, Any]] = []
    near_constant: dict[str, str] = {}
    usable: list[str] = []
    for col in cols:
        x = raw[col]
        observed = x.dropna()
        coverage = 100 * x.notna().mean()
        if observed.empty:
            near_constant[col] = "complet lipsa in TRAIN"
        elif observed.nunique() <= 1:
            near_constant[col] = "constanta in TRAIN"
        else:
            dominant = float(observed.value_counts(normalize=True).iloc[0])
            if dominant >= 0.995:
                near_constant[col] = f"aproape constanta: {dominant:.4f} din valorile observate sunt identice"
            else:
                usable.append(col)
        rows.append({"feature": col, "family": family_of(col[2:]), "coverage_train_pct": coverage,
                     "unique_observed": int(observed.nunique()),
                     "dominant_value_share_observed": float(observed.value_counts(normalize=True).iloc[0]) if len(observed) else np.nan,
                     "near_constant_reason": near_constant.get(col, "")})

    reasons: dict[str, str] = {c: f"near-constant: {why}" for c, why in near_constant.items()}
    if not usable:
        rep.text("Toate feature-urile sunt constante/lipsa in TRAIN; nu se poate propune un set redus.")
        rep.table(pd.DataFrame(rows), "feature_selection_diagnostics", max_rows=50)
        return {"candidate_features": cols, "corr_filtered": [], "vif_reduced": [], "drop_reasons": reasons}

    X = raw[usable].copy()
    medians = X.median()
    X = X.fillna(medians).fillna(0.0)
    y = train["MARGIN"].astype(float)
    signal = X.corrwith(y).abs().fillna(0.0)

    # Filtru greedy de corelatie: feature-urile protejate sunt procesate primele,
    # apoi cele cu relatie mai puternica cu MARGIN. Pragul este diagnostic, nu
    # garantie de performanta si nu este aplicat CSV-ului original.
    protected_bases = {"ELO", "SEASON_NET_RTG", "R10_NET_RTG", "R5_NET_RTG",
                       "SEASON_WIN_PCT", "PREV_SRS"}
    protected = [c for c in usable if c[2:] in protected_bases]
    order = sorted(protected, key=lambda c: signal.get(c, 0), reverse=True)
    order += [c for c in sorted(usable, key=lambda c: signal.get(c, 0), reverse=True) if c not in order]
    corr = X.corr().abs()
    kept: list[str] = []
    for col in order:
        hit = next((k for k in kept if corr.loc[col, k] >= CORRELATION_THRESHOLD), None)
        if hit is None:
            kept.append(col)
        else:
            reasons[col] = f"corelatie |r|={corr.loc[col, hit]:.3f} cu {hit} (prag {CORRELATION_THRESHOLD:.2f})"

    # VIF iterativ pe feature-urile ramase. Mediana si matricea sunt obtinute numai
    # din TRAIN. Pseudoinversa trateaza stabil cazurile de coliniaritate aproape perfecta.
    vif_kept = list(kept)
    vif_at_end: dict[str, float] = {}
    vif_removed: dict[str, float] = {}
    while len(vif_kept) > 1:
        Z = X[vif_kept].to_numpy(dtype=float)
        sd = Z.std(axis=0, ddof=0)
        variable = sd > 1e-12
        if not variable.all():
            bad = [vif_kept[i] for i, ok in enumerate(variable) if not ok]
            for col in bad:
                reasons[col] = "constanta dupa imputarea diagnostica"
                vif_kept.remove(col)
            if len(vif_kept) <= 1:
                break
            continue
        Z = (Z - Z.mean(axis=0)) / sd
        corr_mat = np.corrcoef(Z, rowvar=False)
        inv = np.linalg.pinv(corr_mat, rcond=1e-10)
        vif_values = np.maximum(np.diag(inv), 1.0)
        protected_now = {c for c in vif_kept if c[2:] in protected_bases}
        eligible = [i for i, c in enumerate(vif_kept)
                    if vif_values[i] > 10.0 and c not in protected_now]
        if not eligible:
            vif_at_end = {c: float(vif_values[i]) for i, c in enumerate(vif_kept)}
            break
        # Dintre feature-urile cu VIF mare, eliminam cel cu cel mai slab semnal
        # univariat train. Features protejate nu sunt eliminate de VIF.
        remove_i = min(eligible, key=lambda i: signal.get(vif_kept[i], 0.0))
        remove_col = vif_kept[remove_i]
        vif_removed[remove_col] = float(vif_values[remove_i])
        reasons[remove_col] = f"VIF={vif_values[remove_i]:.2f} (>10); semnal univariat mai slab in grupul coliniar"
        vif_kept.pop(remove_i)
    if len(vif_kept) == 1:
        vif_at_end = {vif_kept[0]: 1.0}

    for col in cols:
        base_row = next(r for r in rows if r["feature"] == col)
        base_row["abs_corr_margin_train"] = float(signal[col]) if col in signal else np.nan
        base_row["kept_after_corr"] = col in kept
        base_row["vif_removed"] = col in vif_removed
        base_row["vif_at_removal"] = vif_removed.get(col, np.nan)
        base_row["vif_final"] = vif_at_end.get(col, np.nan)
        base_row["kept_reduced"] = col in vif_kept
        base_row["selection_reason"] = reasons.get(col, "pastrat")
    diagnostic = pd.DataFrame(rows).sort_values(["kept_reduced", "abs_corr_margin_train"], ascending=[False, False])
    rep.table(diagnostic, "feature_selection_diagnostics", max_rows=45)
    rep.text(f"Candidate features: {len(cols)} | dupa near-constant: {len(usable)} | dupa filtru de corelatie: {len(kept)} | set liniar redus dupa VIF: {len(vif_kept)}.")
    rep.text("Aceasta este o propunere de selectie pentru comparatii. Setul full trebuie pastrat pentru modele tree/boosting; VIF este relevant in special pentru interpretarea regresiilor liniare.")
    return {
        "candidate_features": cols,
        "corr_filtered": kept,
        "vif_reduced": vif_kept,
        "drop_reasons": reasons,
        "vif_final": vif_at_end,
        "protected_features": sorted(f"D_{b}" for b in protected_bases if f"D_{b}" in cols),
    }


# ---------------------------------------------------------------------------
# 10c. ABLATIE PE FAMILII SI HALF-LIFE (walk-forward in TRAIN)
# ---------------------------------------------------------------------------
def ablation_group(base: str) -> str:
    if base == "ELO":
        return "ELO"
    if base == "SEASON_NET_RTG":
        return "SEASON_NET"
    if base.startswith("EW"):
        return "EW"
    if base.startswith("SCHED_"):
        return "SCHED"
    if base.startswith("INJ_"):
        return "INJURY"
    return "OLD"


def fit_weighted_logit(X: pd.DataFrame, y: pd.Series | np.ndarray,
                       sample_weight: np.ndarray | None = None) -> Pipeline:
    mdl = make_logit_pipeline()
    if sample_weight is None:
        mdl.fit(X, y)
    else:
        mdl.fit(X, y, model__sample_weight=sample_weight)
    return mdl


def family_ablation_walk_forward(df: pd.DataFrame, bases: list[str], table_dir: Path,
                                 figure_dir: Path, rep: Report,
                                 n_seasons: int = 8, half_life: float = RECENCY_HALF_LIFE) -> pd.DataFrame:
    rep.section("17. Ablatie pe familii de features – walk-forward numai in TRAIN")
    train = df[df["SPLIT"] == "train"].copy()
    if train.empty:
        rep.text("Nu exista TRAIN pentru ablatie.")
        return pd.DataFrame()
    train["season_year"] = train["SEASON"].map(season_start_year)
    years = sorted(y for y in train["season_year"].dropna().unique())
    families: dict[str, list[str]] = {}
    for base in bases:
        col = f"D_{base}"
        x = as_float_series(train[col])
        if x.notna().sum() < 100 or x.dropna().nunique() <= 1:
            continue
        families.setdefault(ablation_group(base), []).append(col)

    old = families.get("OLD", [])
    additional = [g for g in ["ELO", "SEASON_NET", "EW", "SCHED"] if families.get(g)]
    if not old or not additional:
        rep.text("Nu exista suficiente familii OLD + noi pentru ablatie.")
        return pd.DataFrame()
    sets: dict[str, list[str]] = {"OLD": old}
    for family in additional:
        sets[f"OLD+{family}"] = old + families[family]
    all_noninj = list(dict.fromkeys(old + [c for f in additional for c in families[f]]))
    sets["OLD+ALL_NON_INJURY"] = all_noninj
    if families.get("ELO"):
        sets["ELO_ONLY"] = families["ELO"]

    rows = []
    for year in years[-n_seasons:]:
        fit = train[train["season_year"] < year]
        evaluate = train[train["season_year"] == year]
        if len(fit) < 2000 or len(evaluate) < 200 or fit["HOME_WIN"].nunique() < 2 or evaluate["HOME_WIN"].nunique() < 2:
            continue
        fit_years = fit["season_year"].to_numpy(dtype=float)
        weights = 0.5 ** ((year - 1 - fit_years) / half_life) if np.isfinite(half_life) else np.ones(len(fit))
        for name, requested in sets.items():
            cols = [c for c in requested if fit[c].notna().any()]
            if not cols:
                continue
            try:
                model = fit_weighted_logit(fit[cols], fit["HOME_WIN"].astype(int), weights)
                p = model.predict_proba(evaluate[cols])[:, 1]
                y = evaluate["HOME_WIN"].astype(int).to_numpy()
                rows.append({"season": str(evaluate["SEASON"].iloc[0]), "family_set": name,
                             "features": len(cols), "fit_games": len(fit), "eval_games": len(evaluate),
                             "logloss": log_loss(y, p, labels=[0, 1]),
                             "AUC": roc_auc_score(y, p), "brier": brier_score_loss(y, p)})
            except Exception as exc:
                rep.text(f"Ablatie {name} / {year} omisa: {type(exc).__name__}: {exc}")

    result = pd.DataFrame(rows)
    if result.empty:
        rep.text("Nu s-au putut construi fold-uri suficiente pentru ablatie.")
        return result
    summary = result.groupby("family_set").agg(
        folds=("season", "count"), mean_logloss=("logloss", "mean"),
        std_logloss=("logloss", "std"), mean_auc=("AUC", "mean"),
        mean_brier=("brier", "mean"), features=("features", "mean"),
    ).reset_index().sort_values("mean_logloss")
    rep.table(result, "family_ablation_by_season", max_rows=40)
    rep.table(summary, "family_ablation_summary", max_rows=20)
    rep.text("Ablatia este comparata numai in fold-uri temporale din TRAIN. Diferentele mici intre seturi trebuie tratate ca zgomot; nu alege familia castigatoare dupa test.")

    fig, ax = plt.subplots(figsize=(9, 4.8))
    plot = summary.sort_values("mean_logloss", ascending=False)
    ax.barh(plot["family_set"], plot["mean_logloss"], color=COLORS["blue"])
    ax.set_xlabel("Log-loss mediu walk-forward (mai mic = mai bine)")
    ax.set_title("Ablatie pe familii de features in TRAIN")
    ax.grid(axis="x", alpha=0.2)
    save_figure(fig, figure_dir / "18_family_ablation.png")
    return result


def half_life_grid_walk_forward(df: pd.DataFrame, table_dir: Path, rep: Report,
                                n_seasons: int = 8) -> pd.DataFrame:
    rep.section("18. Grila de ponderare recenta (half-life) – numai TRAIN")
    train = df[df["SPLIT"] == "train"].copy()
    cols = [c for c in ["D_ELO", "D_SEASON_NET_RTG", "D_PREV_SRS"]
            if c in train.columns and as_float_series(train[c]).notna().any()]
    if not cols:
        rep.text("Nu exista feature-uri core pentru comparatia half-life.")
        return pd.DataFrame()
    train["season_year"] = train["SEASON"].map(season_start_year)
    years = sorted(y for y in train["season_year"].dropna().unique())
    half_lives = [2.0, 4.0, 8.0, 16.0, float("inf")]
    rows = []
    for year in years[-n_seasons:]:
        fit = train[train["season_year"] < year]
        evaluate = train[train["season_year"] == year]
        if len(fit) < 2000 or len(evaluate) < 200 or fit["HOME_WIN"].nunique() < 2 or evaluate["HOME_WIN"].nunique() < 2:
            continue
        yrs = fit["season_year"].to_numpy(dtype=float)
        y_fit = fit["HOME_WIN"].astype(int)
        y_eval = evaluate["HOME_WIN"].astype(int).to_numpy()
        for half_life in half_lives:
            weights = np.ones(len(fit)) if np.isinf(half_life) else 0.5 ** ((year - 1 - yrs) / half_life)
            try:
                model = fit_weighted_logit(fit[cols], y_fit, weights)
                p = model.predict_proba(evaluate[cols])[:, 1]
                rows.append({"season": str(evaluate["SEASON"].iloc[0]),
                             "half_life_seasons": "infinite" if np.isinf(half_life) else half_life,
                             "fit_games": len(fit), "eval_games": len(evaluate),
                             "logloss": log_loss(y_eval, p, labels=[0, 1]),
                             "AUC": roc_auc_score(y_eval, p), "brier": brier_score_loss(y_eval, p)})
            except Exception as exc:
                rep.text(f"Half-life {half_life} / {year} omis: {type(exc).__name__}: {exc}")
    result = pd.DataFrame(rows)
    if result.empty:
        rep.text("Nu exista fold-uri suficiente pentru grila half-life.")
        return result
    summary = result.groupby("half_life_seasons").agg(
        folds=("season", "count"), mean_logloss=("logloss", "mean"),
        std_logloss=("logloss", "std"), mean_auc=("AUC", "mean"),
        mean_brier=("brier", "mean"),
    ).reset_index().sort_values("mean_logloss")
    rep.table(result, "half_life_by_season", max_rows=40)
    rep.table(summary, "half_life_summary", max_rows=10)
    best = summary.iloc[0]
    rep.text(f"Cel mai mic log-loss mediu walk-forward: half-life={best['half_life_seasons']} sezoane. Acesta este un indiciu pentru experimentul de modelare, nu o selectie finala; confirma pe validation.")
    return result


def injury_cohort_ablation(df: pd.DataFrame, table_dir: Path, rep: Report) -> pd.DataFrame:
    """Compara modelul fara/cu injury pe aceeasi cohorta cu ambele rapoarte trimise."""
    rep.section("19. Contributia accidentarilor pe cohorta comparabila")
    needed = {"INJ_BOTH_TEAMS_SUBMITTED", "D_INJ_OUT_N", "D_INJ_QD_N"}
    if not needed.issubset(df.columns):
        rep.text("Lipsesc coloane necesare pentru experimentul injury pe cohorta comparabila.")
        return pd.DataFrame()
    train = df[(df["SPLIT"] == "train") & df["INJ_BOTH_TEAMS_SUBMITTED"].eq(1)].copy()
    if len(train) < 200 or train["HOME_WIN"].nunique() < 2:
        rep.text(f"Prea putine meciuri train cu ambele echipe raportate ({len(train)}); sar peste modelul cu injury.")
        return pd.DataFrame()
    base_requested = ["D_ELO", "D_SEASON_NET_RTG", "D_R10_NET_RTG", "D_PREV_SRS"]
    injury_requested = ["D_INJ_OUT_N", "D_INJ_QD_N", "D_INJ_OUT_PREV_MIN_SUM", "D_INJ_QD_PREV_MIN_SUM"]
    base = [c for c in base_requested if c in df.columns and train[c].notna().any()]
    inj = [c for c in injury_requested if c in df.columns and train[c].notna().any()]
    if not base or not inj:
        rep.text("Nu exista simultan features de baza si injury observate in train.")
        return pd.DataFrame()

    results = []
    for split in ["val", "test"]:
        cohort = df[(df["SPLIT"] == split) & df["INJ_BOTH_TEAMS_SUBMITTED"].eq(1)].copy()
        if len(cohort) < 30 or cohort["HOME_WIN"].nunique() < 2:
            continue
        for label, cols in [("base_no_injury", base), ("base_plus_injury", base + inj)]:
            model = make_logit_pipeline()
            try:
                model.fit(train[cols], train["HOME_WIN"].astype(int))
                p = model.predict_proba(cohort[cols])[:, 1]
                y = cohort["HOME_WIN"].astype(int).to_numpy()
                results.append({"split": split, "model": label, "train_both_reports_games": len(train),
                                "evaluation_both_reports_games": len(cohort), "features": len(cols),
                                "AUC": roc_auc_score(y, p), "logloss": log_loss(y, p, labels=[0, 1]),
                                "brier": brier_score_loss(y, p), "accuracy": accuracy_score(y, p >= 0.5)})
            except Exception as exc:
                rep.text(f"Model injury {label}/{split} omis: {type(exc).__name__}: {exc}")
    result = pd.DataFrame(results)
    if result.empty:
        rep.text("Nu exista suficient esantion injury atat in train, cat si in validation/test.")
        return result
    rep.table(result, "injury_cohort_model_comparison", max_rows=10)
    rep.text("Comparatia este corecta ca esantion: ambele modele sunt antrenate si evaluate numai pe meciurile in care ambele echipe au trimis raport. Volumul poate fi mic; rezultatul este exploratoriu, nu concluzie cauzala.")
    return result


# ---------------------------------------------------------------------------
# 11. BASELINE-URI + WALK-FORWARD (toate fit doar pe TRAIN)
# ---------------------------------------------------------------------------
def make_logit_pipeline() -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=3000, C=1.0, solver="lbfgs")),
    ])


def metric_row(split: str, model_name: str, y: np.ndarray,
               p: np.ndarray, bootstrap: bool = False) -> dict[str, Any]:
    y = np.asarray(y, dtype=int)
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return {
        "split": split, "model": model_name, "games": len(y),
        "accuracy": accuracy_score(y, p >= 0.5),
        "AUC": roc_auc_score(y, p) if np.unique(y).size == 2 else np.nan,
        "AUC_IC95": bootstrap_auc_ci(y, p) if bootstrap else "",
        "logloss": log_loss(y, p, labels=[0, 1]),
        "brier": brier_score_loss(y, p),
        "mean_predicted_probability": p.mean(),
        "actual_home_win_rate": y.mean(),
        "calibration_gap_pp": 100 * (p.mean() - y.mean()),
    }


def baseline_models(df: pd.DataFrame, table_dir: Path, figure_dir: Path,
                    rep: Report, include_models: bool = True) -> tuple[pd.DataFrame, dict[str, Any]]:
    rep.section("15. Baseline-uri predictive si calibrare")
    if not include_models:
        rep.text("Modelele au fost dezactivate prin --no-models; analizele descriptive raman disponibile.")
        return pd.DataFrame(), {}
    train = df[df["SPLIT"] == "train"].copy()
    if train.empty:
        rep.text("Nu exista split train; baseline-urile nu pot fi calculate.")
        return pd.DataFrame(), {}

    feature_sets: dict[str, list[str]] = {
        "logit_elo_season_prev": ["D_ELO", "D_SEASON_NET_RTG", "D_PREV_SRS"],
        "logit_recent_prev": ["D_R5_NET_RTG", "D_R10_NET_RTG", "D_PREV_SRS"],
        "logit_core_context": ["D_ELO", "D_SEASON_NET_RTG", "D_R10_NET_RTG", "D_PREV_SRS",
                               "D_REST_DAYS", "D_B2B", "D_SCHED_GAMES_PREV7D"],
    }
    rows: list[dict[str, Any]] = []
    prediction_store: dict[str, dict[str, np.ndarray]] = {}
    y_train = train["HOME_WIN"].astype(int).to_numpy()
    prior = float(y_train.mean())

    for split in SPLITS:
        g = df[df["SPLIT"] == split]
        if g.empty:
            continue
        y = g["HOME_WIN"].astype(int).to_numpy()
        rows.append(metric_row(split, "baseline_always_home_train_prior", y, np.full(len(g), prior), bootstrap=(split == "test")))

    # Elo direct is untrained and remains a fixed diagnostic baseline.
    if "D_ELO" in df.columns:
        p_elo = 1 / (1 + 10 ** (-(as_float_series(df["D_ELO"]) + ELO_HFA) / 400))
        for split in SPLITS:
            mask = df["SPLIT"].eq(split) & p_elo.notna()
            if mask.sum() > 0:
                rows.append(metric_row(split, "elo_direct", df.loc[mask, "HOME_WIN"].astype(int).to_numpy(),
                                        p_elo.loc[mask].to_numpy(), bootstrap=(split == "test")))

    for name, requested in feature_sets.items():
        cols = [c for c in requested if c in df.columns]
        if not cols:
            continue
        # Elimina coloane integral goale in TRAIN; imputerul este fit doar pe TRAIN.
        cols = [c for c in cols if as_float_series(train[c]).notna().any()]
        if not cols:
            continue
        model = make_logit_pipeline()
        try:
            model.fit(train[cols], y_train)
        except Exception as exc:
            rep.text(f"Baseline {name} omis: {type(exc).__name__}: {exc}")
            continue
        prediction_store[name] = {}
        for split in SPLITS:
            g = df[df["SPLIT"] == split]
            if g.empty:
                continue
            p = model.predict_proba(g[cols])[:, 1]
            prediction_store[name][split] = p
            rows.append(metric_row(split, name, g["HOME_WIN"].astype(int).to_numpy(), p,
                                   bootstrap=(split == "test")))

    # Varianta ponderata recent a modelului core (half-life 8 sezoane), tot doar train.
    recency_cols = [c for c in feature_sets["logit_elo_season_prev"] if c in df.columns and train[c].notna().any()]
    if recency_cols:
        years = train["SEASON"].map(season_start_year).to_numpy(dtype=float)
        max_year = np.nanmax(years)
        weights = 0.5 ** ((max_year - years) / RECENCY_HALF_LIFE)
        mdl = make_logit_pipeline()
        try:
            mdl.fit(train[recency_cols], y_train, model__sample_weight=weights)
            prediction_store["logit_elo_season_prev_recent_weighted"] = {}
            for split in SPLITS:
                g = df[df["SPLIT"] == split]
                if g.empty:
                    continue
                p = mdl.predict_proba(g[recency_cols])[:, 1]
                prediction_store["logit_elo_season_prev_recent_weighted"][split] = p
                rows.append(metric_row(split, "logit_elo_season_prev_recent_weighted", g["HOME_WIN"].astype(int).to_numpy(), p,
                                       bootstrap=(split == "test")))
        except Exception as exc:
            rep.text(f"Baseline ponderat recent omis: {type(exc).__name__}: {exc}")

    metrics = pd.DataFrame(rows)
    if not metrics.empty:
        rep.table(metrics.sort_values(["split", "logloss", "AUC"], ascending=[True, True, False]),
                  "baseline_metrics", max_rows=40)
        rep.text("Nu selecta modelul final dupa test. Compara modelele pe validation si foloseste test numai pentru evaluarea finala, dupa ce ai fixat configuratia.")

    # Calibration plot for selected compact logit, if trained successfully.
    candidate = "logit_elo_season_prev"
    if candidate in prediction_store:
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.plot([0, 1], [0, 1], "k--", linewidth=0.8, label="Perfect")
        for split in SPLITS:
            if split not in prediction_store[candidate]:
                continue
            g = df[df["SPLIT"] == split]
            temp = pd.DataFrame({"p": prediction_store[candidate][split], "y": g["HOME_WIN"].to_numpy()})
            if temp["p"].nunique() < 2:
                continue
            temp["bin"] = pd.qcut(temp["p"], q=min(10, max(2, temp["p"].nunique())), duplicates="drop")
            cal = temp.groupby("bin", observed=False).agg(p_mean=("p", "mean"), y_mean=("y", "mean"), n=("y", "size")).reset_index(drop=True)
            cal = cal[cal["n"] >= 10]
            if not cal.empty:
                ax.plot(cal["p_mean"], cal["y_mean"], marker="o", label=split, color=COLORS[split])
        ax.set_xlabel("Probabilitate prezisa")
        ax.set_ylabel("Rata reala home win")
        ax.set_title("Calibrare logit compact: ELO + SEASON_NET + PREV_SRS")
        ax.grid(alpha=0.2)
        ax.legend()
        save_figure(fig, figure_dir / "17_logit_calibration.png")

    return metrics, prediction_store


def walk_forward_validation(df: pd.DataFrame, table_dir: Path, rep: Report,
                             n_seasons: int = 8) -> pd.DataFrame:
    rep.section("16. Walk-forward validation in interiorul TRAIN")
    train = df[df["SPLIT"] == "train"].copy()
    requested = ["D_ELO", "D_SEASON_NET_RTG", "D_PREV_SRS"]
    cols = [c for c in requested if c in train.columns and as_float_series(train[c]).notna().any()]
    if len(cols) < 1:
        rep.text("Nu exista features core pentru walk-forward.")
        return pd.DataFrame()
    train["season_year"] = train["SEASON"].map(season_start_year)
    years = sorted(y for y in train["season_year"].dropna().unique())
    rows = []
    for year in years[-n_seasons:]:
        fit = train[train["season_year"] < year]
        test = train[train["season_year"] == year]
        if len(fit) < 1500 or len(test) < 150:
            continue
        if fit["HOME_WIN"].nunique() < 2 or test["HOME_WIN"].nunique() < 2:
            continue
        mdl = make_logit_pipeline()
        mdl.fit(fit[cols], fit["HOME_WIN"].astype(int))
        p = mdl.predict_proba(test[cols])[:, 1]
        row = metric_row(f"walk_forward_{year}", "logit_ELO_SEASON_PREV", test["HOME_WIN"].astype(int).to_numpy(), p)
        row["fit_games"] = len(fit)
        row["fit_seasons"] = fit["SEASON"].nunique()
        rows.append(row)
    result = pd.DataFrame(rows)
    if result.empty:
        rep.text("Nu au fost suficiente date pentru fold-uri walk-forward (minim 1.500 train / 150 sezon evaluat).")
        return result
    rep.table(result, "walk_forward_train_only", max_rows=20)
    means = result[["accuracy", "AUC", "logloss", "brier"]].mean().to_frame("mean_across_folds").reset_index(names="metric")
    rep.table(means, "walk_forward_train_only_summary", max_rows=10)
    rep.text("Walk-forward foloseste numai sezoane din TRAIN: fiecare sezon este prezis de un model fitat pe sezoanele anterioare. Validation si test nu participa la acest exercitiu.")
    return result


# ---------------------------------------------------------------------------
# 12. CALITATEA EXTRACTIEI + RECOMANDARI
# ---------------------------------------------------------------------------
def include_builder_quality_files(root: Path, table_dir: Path, rep: Report) -> None:
    quality_dir = root / "results" / "data_quality"
    candidates = ["quality_by_season.csv", "excluded_games.csv", "input_missingness_by_season.csv"]
    found = []
    loaded: dict[str, pd.DataFrame] = {}
    for name in candidates:
        path = quality_dir / name
        if path.exists():
            found.append(path)
            try:
                q = pd.read_csv(path)
                loaded[name] = q
                save_csv(q, table_dir / f"builder_{name}")
                rep.text(f"Am preluat si raportul builder-ului: {path.relative_to(root)} ({len(q)} randuri).")
            except Exception as exc:
                rep.text(f"Nu am putut citi {path.name}: {exc}")

    excluded = loaded.get("excluded_games.csv")
    if excluded is not None and not excluded.empty:
        rep.section("Diagnostic suplimentar: meciuri eliminate de Build_dataset.py")
        if {"SEASON", "REASON"}.issubset(excluded.columns):
            summary = excluded.groupby(["SEASON", "REASON"], dropna=False).size().rename("excluded_games").reset_index()
            rep.table(summary, "builder_exclusions_by_season_reason", max_rows=40)
        else:
            rep.table(excluded, "builder_excluded_games_detail", max_rows=30)
        rep.text(f"Total meciuri din excluded_games.csv: {len(excluded)}. Verifica in special sezoanele validation si test; pierderile din aceste sezoane afecteaza direct evaluarea.")

    quality = loaded.get("quality_by_season.csv")
    if quality is not None and not quality.empty:
        miss_cols = [c for c in quality.columns if c.startswith("MISSING_")]
        if miss_cols and "SEASON" in quality.columns:
            q = quality[["SEASON"] + miss_cols].copy()
            q["missing_required_stat_cells"] = q[miss_cols].sum(axis=1)
            q = q[q["missing_required_stat_cells"] > 0].sort_values("missing_required_stat_cells", ascending=False)
            if not q.empty:
                rep.text("Sezoane cu valori lipsa in statisticile brute obligatorii, conform builder-ului:")
                rep.table(q, "builder_raw_stat_missingness", max_rows=25)

    raw_missing = loaded.get("input_missingness_by_season.csv")
    if raw_missing is not None and not raw_missing.empty:
        rep.text("Auditul de missingness pentru fisierele raw a fost copiat in tables/builder_input_missingness_by_season.csv.")

    if not found:
        rep.text("Nu am gasit rapoartele auxiliare din results/data_quality; EDA continua folosind doar CSV-ul final.")


def write_recommendations(df: pd.DataFrame, bases: list[str], integrity: pd.DataFrame,
                          selection: dict[str, Any], baseline_metrics: pd.DataFrame,
                          table_dir: Path, rep: Report) -> dict[str, Any]:
    rep.section("20. Concluzii automate si verificari inainte de modelare")
    recommendations: list[dict[str, str]] = []
    failed = integrity[integrity["status"] == "FAIL"] if not integrity.empty else pd.DataFrame()
    if not failed.empty:
        for row in failed.itertuples(index=False):
            recommendations.append({"priority": "HIGH", "topic": row.check, "finding": row.detail,
                                    "action": "Investigheaza si corecteaza in builder/CSV inainte de modelare."})
    else:
        recommendations.append({"priority": "LOW", "topic": "Integritate", "finding": "Verificarile principale au trecut.",
                                "action": "Pastreaza aceasta versiune ca snapshot de referinta."})

    if "D_INJ_OUT_N" in df.columns and "INJ_BOTH_TEAMS_SUBMITTED" in df.columns:
        both = df["INJ_BOTH_TEAMS_SUBMITTED"].eq(1)
        coverage = 100 * both.mean()
        recommendations.append({
            "priority": "MEDIUM", "topic": "Accidentari",
            "finding": f"Ambele echipe au trimis raportul in {coverage:.1f}% din toate meciurile (include era istorica fara rapoarte).",
            "action": "Raporteaza separat acoperirea dupa primul raport D-1 si pastreaza NaN cand echipa nu a trimis raportul; nu transforma lipsa in zero.",
        })

    injury_cols = [c for c in ["D_INJ_OUT_N", "D_INJ_QD_N", "D_INJ_OUT_PREV_MIN_SUM", "D_INJ_QD_PREV_MIN_SUM"] if c in df]
    if injury_cols:
        recommendations.append({"priority": "MEDIUM", "topic": "Model cu accidentari",
                                "finding": "Features injury sunt observate numai cand raportarea este suficienta; acoperirea poate fi selectionata, nu aleatoare.",
                                "action": "Compara modelul fara injury pe tot testul cu modelul injury doar pe cohorta cu ambele rapoarte. Pastreaza indicatorii de submit separat."})

    if "D_PREV_SRS" in df:
        miss = 100 * df["D_PREV_SRS"].isna().mean()
        if miss > 0:
            recommendations.append({"priority": "LOW", "topic": "PREV_SRS",
                                    "finding": f"D_PREV_SRS are {miss:.2f}% valori lipsa.",
                                    "action": "Inspecteaza missing_prev pe echipa/sezon; verifica aliasurile si echipele de expansiune. Imputarea si indicatorul de lipsa se fitaza pe train."})

    if baseline_metrics is not None and not baseline_metrics.empty:
        test = baseline_metrics[baseline_metrics["split"] == "test"].sort_values("logloss")
        if len(test):
            best = test.iloc[0]
            recommendations.append({"priority": "INFO", "topic": "Baseline test",
                                    "finding": f"Cel mai mic log-loss dintre baseline-urile diagnostice este {best['model']} ({best['logloss']:.4f}).",
                                    "action": "Nu selecta modelul final dupa test; foloseste validation/walk-forward pentru selectie si test doar o data la final."})

    rec = pd.DataFrame(recommendations)
    rep.table(rec, "recommendations", max_rows=30)

    # JSON cu inventarul de features pentru scriptul de modelare; nu este un dataset imputat.
    families: dict[str, list[str]] = {}
    for b in bases:
        families.setdefault(family_of(b), []).append(f"D_{b}")
    feature_lists = {
        "source_dataset": "games_clean2.csv / games.csv (input selectat prin --data)",
        "target": ["HOME_WIN", "MARGIN"],
        "meta_columns": [c for c in ID_COLUMNS if c in df.columns],
        "candidate_difference_features": feature_columns(bases),
        "feature_families": families,
        "corr_filtered_features_train_only": selection.get("corr_filtered", []),
        "vif_reduced_features_train_only": selection.get("vif_reduced", []),
        "feature_selection_drop_reasons_train_only": selection.get("drop_reasons", {}),
        "compact_baseline_features": [c for c in ["D_ELO", "D_SEASON_NET_RTG", "D_PREV_SRS"] if c in df.columns],
        "recent_baseline_features": [c for c in ["D_R5_NET_RTG", "D_R10_NET_RTG", "D_PREV_SRS"] if c in df.columns],
        "injury_difference_features": [c for c in injury_cols if c in df.columns],
        "important_note": "Lista este inventar, nu o selectie finala. Nu include target-uri sau box-score din meciul curent.",
    }
    return feature_lists


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------
def run_eda(data_path: Path, output_dir: Path, include_models: bool = True,
            bootstrap_reps: int = BOOTSTRAP_REPS, walk_forward_seasons: int = 8) -> None:
    global BOOTSTRAP_REPS
    BOOTSTRAP_REPS = int(max(0, bootstrap_reps))

    figure_dir = output_dir / "figures"
    table_dir = output_dir / "tables"
    figure_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)
    rep = Report(output_dir / "eda_report.md", table_dir)
    rep.title("EDA COMPLET – Predictia rezultatelor meciurilor NBA")

    df = load_data(data_path)
    bases = detect_feature_bases(df)
    rep.text(f"Sursa: {data_path}")
    rep.text(f"Dataset incarcat: {len(df):,} meciuri x {df.shape[1]} coloane; {len(bases)} baze H/A/D identificate.")
    rep.text(f"Perioada: {df['GAME_DATE'].min()} – {df['GAME_DATE'].max()}")
    rep.text("Nota metodologica: EDA nu modifica CSV-ul sursa. Corelatiile si asocierile descriu datele, nu demonstreaza cauzalitate.")

    dataset_overview(df, bases, table_dir, figure_dir, rep)
    integrity = integrity_checks(df, bases, table_dir, rep)
    team_timeline_checks(df, table_dir, rep)
    missingness_analysis(df, bases, table_dir, figure_dir, rep)
    injury_coverage_analysis(df, table_dir, figure_dir, rep)
    target_analysis(df, table_dir, figure_dir, rep)
    feature_distribution_analysis(df, bases, table_dir, figure_dir, rep)
    era_drift_analysis(df, bases, figure_dir, table_dir, rep)
    relation = feature_target_relationships(df, bases, table_dir, figure_dir, rep)
    feature_stability(df, relation, table_dir, figure_dir, rep)
    feature_drift(df, bases, table_dir, figure_dir, rep)
    elo_analysis(df, table_dir, figure_dir, rep)
    context_analysis(df, table_dir, figure_dir, rep)
    selection = feature_selection_diagnostics(df, bases, table_dir, rep)
    baseline_metrics, _ = baseline_models(df, table_dir, figure_dir, rep, include_models=include_models)
    if include_models:
        walk_forward_validation(df, table_dir, rep, n_seasons=walk_forward_seasons)
        family_ablation_walk_forward(df, bases, table_dir, figure_dir, rep, n_seasons=walk_forward_seasons)
        half_life_grid_walk_forward(df, table_dir, rep, n_seasons=walk_forward_seasons)
        injury_cohort_ablation(df, table_dir, rep)
    include_builder_quality_files(ROOT, table_dir, rep)
    feature_lists = write_recommendations(df, bases, integrity, selection, baseline_metrics, table_dir, rep)

    (output_dir / "feature_lists.json").write_text(json.dumps(feature_lists, indent=2, ensure_ascii=False), encoding="utf-8")
    rep.section("21. Fisiere generate")
    rep.text(f"Raport Markdown: {output_dir / 'eda_report.md'}")
    rep.text(f"Grafice: {figure_dir}")
    rep.text(f"Tabele CSV: {table_dir}")
    rep.text(f"Inventar features: {output_dir / 'feature_lists.json'}")
    rep.text("CSV-ul original nu a fost modificat si nu s-a generat automat un dataset imputat. Imputarea/scalarea din baseline-uri este fitata numai pe TRAIN.")
    rep.save()
    print("\nEDA FINALIZAT.")
    print(f"Raport: {output_dir / 'eda_report.md'}")
    print(f"Grafice: {figure_dir}")
    print(f"Tabele: {table_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="EDA complet pentru datasetul NBA.")
    parser.add_argument("--data", type=Path, default=None, help="CSV-ul final (games_clean2.csv / games.csv).")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Directorul pentru raport, grafice si tabele.")
    parser.add_argument("--no-models", action="store_true", help="Sare peste baseline-uri si walk-forward; pastreaza toate analizele descriptive.")
    parser.add_argument("--bootstrap", type=int, default=BOOTSTRAP_REPS, help="Replicari bootstrap pentru IC AUC pe test (default 300; 0 dezactiveaza).")
    parser.add_argument("--walk-forward-seasons", type=int, default=8, help="Numarul ultimelor sezoane din TRAIN evaluate walk-forward.")
    args = parser.parse_args()

    data_path = args.data if args.data is not None else first_existing_data_path()
    output_dir = args.output if args.output.is_absolute() else ROOT / args.output
    run_eda(data_path.resolve(), output_dir.resolve(), include_models=not args.no_models,
            bootstrap_reps=args.bootstrap, walk_forward_seasons=args.walk_forward_seasons)


if __name__ == "__main__":
    main()
