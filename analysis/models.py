#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""NBA HOME_WIN modeling: CPU + GPU, temporal tuning, calibration, thresholding.

Run from the repository root:
    python analysis/models.py
    python analysis/models.py --quick
    python analysis/models.py --device mixed --trials-scale 1.5 --retune
    python analysis/models.py --device cuda --models torch_logreg catboost
    python analysis/models.py --device cpu --models logreg rf et hgb

Inputs:
    data/processed/games_clean2.csv (preferred; fallback to games_clean.csv)
    results/eda/feature_lists.json (optional)

Outputs (default: results/models_optimized/):
    summary.md, selected_model.json, best_params.json
    tables/metrics.csv, predictions.csv, tuning_trials.csv,
    tables/walk_forward_scores.csv, tables/cv_oof_predictions.csv,
    tables/elo_handicap_sweep.csv, tables/elo_handicap_predictions.csv
    figures/*.png, including elo_handicap_sweep.png, artifacts/*

Methodology:
* All predictors are numeric pre-game D_* differences; D_INJ_* is excluded because
  the injury data is sparse and non-randomly observed in the historical dataset.
* The model list includes CPU models (LogReg, MLP, RF, ExtraTrees, HistGB,
  optional LightGBM) and accelerator models (PyTorch, XGBoost, CatBoost).
* --device mixed (default) uses CUDA for a backend only after a real GPU fit probe;
  all other available models run on CPU. --device cuda is strict (no CPU fallback).
* Hyperparameters are tuned only in expanding-window walk-forward folds from TRAIN.
  The tuning objective is mean fold log-loss. Imputation/scaling are fitted per fold.
* Platt calibration and classification thresholds are estimated from TRAIN OOF
  predictions. Final candidate selection uses VALIDATION only; TEST is reporting-only.
* By default selection targets validation accuracy (for winner-pick accuracy), while
  log-loss, AUC, Brier, calibration and accuracy at 0.50 are reported too. Change to
  --selection-metric logloss for probability quality, or auc for ranking quality.
* All saved final pipelines are refit on TRAIN+VALIDATION after selection.
* A deterministic ELO handicap sweep is evaluated as an additional candidate:
  adjusted_home_elo = H_ELO + B and adjusted_away_elo = A_ELO - B.
  B values default to 0, 25, 50, 75, 100, 125, 150; the winner is the team with
  the higher adjusted ELO. Elo expected-win probabilities are also reported.

Important: the 2025-26 test split has previously been inspected during EDA in this
project. This run does not use test for tuning/selection, but the project-wide test
is no longer a completely untouched blind holdout.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import sys
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    brier_score_loss,
    log_loss,
    matthews_corrcoef,
    roc_auc_score,
)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# PyTorch is optional, but provides actual CUDA implementations for the linear
# baseline and MLP. Import failures are handled as unavailable GPU backends.
torch = None
nn = None
F = None
if importlib.util.find_spec("torch"):
    try:
        import torch as _torch
        from torch import nn as _nn
        from torch.nn import functional as _F
        torch, nn, F = _torch, _nn, _F
    except Exception:
        torch, nn, F = None, None, None

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

try:
    from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
except ImportError as exc:  # pragma: no cover
    raise SystemExit("scikit-learn lipseste sau este prea vechi. Instaleaza requirements-models.txt") from exc

# Optional boosters. The script remains usable without any of them.
xgb = None
LGBMClassifier = None
CatBoostClassifier = None
if importlib.util.find_spec("xgboost"):
    try:
        import xgboost as xgb  # type: ignore[no-redef]
    except Exception:
        xgb = None
if importlib.util.find_spec("lightgbm"):
    try:
        from lightgbm import LGBMClassifier
    except Exception:
        LGBMClassifier = None
if importlib.util.find_spec("catboost"):
    try:
        from catboost import CatBoostClassifier
    except Exception:
        CatBoostClassifier = None


# ---------------------------------------------------------------------------
# Paths / reproducibility
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "data" / "processed" / "games_clean2.csv"
DEFAULT_FEATURES = ROOT / "results" / "eda" / "feature_lists.json"
DEFAULT_OUTPUT = ROOT / "results" / "models_optimized"
RANDOM_STATE = 42
PIPELINE_VERSION = "nba-models-2.0-mixed-oof-threshold"
ELO_HOME_FIELD_ADVANTAGE = 100.0  # echivalent cu H_ELO + 50 si A_ELO - 50
ELO_HOME_BONUS_GRID = (0, 25, 50, 75, 100, 125, 150)  # bonus per echipa, puncte ELO
HALF_LIVES: tuple[int | None, ...] = (2, 4, 8, None)  # None = fara ponderare


@dataclass(frozen=True)
class ModelSpec:
    name: str
    default_trials: int
    weighted: bool
    scaled: bool
    optional: bool = False


SPECS: dict[str, ModelSpec] = {
    "logreg": ModelSpec("logreg", 12, True, True),
    "mlp": ModelSpec("mlp", 5, False, True),
    "rf": ModelSpec("rf", 8, True, False),
    "et": ModelSpec("et", 8, True, False),
    "hgb": ModelSpec("hgb", 10, True, False),
    "xgb": ModelSpec("xgb", 12, True, False, True),
    "lightgbm": ModelSpec("lightgbm", 12, True, False, True),
    "catboost": ModelSpec("catboost", 12, True, False, True),
    "torch_logreg": ModelSpec("torch_logreg", 8, True, True, True),
    "torch_mlp": ModelSpec("torch_mlp", 5, True, True, True),
}

GPU_MODEL_NAMES = ("torch_logreg", "torch_mlp", "xgb", "catboost")
CPU_ONLY_MODEL_NAMES = ("logreg", "mlp", "rf", "et", "hgb", "lightgbm")


# ---------------------------------------------------------------------------
# Basic utilities
# ---------------------------------------------------------------------------
def safe_json(value: Any) -> Any:
    """Convert numpy/path values to JSON-safe values; no NaN/Infinity."""
    if isinstance(value, dict):
        return {str(k): safe_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [safe_json(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        v = float(value)
        return v if np.isfinite(v) else None
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    return value


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def season_year(value: Any) -> int:
    try:
        return int(str(value).strip()[:4])
    except (TypeError, ValueError):
        return -1


def weighted_by_recency(years: np.ndarray, half_life: int | None) -> np.ndarray:
    years = np.asarray(years, dtype=int)
    if half_life is None:
        return np.ones(len(years), dtype=float)
    latest = int(np.max(years))
    return np.power(0.5, (latest - years) / float(half_life))


def clip_probabilities(p: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)


def model_logloss(y: np.ndarray, p: np.ndarray) -> float:
    return float(log_loss(np.asarray(y, dtype=int), clip_probabilities(p), labels=[0, 1]))


def elo_base_components(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return home ELO, away ELO and their difference, with a safe D_ELO fallback."""
    has_home_away = "H_ELO" in frame.columns and "A_ELO" in frame.columns
    if has_home_away:
        # copy=True is essential: with pandas Copy-on-Write enabled,
        # Series.to_numpy() may expose a read-only view. We modify missing
        # values below, so these arrays must own writable memory.
        home = pd.to_numeric(frame["H_ELO"], errors="coerce").to_numpy(dtype=float, copy=True)
        away = pd.to_numeric(frame["A_ELO"], errors="coerce").to_numpy(dtype=float, copy=True)
        difference = np.array(home - away, dtype=float, copy=True)
    else:
        home = np.full(len(frame), np.nan, dtype=float)
        away = np.full(len(frame), np.nan, dtype=float)
        difference = np.full(len(frame), np.nan, dtype=float)

    if "D_ELO" in frame.columns:
        d_elo = pd.to_numeric(frame["D_ELO"], errors="coerce").to_numpy(dtype=float, copy=True)
        difference = np.where(np.isfinite(difference), difference, d_elo)
    if not np.isfinite(difference).all():
        missing = int((~np.isfinite(difference)).sum())
        raise ValueError(
            f"ELO lipsa pentru {missing} meciuri. Verifica H_ELO, A_ELO si D_ELO in dataset."
        )

    # For older datasets containing only D_ELO, create a centered pair for transparent output.
    if not has_home_away:
        home = difference / 2.0
        away = -difference / 2.0
    else:
        # If a home/away value is missing but D_ELO exists, reconstruct a centered pair
        # preserving the observed difference for that row.
        missing_pair = ~(np.isfinite(home) & np.isfinite(away))
        home[missing_pair] = difference[missing_pair] / 2.0
        away[missing_pair] = -difference[missing_pair] / 2.0
    return home, away, difference


def elo_expected_probability(adjusted_difference: np.ndarray, scale: float = 400.0) -> np.ndarray:
    """Standard Elo expected home-win probability from adjusted home-away ELO difference."""
    diff = np.asarray(adjusted_difference, dtype=float)
    exponent = np.clip(-diff / float(scale), -50.0, 50.0)
    return clip_probabilities(1.0 / (1.0 + np.power(10.0, exponent)))


def elo_handicap_candidate_name(home_bonus: int) -> str:
    return f"elo_home_plus_{int(home_bonus)}_away_minus_{int(home_bonus)}"


def available_models() -> list[str]:
    """All estimators whose Python libraries are installed (hardware checked separately)."""
    names = ["logreg", "mlp", "rf", "et", "hgb"]
    if xgb is not None:
        names.append("xgb")
    if LGBMClassifier is not None:
        names.append("lightgbm")
    if CatBoostClassifier is not None:
        names.append("catboost")
    if torch is not None:
        names.extend(["torch_logreg", "torch_mlp"])
    return names


def detect_gpu(requested: str) -> dict[str, bool]:
    """Probe each real GPU backend. In --device cuda mode, no CPU fallback is allowed."""
    status = {"xgb": False, "catboost": False, "torch": False}
    if requested == "cpu":
        return status

    if torch is not None:
        try:
            if torch.cuda.is_available():
                # Force a real CUDA allocation and operation, not just a driver flag.
                a = torch.ones((16, 16), device="cuda", requires_grad=True)
                loss = (a @ a).sum()
                loss.backward()
                torch.cuda.synchronize()
                status["torch"] = True
        except Exception:
            status["torch"] = False

    rng = np.random.default_rng(RANDOM_STATE)
    X = rng.normal(size=(64, 5)).astype(np.float32)
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    if xgb is not None:
        try:
            probe_xgb = xgb.XGBClassifier(
                n_estimators=2, max_depth=2, tree_method="hist", device="cuda",
                eval_metric="logloss", n_jobs=1, verbosity=0,
            )
            probe_xgb.fit(X, y)
            # Recent XGBoost versions may warn and silently fall back to CPU.
            # Inspect the trained booster config so CUDA is only reported when used.
            cfg = json.loads(probe_xgb.get_booster().save_config())
            actual_device = str(cfg.get("learner", {}).get("generic_param", {}).get("device", "cpu"))
            status["xgb"] = actual_device.startswith("cuda")
        except Exception:
            status["xgb"] = False
    if CatBoostClassifier is not None:
        try:
            probe_cat = CatBoostClassifier(
                iterations=2, depth=2, task_type="GPU", devices="0", verbose=False,
                allow_writing_files=False, thread_count=1,
            )
            probe_cat.fit(X, y)
            status["catboost"] = str(probe_cat.get_all_params().get("task_type", "CPU")).upper() == "GPU"
        except Exception:
            status["catboost"] = False
    return status


def _gpu_backend_available(name: str, gpu: dict[str, bool]) -> bool:
    if name in {"torch_logreg", "torch_mlp"}:
        return bool(gpu.get("torch", False))
    if name in {"xgb", "catboost"}:
        return bool(gpu.get(name, False))
    return False


# ---------------------------------------------------------------------------
# Data loading and leakage guards
# ---------------------------------------------------------------------------
def resolve_data_path(arg: Path | None) -> Path:
    if arg is not None:
        path = arg if arg.is_absolute() else ROOT / arg
        if path.exists():
            return path.resolve()
        raise SystemExit(f"Nu exista datasetul: {path}")
    if DEFAULT_DATA.exists():
        return DEFAULT_DATA
    for fallback in (ROOT / "data" / "processed" / "games_clean.csv",
                     ROOT / "data" / "processed" / "games.csv"):
        if fallback.exists():
            print(f"[AVERTISMENT] Nu exista games_clean2.csv; folosesc {fallback.name}.")
            return fallback
    raise SystemExit(
        f"Nu gasesc {DEFAULT_DATA}. Ruleaza intai extraction/Build_dataset.py "
        "sau foloseste --data <cale-catre-csv>."
    )


def discover_features(df: pd.DataFrame, feature_json: Path | None) -> tuple[list[str], str]:
    candidates: list[str] = []
    source = "detectie directa din CSV"
    if feature_json is not None and feature_json.exists():
        payload = json.loads(feature_json.read_text(encoding="utf-8"))
        candidates = payload.get("candidate_difference_features", [])
        source = str(feature_json)
    if not candidates:
        candidates = [
            c for c in df.columns
            if c.startswith("D_") and f"H_{c[2:]}" in df.columns and f"A_{c[2:]}" in df.columns
        ]
    # Keep only paired numeric features that are known to be available before a game.
    # Injury differences are excluded from the main model due to structural missingness.
    selected: list[str] = []
    for col in candidates:
        if not isinstance(col, str) or not col.startswith("D_") or col not in df.columns:
            continue
        if col.startswith("D_INJ_"):
            continue
        base = col[2:]
        if f"H_{base}" not in df.columns or f"A_{base}" not in df.columns:
            continue
        values = pd.to_numeric(df[col], errors="coerce")
        # Only remove all-missing features. Do not select based on target or future folds.
        if values.notna().any():
            selected.append(col)
    selected = list(dict.fromkeys(selected))
    if not selected:
        raise SystemExit("Nu am identificat features numerice D_* pre-meci. Verifica CSV-ul si EDA feature_lists.json.")
    return selected, source


def load_dataset(data_path: Path, feature_json: Path | None) -> tuple[pd.DataFrame, list[str], dict[str, Any]]:
    df = pd.read_csv(data_path, low_memory=False)
    required = {"GAME_ID", "GAME_DATE", "SEASON", "SPLIT", "HOME_WIN", "MARGIN"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise SystemExit(f"Dataset incompatibil; lipsesc coloanele: {missing}")

    df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"], errors="coerce")
    df["SEASON"] = df["SEASON"].astype("string").str.strip()
    df["SPLIT"] = df["SPLIT"].astype("string").str.strip().str.lower()
    df["HOME_WIN"] = pd.to_numeric(df["HOME_WIN"], errors="coerce")
    df["MARGIN"] = pd.to_numeric(df["MARGIN"], errors="coerce")

    # Convert all D_* columns together. Repeated single-column assignments were
    # fragmenting the DataFrame and causing a pandas PerformanceWarning.
    d_cols = [c for c in df.columns if c.startswith("D_")]
    if d_cols:
        d_numeric = df[d_cols].apply(pd.to_numeric, errors="coerce")
        df = pd.concat([df.drop(columns=d_cols), d_numeric], axis=1)
    # Add the season-year column through concat to avoid pandas block fragmentation.
    season_year_col = pd.Series(
        df["SEASON"].map(season_year).to_numpy(dtype=int),
        index=df.index,
        name="__SEASON_YEAR",
    )
    df = pd.concat([df.copy(), season_year_col], axis=1)

    if df["GAME_ID"].isna().any() or df["GAME_ID"].duplicated().any():
        raise SystemExit("GAME_ID lipsa sau duplicat: opresc modelarea pana la corectarea datasetului.")
    if df["GAME_DATE"].isna().any() or df["__SEASON_YEAR"].le(0).any():
        raise SystemExit("GAME_DATE/SEASON invalid: opresc modelarea.")
    if not df["HOME_WIN"].dropna().isin([0, 1]).all() or df["HOME_WIN"].isna().any():
        raise SystemExit("HOME_WIN trebuie sa fie complet si binar (0/1).")
    if set(df["SPLIT"].dropna().unique()) != {"train", "val", "test"}:
        raise SystemExit("SPLIT trebuie sa contina exact train, val si test.")
    if df.groupby("SEASON")["SPLIT"].nunique().gt(1).any():
        raise SystemExit("Un sezon apare in mai mult de un split; verifica separarea cronologica.")

    ranges = df.groupby("SPLIT")["GAME_DATE"].agg(["min", "max"])
    if not (ranges.loc["train", "max"] < ranges.loc["val", "min"] < ranges.loc["test", "min"]
            and ranges.loc["val", "max"] < ranges.loc["test", "min"]):
        raise SystemExit("Split-urile nu sunt strict cronologice (train < val < test).")

    features, features_source = discover_features(df, feature_json)
    # All selected columns must be numeric, and targets/meta are never eligible.
    forbidden = {"HOME_WIN", "MARGIN", "GAME_ID", "GAME_DATE", "SEASON", "SPLIT"}
    if forbidden.intersection(features) or any(not c.startswith("D_") for c in features):
        raise SystemExit("Feature list contine target/meta sau coloane care nu sunt D_*.")

    df = df.sort_values(["GAME_DATE", "GAME_ID"]).reset_index(drop=True)
    train, val, test = [df[df["SPLIT"] == s].copy().reset_index(drop=True) for s in ("train", "val", "test")]
    if min(len(train), len(val), len(test)) == 0:
        raise SystemExit("Train/validation/test trebuie sa fie toate ne-goale.")
    if train["__SEASON_YEAR"].nunique() < 5:
        raise SystemExit("Sunt necesare cel putin 5 sezoane in TRAIN pentru validare walk-forward.")

    # Validate that the selected predictors have pre-game names and are not post-game scores.
    suspicious = [c for c in features if c in {"D_PTS", "D_FGM", "D_FGA", "D_FG_PCT", "D_FG3M", "D_FG3A", "D_FT", "D_REB", "D_AST"}]
    if suspicious:
        raise SystemExit(f"Features posibil post-game detectate: {suspicious}. Verifica feature_lists.json.")

    audit = {
        "dataset_path": str(data_path),
        "rows": int(len(df)),
        "columns": int(df.shape[1] - 1),
        "features": int(len(features)),
        "features_source": features_source,
        "injury_features_excluded": sorted([c for c in df.columns if c.startswith("D_INJ_")]),
        "train_games": int(len(train)),
        "val_games": int(len(val)),
        "test_games": int(len(test)),
        "train_seasons": sorted(train["SEASON"].astype(str).unique().tolist()),
        "val_seasons": sorted(val["SEASON"].astype(str).unique().tolist()),
        "test_seasons": sorted(test["SEASON"].astype(str).unique().tolist()),
        "date_ranges": {s: {"min": str(g["GAME_DATE"].min().date()), "max": str(g["GAME_DATE"].max().date())}
                        for s, g in (("train", train), ("val", val), ("test", test))},
    }
    return df, features, audit


# ---------------------------------------------------------------------------
# Model search spaces
# ---------------------------------------------------------------------------
def log_uniform(rng: np.random.Generator, low: float, high: float) -> float:
    return float(np.exp(rng.uniform(np.log(low), np.log(high))))


def choice(rng: np.random.Generator, values: tuple | list) -> Any:
    return values[int(rng.integers(0, len(values)))]


def sample_params(name: str, rng: np.random.Generator) -> dict[str, Any]:
    hl = choice(rng, HALF_LIVES)
    if name == "logreg":
        return {"half_life": hl, "C": log_uniform(rng, 1e-3, 100.0), "penalty": choice(rng, ["l1", "l2"])}
    if name == "mlp":
        return {
            "half_life": None,
            "layers": int(choice(rng, [1, 2, 3])),
            "width": int(choice(rng, [32, 64, 96, 128])),
            "activation": choice(rng, ["relu", "tanh"]),
            "alpha": log_uniform(rng, 1e-5, 1e-1),
            "learning_rate": log_uniform(rng, 5e-4, 1e-2),
            "batch_size": int(choice(rng, [128, 256, 512])),
        }
    if name in {"rf", "et"}:
        p = {
            "half_life": hl,
            "n_estimators": int(rng.integers(180, 421)),
            "max_depth": choice(rng, [6, 10, 14, 20, None]),
            "min_samples_leaf": int(rng.integers(8, 81)),
            "max_features": choice(rng, ["sqrt", 0.35, 0.5, 0.7, 0.9]),
        }
        if name == "rf":
            p["max_samples"] = float(rng.uniform(0.65, 1.0))
        return p
    if name == "hgb":
        return {
            "half_life": hl,
            "learning_rate": log_uniform(rng, 0.015, 0.18),
            "max_iter": int(rng.integers(140, 501)),
            "max_leaf_nodes": int(rng.integers(12, 49)),
            "max_depth": choice(rng, [None, 3, 4, 6, 8]),
            "min_samples_leaf": int(rng.integers(20, 181)),
            "l2_regularization": log_uniform(rng, 1e-4, 20.0),
        }
    if name == "xgb":
        return {
            "half_life": hl,
            "n_estimators": int(rng.integers(180, 901)),
            "learning_rate": log_uniform(rng, 0.008, 0.12),
            "max_depth": int(rng.integers(2, 7)),
            "min_child_weight": log_uniform(rng, 1.0, 40.0),
            "subsample": float(rng.uniform(0.6, 1.0)),
            "colsample_bytree": float(rng.uniform(0.55, 1.0)),
            "reg_lambda": log_uniform(rng, 0.2, 40.0),
            "reg_alpha": log_uniform(rng, 1e-4, 10.0),
            "gamma": float(rng.uniform(0.0, 2.0)),
        }
    if name == "lightgbm":
        return {
            "half_life": hl,
            "n_estimators": int(rng.integers(180, 901)),
            "learning_rate": log_uniform(rng, 0.008, 0.12),
            "num_leaves": int(rng.integers(12, 64)),
            "max_depth": choice(rng, [-1, 4, 6, 8, 10]),
            "min_child_samples": int(rng.integers(20, 181)),
            "subsample": float(rng.uniform(0.65, 1.0)),
            "colsample_bytree": float(rng.uniform(0.55, 1.0)),
            "reg_lambda": log_uniform(rng, 0.2, 40.0),
            "reg_alpha": log_uniform(rng, 1e-4, 10.0),
        }
    if name == "catboost":
        return {
            "half_life": hl,
            "iterations": int(rng.integers(250, 1001)),
            "depth": int(rng.integers(4, 9)),
            "learning_rate": log_uniform(rng, 0.008, 0.12),
            "l2_leaf_reg": log_uniform(rng, 1.0, 40.0),
            "random_strength": log_uniform(rng, 0.05, 5.0),
            "bagging_temperature": float(rng.uniform(0.0, 1.5)),
        }
    if name == "torch_logreg":
        return {
            "half_life": hl,
            "learning_rate": log_uniform(rng, 0.002, 0.05),
            "weight_decay": log_uniform(rng, 1e-6, 0.2),
            "epochs": int(choice(rng, [80, 120, 180, 240])),
            "batch_size": int(choice(rng, [1024, 2048, 4096, 8192])),
        }
    if name == "torch_mlp":
        return {
            "half_life": hl,
            "layers": int(choice(rng, [1, 2, 3])),
            "width": int(choice(rng, [32, 64, 96, 128])),
            "dropout": float(rng.uniform(0.0, 0.35)),
            "learning_rate": log_uniform(rng, 1e-4, 8e-3),
            "weight_decay": log_uniform(rng, 1e-6, 0.1),
            "epochs": int(choice(rng, [50, 80, 120, 160])),
            "batch_size": int(choice(rng, [512, 1024, 2048, 4096])),
        }
    raise ValueError(f"Model necunoscut: {name}")


# ---------------------------------------------------------------------------
# Estimators and fitted ensemble wrapper
# ---------------------------------------------------------------------------
class TorchTabularClassifier(ClassifierMixin, BaseEstimator):
    """PyTorch binary classifier trained on CUDA when available/required."""
    def __init__(self, kind: str, params: dict[str, Any], seed: int, use_gpu: bool):
        self.kind = kind
        self.params = params
        self.seed = seed
        self.use_gpu = use_gpu

    def fit(self, X, y, sample_weight=None):
        if torch is None or nn is None or F is None:
            raise RuntimeError("PyTorch nu este instalat. Instaleaza build-ul CUDA din pagina oficiala PyTorch.")
        if self.use_gpu and not torch.cuda.is_available():
            raise RuntimeError("PyTorch nu vede CUDA; refuz antrenarea pe CPU.")
        self.device_ = torch.device("cuda" if self.use_gpu else "cpu")
        torch.manual_seed(int(self.seed))
        if self.device_.type == "cuda":
            torch.cuda.manual_seed_all(int(self.seed))

        x_np = np.ascontiguousarray(np.asarray(X, dtype=np.float32))
        y_np = np.asarray(y, dtype=np.float32).reshape(-1)
        if sample_weight is None:
            w_np = np.ones(len(y_np), dtype=np.float32)
        else:
            w_np = np.asarray(sample_weight, dtype=np.float32).reshape(-1)
            w_np = w_np / max(float(w_np.mean()), 1e-12)

        x_t = torch.as_tensor(x_np, device=self.device_)
        y_t = torch.as_tensor(y_np, device=self.device_)
        w_t = torch.as_tensor(w_np, device=self.device_)
        n_features = int(x_np.shape[1])
        p = self.params

        if self.kind == "torch_logreg":
            net = nn.Linear(n_features, 1)
        elif self.kind == "torch_mlp":
            layers: list[nn.Module] = []
            in_features = n_features
            activation = nn.GELU
            for _ in range(int(p["layers"])):
                width = int(p["width"])
                layers.extend([nn.Linear(in_features, width), activation()])
                drop = float(p["dropout"])
                if drop > 0:
                    layers.append(nn.Dropout(drop))
                in_features = width
            layers.append(nn.Linear(in_features, 1))
            net = nn.Sequential(*layers)
        else:
            raise ValueError(f"Tip PyTorch necunoscut: {self.kind}")

        self.model_ = net.to(self.device_)
        optimizer = torch.optim.AdamW(
            self.model_.parameters(),
            lr=float(p["learning_rate"]),
            weight_decay=float(p["weight_decay"]),
        )
        batch_size = min(int(p["batch_size"]), len(y_np))
        epochs = int(p["epochs"])
        self.training_loss_ = []

        for epoch in range(epochs):
            self.model_.train()
            order = torch.randperm(len(y_t), device=self.device_)
            epoch_loss = 0.0
            for start in range(0, len(y_t), batch_size):
                idx = order[start:start + batch_size]
                logits = self.model_(x_t[idx]).reshape(-1)
                per_row = F.binary_cross_entropy_with_logits(logits, y_t[idx], reduction="none")
                batch_weights = w_t[idx]
                loss = torch.sum(per_row * batch_weights) / torch.clamp(batch_weights.sum(), min=1e-8)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                epoch_loss += float(loss.detach().item()) * len(idx) / len(y_t)
            self.training_loss_.append(epoch_loss)

        self.classes_ = np.asarray([0, 1], dtype=int)
        self.n_features_in_ = n_features
        return self

    def predict_proba(self, X):
        x_np = np.ascontiguousarray(np.asarray(X, dtype=np.float32))
        x_t = torch.as_tensor(x_np, device=self.device_)
        self.model_.eval()
        with torch.no_grad():
            logits = self.model_(x_t).reshape(-1)
            prob = torch.sigmoid(logits).detach().cpu().numpy()
        return np.column_stack([1.0 - prob, prob])

    @property
    def coef_(self):
        if self.kind != "torch_logreg":
            raise AttributeError("coef_ exista doar pentru torch_logreg")
        return self.model_.weight.detach().cpu().numpy()


class CatBoostAdapter(ClassifierMixin, BaseEstimator):
    """Small sklearn-compatible adapter (also fixes CatBoost/sklearn tag mismatch)."""
    def __init__(self, params: dict[str, Any], seed: int, use_gpu: bool):
        self.params = params
        self.seed = seed
        self.use_gpu = use_gpu

    def fit(self, X, y, sample_weight=None):
        if CatBoostClassifier is None:
            raise RuntimeError("catboost nu este instalat")
        p = self.params
        kw = {"task_type": "GPU", "devices": "0"} if self.use_gpu else {"task_type": "CPU", "thread_count": 4}
        self.estimator_ = CatBoostClassifier(
            iterations=int(p["iterations"]), depth=int(p["depth"]),
            learning_rate=float(p["learning_rate"]), l2_leaf_reg=float(p["l2_leaf_reg"]),
            random_strength=float(p["random_strength"]), bagging_temperature=float(p["bagging_temperature"]),
            loss_function="Logloss", eval_metric="Logloss", random_seed=int(self.seed),
            verbose=False, allow_writing_files=False, **kw,
        )
        self.estimator_.fit(X, y, sample_weight=sample_weight, verbose=False)
        self.classes_ = np.asarray([0, 1])
        self.n_features_in_ = np.asarray(X).shape[1]
        return self

    def predict_proba(self, X):
        return self.estimator_.predict_proba(X)

    @property
    def feature_importances_(self):
        return self.estimator_.feature_importances_


def make_estimator(name: str, p: dict[str, Any], seed: int, gpu: dict[str, bool]):
    if name == "logreg":
        return LogisticRegression(
            C=float(p["C"]), penalty=p["penalty"], solver="saga", max_iter=4000,
            tol=2e-4, random_state=seed, n_jobs=1,
        )
    if name == "mlp":
        hidden = tuple([int(p["width"])] * int(p["layers"]))
        return MLPClassifier(
            hidden_layer_sizes=hidden, activation=p["activation"], alpha=float(p["alpha"]),
            learning_rate_init=float(p["learning_rate"]), batch_size=int(p["batch_size"]),
            max_iter=350, early_stopping=True, validation_fraction=0.12,
            n_iter_no_change=18, random_state=seed,
        )
    if name == "rf":
        return RandomForestClassifier(
            n_estimators=int(p["n_estimators"]), max_depth=p["max_depth"],
            min_samples_leaf=int(p["min_samples_leaf"]), max_features=p["max_features"],
            max_samples=float(p["max_samples"]), n_jobs=-1, random_state=seed,
        )
    if name == "et":
        return ExtraTreesClassifier(
            n_estimators=int(p["n_estimators"]), max_depth=p["max_depth"],
            min_samples_leaf=int(p["min_samples_leaf"]), max_features=p["max_features"],
            n_jobs=-1, random_state=seed,
        )
    if name == "hgb":
        return HistGradientBoostingClassifier(
            learning_rate=float(p["learning_rate"]), max_iter=int(p["max_iter"]),
            max_leaf_nodes=int(p["max_leaf_nodes"]), max_depth=p["max_depth"],
            min_samples_leaf=int(p["min_samples_leaf"]),
            l2_regularization=float(p["l2_regularization"]), random_state=seed,
        )
    if name == "xgb":
        if xgb is None:
            raise RuntimeError("xgboost nu este instalat")
        return xgb.XGBClassifier(
            n_estimators=int(p["n_estimators"]), learning_rate=float(p["learning_rate"]),
            max_depth=int(p["max_depth"]), min_child_weight=float(p["min_child_weight"]),
            subsample=float(p["subsample"]), colsample_bytree=float(p["colsample_bytree"]),
            reg_lambda=float(p["reg_lambda"]), reg_alpha=float(p["reg_alpha"]), gamma=float(p["gamma"]),
            tree_method="hist", device="cuda" if gpu.get("xgb", False) else "cpu",
            eval_metric="logloss", n_jobs=4, random_state=seed, verbosity=0,
        )
    if name == "lightgbm":
        if LGBMClassifier is None:
            raise RuntimeError("lightgbm nu este instalat")
        return LGBMClassifier(
            n_estimators=int(p["n_estimators"]), learning_rate=float(p["learning_rate"]),
            num_leaves=int(p["num_leaves"]), max_depth=int(p["max_depth"]),
            min_child_samples=int(p["min_child_samples"]), subsample=float(p["subsample"]),
            subsample_freq=1, colsample_bytree=float(p["colsample_bytree"]),
            reg_lambda=float(p["reg_lambda"]), reg_alpha=float(p["reg_alpha"]),
            objective="binary", verbosity=-1, n_jobs=4, random_state=seed,
        )
    if name == "catboost":
        if CatBoostClassifier is None:
            raise RuntimeError("catboost nu este instalat")
        return CatBoostAdapter(p, seed, gpu.get("catboost", False))
    if name in {"torch_logreg", "torch_mlp"}:
        if torch is None:
            raise RuntimeError("torch nu este instalat")
        return TorchTabularClassifier(name, p, seed, gpu.get("torch", False))
    raise ValueError(f"Model necunoscut: {name}")


class FittedModel:
    """One or more independently seeded sklearn pipelines, averaged in probability space."""
    def __init__(self, name: str, params: dict[str, Any], seeds: list[int], gpu: dict[str, bool]):
        self.name = name
        self.params = params
        self.seeds = list(seeds)
        self.gpu = gpu
        self.estimators: list[Pipeline] = []

    def _pipeline(self, seed: int) -> Pipeline:
        estimator = make_estimator(self.name, self.params, seed, self.gpu)
        steps: list[tuple[str, Any]] = [
            ("imputer", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True))
        ]
        if SPECS[self.name].scaled:
            steps.append(("scaler", StandardScaler()))
        steps.append(("model", estimator))
        return Pipeline(steps)

    def fit(self, X: pd.DataFrame, y: np.ndarray, years: np.ndarray):
        self.estimators = []
        hl = self.params.get("half_life")
        w = weighted_by_recency(years, hl) if SPECS[self.name].weighted else None
        for seed in self.seeds:
            pipe = self._pipeline(seed)
            if w is None:
                pipe.fit(X, y)
            else:
                pipe.fit(X, y, model__sample_weight=w)
            self.estimators.append(pipe)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if not self.estimators:
            raise RuntimeError("Modelul nu a fost antrenat")
        preds = [pipe.predict_proba(X)[:, 1] for pipe in self.estimators]
        return clip_probabilities(np.mean(preds, axis=0))

    def feature_importance(self, feature_cols: list[str]) -> pd.DataFrame:
        rows = []
        for seed_i, pipe in enumerate(self.estimators):
            imputer = pipe.named_steps["imputer"]
            names = list(imputer.get_feature_names_out(feature_cols))
            est = pipe.named_steps["model"]
            if hasattr(est, "feature_importances_"):
                vals = np.asarray(est.feature_importances_, dtype=float)
                kind = "impurity/gain"
            elif hasattr(est, "coef_"):
                vals = np.asarray(est.coef_).reshape(-1)
                kind = "coef_standardizat"
            else:
                continue
            if len(vals) != len(names):
                continue
            rows.extend({"model": self.name, "seed": seed_i, "feature": f,
                         "importance": float(v), "importance_type": kind} for f, v in zip(names, vals))
        if not rows:
            return pd.DataFrame(columns=["model", "feature", "importance", "importance_type"])
        return pd.DataFrame(rows).groupby(["model", "feature", "importance_type"], as_index=False)["importance"].mean()

    def save(self, out_dir: Path):
        out_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.estimators, out_dir / "pipelines.joblib", compress=3)
        (out_dir / "params.json").write_text(json.dumps(safe_json(self.params), indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# Platt calibration (trained only on walk-forward out-of-fold predictions)
# ---------------------------------------------------------------------------
class PlattCalibrator:
    def __init__(self):
        self.model = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000)

    @staticmethod
    def _logit(p: np.ndarray) -> np.ndarray:
        q = clip_probabilities(p)
        return np.log(q / (1.0 - q)).reshape(-1, 1)

    def fit(self, p: np.ndarray, y: np.ndarray):
        self.model.fit(self._logit(p), np.asarray(y, dtype=int))
        return self

    def predict(self, p: np.ndarray) -> np.ndarray:
        return clip_probabilities(self.model.predict_proba(self._logit(p))[:, 1])


# ---------------------------------------------------------------------------
# Temporal CV and hyperparameter search
# ---------------------------------------------------------------------------
def make_folds(train: pd.DataFrame, n_folds: int) -> list[int]:
    years = sorted(train["__SEASON_YEAR"].unique().tolist())
    if len(years) < 3:
        raise SystemExit("Nu exista suficiente sezoane pentru walk-forward.")
    n = min(max(2, int(n_folds)), len(years) - 1)
    return [int(y) for y in years[-n:]]


def fold_masks(train: pd.DataFrame, year: int) -> tuple[np.ndarray, np.ndarray]:
    years = train["__SEASON_YEAR"].to_numpy(dtype=int)
    fit = years < year
    evaluate = years == year
    if fit.sum() == 0 or evaluate.sum() == 0:
        raise ValueError(f"Fold invalid pentru sezonul {year}")
    return fit, evaluate


def score_params(name: str, params: dict[str, Any], train: pd.DataFrame,
                 features: list[str], fold_years: list[int], gpu: dict[str, bool]) -> tuple[float, list[float]]:
    scores: list[float] = []
    for fold_year in fold_years:
        fit_mask, eval_mask = fold_masks(train, fold_year)
        model = FittedModel(name, params, [RANDOM_STATE], gpu).fit(
            train.loc[fit_mask, features], train.loc[fit_mask, "HOME_WIN"].to_numpy(dtype=int),
            train.loc[fit_mask, "__SEASON_YEAR"].to_numpy(dtype=int),
        )
        p = model.predict_proba(train.loc[eval_mask, features])
        scores.append(model_logloss(train.loc[eval_mask, "HOME_WIN"].to_numpy(dtype=int), p))
        del model
    return float(np.mean(scores)), scores


def tune_model(name: str, train: pd.DataFrame, features: list[str], fold_years: list[int],
               n_trials: int, gpu: dict[str, bool], rng: np.random.Generator,
               all_trials: list[dict[str, Any]]) -> tuple[dict[str, Any], float, list[float]]:
    best_params: dict[str, Any] | None = None
    best_score = float("inf")
    best_folds: list[float] = []
    for trial in range(n_trials):
        params = sample_params(name, rng)
        start = time.time()
        try:
            mean_score, fold_scores = score_params(name, params, train, features, fold_years, gpu)
            error = ""
        except Exception as exc:  # continue search if an optional estimator configuration fails
            mean_score, fold_scores = float("inf"), []
            error = f"{type(exc).__name__}: {exc}"[:500]
        duration = time.time() - start
        all_trials.append({
            "model": name, "trial": trial + 1,
            "cv_logloss": mean_score if np.isfinite(mean_score) else np.nan,
            "fold_logloss": json.dumps(fold_scores),
            "params": json.dumps(safe_json(params)), "seconds": duration, "error": error,
        })
        if mean_score < best_score:
            best_score, best_params, best_folds = mean_score, params, fold_scores
        print(f"  [{name}] trial {trial + 1}/{n_trials}: "
              f"CV log-loss={mean_score:.5f}" if np.isfinite(mean_score) else
              f"  [{name}] trial {trial + 1}/{n_trials}: ESUAT ({error})")
    if best_params is None:
        raise RuntimeError(f"Toate trial-urile au esuat pentru {name}. Verifica dependintele/logul.")
    return best_params, best_score, best_folds


def generate_oof(name: str, params: dict[str, Any], train: pd.DataFrame, features: list[str],
                 fold_years: list[int], gpu: dict[str, bool]) -> tuple[np.ndarray, pd.DataFrame]:
    oof = np.full(len(train), np.nan, dtype=float)
    rows = []
    for fold_year in fold_years:
        fit_mask, eval_mask = fold_masks(train, fold_year)
        model = FittedModel(name, params, [RANDOM_STATE], gpu).fit(
            train.loc[fit_mask, features], train.loc[fit_mask, "HOME_WIN"].to_numpy(dtype=int),
            train.loc[fit_mask, "__SEASON_YEAR"].to_numpy(dtype=int),
        )
        p = model.predict_proba(train.loc[eval_mask, features])
        oof[eval_mask] = p
        chunk = train.loc[eval_mask, ["GAME_ID", "GAME_DATE", "SEASON", "HOME_WIN"]].copy()
        chunk["fold_season"] = fold_year
        chunk["model"] = name
        chunk["p_raw"] = p
        rows.append(chunk)
    return oof, pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


# ---------------------------------------------------------------------------
# Metrics and charts
# ---------------------------------------------------------------------------
def expected_calibration_error(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    y = np.asarray(y, dtype=int)
    p = clip_probabilities(p)
    edges = np.quantile(p, np.linspace(0, 1, bins + 1))
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, bins - 1)
    ece = 0.0
    for b in range(bins):
        mask = idx == b
        if mask.any():
            ece += float(mask.mean()) * abs(float(y[mask].mean()) - float(p[mask].mean()))
    return float(ece)


def best_accuracy_threshold(y: np.ndarray, p: np.ndarray) -> float:
    """Choose threshold from TRAIN OOF only; ties prefer the conventional 0.50."""
    y = np.asarray(y, dtype=int)
    p = clip_probabilities(p)
    grid = np.unique(np.concatenate([np.linspace(0.35, 0.65, 61), np.asarray([0.5])]))
    scores = np.asarray([accuracy_score(y, p >= t) for t in grid], dtype=float)
    best = float(scores.max())
    tied = grid[np.isclose(scores, best)]
    return float(sorted(tied, key=lambda t: (abs(float(t) - 0.5), float(t)))[0])


def metric_row(split: str, candidate: str, model_name: str, y: np.ndarray, p: np.ndarray,
               cv_logloss: float | None = None, threshold: float = 0.5) -> dict[str, Any]:
    y = np.asarray(y, dtype=int)
    p = clip_probabilities(p)
    y_hat = p >= float(threshold)
    y_hat_05 = p >= 0.5
    return {
        "split": split,
        "candidate": candidate,
        "model": model_name,
        "games": int(len(y)),
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y, y_hat)),
        "accuracy_at_0_50": float(accuracy_score(y, y_hat_05)),
        "balanced_accuracy": float(balanced_accuracy_score(y, y_hat)),
        "AUC": float(roc_auc_score(y, p)) if np.unique(y).size > 1 else np.nan,
        "logloss": model_logloss(y, p),
        "brier": float(brier_score_loss(y, p)),
        "ECE": expected_calibration_error(y, p),
        "MCC": float(matthews_corrcoef(y, y_hat)),
        "mean_predicted_probability": float(np.mean(p)),
        "actual_home_win_rate": float(np.mean(y)),
        "calibration_gap_pp": float((np.mean(p) - np.mean(y)) * 100),
        "cv_logloss": cv_logloss,
    }


def make_calibration_table(y: np.ndarray, p: np.ndarray, name: str, split: str) -> pd.DataFrame:
    frac, mean_pred = calibration_curve(y, clip_probabilities(p), n_bins=10, strategy="quantile")
    return pd.DataFrame({"candidate": name, "split": split,
                         "mean_predicted_probability": mean_pred,
                         "observed_home_win_rate": frac})


def plot_metric_comparison(metrics: pd.DataFrame, output: Path, selected: str):
    val = metrics[metrics["split"] == "val"].sort_values("logloss")
    if val.empty:
        return
    fig, ax = plt.subplots(figsize=(11, max(4.5, 0.42 * len(val))))
    names = val["candidate"].tolist()[::-1]
    scores = val["logloss"].to_numpy()[::-1]
    bars = ax.barh(names, scores)
    for bar, name in zip(bars, names):
        if name == selected:
            bar.set_edgecolor("black")
            bar.set_linewidth(2.0)
    ax.set_xlabel("Log-loss pe validation (mai mic = mai bine)")
    ax.set_title("Comparatia modelelor – selectia se face doar pe validation")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output / "01_validation_logloss.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_calibration(calibration: pd.DataFrame, output: Path, split: str, selected: str):
    g = calibration[calibration["split"] == split]
    if g.empty:
        return
    fig, ax = plt.subplots(figsize=(7, 6))
    for name, part in g.groupby("candidate"):
        lw = 2.6 if name == selected else 1.2
        ax.plot(part["mean_predicted_probability"], part["observed_home_win_rate"],
                marker="o", linewidth=lw, label=name)
    ax.plot([0, 1], [0, 1], "k--", linewidth=1)
    ax.set_xlabel("Probabilitate medie prezisa")
    ax.set_ylabel("Rata observata a victoriei gazdei")
    ax.set_title(f"Calibrare – {split}")
    ax.legend(fontsize=8, loc="best")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(output / f"02_calibration_{split}.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_elo_handicap_sweep(sweep: pd.DataFrame, output: Path) -> None:
    """Plot validation and test performance for each symmetric Elo bonus."""
    if sweep.empty:
        return
    fig, ax = plt.subplots(figsize=(9, 5.2))
    for split, style, label in (("val", "o-", "Validation (folosit pentru alegerea bonusului)"),
                                ("test", "s--", "Test (doar raportare)")):
        part = sweep[sweep["split"] == split].sort_values("home_bonus_each_team")
        if not part.empty:
            ax.plot(part["home_bonus_each_team"], part["accuracy"], style,
                    linewidth=2.2, markersize=6, label=label)
    ax.set_xlabel("Bonus ELO per echipa: Home +B, Away -B")
    ax.set_ylabel("Accuracy")
    ax.set_title("Sensibilitatea regulii ELO la avantajul terenului propriu")
    ax.set_xticks(sorted(sweep["home_bonus_each_team"].unique()))
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output / "04_elo_handicap_sweep.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def write_summary(path: Path, audit: dict[str, Any], features: list[str], fold_years: list[int],
                  metrics: pd.DataFrame, selected: str, cv_table: pd.DataFrame,
                  gpu: dict[str, bool], best_params: dict[str, Any], selection_metric: str):
    val = metrics[metrics["split"] == "val"].copy()
    test = metrics[metrics["split"] == "test"].copy()
    sort_cols = {
        "accuracy": (["accuracy", "balanced_accuracy", "AUC", "logloss"], [False, False, False, True]),
        "logloss": (["logloss", "brier", "AUC"], [True, True, False]),
        "auc": (["AUC", "accuracy", "logloss"], [False, False, True]),
    }
    cols, ascending = sort_cols[selection_metric]
    val = val.sort_values(cols, ascending=ascending)
    test = test.sort_values("logloss")
    selected_row = val[val["candidate"] == selected].iloc[0]
    lines = [
        "# NBA – raport de modelare optimizat",
        "",
        "## Protocol si date",
        "",
        f"- Dataset: `{audit['dataset_path']}`",
        f"- Meciuri: {audit['rows']:,}; features principale: {len(features)}",
        f"- Train / validation / test: {audit['train_games']:,} / {audit['val_games']:,} / {audit['test_games']:,}",
        f"- Sezoane walk-forward: {', '.join(map(str, fold_years))}",
        f"- Features: numai diferente numerice pre-meci `D_*`; sursa: `{audit['features_source']}`",
        "- Excluse din modelul principal: toate `D_INJ_*` (acoperire rara si selectiva).",
        f"- Baseline ELO direct: p = 1 / (1 + 10^(-(D_ELO + {ELO_HOME_FIELD_ADVANTAGE:.0f}) / 400)).",
        "- Imputarea si scalarea sunt invatate exclusiv pe train-ul fiecarui fold.",
        "- Hiperparametrii se aleg prin walk-forward in TRAIN; calibratoarele si pragurile se estimeaza din OOF TRAIN.",
        f"- Candidatul final este ales pe VALIDATION dupa `{selection_metric}`; TEST este doar raportare.",
        "- PyTorch / XGBoost / CatBoost folosesc GPU numai daca testul real de antrenare CUDA reuseste.",
        "- GPU: " + ", ".join([f"{k}={'DA' if v else 'NU'}" for k, v in gpu.items()]),
        "",
        "> **Nota:** split-ul test 2025–26 a fost deja inspectat in EDA-ul anterior. Acest script nu il foloseste la tuning sau selectie, dar nu mai este un holdout complet neatins la nivelul proiectului.",
        "",
        "## Selectia finala",
        "",
        f"Candidat ales numai pe baza VALIDATION ({selection_metric}): **{selected}**.",
        f"- Prag de clasificare estimat din OOF TRAIN: **{float(selected_row['threshold']):.3f}**",
        f"- Validation accuracy: **{float(selected_row['accuracy']):.4f}** (accuracy la prag 0.50: {float(selected_row['accuracy_at_0_50']):.4f})",
        f"- Validation AUC: **{float(selected_row['AUC']):.4f}**; log-loss: **{float(selected_row['logloss']):.4f}**",
        "",
        "### Validation – ordonat dupa criteriul de selectie",
        "",
        val[["candidate", "threshold", "accuracy", "accuracy_at_0_50", "balanced_accuracy", "AUC", "logloss", "brier", "ECE", "MCC"]].round(4).to_markdown(index=False),
        "",
        "### Test – aceiasi candidati; fara selectie pe test",
        "",
        test[["candidate", "threshold", "accuracy", "accuracy_at_0_50", "balanced_accuracy", "AUC", "logloss", "brier", "ECE", "MCC"]].round(4).to_markdown(index=False),
        "",
        "### Rezultate walk-forward pentru hiperparametrii alesi",
        "",
        cv_table.round(5).to_markdown(index=False) if not cv_table.empty else "Nu exista rezultate CV.",
        "",
        "## Hiperparametrii selectati",
        "",
        "```json",
        json.dumps(safe_json(best_params), indent=2, ensure_ascii=False),
        "```",
        "",
        "## Fisiere generate",
        "",
        "- `tables/metrics.csv`: metrici validation si test, inclusiv pragurile si accuracy la 0.50.",
        "- `tables/tuning_trials.csv`: trial-uri si scoruri pe fold.",
        "- `tables/predictions.csv`: probabilitati brute si calibrate pe validation/test.",
        "- `tables/cv_oof_predictions.csv`: predictii out-of-fold din TRAIN.",
        "- `tables/thresholds.json`: pragurile estimate exclusiv din OOF TRAIN.",
        "- `tables/feature_importance.csv`: importanta features disponibila nativ/permutation.",
        "- `artifacts/`: pipeline-urile antrenate pe train+validation si calibratoarele.",
        "- `figures/`: comparatie validation si grafice de calibrare.",
        "",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# Main workflow
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Modelare NBA CPU+GPU cu tuning temporal, OOF si calibrare.")
    parser.add_argument("--data", type=Path, default=None, help="CSV; implicit games_clean2.csv, apoi games_clean.csv")
    parser.add_argument("--feature-lists", type=Path, default=DEFAULT_FEATURES,
                        help="feature_lists.json din EDA; poate lipsi")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="director rezultate")
    parser.add_argument("--models", nargs="+", default=None, choices=list(SPECS), help="modele de rulat")
    parser.add_argument("--folds", type=int, default=6, help="ultimele N sezoane TRAIN evaluate walk-forward")
    parser.add_argument("--trials-scale", type=float, default=1.0, help="multiplica numarul de trial-uri per model")
    parser.add_argument("--seeds", type=int, default=3, help="seed-uri mediate pentru modelele finale")
    parser.add_argument(
        "--device", choices=["mixed", "auto", "cpu", "cuda"], default="mixed",
        help="mixed/auto = foloseste GPU unde e disponibil si CPU pentru restul; cuda = numai GPU, fara fallback; cpu = numai CPU",
    )
    parser.add_argument("--selection-metric", choices=["accuracy", "logloss", "auc"], default="accuracy",
                        help="criteriul de selectie pe VALIDATION; accuracy optimizeaza procentul de castiguri ghicite")
    parser.add_argument("--elo-bonuses", nargs="+", type=int, default=list(ELO_HOME_BONUS_GRID),
                        help="bonusuri ELO simetrice per echipa: Home +B si Away -B; implicit 0 25 50 75 100 125 150")
    parser.add_argument("--quick", action="store_true", help="smoke test: 1 trial/model, 2 fold-uri, 1 seed")
    parser.add_argument("--retune", action="store_true", help="ignora best_params.json si reface tuning-ul")
    parser.add_argument("--permutation-repeats", type=int, default=2,
                        help="permutari pentru importanta candidatului ales; 0 dezactiveaza")
    args = parser.parse_args()

    if args.quick:
        args.folds = 2
        args.trials_scale = 0.0
        args.seeds = 1
        args.permutation_repeats = 0

    if args.folds < 2:
        raise SystemExit("--folds trebuie sa fie cel putin 2.")
    if args.trials_scale < 0:
        raise SystemExit("--trials-scale nu poate fi negativ.")
    if args.seeds < 1:
        raise SystemExit("--seeds trebuie sa fie cel putin 1.")

    if not args.elo_bonuses or any(b < 0 for b in args.elo_bonuses):
        raise SystemExit("--elo-bonuses trebuie sa contina valori intregi >= 0.")
    args.elo_bonuses = list(dict.fromkeys(args.elo_bonuses))

    data_path = resolve_data_path(args.data)
    features_path = args.feature_lists
    if not features_path.is_absolute():
        features_path = ROOT / features_path
    features_path = features_path.resolve()
    # Backward-compatible path used by the first version of EDA.py.
    if not features_path.exists() and args.feature_lists == DEFAULT_FEATURES:
        old_features = ROOT / "analysis" / "outputs_eda" / "eda" / "feature_lists.json"
        if old_features.exists():
            features_path = old_features

    out = args.output if args.output.is_absolute() else ROOT / args.output
    out = out.resolve()
    tab_dir, fig_dir, artifact_dir = out / "tables", out / "figures", out / "artifacts"
    model_artifacts = artifact_dir / "models"
    for d in (tab_dir, fig_dir, artifact_dir, model_artifacts):
        d.mkdir(parents=True, exist_ok=True)

    df, features, audit = load_dataset(data_path, features_path)
    train = df[df["SPLIT"] == "train"].copy().reset_index(drop=True)
    val = df[df["SPLIT"] == "val"].copy().reset_index(drop=True)
    test = df[df["SPLIT"] == "test"].copy().reset_index(drop=True)
    train_val = pd.concat([train, val], ignore_index=True)
    fold_years = make_folds(train, args.folds)

    gpu = detect_gpu(args.device)
    installed = set(available_models())
    if args.models is not None:
        model_names = list(args.models)
    elif args.device == "cuda":
        model_names = [m for m in GPU_MODEL_NAMES if m in installed and _gpu_backend_available(m, gpu)]
    else:
        # Mixed/auto is the quality-first default: include every installed estimator.
        model_names = available_models()

    not_installed = [m for m in model_names if m not in installed]
    if not_installed:
        if args.device == "cuda":
            raise SystemExit(
                "Lipsesc bibliotecile pentru modelele cerute: " + ", ".join(not_installed)
                + ". Instaleaza dependintele mentionate in README_MODELS_OPTIMIZED.md."
            )
        print(f"[INFO] Modele sarite, dependinte lipsa: {', '.join(not_installed)}")
        model_names = [m for m in model_names if m in installed]

    if args.device == "cuda":
        cpu_requested = [m for m in model_names if m not in GPU_MODEL_NAMES]
        if cpu_requested:
            raise SystemExit(
                "--device cuda accepta doar torch_logreg / torch_mlp / xgb / catboost. CPU-only cerute: "
                + ", ".join(cpu_requested)
                + ". Foloseste --device mixed sau --device cpu pentru o comparatie completa."
            )
        unavailable_gpu = [m for m in model_names if not _gpu_backend_available(m, gpu)]
        if unavailable_gpu:
            raise SystemExit(
                "CUDA nu a trecut testul real de antrenare pentru: " + ", ".join(unavailable_gpu)
                + ". Nu fac fallback la CPU in modul cuda. Foloseste --device mixed pentru fallback explicit."
            )
    if not model_names:
        raise SystemExit("Nu exista niciun model disponibil pentru antrenare.")

    def device_for(name: str) -> str:
        if name in {"torch_logreg", "torch_mlp"}:
            return "CUDA" if gpu.get("torch", False) else "CPU"
        if name in {"xgb", "catboost"}:
            return "CUDA" if gpu.get(name, False) else "CPU"
        return "CPU"

    print("\n" + "=" * 82)
    print("NBA MODELING – MIXED CPU/GPU, WALK-FORWARD, OOF CALIBRATION")
    print("=" * 82)
    print(f"Dataset: {data_path}")
    print(f"Meciuri: train={len(train):,} | validation={len(val):,} | test={len(test):,}")
    print(f"Features: {len(features)} pre-meci (D_INJ_* exclus)")
    print(f"Fold-uri temporale: {fold_years}")
    print("Device efectiv: " + " | ".join(f"{m}={device_for(m)}" for m in model_names))
    print(f"Selectie finala: validation {args.selection_metric}; tuning: walk-forward log-loss")
    print("ELO handicap sweep: " + ", ".join(f"Home +{b} / Away -{b}" for b in args.elo_bonuses))
    print("Nota: Home +50 / Away -50 este echivalent cu baseline_elo_direct (D_ELO + 100).")
    print("Imputare/scalare per fold; pragurile/calibrarea se invata din OOF TRAIN; testul nu selecteaza modele.\n")

    # Cache is valid only for identical source data, features, CV folds, models and devices.
    signature_payload = {
        "pipeline_version": PIPELINE_VERSION,
        "data_sha256": sha256_file(data_path),
        "features": features,
        "fold_years": fold_years,
        "models": model_names,
        "trials_scale": float(args.trials_scale),
        "device_request": args.device,
        "gpu_detected": gpu,
    }
    signature = hashlib.sha256(json.dumps(signature_payload, sort_keys=True).encode("utf-8")).hexdigest()
    best_path = out / "best_params.json"
    trials_path = tab_dir / "tuning_trials.csv"
    cached: dict[str, Any] = {}
    trial_rows: list[dict[str, Any]] = []
    if best_path.exists() and not args.retune:
        try:
            saved = json.loads(best_path.read_text(encoding="utf-8"))
            if saved.get("signature") == signature:
                cached = saved.get("best", {})
                if trials_path.exists():
                    trial_rows = pd.read_csv(trials_path).to_dict("records")
                print("[CACHE] Hiperparametrii corespund datasetului/configuratiei; tuning-ul este reutilizat.")
            else:
                print("[INFO] Cache incompatibil; refac tuning-ul.")
        except Exception as exc:
            print(f"[INFO] Cache ilizibil ({exc}); refac tuning-ul.")
    elif args.retune:
        print("[INFO] --retune activ; ignor parametrii memorati.")

    best: dict[str, dict[str, Any]] = {}
    for i, name in enumerate(model_names):
        if name in cached:
            best[name] = cached[name]
            continue
        n_trials = 1 if args.quick else max(2, int(round(SPECS[name].default_trials * max(args.trials_scale, 0.1))))
        print(f"\n--- TUNING {name} [{device_for(name)}]: {n_trials} trial-uri x {len(fold_years)} fold-uri ---")
        params, score, fold_scores = tune_model(
            name, train, features, fold_years, n_trials, gpu,
            np.random.default_rng(RANDOM_STATE + 101 * i), trial_rows,
        )
        best[name] = {"params": params, "cv_logloss": score, "fold_logloss": fold_scores}
        pd.DataFrame(trial_rows).to_csv(trials_path, index=False, encoding="utf-8-sig")
        best_path.write_text(json.dumps({"signature": signature, "best": safe_json(best)}, indent=2, ensure_ascii=False),
                             encoding="utf-8")

    # Rebuild OOF predictions with selected hyperparameters.
    print("\n--- GENERARE PREDICTII WALK-FORWARD OUT-OF-FOLD ---")
    oof_by_model: dict[str, np.ndarray] = {}
    oof_frames: list[pd.DataFrame] = []
    cv_rows: list[dict[str, Any]] = []
    y_train = train["HOME_WIN"].to_numpy(dtype=int)
    for name in model_names:
        p, frame = generate_oof(name, best[name]["params"], train, features, fold_years, gpu)
        oof_by_model[name] = p
        if not frame.empty:
            oof_frames.append(frame)
        valid = np.isfinite(p)
        y_oof = y_train[valid]
        p_oof = p[valid]
        cv_rows.append({
            "model": name, "device": device_for(name), "folds": len(fold_years),
            "oof_games": int(valid.sum()), "oof_logloss": model_logloss(y_oof, p_oof),
            "oof_AUC": float(roc_auc_score(y_oof, p_oof)),
            "tuning_mean_fold_logloss": float(best[name]["cv_logloss"]),
            "fold_logloss": json.dumps(best[name]["fold_logloss"]),
        })
        print(f"  {name}: OOF log-loss={cv_rows[-1]['oof_logloss']:.5f}; AUC={cv_rows[-1]['oof_AUC']:.4f}")
    cv_table = pd.DataFrame(cv_rows).sort_values(["oof_logloss", "oof_AUC"], ascending=[True, False])
    cv_table.to_csv(tab_dir / "walk_forward_scores.csv", index=False, encoding="utf-8-sig")

    # Choose the top-three ensemble using walk-forward OOF, not validation/test.
    top_models = cv_table["model"].head(min(3, len(model_names))).tolist()
    oof_mask = np.logical_and.reduce([np.isfinite(oof_by_model[m]) for m in top_models])
    y_oof_ens = y_train[oof_mask]
    p_oof_ens = np.mean([oof_by_model[m][oof_mask] for m in top_models], axis=0)
    ensemble_calibrator = PlattCalibrator().fit(p_oof_ens, y_oof_ens)

    calibrators: dict[str, PlattCalibrator] = {}
    thresholds: dict[str, float] = {}
    oof_calibrated: dict[str, np.ndarray] = {}
    for name in model_names:
        mask = np.isfinite(oof_by_model[name])
        y_oof = y_train[mask]
        p_oof = oof_by_model[name][mask]
        calibrators[name] = PlattCalibrator().fit(p_oof, y_oof)
        oof_cal = calibrators[name].predict(p_oof)
        oof_calibrated[name] = oof_cal
        thresholds[f"{name}_raw"] = best_accuracy_threshold(y_oof, p_oof)
        thresholds[f"{name}_platt"] = best_accuracy_threshold(y_oof, oof_cal)
        joblib.dump(calibrators[name], artifact_dir / f"calibrator_{name}.joblib", compress=3)

    thresholds["ensemble_top3_raw"] = best_accuracy_threshold(y_oof_ens, p_oof_ens)
    oof_ens_cal = ensemble_calibrator.predict(p_oof_ens)
    thresholds["ensemble_top3_platt"] = best_accuracy_threshold(y_oof_ens, oof_ens_cal)
    joblib.dump(ensemble_calibrator, artifact_dir / "calibrator_ensemble_top3.joblib", compress=3)
    (tab_dir / "thresholds.json").write_text(
        json.dumps({"source": "TRAIN walk-forward OOF only", "thresholds": thresholds}, indent=2),
        encoding="utf-8",
    )

    # Fit models for honest validation (train-only) and final test scoring (train+validation).
    print("\n--- FIT FINAL: TRAIN -> VALIDATION; TRAIN+VALIDATION -> TEST ---")
    seeds = [RANDOM_STATE + 100 * k for k in range(args.seeds)]
    val_raw: dict[str, np.ndarray] = {}
    test_raw: dict[str, np.ndarray] = {}
    final_models: dict[str, FittedModel] = {}
    for name in model_names:
        params = best[name]["params"]
        print(f"  {name} [{device_for(name)}]")
        fit_val = FittedModel(name, params, seeds, gpu).fit(
            train[features], train["HOME_WIN"].to_numpy(dtype=int),
            train["__SEASON_YEAR"].to_numpy(dtype=int),
        )
        val_raw[name] = fit_val.predict_proba(val[features])
        print(f"    validation raw log-loss={model_logloss(val['HOME_WIN'].to_numpy(dtype=int), val_raw[name]):.5f}")
        del fit_val

        fit_test = FittedModel(name, params, seeds, gpu).fit(
            train_val[features], train_val["HOME_WIN"].to_numpy(dtype=int),
            train_val["__SEASON_YEAR"].to_numpy(dtype=int),
        )
        test_raw[name] = fit_test.predict_proba(test[features])
        fit_test.save(model_artifacts / name)
        imp = fit_test.feature_importance(features)
        if not imp.empty:
            imp.to_csv(tab_dir / f"feature_importance_{name}.csv", index=False, encoding="utf-8-sig")
        final_models[name] = fit_test
        print(f"    test raw log-loss={model_logloss(test['HOME_WIN'].to_numpy(dtype=int), test_raw[name]):.5f}")

    # Candidate predictions: raw and OOF-Platt calibrated.
    val_pred: dict[str, np.ndarray] = {}
    test_pred: dict[str, np.ndarray] = {}
    candidate_to_model: dict[str, str] = {}
    cv_lookup = {r["model"]: float(r["tuning_mean_fold_logloss"]) for r in cv_rows}
    for name in model_names:
        val_pred[f"{name}_raw"] = val_raw[name]
        test_pred[f"{name}_raw"] = test_raw[name]
        val_pred[f"{name}_platt"] = calibrators[name].predict(val_raw[name])
        test_pred[f"{name}_platt"] = calibrators[name].predict(test_raw[name])
        candidate_to_model[f"{name}_raw"] = name
        candidate_to_model[f"{name}_platt"] = name

    val_ens_raw = np.mean([val_raw[m] for m in top_models], axis=0)
    test_ens_raw = np.mean([test_raw[m] for m in top_models], axis=0)
    val_pred["ensemble_top3_raw"] = val_ens_raw
    test_pred["ensemble_top3_raw"] = test_ens_raw
    val_pred["ensemble_top3_platt"] = ensemble_calibrator.predict(val_ens_raw)
    test_pred["ensemble_top3_platt"] = ensemble_calibrator.predict(test_ens_raw)
    candidate_to_model["ensemble_top3_raw"] = "ensemble"
    candidate_to_model["ensemble_top3_platt"] = "ensemble"

    # Benchmarks.
    if "D_ELO" in val.columns and "D_ELO" in test.columns:
        val_elo = pd.to_numeric(val["D_ELO"], errors="coerce").to_numpy(dtype=float)
        test_elo = pd.to_numeric(test["D_ELO"], errors="coerce").to_numpy(dtype=float)
        val_pred["baseline_elo_direct"] = 1.0 / (1.0 + np.power(10.0, -(val_elo + ELO_HOME_FIELD_ADVANTAGE) / 400.0))
        test_pred["baseline_elo_direct"] = 1.0 / (1.0 + np.power(10.0, -(test_elo + ELO_HOME_FIELD_ADVANTAGE) / 400.0))
        candidate_to_model["baseline_elo_direct"] = "elo_baseline"
        thresholds["baseline_elo_direct"] = 0.5

    # Deterministic Elo rule: adjusted home ELO = H_ELO + B, away ELO = A_ELO - B.
    # The predicted winner is whichever adjusted rating is higher; expected Elo probability
    # is retained for AUC/log-loss/Brier. B=50 exactly matches D_ELO + 100 above.
    elo_sweep_rows: list[dict[str, Any]] = []
    elo_prediction_frames: list[pd.DataFrame] = []
    elo_base_by_split: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for split_name, split_df, split_pred in (("val", val, val_pred), ("test", test, test_pred)):
        h_elo, a_elo, d_elo = elo_base_components(split_df)
        elo_base_by_split[split_name] = (h_elo, a_elo, d_elo)
        y_split = split_df["HOME_WIN"].to_numpy(dtype=int)
        base_meta = split_df[[c for c in ["GAME_ID", "GAME_DATE", "SEASON", "HOME_WIN", "MARGIN"]
                              if c in split_df.columns]].copy()
        for bonus in args.elo_bonuses:
            candidate = elo_handicap_candidate_name(bonus)
            adjusted_home = h_elo + float(bonus)
            adjusted_away = a_elo - float(bonus)
            adjusted_difference = adjusted_home - adjusted_away
            p_home = elo_expected_probability(adjusted_difference)
            split_pred[candidate] = p_home
            candidate_to_model[candidate] = "elo_handicap_rule"
            thresholds[candidate] = 0.5

            row = metric_row(split_name, candidate, "elo_handicap_rule", y_split, p_home,
                             cv_logloss=None, threshold=0.5)
            row.update({
                "home_bonus_each_team": int(bonus),
                "effective_home_advantage": int(2 * bonus),
                "predicted_home_wins": int(np.sum(p_home >= 0.5)),
                "correct_predictions": int(np.sum((p_home >= 0.5) == y_split)),
            })
            elo_sweep_rows.append(row)

            details = base_meta.copy()
            details["split"] = split_name
            details["home_elo_original"] = h_elo
            details["away_elo_original"] = a_elo
            details["home_elo_adjusted"] = adjusted_home
            details["away_elo_adjusted"] = adjusted_away
            details["adjusted_elo_difference"] = adjusted_difference
            details["home_win_probability"] = p_home
            details["predicted_HOME_WIN"] = (p_home >= 0.5).astype(int)
            details["correct"] = (details["predicted_HOME_WIN"].to_numpy() == y_split).astype(int)
            details["home_bonus_each_team"] = int(bonus)
            details["effective_home_advantage"] = int(2 * bonus)
            elo_prediction_frames.append(details)

    elo_sweep_df = pd.DataFrame(elo_sweep_rows)
    elo_sweep_df.to_csv(tab_dir / "elo_handicap_sweep.csv", index=False, encoding="utf-8-sig")
    if elo_prediction_frames:
        pd.concat(elo_prediction_frames, ignore_index=True).to_csv(
            tab_dir / "elo_handicap_predictions.csv", index=False, encoding="utf-8-sig"
        )

    prior_val = float(np.average(train["HOME_WIN"], weights=weighted_by_recency(
        train["__SEASON_YEAR"].to_numpy(dtype=int), 4)))
    prior_test = float(np.average(train_val["HOME_WIN"], weights=weighted_by_recency(
        train_val["__SEASON_YEAR"].to_numpy(dtype=int), 4)))
    val_pred["baseline_weighted_home_rate"] = np.full(len(val), prior_val)
    test_pred["baseline_weighted_home_rate"] = np.full(len(test), prior_test)
    candidate_to_model["baseline_weighted_home_rate"] = "baseline"
    thresholds["baseline_weighted_home_rate"] = 0.5

    # Every candidate threshold is learned from OOF TRAIN, never validation/test labels.
    for candidate in val_pred:
        thresholds.setdefault(candidate, 0.5)

    y_val = val["HOME_WIN"].to_numpy(dtype=int)
    y_test = test["HOME_WIN"].to_numpy(dtype=int)
    val_metrics_rows = [
        metric_row("val", c, candidate_to_model[c], y_val, p,
                   cv_lookup.get(candidate_to_model[c]), thresholds[c])
        for c, p in val_pred.items()
    ]
    val_metrics_df = pd.DataFrame(val_metrics_rows)
    sort_rules = {
        "accuracy": (["accuracy", "balanced_accuracy", "AUC", "logloss"], [False, False, False, True]),
        "logloss": (["logloss", "brier", "AUC"], [True, True, False]),
        "auc": (["AUC", "accuracy", "logloss"], [False, False, True]),
    }
    sort_cols, sort_ascending = sort_rules[args.selection_metric]
    val_metrics_df = val_metrics_df.sort_values(sort_cols, ascending=sort_ascending).reset_index(drop=True)
    selected = str(val_metrics_df.iloc[0]["candidate"])
    selected_threshold = float(thresholds[selected])

    test_metrics_rows = [
        metric_row("test", c, candidate_to_model[c], y_test, p,
                   cv_lookup.get(candidate_to_model[c]), thresholds[c])
        for c, p in test_pred.items()
    ]
    metrics = pd.concat([val_metrics_df, pd.DataFrame(test_metrics_rows)], ignore_index=True)
    metrics.to_csv(tab_dir / "metrics.csv", index=False, encoding="utf-8-sig")

    # Persist predictions (IDs and candidate probabilities).
    keep_cols = [c for c in ["GAME_ID", "GAME_DATE", "SEASON", "SPLIT", "HOME_WIN", "MARGIN"] if c in df.columns]
    val_out = val[keep_cols].copy()
    test_out = test[keep_cols].copy()
    for c, p in val_pred.items():
        val_out[c] = p
    for c, p in test_pred.items():
        test_out[c] = p
    pd.concat([val_out, test_out], ignore_index=True).to_csv(
        tab_dir / "predictions.csv", index=False, encoding="utf-8-sig"
    )
    if oof_frames:
        oof_full = pd.concat(oof_frames, ignore_index=True)
        oof_full.to_csv(tab_dir / "cv_oof_predictions.csv", index=False, encoding="utf-8-sig")

    # Consolidate native feature importance.
    imp_frames = []
    for name, model in final_models.items():
        imp = model.feature_importance(features)
        if not imp.empty:
            imp_frames.append(imp)
    if imp_frames:
        pd.concat(imp_frames, ignore_index=True).to_csv(
            tab_dir / "feature_importance.csv", index=False, encoding="utf-8-sig"
        )

    # Permutation importance: explanatory only, never changes selection.
    selected_base = candidate_to_model[selected]
    if args.permutation_repeats > 0 and selected_base in final_models:
        try:
            importance_model = FittedModel(selected_base, best[selected_base]["params"], seeds, gpu).fit(
                train[features], train["HOME_WIN"].to_numpy(dtype=int),
                train["__SEASON_YEAR"].to_numpy(dtype=int),
            )

            class _Predictor(ClassifierMixin, BaseEstimator):
                def __init__(self, fitted):
                    self.fitted = fitted
                @property
                def classes_(self):
                    return np.asarray([0, 1])
                def fit(self, X, y):
                    self.is_fitted_ = True
                    return self
                def predict_proba(self, X):
                    p = self.fitted.predict_proba(X)
                    return np.column_stack([1 - p, p])

            perm = permutation_importance(
                _Predictor(importance_model), val[features], y_val,
                n_repeats=max(1, int(args.permutation_repeats)), random_state=RANDOM_STATE,
                scoring="neg_log_loss", n_jobs=1,
            )
            pd.DataFrame({"feature": features, "permutation_importance_mean": perm.importances_mean,
                          "permutation_importance_std": perm.importances_std}).sort_values(
                "permutation_importance_mean", ascending=False
            ).to_csv(tab_dir / "permutation_importance_selected.csv", index=False, encoding="utf-8-sig")
            del importance_model
        except Exception as exc:
            print(f"[AVERTISMENT] Permutation importance nu a putut fi calculata: {exc}")

    calibration_frames = []
    for split_name, y, pred_dict in (("val", y_val, val_pred), ("test", y_test, test_pred)):
        for cand, p in pred_dict.items():
            calibration_frames.append(make_calibration_table(y, p, cand, split_name))
    calibration_df = pd.concat(calibration_frames, ignore_index=True)
    calibration_df.to_csv(tab_dir / "calibration_points.csv", index=False, encoding="utf-8-sig")

    plot_metric_comparison(metrics, fig_dir, selected)
    plot_calibration(calibration_df, fig_dir, "val", selected)
    plot_calibration(calibration_df, fig_dir, "test", selected)
    plot_elo_handicap_sweep(elo_sweep_df, fig_dir)

    selected_payload = {
        "selected_candidate": selected,
        "selection_metric": f"validation {args.selection_metric}",
        "selected_threshold_from_train_oof": selected_threshold,
        "selected_base_model": selected_base,
        "selected_is_deterministic_elo_rule": selected_base == "elo_handicap_rule",
        "selected_elo_home_bonus_each_team": next(
            (int(b) for b in args.elo_bonuses if selected == elo_handicap_candidate_name(b)), None
        ),
        "top3_ensemble_models_ranked_by_walk_forward_oof_logloss": top_models,
        "features": features,
        "excluded_injury_features": audit["injury_features_excluded"],
        "fit_final_artifacts_on": "train+validation",
        "cv_fold_seasons": fold_years,
        "data_sha256": signature_payload["data_sha256"],
        "test_previously_inspected_in_eda": True,
        "device_per_model": {m: device_for(m) for m in model_names},
    }
    (out / "selected_model.json").write_text(
        json.dumps(safe_json(selected_payload), indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (artifact_dir / "manifest.json").write_text(json.dumps(safe_json({
        **selected_payload,
        "model_artifacts": {m: f"models/{m}/pipelines.joblib" for m in model_names},
        "calibrators": {m: f"calibrator_{m}.joblib" for m in model_names},
        "ensemble_calibrator": "calibrator_ensemble_top3.joblib",
        "seeds": seeds,
    }), indent=2, ensure_ascii=False), encoding="utf-8")

    write_summary(out / "summary.md", audit, features, fold_years, metrics, selected,
                  cv_table, gpu, {m: best[m]["params"] for m in model_names}, args.selection_metric)

    # Add an explicit interpretation of the user's symmetric ELO-home-advantage experiment.
    elo_val_table = elo_sweep_df[elo_sweep_df["split"] == "val"].copy()
    elo_test_table = elo_sweep_df[elo_sweep_df["split"] == "test"].copy()
    best_elo_acc = elo_val_table.sort_values(
        ["accuracy", "balanced_accuracy", "AUC", "logloss"],
        ascending=[False, False, False, True],
    ).iloc[0]
    best_elo_ll = elo_val_table.sort_values(
        ["logloss", "brier", "AUC"], ascending=[True, True, False]
    ).iloc[0]
    with (out / "summary.md").open("a", encoding="utf-8") as summary_file:
        summary_file.write("\n\n## Experimente ELO cu avantaj de teren propriu ajustabil\n\n")
        summary_file.write(
            "Pentru fiecare bonus B s-a aplicat regula determinista: "
            "`H_ELO_ajustat = H_ELO + B`, `A_ELO_ajustat = A_ELO - B`. "
            "Castiga echipa cu ELO ajustat mai mare. Probabilitatea este calculata cu "
            "formula Elo standard, iar pragul de victorie este 0.50.\n\n"
        )
        summary_file.write(
            "**Atentie la interpretare:** bonusul B este aplicat simetric pe ambele echipe; "
            "deci diferenta ELO creste cu `2 × B`. Prin urmare, `Home +50 / Away -50` "
            "este exact echivalent cu `D_ELO + 100`, adica `baseline_elo_direct` din acest script.\n\n"
        )
        summary_file.write(
            f"Cel mai bun bonus pe VALIDATION dupa accuracy: **Home +{int(best_elo_acc['home_bonus_each_team'])} / "
            f"Away -{int(best_elo_acc['home_bonus_each_team'])}**, accuracy="
            f"**{float(best_elo_acc['accuracy']):.4f}**.\n\n"
        )
        summary_file.write(
            f"Cel mai bun bonus pe VALIDATION dupa log-loss: **Home +{int(best_elo_ll['home_bonus_each_team'])} / "
            f"Away -{int(best_elo_ll['home_bonus_each_team'])}**, log-loss="
            f"**{float(best_elo_ll['logloss']):.4f}**.\n\n"
        )
        summary_file.write("### Rezultatele sweep-ului ELO\n\n")
        cols_elo = ["split", "home_bonus_each_team", "effective_home_advantage", "accuracy",
                    "balanced_accuracy", "AUC", "logloss", "brier"]
        summary_file.write(elo_sweep_df[cols_elo].round(4).to_markdown(index=False))
        summary_file.write(
            "\n\nValorile din TEST sunt doar raportate; alegerea bonusului trebuie facuta pe VALIDATION. "
            "Fisiere detaliate: `tables/elo_handicap_sweep.csv`, `tables/elo_handicap_predictions.csv`, "
            "`figures/04_elo_handicap_sweep.png`.\n"
        )

    print("\n" + "=" * 82)
    print(f"SELECTIE PE VALIDATION – criteriu: {args.selection_metric}; prag ales din OOF TRAIN")
    print("=" * 82)
    print(val_metrics_df[["candidate", "threshold", "accuracy", "accuracy_at_0_50", "AUC", "logloss", "brier"]]
          .round(4).to_string(index=False))
    print(f"\nCandidat ales: {selected} | prag={selected_threshold:.3f}")
    print("\nELO HANDICAP SWEEP – sortat dupa accuracy pe validation")
    print(elo_sweep_df[elo_sweep_df["split"] == "val"]
          [["home_bonus_each_team", "effective_home_advantage", "accuracy", "balanced_accuracy", "AUC", "logloss"]]
          .sort_values(["accuracy", "balanced_accuracy", "AUC", "logloss"],
                       ascending=[False, False, False, True]).round(4).to_string(index=False))
    print("\nTest ELO sweep: raportare, nu selecta bonusul dupa aceste valori.")
    print(elo_sweep_df[elo_sweep_df["split"] == "test"]
          [["home_bonus_each_team", "effective_home_advantage", "accuracy", "balanced_accuracy", "AUC", "logloss"]]
          .sort_values("home_bonus_each_team").round(4).to_string(index=False))
    selected_test = metrics[(metrics["split"] == "test") & (metrics["candidate"] == selected)]
    if not selected_test.empty:
        print("Evaluare out-of-time a candidatului ales (raportare, nu selectie):")
        print(selected_test[["accuracy", "accuracy_at_0_50", "AUC", "logloss", "brier", "ECE"]]
              .round(4).to_string(index=False))
    print(f"\nGata. Raport si artefacte: {out}")


if __name__ == "__main__":
    main()


