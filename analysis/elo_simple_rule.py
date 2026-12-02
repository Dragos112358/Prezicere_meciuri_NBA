#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Regula ELO simpla pentru predictia victoriei gazdelor in NBA.

Nu antreneaza modele ML si nu ruleaza tuning.
Pentru fiecare meci:
    ELO_home_adjusted = ELO_home + B
    ELO_away_adjusted = ELO_away - B
    castigator prezis = echipa cu ELO ajustat mai mare

Implicit compara B = 0, 25, 37.5, 50 si 75.
B=50 este inclus ca referinta pentru varianta discutata anterior.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "data" / "processed" / "games_clean2.csv"
DEFAULT_OUTPUT = ROOT / "results" / "elo_simple_rule"
DEFAULT_BONUSES = [0.0, 25.0, 37.5, 50.0, 75.0]


def resolve_data(path: Path | None) -> Path:
    if path is not None:
        p = path if path.is_absolute() else ROOT / path
        if not p.exists():
            raise SystemExit(f"Nu gasesc datasetul: {p}")
        return p.resolve()
    if DEFAULT_DATA.exists():
        return DEFAULT_DATA
    fallback = ROOT / "data" / "processed" / "games_clean.csv"
    if fallback.exists():
        print("[INFO] games_clean2.csv nu exista; folosesc games_clean.csv")
        return fallback
    raise SystemExit(
        f"Nu gasesc {DEFAULT_DATA}. Ruleaza intai extraction/Build_dataset.py "
        "sau foloseste --data <cale-catre-csv>."
    )


def load_games(path: Path) -> tuple[pd.DataFrame, str]:
    df = pd.read_csv(path, low_memory=False)
    required = {"GAME_ID", "SPLIT", "HOME_WIN"}
    missing = required - set(df.columns)
    if missing:
        raise SystemExit(f"Dataset incompatibil. Lipsesc coloanele: {sorted(missing)}")

    df["SPLIT"] = df["SPLIT"].astype(str).str.strip().str.lower()
    df["HOME_WIN"] = pd.to_numeric(df["HOME_WIN"], errors="coerce")
    if df["GAME_ID"].isna().any() or df["GAME_ID"].duplicated().any():
        raise SystemExit("GAME_ID lipsa sau duplicat. Verifica datasetul.")
    if df["HOME_WIN"].isna().any() or not df["HOME_WIN"].isin([0, 1]).all():
        raise SystemExit("HOME_WIN trebuie sa contina numai valori 0/1, fara valori lipsa.")

    has_home_away = {"H_ELO", "A_ELO"}.issubset(df.columns)
    if has_home_away:
        df["H_ELO"] = pd.to_numeric(df["H_ELO"], errors="coerce")
        df["A_ELO"] = pd.to_numeric(df["A_ELO"], errors="coerce")
        df["ELO_DIFF_BASE"] = df["H_ELO"] - df["A_ELO"]
        source = "H_ELO si A_ELO"
        if "D_ELO" in df.columns:
            d = pd.to_numeric(df["D_ELO"], errors="coerce")
            mask = df["ELO_DIFF_BASE"].notna() & d.notna()
            if mask.any() and not np.allclose(
                df.loc[mask, "ELO_DIFF_BASE"].to_numpy(), d.loc[mask].to_numpy(),
                atol=1e-5, rtol=1e-6,
            ):
                raise SystemExit("D_ELO nu coincide cu H_ELO - A_ELO. Opreste analiza si verifica feature-urile.")
    elif "D_ELO" in df.columns:
        # Doar diferenta este necesara pentru a decide cine are ELO ajustat mai mare.
        df["ELO_DIFF_BASE"] = pd.to_numeric(df["D_ELO"], errors="coerce")
        source = "D_ELO (diferenta H_ELO - A_ELO)"
    else:
        raise SystemExit("Datasetul trebuie sa contina H_ELO + A_ELO sau D_ELO.")

    df["ELO_DIFF_BASE"] = pd.to_numeric(df["ELO_DIFF_BASE"], errors="coerce")
    missing_elo = int(df["ELO_DIFF_BASE"].isna().sum())
    if missing_elo:
        print(f"[AVERTISMENT] Exclud {missing_elo} meciuri fara ELO disponibil.")
        df = df.loc[df["ELO_DIFF_BASE"].notna()].copy()
    if df.empty:
        raise SystemExit("Nu exista meciuri cu ELO valid.")
    if not {"train", "val", "test"}.issubset(set(df["SPLIT"])):
        raise SystemExit("SPLIT trebuie sa contina train, val si test.")
    return df.reset_index(drop=True), source


def balanced_accuracy(y: np.ndarray, pred: np.ndarray) -> float:
    recalls = []
    for cls in (0, 1):
        mask = y == cls
        if mask.any():
            recalls.append(float(np.mean(pred[mask] == cls)))
    return float(np.mean(recalls)) if recalls else float("nan")


def evaluate_split(games: pd.DataFrame, bonus: float, split: str) -> tuple[dict, pd.DataFrame, np.ndarray]:
    part = games.loc[games["SPLIT"] == split].copy()
    diff = part["ELO_DIFF_BASE"].to_numpy(dtype=float)
    # Home receives +B and Away receives -B; therefore the gap changes by 2*B.
    adjusted_diff = diff + 2.0 * bonus
    y = part["HOME_WIN"].to_numpy(dtype=int)

    # An exact ELO tie has no higher-rated team. Report it separately and do not
    # silently assign the win to either side.
    tie = np.isclose(adjusted_diff, 0.0, atol=1e-10)
    decided = ~tie
    pred = (adjusted_diff > 0).astype(int)
    if decided.any():
        acc = float(np.mean(pred[decided] == y[decided]))
        bal_acc = balanced_accuracy(y[decided], pred[decided])
        correct = int(np.sum(pred[decided] == y[decided]))
        incorrect = int(decided.sum() - correct)
    else:
        acc = float("nan")
        bal_acc = float("nan")
        correct = incorrect = 0

    row = {
        "split": split,
        "home_bonus": bonus,
        "away_penalty": -bonus,
        "games_total": int(len(part)),
        "games_with_decision": int(decided.sum()),
        "elo_ties": int(tie.sum()),
        "correct": correct,
        "incorrect": incorrect,
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "home_win_rate_actual": float(y.mean()) if len(y) else float("nan"),
        "home_win_rate_predicted": float(np.mean(pred[decided])) if decided.any() else float("nan"),
    }

    output = part[[c for c in ["GAME_ID", "GAME_DATE", "SEASON", "SPLIT", "HOME_WIN", "MARGIN"] if c in part.columns]].copy()
    output["ELO_DIFF_BASE"] = diff
    output["HOME_ELO_BONUS"] = bonus
    output["AWAY_ELO_PENALTY"] = -bonus
    output["ELO_DIFF_ADJUSTED"] = adjusted_diff
    if {"H_ELO", "A_ELO"}.issubset(part.columns):
        output["H_ELO_ADJUSTED"] = part["H_ELO"].to_numpy(dtype=float) + bonus
        output["A_ELO_ADJUSTED"] = part["A_ELO"].to_numpy(dtype=float) - bonus
    output["PRED_HOME_WIN"] = np.where(tie, np.nan, pred.astype(float))
    output["ELO_TIE"] = tie
    output["CORRECT"] = np.where(tie, np.nan, (pred == y).astype(float))
    return row, output, np.array([int(np.sum((y[decided] == 0) & (pred[decided] == 0))),
                                 int(np.sum((y[decided] == 0) & (pred[decided] == 1))),
                                 int(np.sum((y[decided] == 1) & (pred[decided] == 0))),
                                 int(np.sum((y[decided] == 1) & (pred[decided] == 1)))])


def plot_accuracy(metrics: pd.DataFrame, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    for split in ("val", "test"):
        g = metrics[metrics["split"] == split].sort_values("home_bonus")
        if not g.empty:
            ax.plot(g["home_bonus"], g["accuracy"] * 100, marker="o", linewidth=2, label=split.upper())
    ax.set_xlabel("Bonus adaugat gazdelor (+B) / scazut oaspetilor (-B)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Regula simpla ELO – acuratete in functie de bonus")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "accuracy_by_bonus.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def plot_confusion(cm: np.ndarray, bonus: float, split: str, out: Path) -> None:
    matrix = np.array([[cm[0], cm[1]], [cm[2], cm[3]]], dtype=int)
    fig, ax = plt.subplots(figsize=(5.4, 4.7))
    im = ax.imshow(matrix, cmap="Blues")
    for (i, j), value in np.ndenumerate(matrix):
        ax.text(j, i, f"{value:,}", ha="center", va="center", fontsize=13,
                color="white" if value > matrix.max() * 0.55 else "black")
    ax.set_xticks([0, 1], labels=["Prezice Away", "Prezice Home"])
    ax.set_yticks([0, 1], labels=["Away a castigat", "Home a castigat"])
    ax.set_xlabel("Predictie ELO")
    ax.set_ylabel("Rezultat real")
    ax.set_title(f"Matrice de confuzie – {split.upper()} | bonus {bonus:g}")
    fig.colorbar(im, ax=ax, shrink=0.8, label="Numar meciuri")
    fig.tight_layout()
    fig.savefig(out / f"confusion_{split}_bonus_{str(bonus).replace('.', '_')}.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def write_summary(path: Path, source: str, metrics: pd.DataFrame, bonuses: list[float]) -> None:
    val = metrics[metrics["split"] == "val"].sort_values("accuracy", ascending=False)
    test = metrics[metrics["split"] == "test"].sort_values("accuracy", ascending=False)
    best_val = val.iloc[0] if not val.empty else None
    lines = [
        "# Regula simpla ELO – NBA", "",
        "## Regula", "",
        "Pentru fiecare meci se calculeaza:",
        "- `ELO_home_ajustat = ELO_home + B`",
        "- `ELO_away_ajustat = ELO_away - B`",
        "- castigatorul prezis este echipa cu ELO ajustat mai mare.",
        "- nu se antreneaza niciun model ML, nu exista tuning, calibrare sau selectie de hiperparametri.",
        "- daca ELO-urile ajustate sunt exact egale, meciul este raportat ca egalitate ELO si nu este inclus in numitorul accuracy.",
        "", f"Coloane folosite: **{source}**.",
        f"Bonusuri testate: {', '.join(f'{b:g}' for b in bonuses)}.",
        "", "## Validation – criteriul pentru alegerea bonusului", "",
        val[["home_bonus", "away_penalty", "games_total", "elo_ties", "accuracy", "balanced_accuracy"]].round(4).to_markdown(index=False),
        "", "## Test – raportare finala, nu selectie", "",
        test[["home_bonus", "away_penalty", "games_total", "elo_ties", "accuracy", "balanced_accuracy"]].round(4).to_markdown(index=False),
        "", "## Interpretare", "",
    ]
    if best_val is not None:
        lines.append(
            f"Cel mai bun bonus pe VALIDATION este **{best_val['home_bonus']:g}** "
            f"(Home +{best_val['home_bonus']:g}, Away -{best_val['home_bonus']:g}), "
            f"cu accuracy {best_val['accuracy']:.4f}. Testul nu trebuie folosit pentru alegerea bonusului."
        )
    lines += [
        "", "**Nota matematica:** deoarece Home primeste `+B`, iar Away `-B`, diferenta ajustata este `D_ELO + 2×B`. "
        "Prin urmare, bonusul `B=50` este echivalent cu regula veche `D_ELO + 100`.",
        "", "## Fisiere generate", "",
        "- `elo_rule_metrics.csv`: accuracy si balanced accuracy pe split si bonus.",
        "- `elo_rule_predictions.csv`: ELO initial, diferenta ajustata si predictia fiecarui meci.",
        "- `accuracy_by_bonus.png`: comparatia accuracy pe validation si test.",
        "- `confusion_*.png`: matrici de confuzie pentru fiecare bonus pe validation si test.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Regula NBA simpla: castiga echipa cu ELO ajustat mai mare.")
    parser.add_argument("--data", type=Path, default=None, help="CSV; implicit games_clean2.csv")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="director de iesire")
    parser.add_argument("--bonuses", nargs="+", type=float, default=DEFAULT_BONUSES,
                        help="bonusuri per echipa; implicit: 0 25 37.5 50 75")
    args = parser.parse_args()

    if any(b < 0 for b in args.bonuses):
        raise SystemExit("Bonusurile trebuie sa fie >= 0. Scriptul aplica automat +B la Home si -B la Away.")
    bonuses = sorted(set(float(b) for b in args.bonuses))
    if not bonuses:
        raise SystemExit("Adauga cel putin un bonus.")

    data_path = resolve_data(args.data)
    out = args.output if args.output.is_absolute() else ROOT / args.output
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    games, elo_source = load_games(data_path)
    print("=" * 78)
    print("NBA – REGULA ELO SIMPLA (fara ML, fara tuning)")
    print("=" * 78)
    print(f"Dataset: {data_path}")
    print(f"Meciuri: {len(games):,} | ELO folosit: {elo_source}")
    print("Regula: Home ELO + B; Away ELO - B; castiga ELO-ul ajustat mai mare.")
    print("Bonusuri: " + ", ".join(f"{b:g}" for b in bonuses))

    metric_rows: list[dict] = []
    prediction_parts: list[pd.DataFrame] = []
    confusion: dict[tuple[str, float], np.ndarray] = {}
    for bonus in bonuses:
        for split in ("train", "val", "test"):
            row, pred_df, cm = evaluate_split(games, bonus, split)
            metric_rows.append(row)
            prediction_parts.append(pred_df)
            confusion[(split, bonus)] = cm
            if split in ("val", "test"):
                print(f"B={bonus:>5g} | {split.upper():4s} | accuracy={row['accuracy']:.4f} "
                      f"| decizii={row['games_with_decision']:,}/{row['games_total']:,} "
                      f"| egalitati ELO={row['elo_ties']}")

    metrics = pd.DataFrame(metric_rows)
    predictions = pd.concat(prediction_parts, ignore_index=True)
    metrics.to_csv(out / "elo_rule_metrics.csv", index=False, encoding="utf-8-sig")
    predictions.to_csv(out / "elo_rule_predictions.csv", index=False, encoding="utf-8-sig")
    plot_accuracy(metrics, out)
    for bonus in bonuses:
        for split in ("val", "test"):
            plot_confusion(confusion[(split, bonus)], bonus, split, out)
    write_summary(out / "summary.md", elo_source, metrics, bonuses)

    print("\n" + "=" * 78)
    print("COMPARATIE VALIDATION – bonusurile sunt sortate dupa accuracy")
    print("=" * 78)
    print(metrics[metrics["split"] == "val"][["home_bonus", "accuracy", "balanced_accuracy", "elo_ties"]]
          .sort_values("accuracy", ascending=False).round(4).to_string(index=False))
    print(f"\nGata. Rezultatele sunt in: {out}")
    print("Alege bonusul pe validation; foloseste testul numai pentru raportarea finala.")


if __name__ == "__main__":
    main()
