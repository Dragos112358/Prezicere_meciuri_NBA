"""Build the pre-game NBA match dataset from 1985-86 through the latest season.

Inputs (optional where noted):
    data/raw/game_log_*.csv
    data/raw/injuries/injury_YYYY-MM-DD.csv       (optional; D-1 report snapshots)
    data/raw/player_log_*.csv                    (optional; prior player minutes)
    data/raw/bref_team_ratings.csv                (optional; prior-season ratings)

Output:
    data/processed/games.csv
    results/data_quality/quality_by_season.csv
    results/data_quality/injury_coverage_by_season.csv
    results/data_quality/injury_game_audit.csv

Leakage controls:
- Season cutoff is 1985-86 because required possession inputs are unavailable before then.
- Rolling/season statistics are shifted: the current game's box score is never a feature.
- Elo snapshots are taken at the beginning of each calendar day; today's games update Elo only
  after every game on that date has been assigned its pre-game rating.
- Injury features are read only from injury_<GAME_DATE - 1 day>.csv and then filtered again
  by the report's own Game Date and exact Matchup.
- Injury impact minutes use only player appearances strictly before the game date.
- Post-game roster proxies (ROS_*) are deliberately not included.

Run from the repository root:
    python extraction/Build_dataset.py
"""
from __future__ import annotations

import re
import unicodedata
from bisect import bisect_left
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
MIN_SEASON_START_YEAR = 1985  # first complete season for the required box-score features
PLAYER_HISTORY_START_YEAR = 1985  # use all available player logs for prior-minute estimates
N_TEST_SEASONS = 1
N_VAL_SEASONS = 1

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
INJ_DIR = RAW_DIR / "injuries"
OUT_PATH = ROOT / "data" / "processed" / "games_clean2.csv"
QUALITY_DIR = ROOT / "results" / "data_quality"

WINDOWS = (5, 10)
MIN_PERIODS = 3
EW_HALFLIFES = (5, 15)
SEASON_SHRINK = 5

BREF_PATH = RAW_DIR / "bref_team_ratings.csv"
BREF_COLS = ["SRS", "ORtg", "DRtg", "Pace"]

# Team-game box-score columns required to calculate possession and efficiency features.
RAW_REQUIRED_STATS = [
    "FGM", "FGA", "FG3M", "FG3A", "FTM", "FTA", "OREB", "DREB",
    "TOV", "REB", "AST", "PTS", "FG_PCT", "FG3_PCT", "FT_PCT",
]

ROLLING_STATS = [
    "PTS", "PTS_OPP", "FG_PCT", "FG3_PCT", "FT_PCT", "REB", "AST", "TOV",
    "EFG", "TOV_RATE", "FT_RATE", "OFF_RTG", "DEF_RTG", "NET_RTG", "POSS",
]
EW_STATS = ["NET_RTG", "OFF_RTG", "DEF_RTG", "EFG", "TOV_RATE", "PTS"]
SEASON_STATS = ["NET_RTG"]

ELO_INIT = 1500.0
ELO_K = 20.0
ELO_HFA = 100.0
ELO_REVERT = 0.25

# Keep injury features compact and genuinely useful. Diagnostics are stored in
# results/data_quality/injury_game_audit.csv, not expanded into dozens of columns.
INJURY_TEAM_FLAGS = ["INJ_TEAM_ROW_FOUND", "INJ_TEAM_SUBMITTED"]
TEAM_INJURY_FEATURES = [
    "INJ_OUT_N",
    "INJ_QD_N",
    "INJ_OUT_PREV_MIN_SUM",
    "INJ_QD_PREV_MIN_SUM",
    "INJ_TEAM_ROW_FOUND",
    "INJ_TEAM_SUBMITTED",
]
GAME_INJURY_METADATA = [
    "INJ_REPORT_FILE_FOUND",
    "INJ_GAME_FOUND",
    "INJ_REPORT_AGE_DAYS",
    "INJ_REPORT_DATE",
    "INJ_BOTH_TEAMS_SUBMITTED",
]

FEATURE_PREFIXES = ("R5_", "R10_", "EW", "ELO", "SCHED_", "PREV_")
FEATURE_EXTRA = ["SEASON_WIN_PCT", "SEASON_NET_RTG", "GAMES_PLAYED", "REST_DAYS", "B2B"]

# Franchise aliases used by both Basketball-Reference and NBA injury reports.
FRANCHISE_ALIASES = {
    "WIZARDS": ["baltimore bullets", "capital bullets", "washington bullets", "washington wizards"],
    "GRIZZLIES": ["vancouver grizzlies", "memphis grizzlies"],
    "PELICANS": [
        "new orleans hornets", "new orleans/oklahoma city hornets",
        "new orleans oklahoma city hornets", "new orleans pelicans",
    ],
    "THUNDER": ["seattle supersonics", "oklahoma city thunder"],
    "NETS": ["new jersey nets", "brooklyn nets"],
    "KINGS": ["kansas city kings", "sacramento kings"],
    "CLIPPERS": ["san diego clippers", "los angeles clippers", "la clippers"],
    "BOBCATS": ["charlotte bobcats"],
}
_ALIAS_LOOKUP = {alias: key for key, aliases in FRANCHISE_ALIASES.items() for alias in aliases}


def _season_start_year(season: Any) -> int | None:
    match = re.search(r"(\d{4})", str(season))
    return int(match.group(1)) if match else None


def _norm_team(name: Any, season: Any) -> str:
    value = re.sub(r"[^a-z0-9/ ]", "", str(name).lower().replace("*", "")).strip()
    if value == "charlotte hornets":
        start = _season_start_year(season) or 2014
        return "PELICANS" if start < 2004 else "BOBCATS"
    return _ALIAS_LOOKUP.get(value, value)


def _norm_player(name: Any) -> str:
    value = str(name or "").strip()
    if "," in value:
        last, first = value.split(",", 1)
        value = f"{first.strip()} {last.strip()}"
    value = unicodedata.normalize("NFKD", value).encode("ascii", "ignore").decode("ascii")
    value = value.lower()
    value = re.sub(r"[.'’\-]", " ", value)
    value = re.sub(r"[^a-z ]", "", value)
    value = re.sub(r"\b(jr|sr|ii|iii|iv|v)\b", "", value)
    return re.sub(r"\s+", " ", value).strip()


def _normalize_csv_column(column: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(column).strip().lower()).strip("_")


def _normalize_matchup(value: Any) -> str:
    """Normalize an official report matchup, e.g. 'LAL @ BOS' -> 'LAL@BOS'."""
    text = str(value or "").upper().strip()
    text = text.replace("VS.", "@").replace("VS", "@")
    text = re.sub(r"\s+", "", text)
    parts = text.split("@")
    if len(parts) != 2 or not all(parts):
        return ""
    return f"{parts[0]}@{parts[1]}"


def _parse_minutes(value: Any) -> float:
    """Parse nba_api MIN values, accepting both numeric minutes and MM:SS strings."""
    if pd.isna(value):
        return np.nan
    text = str(value).strip()
    if not text or text.upper() in {"NAN", "NONE"}:
        return np.nan
    if ":" in text:
        try:
            minutes, seconds = text.split(":", 1)
            return float(minutes) + float(seconds) / 60.0
        except (ValueError, TypeError):
            return np.nan
    try:
        return float(text)
    except (ValueError, TypeError):
        return np.nan


# ---------------------------------------------------------------------------
# Load and validate game logs
# ---------------------------------------------------------------------------
def load_raw() -> pd.DataFrame:
    files = sorted(RAW_DIR.glob("game_log_*.csv"))
    if not files:
        raise SystemExit(f"Nu exista fisiere game_log_*.csv in {RAW_DIR}. Ruleaza Fetch_games.py.")

    frames = [pd.read_csv(path) for path in files]
    df = pd.concat(frames, ignore_index=True)

    required = {
        "GAME_ID", "GAME_DATE", "TEAM_ID", "TEAM_NAME", "TEAM_ABBREVIATION",
        "MATCHUP", "WL", "PTS", "SEASON", *RAW_REQUIRED_STATS,
    }
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Lipsesc coloane obligatorii din game logs: {sorted(missing)}")

    initial_rows = len(df)
    df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"], errors="coerce").dt.normalize()
    df["SEASON"] = df["SEASON"].astype(str).str.strip()
    df["GAME_ID"] = df["GAME_ID"].astype(str)
    df = df.dropna(subset=["GAME_DATE", "GAME_ID", "TEAM_ID", "TEAM_NAME", "MATCHUP"]).copy()
    print(f"Randuri eliminate cu identificatori/data invalide: {initial_rows - len(df):,}")

    # The five seasons before 1985-86 do not contain a complete set of possession inputs.
    start_years = df["SEASON"].map(_season_start_year)
    before_cutoff = len(df)
    df = df[start_years.fillna(0) >= MIN_SEASON_START_YEAR].copy()
    print(
        f"Randuri eliminate inainte de sezonul 1985-86: "
        f"{before_cutoff - len(df):,}"
    )

    numeric_cols = list(dict.fromkeys(RAW_REQUIRED_STATS + ["FG3_PCT", "FT_PCT", "MIN"]))
    for col in numeric_cols:
        if col in df:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # A missing percentage is a genuine zero only when the team attempted zero shots of that type.
    if "FG3A" in df and "FG3_PCT" in df:
        df.loc[df["FG3A"].eq(0) & df["FG3_PCT"].isna(), "FG3_PCT"] = 0.0
    if "FTA" in df and "FT_PCT" in df:
        df.loc[df["FTA"].eq(0) & df["FT_PCT"].isna(), "FT_PCT"] = 0.0

    # Save the pre-filter missingness profile so incomplete seasons/games are auditable.
    QUALITY_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for season, group in df.groupby("SEASON", sort=True):
        missing_any = group[RAW_REQUIRED_STATS].isna().any(axis=1)
        item: dict[str, Any] = {
            "SEASON": season,
            "TEAM_GAME_ROWS": len(group),
            "GAMES": group["GAME_ID"].nunique(),
            "ROWS_WITH_ANY_REQUIRED_MISSING": int(missing_any.sum()),
            "GAMES_WITH_ANY_REQUIRED_MISSING": int(group.loc[missing_any, "GAME_ID"].nunique()),
        }
        for col in RAW_REQUIRED_STATS:
            item[f"MISSING_{col}_N"] = int(group[col].isna().sum())
        rows.append(item)
    pd.DataFrame(rows).to_csv(QUALITY_DIR / "input_missingness_by_season.csv", index=False)

    return df


def clean_games(df: pd.DataFrame) -> pd.DataFrame:
    """Keep complete games (two teams, one home/one away, complete box score for both)."""
    before = len(df)
    df = df.drop_duplicates(subset=["GAME_ID", "TEAM_ID"], keep="last").copy()
    print(f"Randuri duplicate eliminate: {before - len(df):,}")

    is_home = df["MATCHUP"].astype(str).str.contains("vs.", regex=False)
    checks = df.assign(_IS_HOME=is_home).groupby("GAME_ID").agg(
        N_TEAMS=("TEAM_ID", "nunique"), N_HOME=("_IS_HOME", "sum"), N_ROWS=("TEAM_ID", "size")
    )
    structurally_valid = checks.index[(checks["N_TEAMS"] == 2) & (checks["N_ROWS"] == 2) & (checks["N_HOME"] == 1)]
    invalid_structure = set(checks.index) - set(structurally_valid)

    # Drop an entire game if either team's required box score is incomplete.
    row_missing = df[RAW_REQUIRED_STATS].isna().any(axis=1)
    incomplete_games = set(df.loc[row_missing, "GAME_ID"].astype(str))
    invalid_ids = invalid_structure | incomplete_games

    if invalid_structure:
        print(f"Meciuri eliminate din cauza structurii home/away invalide: {len(invalid_structure):,}")
    if incomplete_games:
        print(f"Meciuri eliminate deoarece cel putin o echipa are statistici lipsa: {len(incomplete_games):,}")
        by_season = df[df["GAME_ID"].isin(incomplete_games)].groupby("SEASON")["GAME_ID"].nunique()
        if not by_season.empty:
            print("Meciuri cu statistici lipsa pe sezon:")
            print(by_season.to_string())

    # Persist a per-game exclusion log; this makes every dropped game explainable.
    exclusion_rows = []
    season_map = df.groupby("GAME_ID")["SEASON"].first()
    for game_id in sorted(invalid_ids):
        reasons = []
        if game_id in invalid_structure:
            reasons.append("invalid_home_away_structure")
        if game_id in incomplete_games:
            reasons.append("missing_required_boxscore_stats")
        exclusion_rows.append({
            "GAME_ID": str(game_id),
            "SEASON": season_map.get(game_id, ""),
            "REASON": ";".join(reasons),
        })
    QUALITY_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(exclusion_rows, columns=["GAME_ID", "SEASON", "REASON"]).to_csv(
        QUALITY_DIR / "excluded_games.csv", index=False
    )

    out = df[~df["GAME_ID"].isin(invalid_ids)].copy()
    if out.empty:
        raise SystemExit("Nu au ramas meciuri complete dupa validarea game logs.")

    # Defensive validation: each retained GAME_ID must have exactly one home and one away team.
    final_check = out.assign(_IS_HOME=out["MATCHUP"].astype(str).str.contains("vs.", regex=False)).groupby("GAME_ID").agg(
        N_ROWS=("TEAM_ID", "size"), N_HOME=("_IS_HOME", "sum")
    )
    if not ((final_check["N_ROWS"] == 2) & (final_check["N_HOME"] == 1)).all():
        raise AssertionError("Validarea meciurilor a lasat un GAME_ID cu structura invalida.")

    print(f"Meciuri complete pastrate: {out['GAME_ID'].nunique():,}")
    return out


# ---------------------------------------------------------------------------
# Team box-score features
# ---------------------------------------------------------------------------
def add_game_stats(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["HOME"] = out["MATCHUP"].astype(str).str.contains("vs.", regex=False).astype(int)
    out["WIN"] = out["WL"].astype(str).str.upper().eq("W").astype(int)

    out["POSS"] = out["FGA"] + 0.44 * out["FTA"] - out["OREB"] + out["TOV"]
    poss = out["POSS"].where(out["POSS"] > 0, np.nan)
    fga = out["FGA"].where(out["FGA"] > 0, np.nan)
    out["EFG"] = (out["FGM"] + 0.5 * out["FG3M"]) / fga
    out["TOV_RATE"] = out["TOV"] / poss
    out["FT_RATE"] = out["FTA"] / fga
    out["PTS_OPP"] = out.groupby("GAME_ID")["PTS"].transform("sum") - out["PTS"]
    out["OFF_RTG"] = 100.0 * out["PTS"] / poss
    out["DEF_RTG"] = 100.0 * out["PTS_OPP"] / poss
    out["NET_RTG"] = out["OFF_RTG"] - out["DEF_RTG"]
    return out


def add_prev_season_ratings(df: pd.DataFrame) -> pd.DataFrame:
    """Attach final Basketball-Reference ratings from the previous season only."""
    if not BREF_PATH.exists():
        print("bref_team_ratings.csv lipseste; caracteristicile PREV_* vor ramane NaN.")
        return df

    bref = pd.read_csv(BREF_PATH)
    expected = {"TEAM_NAME", "SEASON", *BREF_COLS}
    missing = expected.difference(bref.columns)
    if missing:
        print(f"bref_team_ratings.csv nu contine {sorted(missing)}; sar peste PREV_*.")
        return df

    bref["SEASON"] = bref["SEASON"].astype(str).str.strip()
    bref["TEAM_KEY"] = [_norm_team(name, season) for name, season in zip(bref["TEAM_NAME"], bref["SEASON"])]
    bref = bref.rename(columns={"SEASON": "PRIOR_SEASON", **{col: f"PREV_{col.upper()}" for col in BREF_COLS}})

    out = df.copy()
    # The current season's start year minus one is the prior season's start year.
    # Example: 1985-86 -> 1984-85 (not the invalid label 1984-84).
    out["PRIOR_SEASON"] = out["SEASON"].map(_previous_season_label)
    out["TEAM_KEY"] = [_norm_team(name, season) for name, season in zip(out["TEAM_NAME"], out["SEASON"])]
    prev_cols = [f"PREV_{col.upper()}" for col in BREF_COLS]
    out = out.merge(
        bref[["PRIOR_SEASON", "TEAM_KEY"] + prev_cols],
        on=["PRIOR_SEASON", "TEAM_KEY"],
        how="left",
        validate="many_to_one",
    )
    missing_srs = int(out["PREV_SRS"].isna().sum())
    print(f"Randuri fara PREV_SRS: {missing_srs:,} ({missing_srs / max(len(out), 1):.1%})")
    return out.drop(columns=["PRIOR_SEASON", "TEAM_KEY"], errors="ignore")


# ---------------------------------------------------------------------------
# Elo ratings, pre-game snapshot per calendar day
# ---------------------------------------------------------------------------
def add_elo(df: pd.DataFrame) -> pd.DataFrame:
    games_all = df.sort_values(["GAME_DATE", "GAME_ID"]).copy()
    home = games_all[games_all["HOME"] == 1][["GAME_ID", "GAME_DATE", "SEASON", "TEAM_ID", "PTS"]].rename(
        columns={"TEAM_ID": "TEAM_ID_H", "PTS": "PTS_H"}
    )
    away = games_all[games_all["HOME"] == 0][["GAME_ID", "TEAM_ID", "PTS"]].rename(
        columns={"TEAM_ID": "TEAM_ID_A", "PTS": "PTS_A"}
    )
    games = home.merge(away, on="GAME_ID", validate="one_to_one").sort_values(["GAME_DATE", "GAME_ID"])

    # A team cannot play twice on one date if we only have date, not tip-off timestamps.
    team_day = pd.concat([
        games[["GAME_DATE", "TEAM_ID_H"]].rename(columns={"TEAM_ID_H": "TEAM_ID"}),
        games[["GAME_DATE", "TEAM_ID_A"]].rename(columns={"TEAM_ID_A": "TEAM_ID"}),
    ], ignore_index=True)
    if team_day.duplicated(["GAME_DATE", "TEAM_ID"]).any():
        sample = team_day[team_day.duplicated(["GAME_DATE", "TEAM_ID"], keep=False)].head(10)
        raise ValueError("O echipa apare in mai multe meciuri in aceeasi zi; nu se poate garanta ordinea pre-meci.\n" + sample.to_string(index=False))

    ratings: dict[int, float] = {}
    last_season: dict[int, str] = {}
    output_rows: list[tuple[str, int, float]] = []

    def prepare_rating(team_id: int, season: str) -> float:
        team_id = int(team_id)
        season = str(season)
        if team_id not in ratings:
            ratings[team_id] = ELO_INIT
        if last_season.get(team_id) != season:
            if team_id in last_season:
                ratings[team_id] = ELO_INIT + (1.0 - ELO_REVERT) * (ratings[team_id] - ELO_INIT)
            last_season[team_id] = season
        return ratings[team_id]

    for _, day_games in games.groupby("GAME_DATE", sort=True):
        season_by_team: dict[int, str] = {}
        for row in day_games.itertuples(index=False):
            season_by_team[int(row.TEAM_ID_H)] = str(row.SEASON)
            season_by_team[int(row.TEAM_ID_A)] = str(row.SEASON)
        day_teams = set(season_by_team)
        start_ratings = {team: prepare_rating(team, season_by_team[team]) for team in day_teams}
        updates: dict[int, float] = defaultdict(float)

        for row in day_games.itertuples(index=False):
            team_home, team_away = int(row.TEAM_ID_H), int(row.TEAM_ID_A)
            elo_home, elo_away = start_ratings[team_home], start_ratings[team_away]
            output_rows.append((str(row.GAME_ID), team_home, elo_home))
            output_rows.append((str(row.GAME_ID), team_away, elo_away))

            expected_diff = elo_home + ELO_HFA - elo_away
            expected_home = 1.0 / (1.0 + 10.0 ** (-expected_diff / 400.0))
            margin = float(row.PTS_H) - float(row.PTS_A)
            home_won = margin > 0
            signed_diff = expected_diff if home_won else -expected_diff
            multiplier = (abs(margin) + 3.0) ** 0.8 / (7.5 + 0.006 * signed_diff)
            delta = ELO_K * multiplier * ((1.0 if home_won else 0.0) - expected_home)
            updates[team_home] += delta
            updates[team_away] -= delta

        for team_id, delta in updates.items():
            ratings[team_id] = start_ratings[team_id] + delta

    elo = pd.DataFrame(output_rows, columns=["GAME_ID", "TEAM_ID", "ELO"])
    out = df.merge(elo, on=["GAME_ID", "TEAM_ID"], how="left", validate="one_to_one")
    if out["ELO"].isna().any():
        raise AssertionError("Au ramas ratinguri Elo lipsa dupa merge.")
    return out


# ---------------------------------------------------------------------------
# Features calculated only from previous games
# ---------------------------------------------------------------------------
def _prior_in_window(dates: pd.Series, days: int) -> pd.Series:
    date_values = dates.values.astype("datetime64[D]").astype("int64")
    left = np.searchsorted(date_values, date_values - days, side="left")
    return pd.Series(np.arange(len(date_values)) - left, index=dates.index)


def add_prior_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.sort_values(["TEAM_ID", "GAME_DATE", "GAME_ID"]).reset_index(drop=True).copy()

    duplicate_team_days = out.duplicated(subset=["TEAM_ID", "GAME_DATE"], keep=False)
    if duplicate_team_days.any():
        sample = out.loc[duplicate_team_days, ["TEAM_ID", "GAME_DATE", "GAME_ID"]].head(10)
        raise ValueError("O echipa are mai multe meciuri in aceeasi zi; lipseste ora de start.\n" + sample.to_string(index=False))

    grouped = out.groupby("TEAM_ID", sort=False)
    rolling: dict[str, pd.Series] = {}
    for window in WINDOWS:
        for stat in ROLLING_STATS:
            rolling[f"R{window}_{stat}"] = grouped[stat].transform(
                lambda series: series.shift(1).rolling(window, min_periods=MIN_PERIODS).mean()
            )
    for half_life in EW_HALFLIFES:
        for stat in EW_STATS:
            rolling[f"EW{half_life}_{stat}"] = grouped[stat].transform(
                lambda series: series.shift(1).ewm(halflife=half_life, min_periods=MIN_PERIODS).mean()
            )
    out = pd.concat([out, pd.DataFrame(rolling, index=out.index)], axis=1)

    season_groups = out.groupby(["TEAM_ID", "SEASON"], sort=False)
    prior_games = season_groups.cumcount()
    prior_wins = season_groups["WIN"].cumsum() - out["WIN"]
    out["SEASON_WIN_PCT"] = (prior_wins / prior_games.where(prior_games > 0)).fillna(0.5)
    for stat in SEASON_STATS:
        prior_sum = season_groups[stat].cumsum() - out[stat]
        out[f"SEASON_{stat}"] = prior_sum / (prior_games + SEASON_SHRINK)
    out["GAMES_PLAYED"] = prior_games

    team_groups = out.groupby("TEAM_ID", sort=False)
    rest = team_groups["GAME_DATE"].diff().dt.days
    out["REST_DAYS"] = rest.fillna(7).clip(upper=7)
    out["B2B"] = out["REST_DAYS"].eq(1).astype(int)
    out["SCHED_GAMES_PREV3D"] = team_groups["GAME_DATE"].transform(lambda series: _prior_in_window(series, 3))
    out["SCHED_GAMES_PREV7D"] = team_groups["GAME_DATE"].transform(lambda series: _prior_in_window(series, 7))
    out["SCHED_3IN4"] = out["SCHED_GAMES_PREV3D"].ge(2).astype(int)

    # Consecutive road-game streak before the current game (current game is excluded).
    previous_team = out["TEAM_ID"].shift()
    previous_season = out["SEASON"].shift()
    previous_home = out["HOME"].shift()
    new_run = out["TEAM_ID"].ne(previous_team) | out["SEASON"].ne(previous_season) | out["HOME"].ne(previous_home)
    run_position = out.groupby(new_run.cumsum()).cumcount()
    out["SCHED_ROAD_GAMES"] = run_position.where(out["HOME"] == 0, 0)
    return out


# ---------------------------------------------------------------------------
# Player history: prior average minutes, used to measure the importance of
# injured players without looking at the current/future game.
# ---------------------------------------------------------------------------
def load_player_history() -> dict[str, tuple[list[pd.Timestamp], list[float], list[int]]] | None:
    files = sorted(
        path for path in RAW_DIR.glob("player_log_*.csv")
        if (_season_start_year(path.stem.replace("player_log_", "")) or 0) >= PLAYER_HISTORY_START_YEAR
    )
    if not files:
        print("player_log_*.csv lipsesc; injury minute-impact features vor ramane NaN.")
        return None

    frames = []
    for path in files:
        try:
            frame = pd.read_csv(path, usecols=lambda col: col in {"GAME_DATE", "GAME_ID", "PLAYER_NAME", "MIN"})
        except Exception as exc:
            print(f"Nu pot citi logul de jucatori {path.name}: {exc}")
            continue
        required = {"GAME_DATE", "PLAYER_NAME", "MIN"}
        if required.issubset(frame.columns):
            frames.append(frame)
    if not frames:
        print("Logurile player_log_* nu contin coloanele necesare; impactul accidentarilor ramane NaN.")
        return None

    players = pd.concat(frames, ignore_index=True)
    players["GAME_DATE"] = pd.to_datetime(players["GAME_DATE"], errors="coerce").dt.normalize()
    players["PLAYER_KEY"] = players["PLAYER_NAME"].map(_norm_player)
    players["MIN"] = players["MIN"].map(_parse_minutes)
    players = players.dropna(subset=["GAME_DATE", "MIN"]).copy()
    players = players[(players["PLAYER_KEY"] != "") & (players["MIN"] > 0)]
    if players.empty:
        print("Nu exista aparitii valide in player_log_*; impactul accidentarilor ramane NaN.")
        return None

    sort_cols = ["PLAYER_KEY", "GAME_DATE"] + (["GAME_ID"] if "GAME_ID" in players.columns else [])
    players = players.sort_values(sort_cols).drop_duplicates(["PLAYER_KEY", "GAME_DATE"], keep="last")
    grouped = players.groupby("PLAYER_KEY", sort=False)
    players["PRIOR_APPS"] = grouped.cumcount() + 1
    players["AVG_MIN_LAST10"] = grouped["MIN"].transform(lambda series: series.rolling(10, min_periods=1).mean())

    history: dict[str, tuple[list[pd.Timestamp], list[float], list[int]]] = {}
    for player_key, group in players.groupby("PLAYER_KEY", sort=False):
        history[str(player_key)] = (
            group["GAME_DATE"].tolist(),
            group["AVG_MIN_LAST10"].astype(float).tolist(),
            group["PRIOR_APPS"].astype(int).tolist(),
        )
    print(f"Istoric jucatori incarcat: {len(history):,} jucatori")
    return history


def _previous_season_label(season: Any) -> str:
    start = _season_start_year(season)
    if start is None:
        return ""
    previous = start - 1
    return f"{previous}-{(previous + 1) % 100:02d}"


def _prior_player_minutes(
    player_history: dict[str, tuple[list[pd.Timestamp], list[float], list[int]]] | None,
    player_name: Any,
    game_date: pd.Timestamp,
) -> tuple[float, int] | None:
    if player_history is None:
        return None
    key = _norm_player(player_name)
    record = player_history.get(key)
    if not record:
        return None
    dates, avg_minutes, apps = record
    # Strictly earlier than the game date: appearances from the same date are excluded.
    index = bisect_left(dates, game_date) - 1
    if index < 0:
        return None
    return float(avg_minutes[index]), int(apps[index])


# ---------------------------------------------------------------------------
# Injury report parsing and exact pre-game matching
# ---------------------------------------------------------------------------
def load_injury_report(report_date: pd.Timestamp, cache: dict[pd.Timestamp, pd.DataFrame | None]) -> pd.DataFrame | None:
    """Read injury_<report_date>.csv; the filename is the snapshot/request date."""
    report_date = pd.Timestamp(report_date).normalize()
    if report_date in cache:
        return cache[report_date]

    path = INJ_DIR / f"injury_{report_date:%Y-%m-%d}.csv"
    if not path.exists():
        cache[report_date] = None
        return None

    try:
        report = pd.read_csv(path, dtype=str, keep_default_na=False)
    except pd.errors.EmptyDataError:
        report = pd.DataFrame(columns=["game_date", "game_time", "matchup", "team", "player_name", "current_status", "reason"])
    except Exception as exc:
        print(f"Nu pot citi {path.name}: {exc}")
        cache[report_date] = None
        return None

    report.columns = [_normalize_csv_column(col) for col in report.columns]
    required = {"game_date", "matchup", "team", "player_name", "current_status"}
    if not required.issubset(report.columns):
        print(f"Ignor {path.name}: lipsesc coloanele {sorted(required - set(report.columns))}.")
        cache[report_date] = None
        return None

    # Official NBA injury CSVs currently use MM/DD/YYYY; fallback also accepts ISO dates.
    report["GAME_DATE_NORM"] = pd.to_datetime(report["game_date"], format="%m/%d/%Y", errors="coerce")
    remaining_dates = report["GAME_DATE_NORM"].isna() & report["game_date"].ne("")
    if remaining_dates.any():
        report.loc[remaining_dates, "GAME_DATE_NORM"] = pd.to_datetime(
            report.loc[remaining_dates, "game_date"], errors="coerce"
        )
    report["MATCHUP_KEY"] = report["matchup"].map(_normalize_matchup)
    report["TEAM_KEY"] = [
        _norm_team(team, _season_start_year(date) if pd.notna(date) else report_date.year)
        for team, date in zip(report["team"], report["GAME_DATE_NORM"])
    ]
    report["PLAYER_KEY"] = report["player_name"].map(_norm_player)
    report["STATUS_KEY"] = report["current_status"].astype(str).str.strip().str.upper()
    report["REASON_KEY"] = report["reason"].astype(str).str.strip().str.upper() if "reason" in report else ""

    cache[report_date] = report
    return report


def _summarize_team_report(
    team_rows: pd.DataFrame,
    game_date: pd.Timestamp,
    player_history: dict[str, tuple[list[pd.Timestamp], list[float], list[int]]] | None,
) -> dict[str, float]:
    """Return compact pre-game injury features for one team.

    OUT/QD counts are based on the exact game section of the D-1 report.
    Minutes are summed from each player's prior 10 appearances, strictly
    before game_date. A missing/unsubmitted report stays NaN, never zero.
    """
    result = {
        "INJ_OUT_N": np.nan,
        "INJ_QD_N": np.nan,
        "INJ_OUT_PREV_MIN_SUM": np.nan,
        "INJ_QD_PREV_MIN_SUM": np.nan,
        "INJ_TEAM_ROW_FOUND": float(not team_rows.empty),
        "INJ_TEAM_SUBMITTED": 0.0,
    }
    if team_rows.empty:
        return result

    actual = team_rows.copy()
    actual["PLAYER_KEY"] = actual["PLAYER_KEY"].fillna("")
    placeholder = (
        actual["REASON_KEY"].fillna("").str.contains("NOT YET SUBMITTED", na=False)
        | actual["PLAYER_KEY"].eq("")
        | actual["STATUS_KEY"].fillna("").eq("")
    )
    actual = actual[~placeholder].copy()
    if actual.empty:
        return result

    actual = actual.drop_duplicates(subset=["PLAYER_KEY"], keep="last")
    result["INJ_TEAM_SUBMITTED"] = 1.0
    out_rows = actual[actual["STATUS_KEY"].eq("OUT")]
    qd_rows = actual[actual["STATUS_KEY"].isin({"QUESTIONABLE", "DOUBTFUL"})]
    result["INJ_OUT_N"] = float(out_rows["PLAYER_KEY"].nunique())
    result["INJ_QD_N"] = float(qd_rows["PLAYER_KEY"].nunique())

    def prior_minutes(rows: pd.DataFrame) -> float:
        if rows.empty:
            return 0.0
        if player_history is None:
            return np.nan
        values = []
        for player_name in rows["player_name"].tolist():
            record = _prior_player_minutes(player_history, player_name, game_date)
            if record is not None:
                values.append(record[0])
        # Players without a prior NBA appearance (e.g. rookies) have no
        # historical minutes to add; name/history matches are audited separately.
        return float(sum(values))

    result["INJ_OUT_PREV_MIN_SUM"] = prior_minutes(out_rows)
    result["INJ_QD_PREV_MIN_SUM"] = prior_minutes(qd_rows)
    return result

def add_injury_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Attach exact D-1 reports efficiently, skipping dates without a report file.

    The previous implementation iterated through every NBA game since 1985 and
    repeatedly filtered the full team-game DataFrame. Injury reports only exist
    for a small recent subset of dates, so this version visits only games whose
    D-1 report file is actually present and maps results back in bulk.
    """
    player_history = load_player_history()
    report_cache: dict[pd.Timestamp, pd.DataFrame | None] = {}
    out = df.copy()

    # Default coverage is explicitly unknown/absent, not "zero injuries".
    for col in TEAM_INJURY_FEATURES:
        out[col] = np.nan
    for col in INJURY_TEAM_FLAGS:
        out[col] = 0.0
    out["INJ_REPORT_FILE_FOUND"] = 0.0
    out["INJ_GAME_FOUND"] = 0.0
    out["INJ_REPORT_AGE_DAYS"] = np.nan
    out["INJ_REPORT_DATE"] = ""

    # Build one compact row per match (rather than filtering the team rows for
    # every GAME_ID) and identify only report dates available on disk.
    identity = ["GAME_ID", "GAME_DATE", "SEASON", "TEAM_NAME", "TEAM_ABBREVIATION"]
    home = out.loc[out["HOME"].eq(1), identity].rename(columns={
        "TEAM_NAME": "H_TEAM_NAME", "TEAM_ABBREVIATION": "H_TEAM_ABBREVIATION"
    })
    away = out.loc[out["HOME"].eq(0), identity].drop(columns=["GAME_DATE", "SEASON"]).rename(columns={
        "TEAM_NAME": "A_TEAM_NAME", "TEAM_ABBREVIATION": "A_TEAM_ABBREVIATION"
    })
    games = home.merge(away, on="GAME_ID", how="inner", validate="one_to_one")
    games["GAME_DATE"] = pd.to_datetime(games["GAME_DATE"], errors="coerce").dt.normalize()
    games["REPORT_DATE"] = games["GAME_DATE"] - pd.Timedelta(days=1)
    games["MATCHUP_KEY"] = (
        games["A_TEAM_ABBREVIATION"].astype(str).str.strip().str.upper()
        + "@"
        + games["H_TEAM_ABBREVIATION"].astype(str).str.strip().str.upper()
    )

    available_report_dates: set[pd.Timestamp] = set()
    if INJ_DIR.exists():
        for path in INJ_DIR.glob("injury_*.csv"):
            try:
                value = pd.Timestamp(path.stem.removeprefix("injury_")).normalize()
                available_report_dates.add(value)
            except Exception:
                continue

    eligible_games = games[games["REPORT_DATE"].isin(available_report_dates)].copy()
    total_dates = int(eligible_games["REPORT_DATE"].nunique())
    print(
        f"Meciuri cu fisier D-1 disponibil: {len(eligible_games):,} / {len(games):,} "
        f"({total_dates:,} zile de raport).",
        flush=True,
    )

    game_feature_records: list[dict[str, Any]] = []
    for date_number, (report_date, date_games) in enumerate(
        eligible_games.groupby("REPORT_DATE", sort=True), start=1
    ):
        report = load_injury_report(pd.Timestamp(report_date), report_cache)
        if report is None:
            continue

        # Index a report once by its own game date + matchup. This avoids
        # re-filtering the entire report file separately for each game.
        report_groups: dict[tuple[pd.Timestamp, str], pd.DataFrame] = {}
        if not report.empty:
            report_groups = {
                (pd.Timestamp(game_date).normalize(), str(matchup)): group
                for (game_date, matchup), group in report.groupby(
                    ["GAME_DATE_NORM", "MATCHUP_KEY"], sort=False
                )
            }

        for game in date_games.itertuples(index=False):
            game_date = pd.Timestamp(game.GAME_DATE).normalize()
            matchup_key = str(game.MATCHUP_KEY)
            game_report = report_groups.get((game_date, matchup_key))
            game_found = game_report is not None and not game_report.empty

            home_key = _norm_team(game.H_TEAM_NAME, game.SEASON)
            away_key = _norm_team(game.A_TEAM_NAME, game.SEASON)
            if game_found:
                home_rows = game_report[game_report["TEAM_KEY"].eq(home_key)]
                away_rows = game_report[game_report["TEAM_KEY"].eq(away_key)]
            else:
                home_rows = pd.DataFrame()
                away_rows = pd.DataFrame()

            home_summary = _summarize_team_report(home_rows, game_date, player_history)
            away_summary = _summarize_team_report(away_rows, game_date, player_history)

            record: dict[str, Any] = {
                "GAME_ID": str(game.GAME_ID),
                "INJ_REPORT_FILE_FOUND": 1.0,
                "INJ_GAME_FOUND": float(game_found),
                "INJ_REPORT_AGE_DAYS": float((game_date - pd.Timestamp(report_date)).days),
                "INJ_REPORT_DATE": pd.Timestamp(report_date).strftime("%Y-%m-%d"),
            }
            record.update({f"H_{key}": value for key, value in home_summary.items()})
            record.update({f"A_{key}": value for key, value in away_summary.items()})
            record.update({
                "REPORT_FILE_FOUND": 1,
                "EXACT_GAME_FOUND": int(game_found),
                "HOME_TEAM_ROW_FOUND": int(home_summary["INJ_TEAM_ROW_FOUND"]),
                "AWAY_TEAM_ROW_FOUND": int(away_summary["INJ_TEAM_ROW_FOUND"]),
                "HOME_TEAM_SUBMITTED": int(home_summary["INJ_TEAM_SUBMITTED"]),
                "AWAY_TEAM_SUBMITTED": int(away_summary["INJ_TEAM_SUBMITTED"]),
                "BOTH_TEAMS_SUBMITTED": int(
                    home_summary["INJ_TEAM_SUBMITTED"] == 1
                    and away_summary["INJ_TEAM_SUBMITTED"] == 1
                ),
                "AUDIT_GAME_DATE": game_date.strftime("%Y-%m-%d"),
                "AUDIT_REPORT_DATE": pd.Timestamp(report_date).strftime("%Y-%m-%d"),
                "AUDIT_MATCHUP": matchup_key,
            })
            game_feature_records.append(record)

        if date_number == 1 or date_number % 50 == 0 or date_number == total_dates:
            print(
                f"Rapoarte D-1 procesate: {date_number:,}/{total_dates:,} zile; "
                f"{len(game_feature_records):,} meciuri evaluate.",
                flush=True,
            )

    if game_feature_records:
        game_features = pd.DataFrame(game_feature_records).set_index("GAME_ID")
        game_features.index = game_features.index.astype(str)
        if game_features.index.has_duplicates:
            raise AssertionError("Un GAME_ID a fost procesat de mai multe ori in rapoartele D-1.")

        game_ids = out["GAME_ID"].astype(str)
        home_mask = out["HOME"].eq(1)
        away_mask = out["HOME"].eq(0)
        for col in TEAM_INJURY_FEATURES:
            h_col, a_col = f"H_{col}", f"A_{col}"
            if h_col in game_features:
                h_ids = game_ids.loc[home_mask]
                a_ids = game_ids.loc[away_mask]
                h_mapped = h_ids.map(game_features[h_col])
                a_mapped = a_ids.map(game_features[a_col])
                out.loc[home_mask, col] = h_mapped.where(h_ids.isin(game_features.index), out.loc[home_mask, col])
                out.loc[away_mask, col] = a_mapped.where(a_ids.isin(game_features.index), out.loc[away_mask, col])
        for col in ["INJ_REPORT_FILE_FOUND", "INJ_GAME_FOUND", "INJ_REPORT_AGE_DAYS", "INJ_REPORT_DATE"]:
            out[col] = game_ids.map(game_features[col]).where(
                game_ids.isin(game_features.index), out[col]
            )

        audit_columns = [
            "GAME_ID", "REPORT_FILE_FOUND", "EXACT_GAME_FOUND", "HOME_TEAM_ROW_FOUND",
            "AWAY_TEAM_ROW_FOUND", "HOME_TEAM_SUBMITTED", "AWAY_TEAM_SUBMITTED",
            "BOTH_TEAMS_SUBMITTED", "AUDIT_GAME_DATE", "AUDIT_REPORT_DATE", "AUDIT_MATCHUP",
        ]
        audit_found = game_features.reset_index()[audit_columns].rename(columns={
            "AUDIT_GAME_DATE": "GAME_DATE",
            "AUDIT_REPORT_DATE": "REPORT_DATE",
            "AUDIT_MATCHUP": "MATCHUP",
        })
    else:
        audit_found = pd.DataFrame(columns=[
            "GAME_ID", "REPORT_FILE_FOUND", "EXACT_GAME_FOUND", "HOME_TEAM_ROW_FOUND",
            "AWAY_TEAM_ROW_FOUND", "HOME_TEAM_SUBMITTED", "AWAY_TEAM_SUBMITTED",
            "BOTH_TEAMS_SUBMITTED", "GAME_DATE", "REPORT_DATE", "MATCHUP",
        ])

    audit = games[["GAME_ID", "GAME_DATE", "REPORT_DATE", "MATCHUP_KEY"]].rename(
        columns={"MATCHUP_KEY": "MATCHUP"}
    ).copy()
    if not audit_found.empty:
        audit_metrics = audit_found.drop(columns=["GAME_DATE", "REPORT_DATE", "MATCHUP"])
        audit = audit.merge(audit_metrics, on="GAME_ID", how="left", validate="one_to_one")
    for col in [
        "REPORT_FILE_FOUND", "EXACT_GAME_FOUND", "HOME_TEAM_ROW_FOUND", "AWAY_TEAM_ROW_FOUND",
        "HOME_TEAM_SUBMITTED", "AWAY_TEAM_SUBMITTED", "BOTH_TEAMS_SUBMITTED",
    ]:
        if col not in audit:
            audit[col] = 0
        audit[col] = audit[col].fillna(0).astype(int)
    audit["GAME_DATE"] = pd.to_datetime(audit["GAME_DATE"], errors="coerce").dt.strftime("%Y-%m-%d")
    audit["REPORT_DATE"] = pd.to_datetime(audit["REPORT_DATE"], errors="coerce").dt.strftime("%Y-%m-%d")
    audit = audit[[
        "GAME_ID", "GAME_DATE", "REPORT_DATE", "MATCHUP", "REPORT_FILE_FOUND", "EXACT_GAME_FOUND",
        "HOME_TEAM_ROW_FOUND", "AWAY_TEAM_ROW_FOUND", "HOME_TEAM_SUBMITTED",
        "AWAY_TEAM_SUBMITTED", "BOTH_TEAMS_SUBMITTED",
    ]]

    if len(audit):
        print(
            f"Rapoarte D-1 gasite: {audit['REPORT_FILE_FOUND'].sum():,.0f} / "
            f"{len(audit):,} meciuri"
        )
        print(f"Matchup exact gasit in raportul D-1: {audit['EXACT_GAME_FOUND'].mean():.1%}")
        print(f"Ambele echipe au trimis raportul: {audit['BOTH_TEAMS_SUBMITTED'].mean():.1%}")
    else:
        print("Fara meciuri pentru audit injury.")
    return out, audit


# ---------------------------------------------------------------------------
# Convert team rows to one row per game, target and chronological split
# ---------------------------------------------------------------------------
def to_match_rows(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    feature_cols = [
        col for col in df.columns
        if col.startswith(FEATURE_PREFIXES)
        or col in FEATURE_EXTRA
        or col in TEAM_INJURY_FEATURES
    ]
    feature_cols = list(dict.fromkeys(feature_cols))
    identity = ["GAME_ID", "TEAM_ID", "TEAM_ABBREVIATION", "TEAM_NAME"]
    keep = identity + feature_cols
    home = df[df["HOME"] == 1][keep + ["GAME_DATE", "SEASON", "PTS", *GAME_INJURY_METADATA[:-1]]].copy()
    away = df[df["HOME"] == 0][keep + ["PTS"]].copy()

    home_rename = {col: f"H_{col}" for col in keep if col != "GAME_ID"}
    away_rename = {col: f"A_{col}" for col in keep if col != "GAME_ID"}
    home_rename["PTS"] = "H_PTS"
    away_rename["PTS"] = "A_PTS"
    home = home.rename(columns=home_rename)
    away = away.rename(columns=away_rename)

    matches = home.merge(away, on="GAME_ID", how="inner", validate="one_to_one")
    matches["HOME_WIN"] = (matches["H_PTS"] > matches["A_PTS"]).astype(int)
    matches["MARGIN"] = matches["H_PTS"] - matches["A_PTS"]
    matches = matches.drop(columns=["H_PTS", "A_PTS"])

    # Game-level report metadata is not a home-minus-away difference.
    matches["INJ_BOTH_TEAMS_SUBMITTED"] = (
        matches["H_INJ_TEAM_SUBMITTED"].eq(1) & matches["A_INJ_TEAM_SUBMITTED"].eq(1)
    ).astype(int)

    diff_cols: dict[str, pd.Series] = {}
    injury_base_names = {"INJ_OUT_N", "INJ_QD_N", "INJ_OUT_PREV_MIN_SUM", "INJ_QD_PREV_MIN_SUM"}
    for col in feature_cols:
        home_col, away_col = f"H_{col}", f"A_{col}"
        if col in {"INJ_TEAM_ROW_FOUND", "INJ_TEAM_SUBMITTED"}:
            continue  # these are coverage flags, not team-strength differences
        if home_col in matches and away_col in matches:
            if pd.api.types.is_numeric_dtype(matches[home_col]) and pd.api.types.is_numeric_dtype(matches[away_col]):
                diff = matches[home_col] - matches[away_col]
                # A numerical D_INJ_* is meaningful only if BOTH teams submitted
                # an actual report. Otherwise retain NaN (not 0) and let the
                # explicit submission flags describe coverage.
                if col in injury_base_names:
                    both = matches["H_INJ_TEAM_SUBMITTED"].eq(1) & matches["A_INJ_TEAM_SUBMITTED"].eq(1)
                    diff = diff.where(both)
                diff_cols[f"D_{col}"] = diff
    if diff_cols:
        matches = pd.concat([matches, pd.DataFrame(diff_cols, index=matches.index)], axis=1)

    seasons = sorted(matches["SEASON"].dropna().astype(str).unique())
    if len(seasons) < N_TEST_SEASONS + N_VAL_SEASONS + 1:
        raise SystemExit("Prea putine sezoane pentru split train/validation/test.")
    test_seasons = set(seasons[-N_TEST_SEASONS:])
    val_seasons = set(seasons[-(N_TEST_SEASONS + N_VAL_SEASONS):-N_TEST_SEASONS])
    matches["SPLIT"] = "train"
    matches.loc[matches["SEASON"].isin(val_seasons), "SPLIT"] = "val"
    matches.loc[matches["SEASON"].isin(test_seasons), "SPLIT"] = "test"

    required_history = [col for col in ["H_R5_NET_RTG", "A_R5_NET_RTG", "H_R10_NET_RTG", "A_R10_NET_RTG"] if col in matches]
    before_history = len(matches)
    if required_history:
        matches = matches.dropna(subset=required_history).copy()
    removed_history = before_history - len(matches)
    print(f"Meciuri eliminate fara istoric minim R5/R10: {removed_history:,}")

    print(f"Sezoane train: {seasons[:-(N_TEST_SEASONS + N_VAL_SEASONS)]}")
    print(f"Sezon validation: {sorted(val_seasons)}")
    print(f"Sezon test: {sorted(test_seasons)}")
    return matches.sort_values(["GAME_DATE", "GAME_ID"]).reset_index(drop=True), pd.DataFrame({"METRIC": ["games_before_history_filter", "games_removed_for_history", "games_after_history_filter"], "VALUE": [before_history, removed_history, len(matches)]})


# ---------------------------------------------------------------------------
# Diagnostics and output
# ---------------------------------------------------------------------------
def save_quality_reports(team_df: pd.DataFrame, matches: pd.DataFrame, injury_audit: pd.DataFrame) -> None:
    QUALITY_DIR.mkdir(parents=True, exist_ok=True)

    # Team-row feature quality by season; this makes any unexpected missingness visible.
    rows = []
    for season, group in team_df.groupby("SEASON", sort=True):
        item: dict[str, Any] = {
            "SEASON": season,
            "TEAM_GAME_ROWS": len(group),
            "GAMES": group["GAME_ID"].nunique(),
        }
        for col in RAW_REQUIRED_STATS:
            item[f"MISSING_{col}_N"] = int(group[col].isna().sum())
        rows.append(item)
    pd.DataFrame(rows).to_csv(QUALITY_DIR / "quality_by_season.csv", index=False)

    # Injury coverage by season is evaluated at game level, not team-row level.
    if not injury_audit.empty:
        audit = injury_audit.copy()
        season_map = team_df.groupby("GAME_ID")["SEASON"].first()
        audit["SEASON"] = audit["GAME_ID"].map(season_map)
        audit = audit.dropna(subset=["SEASON"])
        by_season = audit.groupby("SEASON", sort=True).agg(
            GAMES=("GAME_ID", "count"),
            D1_REPORT_FILE_GAMES=("REPORT_FILE_FOUND", "sum"),
            EXACT_MATCHUP_GAMES=("EXACT_GAME_FOUND", "sum"),
            BOTH_TEAMS_SUBMITTED_GAMES=("BOTH_TEAMS_SUBMITTED", "sum"),
        ).reset_index()
        by_season["REPORT_FILE_COVERAGE"] = by_season["D1_REPORT_FILE_GAMES"] / by_season["GAMES"]
        by_season["EXACT_MATCHUP_COVERAGE"] = by_season["EXACT_MATCHUP_GAMES"] / by_season["GAMES"]
        by_season["BOTH_TEAMS_SUBMITTED_COVERAGE"] = by_season["BOTH_TEAMS_SUBMITTED_GAMES"] / by_season["GAMES"]
        by_season.to_csv(QUALITY_DIR / "injury_coverage_by_season.csv", index=False)
        injury_audit.to_csv(QUALITY_DIR / "injury_game_audit.csv", index=False)

    # Final feature null audit.
    metadata = {
        "GAME_ID", "GAME_DATE", "SEASON", "SPLIT", "HOME_WIN", "MARGIN",
        "H_TEAM_ID", "A_TEAM_ID", "H_TEAM_ABBREVIATION", "A_TEAM_ABBREVIATION",
        "H_TEAM_NAME", "A_TEAM_NAME", *GAME_INJURY_METADATA,
    }
    features = [col for col in matches.columns if col not in metadata]
    nulls = pd.DataFrame({
        "FEATURE": features,
        "NULL_N": [int(matches[col].isna().sum()) for col in features],
        "NULL_RATE": [float(matches[col].isna().mean()) for col in features],
    }).sort_values("NULL_RATE", ascending=False)
    nulls.to_csv(QUALITY_DIR / "feature_missingness.csv", index=False)


def main() -> None:
    print("\n=== NBA MATCH DATASET BUILDER ===")
    print(f"Perioada: sezonul {MIN_SEASON_START_YEAR}-{str((MIN_SEASON_START_YEAR + 1) % 100).zfill(2)} pana la ultimul sezon disponibil")

    df = load_raw()
    print(f"Game logs dupa cutoff: {len(df):,} randuri / {df['GAME_ID'].nunique():,} GAME_ID-uri")
    df = clean_games(df)
    df = add_game_stats(df)
    df = add_prev_season_ratings(df)
    df = add_elo(df)
    df = add_prior_features(df)
    df, injury_audit = add_injury_features(df)
    matches, history_audit = to_match_rows(df)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    matches.to_csv(OUT_PATH, index=False)
    save_quality_reports(df, matches, injury_audit)

    print(f"\nDataset salvat: {OUT_PATH}")
    print(f"Dimensiune: {matches.shape[0]:,} meciuri x {matches.shape[1]} coloane")
    print("Splituri:")
    print(matches["SPLIT"].value_counts().reindex(["train", "val", "test"]).fillna(0).astype(int).to_string())
    print(f"Rata victoriilor gazdelor: {matches['HOME_WIN'].mean():.3f}")
    print(f"Meciuri cu raport D-1 si matchup exact: {matches['INJ_GAME_FOUND'].fillna(0).mean():.1%}")
    print(f"Meciuri cu ambele echipe raportoare: {matches['INJ_BOTH_TEAMS_SUBMITTED'].fillna(0).mean():.1%}")
    print(f"\nRapoarte de calitate: {QUALITY_DIR}")
    print("Verifica injury_coverage_by_season.csv si feature_missingness.csv inainte de modelare.")


if __name__ == "__main__":
    main()
