from __future__ import annotations

import math
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy.stats import poisson as scipy_poisson
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import confusion_matrix, log_loss
from sklearn.model_selection import train_test_split

RANDOM_STATE = 42
TODAY = pd.Timestamp.today().normalize()

HALF_LIFE_DAYS = 730
DECAY_LAMBDA = math.log(2) / HALF_LIFE_DAYS

FORM_SPAN = 5
MAX_GOALS = 10
K_NEIGHBORS_FALLBACK = 5
DIXON_COLES_RHO = -0.10

QUALIFY_DIRECT = 2
N_BEST_THIRDS = 8
N_SIMULATIONS = 10_000

TOURNAMENT_BUCKETS = {
    "world_cup": 4.0,
    "continental_cup": 2.5,
    "qualifier": 2.0,
    "friendly_other": 1.0,
}

DEFAULT_PATHS = {
    "results": "results.csv",
    "ranking": "fifa_ranking.csv",
    "groups": "world_cup_groups.csv",
}

FEATURES = [
    "rank_diff",
    "points_diff",
    "home_rank",
    "away_rank",
    "home_points",
    "away_points",
    "home_form_gf",
    "home_form_ga",
    "away_form_gf",
    "away_form_ga",
    "form_attack_diff",
    "form_defense_diff",
    "neutral_int",
]

NAME_MAP = {
    "USA": "United States",
    "Korea Republic": "South Korea",
    "Korea DPR": "North Korea",
    "IR Iran": "Iran",
    "Côte d'Ivoire": "Ivory Coast",
    "Cote d'Ivoire": "Ivory Coast",
    "China PR": "China",
    "Czechia": "Czech Republic",
    "Cabo Verde": "Cape Verde",
    "Türkiye": "Turkey",
    "Curaçao": "Curacao",
    "Kyrgyz Republic": "Kyrgyzstan",
    "St. Kitts and Nevis": "Saint Kitts and Nevis",
    "St. Lucia": "Saint Lucia",
    "St. Vincent and the Grenadines": "Saint Vincent and the Grenadines",
    "Brunei Darussalam": "Brunei",
    "Cape Verde Islands": "Cape Verde",
    "The Gambia": "Gambia",
    "Congo DR": "DR Congo",
}


def normalize_name(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip().replace(NAME_MAP)


REQUIRED_COLUMNS = {
    "results": ["date", "home_team", "away_team", "home_score", "away_score",
                "tournament", "neutral"],
    "ranking": ["rank_date", "country_full", "points", "rank"],
    "groups": ["group", "team"],
}


def _read_csv(source, parse_dates=None) -> pd.DataFrame:
    return pd.read_csv(source, parse_dates=parse_dates)


def _validate(df: pd.DataFrame, kind: str) -> None:
    missing = [c for c in REQUIRED_COLUMNS[kind] if c not in df.columns]
    if missing:
        raise ValueError(
            f"El archivo de '{kind}' no contiene las columnas requeridas: {missing}. "
            f"Columnas encontradas: {list(df.columns)}"
        )


def load_raw(results_src, ranking_src, groups_src):
    results = _read_csv(results_src, parse_dates=["date"])
    ranking = _read_csv(ranking_src, parse_dates=["rank_date"])
    groups = _read_csv(groups_src)

    for df, kind in [(results, "results"), (ranking, "ranking"), (groups, "groups")]:
        _validate(df, kind)

    results = results.copy()
    results["date"] = pd.to_datetime(results["date"], errors="coerce")
    results = results.dropna(subset=["date", "home_score", "away_score"])
    results["home_team"] = normalize_name(results["home_team"])
    results["away_team"] = normalize_name(results["away_team"])
    results["neutral_int"] = (
        results["neutral"].astype(str).str.strip().str.lower()
        .isin(["true", "1", "yes", "t"]).astype(int)
    )

    ranking = ranking.copy()
    ranking["rank_date"] = pd.to_datetime(ranking["rank_date"], dayfirst=True, errors="coerce")
    ranking = ranking.dropna(subset=["rank_date"])
    ranking["country_full"] = normalize_name(ranking["country_full"])

    groups = groups.copy()
    groups["team"] = normalize_name(groups["team"])
    groups["group"] = groups["group"].astype(str).str.strip()

    return results, ranking, groups


def attach_rankings(results: pd.DataFrame, ranking: pd.DataFrame) -> pd.DataFrame:
    rank_cols = ranking[["rank_date", "country_full", "rank", "points"]].sort_values("rank_date")
    res = results.sort_values("date").reset_index(drop=True)

    def _merge_side(frame, team_col, prefix):
        right = rank_cols.rename(
            columns={"country_full": team_col,
                     "rank": f"{prefix}_rank",
                     "points": f"{prefix}_points"}
        )
        merged = pd.merge_asof(
            frame.sort_values("date"),
            right,
            left_on="date",
            right_on="rank_date",
            by=team_col,
            direction="nearest",
        )
        return merged.drop(columns=["rank_date"])

    res = _merge_side(res, "home_team", "home")
    res = _merge_side(res, "away_team", "away")
    return res


def compute_form(results: pd.DataFrame):
    res = results.reset_index(drop=True).copy()
    res["match_id"] = np.arange(len(res))

    home = res[["match_id", "date", "home_team", "home_score", "away_score"]].rename(
        columns={"home_team": "team", "home_score": "gf", "away_score": "ga"})
    home["side"] = "home"
    away = res[["match_id", "date", "away_team", "away_score", "home_score"]].rename(
        columns={"away_team": "team", "away_score": "gf", "home_score": "ga"})
    away["side"] = "away"

    long = pd.concat([home, away], ignore_index=True).sort_values(["team", "date"])

    long["form_gf"] = (
        long.groupby("team")["gf"]
        .transform(lambda s: s.shift(1).ewm(span=FORM_SPAN, min_periods=1).mean())
    )
    long["form_ga"] = (
        long.groupby("team")["ga"]
        .transform(lambda s: s.shift(1).ewm(span=FORM_SPAN, min_periods=1).mean())
    )
    long["cur_gf"] = (
        long.groupby("team")["gf"]
        .transform(lambda s: s.shift(1).ewm(span=FORM_SPAN, min_periods=1).mean())
    )
    long["cur_ga"] = (
        long.groupby("team")["ga"]
        .transform(lambda s: s.shift(1).ewm(span=FORM_SPAN, min_periods=1).mean())
    )

    form_home = long[long.side == "home"][["match_id", "form_gf", "form_ga"]].rename(
        columns={"form_gf": "home_form_gf", "form_ga": "home_form_ga"})
    form_away = long[long.side == "away"][["match_id", "form_gf", "form_ga"]].rename(
        columns={"form_gf": "away_form_gf", "form_ga": "away_form_ga"})

    res = res.merge(form_home, on="match_id").merge(form_away, on="match_id")

    current_form = (
        long.sort_values("date").groupby("team").tail(1)[["team", "cur_gf", "cur_ga"]]
        .set_index("team")
    )
    return res, current_form


def map_tournament_weight(name: str) -> float:
    n = str(name).lower()
    if "qualifi" in n or "qualifying" in n:
        return TOURNAMENT_BUCKETS["qualifier"]
    if "fifa world cup" in n:
        return TOURNAMENT_BUCKETS["world_cup"]
    continental = ("copa américa", "copa america", "uefa euro", "european championship",
                   "african cup of nations", "afc asian cup", "gold cup", "concacaf",
                   "copa rey", "nations cup", "confederations cup")
    if any(k in n for k in continental):
        return TOURNAMENT_BUCKETS["continental_cup"]
    return TOURNAMENT_BUCKETS["friendly_other"]


def build_training_frame(results: pd.DataFrame, ranking: pd.DataFrame):
    df = attach_rankings(results, ranking)
    df, current_form = compute_form(df)

    df = df.dropna(subset=["home_rank", "away_rank", "home_points", "away_points"]).copy()

    df["days_ago"] = pd.to_numeric((TODAY - df["date"]).dt.days, errors="coerce").clip(lower=0).fillna(0)
    df["time_decay"] = np.exp(-DECAY_LAMBDA * df["days_ago"].values.astype(float))
    df["tourn_weight"] = df["tournament"].astype(str).map(map_tournament_weight).astype(float)
    df["sample_weight"] = df["tourn_weight"].values.astype(float) * df["time_decay"].astype(float)

    for col in ["home_form_gf", "home_form_ga", "away_form_gf", "away_form_ga"]:
        df[col] = df[col].fillna(df[col].mean())

    df["rank_diff"] = df["home_rank"] - df["away_rank"]
    df["points_diff"] = df["home_points"] - df["away_points"]
    df["form_attack_diff"] = df["home_form_gf"] - df["away_form_gf"]
    df["form_defense_diff"] = df["home_form_ga"] - df["away_form_ga"]

    df["target"] = np.select(
        [df["home_score"] > df["away_score"], df["home_score"] == df["away_score"]],
        [0, 1],
        default=2,
    )
    return df, current_form


def _make_base_classifier():
    try:
        from xgboost import XGBClassifier
        base = XGBClassifier(
            objective="multi:softprob",
            num_class=3,
            n_estimators=350,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            eval_metric="mlogloss",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        clf = CalibratedClassifierCV(base, method="isotonic", cv=3)
        return clf, "XGBoost+Isotonic"
    except Exception:
        from sklearn.ensemble import RandomForestClassifier
        base = RandomForestClassifier(
            n_estimators=400, max_depth=None, random_state=RANDOM_STATE,
            n_jobs=-1, class_weight="balanced",
        )
        clf = CalibratedClassifierCV(base, method="sigmoid", cv=3)
        return clf, "RandomForest+Sigmoid"


def _make_regressor():
    try:
        from xgboost import XGBRegressor
        return XGBRegressor(
            objective="count:poisson", n_estimators=300, max_depth=4,
            learning_rate=0.05, subsample=0.9, colsample_bytree=0.9,
            random_state=RANDOM_STATE, n_jobs=-1,
        )
    except Exception:
        from sklearn.ensemble import RandomForestRegressor
        return RandomForestRegressor(
            n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1)


def aligned_proba(clf, X) -> np.ndarray:
    p = clf.predict_proba(X)
    classes = clf.classes_
    out = np.zeros((p.shape[0], 3))
    for i, c in enumerate(classes):
        out[:, int(c)] = p[:, i]
    row_sums = out.sum(axis=1, keepdims=True)
    out = np.divide(out, row_sums, out=np.full_like(out, 1 / 3), where=row_sums > 0)
    return out


def train_models(train_df: pd.DataFrame) -> dict:
    X = train_df[FEATURES]
    y = train_df["target"]
    w = train_df["sample_weight"]

    X_tr, X_te, y_tr, y_te, w_tr, w_te = train_test_split(
        X, y, w, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    clf, clf_name = _make_base_classifier()
    clf.fit(X_tr, y_tr, sample_weight=w_tr)

    proba_te = aligned_proba(clf, X_te)

    metrics = {
        "model_name": clf_name,
        "log_loss": log_loss(y_te, proba_te, labels=[0, 1, 2], sample_weight=w_te),
        "confusion_matrix": confusion_matrix(y_te, np.argmax(proba_te, axis=1), labels=[0, 1, 2]),
        "n_train": len(X_tr),
        "n_test": len(X_te),
    }

    reg_home = _make_regressor()
    reg_away = _make_regressor()
    reg_home.fit(X_tr, train_df.loc[X_tr.index, "home_score"], sample_weight=w_tr)
    reg_away.fit(X_tr, train_df.loc[X_tr.index, "away_score"], sample_weight=w_tr)

    return {"clf": clf, "reg_home": reg_home, "reg_away": reg_away, "metrics": metrics}


def build_team_profiles(ranking: pd.DataFrame, current_form: pd.DataFrame, teams) -> dict:
    latest_rank = (
        ranking.sort_values("rank_date").groupby("country_full").tail(1)
        .set_index("country_full")[["rank", "points"]]
    )

    worst_rank = float(latest_rank["rank"].max()) + 1 if len(latest_rank) else 211.0
    min_points = float(latest_rank["points"].min()) if len(latest_rank) else 0.0

    teams_with_form = current_form.index.tolist()
    form_ranks = latest_rank.loc[
        [t for t in teams_with_form if t in latest_rank.index], "rank"
    ].dropna()

    profiles = {}
    for team in teams:
        fallback = False
        if team in latest_rank.index:
            rk = float(latest_rank.loc[team, "rank"])
            pts = float(latest_rank.loc[team, "points"])
        else:
            rk, pts, fallback = worst_rank, min_points, True

        if team in current_form.index:
            gf = float(current_form.loc[team, "cur_gf"])
            ga = float(current_form.loc[team, "cur_ga"])
        else:
            fallback = True
            if len(form_ranks) > 0:
                dists = (form_ranks - rk).abs().sort_values()
                neighbors = dists.head(K_NEIGHBORS_FALLBACK).index.tolist()
                gf = float(current_form.loc[
                    [n for n in neighbors if n in current_form.index], "cur_gf"
                ].mean())
                ga = float(current_form.loc[
                    [n for n in neighbors if n in current_form.index], "cur_ga"
                ].mean())
                if np.isnan(gf):
                    gf = float(current_form["cur_gf"].mean()) if len(current_form) else 1.0
                if np.isnan(ga):
                    ga = float(current_form["cur_ga"].mean()) if len(current_form) else 1.0
            else:
                gf = float(current_form["cur_gf"].mean()) if len(current_form) else 1.0
                ga = float(current_form["cur_ga"].mean()) if len(current_form) else 1.0

        profiles[team] = {"rank": rk, "points": pts, "form_gf": gf,
                          "form_ga": ga, "fallback": fallback}
    return profiles


def _dixon_coles_tau(i: np.ndarray, j: np.ndarray,
                     xg_home: float, xg_away: float,
                     rho: float) -> np.ndarray:
    tau = np.ones_like(i, dtype=np.float64)
    mask_00 = (i == 0) & (j == 0)
    mask_10 = (i == 1) & (j == 0)
    mask_01 = (i == 0) & (j == 1)
    mask_11 = (i == 1) & (j == 1)
    tau[mask_00] = 1.0 - xg_home * xg_away * rho
    tau[mask_10] = 1.0 + xg_away * rho
    tau[mask_01] = 1.0 + xg_home * rho
    tau[mask_11] = 1.0 - rho
    return tau


def _poisson_match_probs_dc(xg_home: float, xg_away: float,
                             max_goals: int = MAX_GOALS,
                             rho: float = DIXON_COLES_RHO) -> tuple[float, float, float]:
    goals = np.arange(0, max_goals + 1)
    pmf_h = scipy_poisson.pmf(goals, xg_home)
    pmf_a = scipy_poisson.pmf(goals, xg_away)

    joint = np.outer(pmf_h, pmf_a)

    ii, jj = np.meshgrid(goals, goals, indexing="ij")
    tau_matrix = _dixon_coles_tau(ii, jj, xg_home, xg_away, rho)
    joint = joint * tau_matrix

    joint = np.maximum(joint, 0.0)

    total = joint.sum()
    if total < 1e-10:
        return 1 / 3, 1 / 3, 1 / 3
    joint = joint / total

    p_home = float(np.tril(joint, k=-1).sum())
    p_draw = float(np.trace(joint))
    p_away = float(np.triu(joint, k=1).sum())

    return p_home, p_draw, p_away


def _match_row(home_p: dict, away_p: dict) -> pd.DataFrame:
    row = {
        "rank_diff": home_p["rank"] - away_p["rank"],
        "points_diff": home_p["points"] - away_p["points"],
        "home_rank": home_p["rank"], "away_rank": away_p["rank"],
        "home_points": home_p["points"], "away_points": away_p["points"],
        "home_form_gf": home_p["form_gf"], "home_form_ga": home_p["form_ga"],
        "away_form_gf": away_p["form_gf"], "away_form_ga": away_p["form_ga"],
        "form_attack_diff": home_p["form_gf"] - away_p["form_gf"],
        "form_defense_diff": home_p["form_ga"] - away_p["form_ga"],
        "neutral_int": 1,
    }
    return pd.DataFrame([row], columns=FEATURES)


def build_matchup_cache(models: dict, profiles: dict, teams: list,
                        rho: float = DIXON_COLES_RHO) -> dict:
    teams = list(teams)
    n = len(teams)
    if n == 0:
        return {}

    rows = []
    index_pairs = []
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            rows.append(_match_row(profiles[teams[i]], profiles[teams[j]]))
            index_pairs.append((teams[i], teams[j]))

    X = pd.concat(rows, ignore_index=True)

    xg_home_arr = np.maximum(0.05, models["reg_home"].predict(X))
    xg_away_arr = np.maximum(0.05, models["reg_away"].predict(X))

    raw = {}
    for k, (a, b) in enumerate(index_pairs):
        raw[(a, b)] = (float(xg_home_arr[k]), float(xg_away_arr[k]))

    cache = {}
    for i in range(n):
        for j in range(i + 1, n):
            a, b = teams[i], teams[j]
            xg1_h, xg1_a = raw[(a, b)]
            xg2_h, xg2_a = raw[(b, a)]

            xg_a = (xg1_h + xg2_a) / 2
            xg_b = (xg1_a + xg2_h) / 2

            p_a, p_draw, p_b = _poisson_match_probs_dc(xg_a, xg_b, rho=rho)

            cache[(a, b)] = (p_a, p_draw, p_b, xg_a, xg_b)
            cache[(b, a)] = (p_b, p_draw, p_a, xg_b, xg_a)

    return cache


def predict_match(cache: dict, team_a: str, team_b: str):
    return cache[(team_a, team_b)]


def simulate_knockout_match(team_a: str, team_b: str, cache: dict,
                            rng: np.random.Generator) -> str:
    _, _, _, xg_a, xg_b = predict_match(cache, team_a, team_b)
    ga = rng.poisson(xg_a)
    gb = rng.poisson(xg_b)

    if ga > gb:
        return team_a
    elif gb > ga:
        return team_b
    else:
        p_a_penalty = xg_a / (xg_a + xg_b)
        p_a_penalty = float(np.clip(p_a_penalty, 0.1, 0.9))
        return team_a if rng.random() < p_a_penalty else team_b


def predict_knockout_match_deterministic(team_a: str, team_b: str,
                                         cache: dict, profiles: dict) -> str:
    p_a, p_draw, p_b, xg_a, xg_b = predict_match(cache, team_a, team_b)
    p_a_adj = p_a + p_draw / 2
    p_b_adj = p_b + p_draw / 2
    if abs(p_a_adj - p_b_adj) < 1e-6:
        if profiles[team_a]["rank"] <= profiles[team_b]["rank"]:
            return team_a
        return team_b
    return team_a if p_a_adj >= p_b_adj else team_b


def project_group_table(group_teams, cache, profiles) -> pd.DataFrame:
    stats = {t: {"Pts": 0.0, "GF": 0.0, "GA": 0.0, "Rank": profiles[t]["rank"]}
             for t in group_teams}

    for a, b in combinations(group_teams, 2):
        p_a, p_draw, p_b, xg_a, xg_b = predict_match(cache, a, b)
        stats[a]["Pts"] += 3 * p_a + 1 * p_draw
        stats[b]["Pts"] += 3 * p_b + 1 * p_draw
        stats[a]["GF"] += xg_a
        stats[a]["GA"] += xg_b
        stats[b]["GF"] += xg_b
        stats[b]["GA"] += xg_a

    table = pd.DataFrame([
        {"Equipo": t, "Pts": round(s["Pts"], 1), "GF": round(s["GF"], 1),
         "GC": round(s["GA"], 1), "DG": round(s["GF"] - s["GA"], 1),
         "Ranking FIFA": int(s["Rank"])}
        for t, s in stats.items()
    ])
    table = table.sort_values(
        ["Pts", "DG", "GF", "Ranking FIFA"],
        ascending=[False, False, False, True],
    ).reset_index(drop=True)
    table.insert(0, "Pos", table.index + 1)
    return table


def _rank_score(pts, gd, gf, rank, rng_noise):
    return (pts * 1e9
            + (gd + 200) * 1e6
            + gf * 1e3
            + (300.0 - np.clip(rank, 0, 300))
            + rng_noise * 1e-6)


def build_playoff_bracket(qualifiers: list[dict]) -> list[tuple[dict, dict]]:
    sorted_q = sorted(
        qualifiers,
        key=lambda x: (-x["pts"], -x["gd"], -x["gf"], x["rank"])
    )
    for i, q in enumerate(sorted_q):
        q["seed"] = i + 1

    matchups = []
    for i in range(16):
        high = sorted_q[i]
        low = sorted_q[31 - i]
        matchups.append((high, low))
    return matchups


def simulate_group_stage(groups: dict, cache: dict, profiles: dict,
                         rng: np.random.Generator, n_direct: int,
                         n_best_thirds: int):
    all_qualifiers = []
    third_place_candidates = []

    for g, teams in groups.items():
        T = len(teams)
        pts_arr = np.zeros(T)
        gf_arr = np.zeros(T)
        ga_arr = np.zeros(T)

        for ia, team_a in enumerate(teams):
            for ib, team_b in enumerate(teams):
                if ia >= ib:
                    continue
                _, _, _, xg_a, xg_b = predict_match(cache, team_a, team_b)
                ga_s = rng.poisson(xg_a)
                gb_s = rng.poisson(xg_b)
                gf_arr[ia] += ga_s
                ga_arr[ia] += gb_s
                gf_arr[ib] += gb_s
                ga_arr[ib] += ga_s
                if ga_s > gb_s:
                    pts_arr[ia] += 3
                elif ga_s == gb_s:
                    pts_arr[ia] += 1
                    pts_arr[ib] += 1
                else:
                    pts_arr[ib] += 3

        gd_arr = gf_arr - ga_arr
        ranks = np.array([profiles[t]["rank"] for t in teams])
        noise = rng.random(T)
        scores = _rank_score(pts_arr, gd_arr, gf_arr, ranks, noise)
        order = np.argsort(-scores)

        for pos in range(min(n_direct, T)):
            t = teams[order[pos]]
            all_qualifiers.append({
                "team": t,
                "pts": float(pts_arr[order[pos]]),
                "gd": float(gd_arr[order[pos]]),
                "gf": float(gf_arr[order[pos]]),
                "rank": float(ranks[order[pos]]),
            })

        if T >= 3 and n_best_thirds > 0:
            third_pos = order[2]
            third_place_candidates.append({
                "team": teams[third_pos],
                "pts": float(pts_arr[third_pos]),
                "gd": float(gd_arr[third_pos]),
                "gf": float(gf_arr[third_pos]),
                "rank": float(ranks[third_pos]),
                "score": float(scores[third_pos]),
            })

    if n_best_thirds > 0 and third_place_candidates:
        third_place_candidates.sort(key=lambda x: -x["score"])
        for tc in third_place_candidates[:n_best_thirds]:
            all_qualifiers.append({
                "team": tc["team"],
                "pts": tc["pts"],
                "gd": tc["gd"],
                "gf": tc["gf"],
                "rank": tc["rank"],
            })

    return all_qualifiers


def run_knockout_bracket(qualifiers: list[dict], cache: dict,
                         rng: np.random.Generator) -> dict:
    matchups = build_playoff_bracket(qualifiers)

    results = {q["team"]: {
        "r16": False, "qf": False, "sf": False, "final": False, "champion": False
    } for q in qualifiers}

    r16_survivors = []
    for team_a_d, team_b_d in matchups:
        winner = simulate_knockout_match(team_a_d["team"], team_b_d["team"], cache, rng)
        r16_survivors.append(winner)
        results[winner]["r16"] = True

    qf_survivors = []
    for i in range(0, len(r16_survivors), 2):
        if i + 1 < len(r16_survivors):
            winner = simulate_knockout_match(r16_survivors[i], r16_survivors[i + 1], cache, rng)
            qf_survivors.append(winner)
            results[winner]["qf"] = True

    sf_survivors = []
    for i in range(0, len(qf_survivors), 2):
        if i + 1 < len(qf_survivors):
            winner = simulate_knockout_match(qf_survivors[i], qf_survivors[i + 1], cache, rng)
            sf_survivors.append(winner)
            results[winner]["sf"] = True

    finalists = []
    for i in range(0, len(sf_survivors), 2):
        if i + 1 < len(sf_survivors):
            winner = simulate_knockout_match(sf_survivors[i], sf_survivors[i + 1], cache, rng)
            finalists.append(winner)
            results[winner]["final"] = True

    if len(finalists) >= 2:
        champion = simulate_knockout_match(finalists[0], finalists[1], cache, rng)
        results[champion]["champion"] = True
    elif len(finalists) == 1:
        results[finalists[0]]["champion"] = True

    return results


def simulate_tournament(groups: dict, cache: dict, profiles: dict,
                        n_sims: int, n_direct: int, n_best_thirds: int,
                        random_state: int = RANDOM_STATE) -> dict:
    rng = np.random.default_rng(random_state)
    all_teams = sorted({t for ts in groups.values() for t in ts})

    counts = {t: {
        "qualify": 0, "r16": 0, "qf": 0, "sf": 0, "final": 0, "champion": 0
    } for t in all_teams}

    for _ in range(n_sims):
        qualifiers = simulate_group_stage(groups, cache, profiles, rng, n_direct, n_best_thirds)
        qualified_teams = {q["team"] for q in qualifiers}

        for t in qualified_teams:
            if t in counts:
                counts[t]["qualify"] += 1

        if len(qualifiers) >= 2:
            knockout_results = run_knockout_bracket(qualifiers, cache, rng)
            for t, rounds in knockout_results.items():
                if t in counts:
                    if rounds["r16"]:
                        counts[t]["r16"] += 1
                    if rounds["qf"]:
                        counts[t]["qf"] += 1
                    if rounds["sf"]:
                        counts[t]["sf"] += 1
                    if rounds["final"]:
                        counts[t]["final"] += 1
                    if rounds["champion"]:
                        counts[t]["champion"] += 1

    return {
        t: {
            "qualify_prob": counts[t]["qualify"] / n_sims,
            "r16_prob": counts[t]["r16"] / n_sims,
            "qf_prob": counts[t]["qf"] / n_sims,
            "sf_prob": counts[t]["sf"] / n_sims,
            "final_prob": counts[t]["final"] / n_sims,
            "champion_prob": counts[t]["champion"] / n_sims,
        }
        for t in all_teams
    }


def run_deterministic_bracket(tables: dict, cache: dict, profiles: dict) -> dict:
    all_third = []
    all_direct = []

    for g, table in tables.items():
        for _, row in table.iterrows():
            pos = int(row["Pos"])
            team = row["Equipo"]
            entry = {
                "team": team,
                "pts": float(row["Pts"]),
                "gd": float(row["DG"]),
                "gf": float(row["GF"]),
                "rank": float(profiles.get(team, {}).get("rank", 200.0)),
                "group": g,
            }
            if pos <= QUALIFY_DIRECT:
                all_direct.append(entry)
            elif pos == 3:
                all_third.append(entry)

    all_third.sort(key=lambda x: (-x["pts"], -x["gd"], -x["gf"], x["rank"]))
    best_thirds = all_third[:N_BEST_THIRDS]
    qualifiers = all_direct + best_thirds

    if len(qualifiers) < 2:
        return {}

    matchups_raw = build_playoff_bracket(qualifiers)
    r32_matchups = [(a["team"], b["team"]) for a, b in matchups_raw]

    r32_winners = []
    for a, b in r32_matchups:
        r32_winners.append(predict_knockout_match_deterministic(a, b, cache, profiles))

    r16_winners = []
    for i in range(0, len(r32_winners), 2):
        if i + 1 < len(r32_winners):
            r16_winners.append(predict_knockout_match_deterministic(
                r32_winners[i], r32_winners[i + 1], cache, profiles))

    qf_winners = []
    for i in range(0, len(r16_winners), 2):
        if i + 1 < len(r16_winners):
            qf_winners.append(predict_knockout_match_deterministic(
                r16_winners[i], r16_winners[i + 1], cache, profiles))

    sf_winners = []
    for i in range(0, len(qf_winners), 2):
        if i + 1 < len(qf_winners):
            sf_winners.append(predict_knockout_match_deterministic(
                qf_winners[i], qf_winners[i + 1], cache, profiles))

    finalists = sf_winners

    champion = ""
    if len(finalists) >= 2:
        champion = predict_knockout_match_deterministic(finalists[0], finalists[1], cache, profiles)
    elif len(finalists) == 1:
        champion = finalists[0]

    seeded = sorted(qualifiers, key=lambda x: (-x["pts"], -x["gd"], -x["gf"], x["rank"]))
    for i, q in enumerate(seeded):
        q["seed"] = i + 1

    return {
        "qualifiers": seeded,
        "r32_matchups": r32_matchups,
        "r32_winners": r32_winners,
        "r16_winners": r16_winners,
        "qf_winners": qf_winners,
        "sf_winners": sf_winners,
        "finalists": finalists,
        "champion": champion,
    }


@st.cache_data(show_spinner="Cargando y procesando datos...")
def cached_pipeline(results_bytes, ranking_bytes, groups_bytes):
    import io
    results, ranking, groups = load_raw(
        io.BytesIO(results_bytes), io.BytesIO(ranking_bytes), io.BytesIO(groups_bytes)
    )
    train_df, current_form = build_training_frame(results, ranking)
    return train_df, current_form, ranking, groups


@st.cache_resource(show_spinner="Entrenando modelos...")
def cached_models(cache_key: str, _train_df):
    return train_models(_train_df)


@st.cache_data(show_spinner="Simulando torneo completo (Monte Carlo)...")
def cached_simulation(cache_key: str, _models, _ranking, _current_form, _groups,
                      random_state: int = RANDOM_STATE,
                      rho: float = DIXON_COLES_RHO):
    teams = _groups["team"].unique().tolist()
    profiles = build_team_profiles(_ranking, _current_form, teams)
    group_map = {g: list(sub["team"]) for g, sub in _groups.groupby("group")}

    all_group_teams = sorted({t for ts in group_map.values() for t in ts})
    matchup_cache = build_matchup_cache(_models, profiles, all_group_teams, rho=rho)

    tables = {g: project_group_table(ts, matchup_cache, profiles) for g, ts in group_map.items()}

    full_probs = simulate_tournament(
        group_map, matchup_cache, profiles, N_SIMULATIONS, QUALIFY_DIRECT, N_BEST_THIRDS,
        random_state=random_state,
    )

    qualify_prob = {t: v["qualify_prob"] for t, v in full_probs.items()}
    det_bracket = run_deterministic_bracket(tables, matchup_cache, profiles)
    fallback_teams = [t for t, p in profiles.items() if p["fallback"]]

    return tables, qualify_prob, full_probs, det_bracket, profiles, fallback_teams


def style_table(table: pd.DataFrame, qualified_teams: set):
    df = table.copy()
    df["Estado"] = np.where(df["Equipo"].isin(qualified_teams), "CLASIFICADO", "ELIMINADO")

    def _highlight(row):
        color = "background-color: rgba(38,166,91,0.18)" if "CLASIFICADO" in row["Estado"] else ""
        return [color] * len(row)

    return (df.style.apply(_highlight, axis=1)
            .format({"Pts": "{:.1f}", "GF": "{:.1f}", "GC": "{:.1f}", "DG": "{:+.1f}"}))


def advancement_chart(group_teams, qualify_prob):
    data = sorted([(t, qualify_prob.get(t, 0.0) * 100) for t in group_teams],
                  key=lambda x: x[1])
    teams = [d[0] for d in data]
    probs = [d[1] for d in data]
    colors = ["#26a65b" if p >= 50 else "#e67e22" if p >= 25 else "#c0392b" for p in probs]

    fig = go.Figure(go.Bar(
        x=probs, y=teams, orientation="h",
        marker_color=colors,
        text=[f"{p:.1f}%" for p in probs], textposition="outside",
    ))
    fig.update_layout(
        title="Probabilidad de clasificar (1, 2 o mejor 3)",
        xaxis_title="Probabilidad (%)", xaxis_range=[0, 109],
        height=340, margin=dict(l=10, r=10, t=50, b=10),
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def champion_prob_chart(full_probs: dict, top_n: int = 20):
    data = sorted(
        [(t, v["champion_prob"] * 100) for t, v in full_probs.items()],
        key=lambda x: -x[1]
    )[:top_n]
    teams = [d[0] for d in reversed(data)]
    probs = [d[1] for d in reversed(data)]
    colors = [
        "#FFD700" if p >= 10 else "#C0C0C0" if p >= 5 else "#CD7F32" if p >= 2 else "#6c757d"
        for p in probs
    ]
    fig = go.Figure(go.Bar(
        x=probs, y=teams, orientation="h",
        marker_color=colors,
        text=[f"{p:.1f}%" for p in probs], textposition="outside",
    ))
    fig.update_layout(
        title=f"Top {top_n} — Probabilidad de ser Campeon del Mundo",
        xaxis_title="Probabilidad (%)",
        xaxis_range=[0, max(probs) * 1.2 if probs else 20],
        height=max(400, top_n * 24),
        margin=dict(l=10, r=10, t=50, b=10),
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def render_bracket(det_bracket: dict):
    if not det_bracket or not det_bracket.get("r32_matchups"):
        st.warning("No se pudo construir el bracket (menos de 32 clasificados).")
        return

    champion = det_bracket.get("champion", "")
    r32 = det_bracket["r32_matchups"]
    r32w = det_bracket.get("r32_winners", [])
    r16w = det_bracket.get("r16_winners", [])
    qfw = det_bracket.get("qf_winners", [])
    sfw = det_bracket.get("sf_winners", [])
    finalists = det_bracket.get("finalists", [])

    def _team_pill(name: str, is_winner: bool = False) -> str:
        if not name:
            return ""
        bg = "#26a65b" if is_winner else "#2c3e50"
        return (
            f'<span style="background:{bg};color:#fff;padding:2px 8px;'
            f'border-radius:4px;font-size:0.82em;white-space:nowrap">{name}</span>'
        )

    def _match_html(team_a: str, team_b: str, winner: str) -> str:
        return (
            f'<div style="border:1px solid #444;border-radius:6px;padding:6px 8px;'
            f'margin:4px 0;background:#1e2a38;min-width:160px">'
            f'{_team_pill(team_a, team_a == winner)}<br>'
            f'{_team_pill(team_b, team_b == winner)}'
            f'</div>'
        )

    st.markdown("### Bracket Determinista — Ronda de 32 a Final")

    with st.expander("Ronda de 32 (16 partidos)", expanded=True):
        cols = st.columns(4)
        for i, (a, b) in enumerate(r32):
            winner = r32w[i] if i < len(r32w) else ""
            with cols[i % 4]:
                st.markdown(
                    f"**M{i+1}** ({i+1} vs {32-i})<br>" + _match_html(a, b, winner),
                    unsafe_allow_html=True
                )

    with st.expander("Octavos de Final (8 partidos)", expanded=True):
        if len(r32w) >= 16:
            cols = st.columns(4)
            for i in range(8):
                a, b = r32w[i * 2], r32w[i * 2 + 1]
                winner = r16w[i] if i < len(r16w) else ""
                with cols[i % 4]:
                    st.markdown(
                        f"**OCT{i+1}**<br>" + _match_html(a, b, winner),
                        unsafe_allow_html=True
                    )
        else:
            st.info("Faltan resultados de Ronda de 32.")

    with st.expander("Cuartos de Final (4 partidos)", expanded=True):
        if len(r16w) >= 8:
            cols = st.columns(4)
            for i in range(4):
                a, b = r16w[i * 2], r16w[i * 2 + 1]
                winner = qfw[i] if i < len(qfw) else ""
                with cols[i]:
                    st.markdown(
                        f"**CF{i+1}**<br>" + _match_html(a, b, winner),
                        unsafe_allow_html=True
                    )
        else:
            st.info("Faltan resultados de Octavos.")

    with st.expander("Semifinales (2 partidos)", expanded=True):
        if len(qfw) >= 4:
            cols = st.columns(2)
            for i in range(2):
                a, b = qfw[i * 2], qfw[i * 2 + 1]
                winner = sfw[i] if i < len(sfw) else ""
                with cols[i]:
                    st.markdown(
                        f"**SF{i+1}**<br>" + _match_html(a, b, winner),
                        unsafe_allow_html=True
                    )
        else:
            st.info("Faltan resultados de Cuartos.")

    st.markdown("---")
    if len(finalists) >= 2:
        st.markdown(
            f"### GRAN FINAL\n"
            f"**{finalists[0]}** vs **{finalists[1]}**"
        )
        if champion:
            st.success(f"**CAMPEON DEL MUNDO: {champion}**")
    elif finalists:
        st.success(f"**CAMPEON DEL MUNDO: {finalists[0]}**")


def render_mc_table(full_probs: dict, top_n: int = 32):
    rows = []
    for team, v in full_probs.items():
        rows.append({
            "Seleccion": team,
            "Fase Grupos (%)": round(v["qualify_prob"] * 100, 1),
            "Octavos (%)": round(v["r16_prob"] * 100, 1),
            "Cuartos (%)": round(v["qf_prob"] * 100, 1),
            "Semifinal (%)": round(v["sf_prob"] * 100, 1),
            "Final (%)": round(v["final_prob"] * 100, 1),
            "Campeon (%)": round(v["champion_prob"] * 100, 1),
        })
    df = pd.DataFrame(rows).sort_values("Campeon (%)", ascending=False).reset_index(drop=True)
    df.insert(0, "#", df.index + 1)
    return df.head(top_n)


def main():
    st.set_page_config(page_title="World Cup 2026 Simulator", layout="wide")
    st.title("World Cup 2026 — Simulador Completo")
    st.caption(
        "Ranking FIFA · time decay · XGBoost + calibracion isotonica · Monte Carlo · "
        "distribucion Poisson conjunta con ajuste de dependencia Dixon-Coles. "
        "Reglas 2026: 12 grupos, 24 + 8 mejores terceros = Ronda de 32 a Final."
    )

    st.sidebar.header("Datos")
    up_results = st.sidebar.file_uploader("results.csv", type="csv")
    up_ranking = st.sidebar.file_uploader("fifa_ranking.csv", type="csv")
    up_groups = st.sidebar.file_uploader("world_cup_groups.csv", type="csv")

    st.sidebar.header("Monte Carlo")
    dynamic_seed = st.sidebar.number_input(
        "Semilla (RANDOM_STATE)",
        min_value=0,
        max_value=999_999,
        value=RANDOM_STATE,
        step=1,
        help="Cambia la semilla para obtener distintas realizaciones del torneo.",
    )

    st.sidebar.header("Modelo de dependencia")
    dynamic_rho = st.sidebar.number_input(
        "Parametro rho (Dixon-Coles)",
        min_value=-0.50,
        max_value=0.00,
        value=DIXON_COLES_RHO,
        step=0.01,
        format="%.2f",
        help=(
            "Factor de correccion de dependencia entre goles (Dixon & Coles, 1997). "
            "Valores negativos incrementan la masa de probabilidad en marcadores bajos (0-0, 1-0, 0-1, 1-1), "
            "elevando p_draw al rango historico FIFA de 22-26%. "
            "Rango recomendado: -0.15 a -0.05."
        ),
    )

    def _resolve(uploaded, default_key):
        if uploaded is not None:
            return uploaded.getvalue()
        path = Path(DEFAULT_PATHS[default_key])
        if path.exists():
            return path.read_bytes()
        return None

    results_bytes = _resolve(up_results, "results")
    ranking_bytes = _resolve(up_ranking, "ranking")
    groups_bytes = _resolve(up_groups, "groups")

    if not all([results_bytes, ranking_bytes, groups_bytes]):
        st.info(
            "Sube los tres CSV en la barra lateral (o colocalos junto a app.py):\n"
            "**results.csv**, **fifa_ranking.csv**, **world_cup_groups.csv**."
        )
        st.stop()

    tables, qualify_prob, full_probs, det_bracket, profiles, fallback_teams = {}, {}, {}, {}, {}, []
    try:
        train_df, current_form, ranking, groups = cached_pipeline(
            results_bytes, ranking_bytes, groups_bytes)
        model_key = f"{len(train_df)}-{int(train_df['target'].sum())}"
        models = cached_models(model_key, train_df)
        sim_key = (
            f"{model_key}-{N_SIMULATIONS}-{QUALIFY_DIRECT}-"
            f"{N_BEST_THIRDS}-seed{dynamic_seed}-rho{dynamic_rho:.2f}"
        )
        tables, qualify_prob, full_probs, det_bracket, profiles, fallback_teams = (
            cached_simulation(
                sim_key, models, ranking, current_form, groups,
                random_state=int(dynamic_seed),
                rho=float(dynamic_rho),
            )
        )
    except ValueError as e:
        st.error(f"Problema con los datos: {e}")
        st.stop()
    except Exception as e:
        import traceback
        st.error(f"Error inesperado: {e}")
        st.code(traceback.format_exc())
        st.stop()

    if fallback_teams:
        st.warning(
            "Sin historial suficiente para: "
            f"{', '.join(fallback_teams)}. "
            f"Se imputaron valores de los {K_NEIGHBORS_FALLBACK} vecinos mas cercanos en FIFA."
        )

    available_groups = sorted(tables.keys())
    if not available_groups:
        st.error("No se pudieron generar las tablas de grupos.")
        st.stop()

    tab1, tab2, tab3 = st.tabs([
        "Fase de Grupos",
        "Simulador de Playoffs",
        "Evaluacion del Modelo",
    ])

    with tab1:
        selected = st.selectbox("Selecciona el Grupo", available_groups)
        group_teams = list(tables[selected]["Equipo"])
        direct_qualified = set(tables[selected].head(QUALIFY_DIRECT)["Equipo"])

        col1, col2 = st.columns([1.1, 1])
        with col1:
            st.subheader(f"Tabla proyectada — Grupo {selected}")
            st.dataframe(
                style_table(tables[selected], direct_qualified),
                use_container_width=True, hide_index=True,
            )
            st.caption(
                "Pts = puntos esperados (3 x P(victoria) + P(empate)). GF/GC = goles esperados "
                "segun distribucion Poisson con correccion Dixon-Coles. "
                "Desempates: Pts > DG > GF > Ranking FIFA."
            )
        with col2:
            st.subheader("Probabilidad de clasificar")
            st.plotly_chart(advancement_chart(group_teams, qualify_prob),
                            use_container_width=True)

    with tab2:
        st.subheader("Simulador de Playoffs")

        sub1, sub2 = st.tabs(["Bracket Proyectado", "Probabilidades Monte Carlo"])

        with sub1:
            st.markdown(
                "Bracket **determinista** basado en el resultado mas probable de la fase de grupos. "
                "Emparejamiento: Sembrado 1 vs 32, 2 vs 31 ... 16 vs 17."
            )
            render_bracket(det_bracket)

            if det_bracket and det_bracket.get("qualifiers"):
                with st.expander("Tabla de Clasificados y Sembrados"):
                    seed_rows = []
                    for q in det_bracket["qualifiers"]:
                        seed_rows.append({
                            "Semilla": q.get("seed", "-"),
                            "Seleccion": q["team"],
                            "Grupo": q.get("group", "-"),
                            "Pts": int(q["pts"]),
                            "DG": round(q["gd"], 1),
                            "GF": round(q["gf"], 1),
                            "Ranking FIFA": int(q["rank"]),
                        })
                    st.dataframe(
                        pd.DataFrame(seed_rows).sort_values("Semilla"),
                        use_container_width=True, hide_index=True
                    )

        with sub2:
            st.markdown(
                f"Resultados de **{N_SIMULATIONS:,} simulaciones** Monte Carlo del torneo completo "
                f"(semilla: `{dynamic_seed}`, rho: `{dynamic_rho:.2f}`)."
            )

            st.plotly_chart(champion_prob_chart(full_probs, top_n=20), use_container_width=True)

            st.markdown("#### Tabla completa de probabilidades por ronda")
            mc_df = render_mc_table(full_probs, top_n=48)

            def _color_gradient(val):
                try:
                    v = float(val)
                    if v >= 30:
                        return "background-color: rgba(38,166,91,0.35)"
                    elif v >= 15:
                        return "background-color: rgba(38,166,91,0.18)"
                    elif v >= 5:
                        return "background-color: rgba(230,126,34,0.18)"
                    return ""
                except Exception:
                    return ""

            styled = mc_df.style.map(_color_gradient, subset=["Campeon (%)"])
            st.dataframe(styled, use_container_width=True, hide_index=True)

    with tab3:
        m = models["metrics"]
        st.subheader("Evaluacion del modelo")
        col_a, col_b = st.columns(2)
        with col_a:
            st.metric("Modelo", m["model_name"])
            st.metric("LogLoss ponderado (test)", f"{m['log_loss']:.4f}")
        with col_b:
            st.metric("Filas entrenamiento", f"{m['n_train']:,}")
            st.metric("Filas test", f"{m['n_test']:,}")

        cm = pd.DataFrame(
            m["confusion_matrix"],
            index=["Real: Local", "Real: Empate", "Real: Visitante"],
            columns=["Pred: Local", "Pred: Empate", "Pred: Visitante"],
        )
        st.write("Matriz de confusion:")
        st.dataframe(cm, use_container_width=True)
        st.caption(
            "Modelo con calibracion isotonica (CalibratedClassifierCV). "
            "Probabilidades de resultado derivadas de distribucion Poisson conjunta con "
            "ajuste de dependencia Dixon-Coles (tau). "
            "LogLoss calculado con pesos de muestra (time decay x torneo). "
            "En playoffs, los empates se resuelven via penales simulados con Bernoulli sesgado por xG."
        )


if __name__ == "__main__":
    main()
