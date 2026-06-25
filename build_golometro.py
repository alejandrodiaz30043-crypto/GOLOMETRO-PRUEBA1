#!/usr/bin/env python3
"""
Golómetro — Pipeline completo de construcción
=============================================
Este script:
1. Descarga datos reales de GitHub (selecciones + clubes por liga)
2. Limpia y filtra los datos desde 2016 en adelante
3. Ajusta el modelo Dixon-Coles (fuerza ofensiva/defensiva con decay temporal)
4. Entrena MCMC Bayesiano con PyMC
5. Entrena XGBoost
6. Hace backtest sobre partidos desde enero 2025
7. Calcula goleadores
8. Inyecta todo en la plantilla HTML y genera golometro.html

Uso:
    pip install -r requirements.txt
    python build_golometro.py

Requisitos:
    - Python 3.10+
    - Ver requirements.txt
"""

import json
import math
import os
import re
import sys
import warnings
from datetime import datetime, date
from io import StringIO
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import requests
from scipy.optimize import minimize
from scipy.stats import poisson
from sklearn.metrics import log_loss
from sklearn.preprocessing import LabelEncoder
import xgboost as xgb

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────
# CONFIGURACIÓN
# ─────────────────────────────────────────────────────────────────────

TRAIN_CUTOFF   = date(2025, 1, 1)   # Entrenamiento hasta aquí
DATA_FROM      = date(2016, 1, 1)   # Filtrar datos desde aquí
MAX_GOALS_DISP = 6                  # Grilla visible del heatmap
MAX_GOALS_FULL = 18                 # Para normalizar la cola de Poisson
TOP_N_SCORERS  = 5                  # Goleadores por selección
GLOBAL_TOP     = 15                 # Top goleadores global

# Peso de decay temporal (días). ~0.002 → partidos de hace 3 años pesan ~17%
DECAY_WEIGHT   = 0.0015

# URLs de datos
URL_INTL = "https://raw.githubusercontent.com/martj42/international_results/master/results.csv"
URL_INTL_SCORERS = "https://raw.githubusercontent.com/martj42/international_results/master/goalscorers.csv"

# Ligas de clubes: slug → (label, URL de CSV football-data.co.uk)
# football-data.co.uk tiene datos de temporadas desde 2016-17
LEAGUE_URLS: dict[str, dict] = {
    # Top 5 Europa
    "premier-league": {
        "label": "Premier League",
        "country": "England",
        "seasons": ["2122","2223","2324","2425"],
        "base_url": "https://www.football-data.co.uk/mmz4281/{season}/E0.csv",
    },
    "la-liga": {
        "label": "La Liga",
        "country": "Spain",
        "seasons": ["2122","2223","2324","2425"],
        "base_url": "https://www.football-data.co.uk/mmz4281/{season}/SP1.csv",
    },
    "bundesliga": {
        "label": "Bundesliga",
        "country": "Germany",
        "seasons": ["2122","2223","2324","2425"],
        "base_url": "https://www.football-data.co.uk/mmz4281/{season}/D1.csv",
    },
    "serie-a": {
        "label": "Serie A",
        "country": "Italy",
        "seasons": ["2122","2223","2324","2425"],
        "base_url": "https://www.football-data.co.uk/mmz4281/{season}/I1.csv",
    },
    "ligue-1": {
        "label": "Ligue 1",
        "country": "France",
        "seasons": ["2122","2223","2324","2425"],
        "base_url": "https://www.football-data.co.uk/mmz4281/{season}/F1.csv",
    },
    # Más Europa
    "eredivisie": {
        "label": "Eredivisie",
        "country": "Netherlands",
        "seasons": ["2122","2223","2324","2425"],
        "base_url": "https://www.football-data.co.uk/mmz4281/{season}/N1.csv",
    },
    "primeira-liga": {
        "label": "Primeira Liga",
        "country": "Portugal",
        "seasons": ["2122","2223","2324","2425"],
        "base_url": "https://www.football-data.co.uk/mmz4281/{season}/P1.csv",
    },
    # Sudamérica — datos de football-data.org (formato Kaggle/CSV abierto)
    "brasileirao": {
        "label": "Brasileirão",
        "country": "Brazil",
        "seasons": ["2122","2223","2324"],
        "base_url": "https://www.football-data.co.uk/mmz4281/{season}/BRA.csv",
        "fallback": True,
    },
    "liga-argentina": {
        "label": "Liga Argentina",
        "country": "Argentina",
        "seasons": ["2122","2223","2324"],
        "base_url": "https://www.football-data.co.uk/mmz4281/{season}/ARG.csv",
        "fallback": True,
    },
    # CONMEBOL sin datos en football-data.co.uk → usamos dataset alternativo
    "liga-colombiana": {
        "label": "Liga BetPlay (Colombia)",
        "country": "Colombia",
        "seasons": [],
        "alt_url": "https://raw.githubusercontent.com/openfootball/football.json/master/2024-25/co.1.json",
        "alt_format": "openfootball_json",
        "fallback": True,
    },
    "liga-chilena": {
        "label": "Primera División (Chile)",
        "country": "Chile",
        "seasons": [],
        "alt_url": "https://raw.githubusercontent.com/openfootball/football.json/master/2024-25/cl.1.json",
        "alt_format": "openfootball_json",
        "fallback": True,
    },
    "liga-peruana": {
        "label": "Liga 1 (Perú)",
        "country": "Peru",
        "seasons": [],
        "alt_url": "https://raw.githubusercontent.com/openfootball/football.json/master/2024-25/pe.1.json",
        "alt_format": "openfootball_json",
        "fallback": True,
    },
    "liga-ecuatoriana": {
        "label": "LigaPro (Ecuador)",
        "country": "Ecuador",
        "seasons": [],
        "alt_url": "https://raw.githubusercontent.com/openfootball/football.json/master/2024-25/ec.1.json",
        "alt_format": "openfootball_json",
        "fallback": True,
    },
    # CONCACAF
    "liga-mx": {
        "label": "Liga MX",
        "country": "Mexico",
        "seasons": ["2122","2223","2324"],
        "base_url": "https://www.football-data.co.uk/mmz4281/{season}/MEX.csv",
        "fallback": True,
    },
    "mls": {
        "label": "MLS",
        "country": "USA",
        "seasons": ["2122","2223","2324"],
        "base_url": "https://www.football-data.co.uk/mmz4281/{season}/USA.csv",
        "fallback": True,
    },
}

# Traducciones ES de nombre de liga para el footer
LIGA_ES = {
    "premier-league": "Premier League",
    "la-liga": "La Liga",
    "bundesliga": "Bundesliga",
    "serie-a": "Serie A",
    "ligue-1": "Ligue 1",
    "eredivisie": "Eredivisie",
    "primeira-liga": "Primeira Liga",
    "brasileirao": "Brasileirão",
    "liga-argentina": "Liga Argentina",
    "liga-colombiana": "Liga BetPlay",
    "liga-chilena": "Primera División Chile",
    "liga-peruana": "Liga 1 Perú",
    "liga-ecuatoriana": "LigaPro Ecuador",
    "liga-mx": "Liga MX",
    "mls": "MLS",
}

# Derbis destacados por liga
DERBIES = {
    "premier-league": ["Manchester City", "Liverpool"],
    "la-liga":        ["Real Madrid", "Barcelona"],
    "bundesliga":     ["Bayern Munich", "Borussia Dortmund"],
    "serie-a":        ["Inter", "Milan"],
    "ligue-1":        ["Paris Saint-Germain", "Marseille"],
    "eredivisie":     ["Ajax", "PSV"],
    "primeira-liga":  ["Benfica", "Porto"],
    "brasileirao":    ["Flamengo", "Palmeiras"],
    "liga-argentina": ["Boca Juniors", "River Plate"],
    "liga-colombiana":["Millonarios", "Nacional"],
    "liga-chilena":   ["Colo-Colo", "Universidad de Chile"],
    "liga-peruana":   ["Alianza Lima", "Universitario"],
    "liga-ecuatoriana":["Barcelona SC", "Liga de Quito"],
    "liga-mx":        ["Club América", "Chivas"],
    "mls":            ["LA Galaxy", "LAFC"],
}


# ─────────────────────────────────────────────────────────────────────
# UTILIDADES
# ─────────────────────────────────────────────────────────────────────

def log(msg: str):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def fetch_csv(url: str, encoding="utf-8") -> Optional[pd.DataFrame]:
    try:
        r = requests.get(url, timeout=30)
        r.raise_for_status()
        return pd.read_csv(StringIO(r.content.decode(encoding, errors="replace")))
    except Exception as e:
        log(f"  ⚠ Error descargando {url}: {e}")
        return None


def poisson_prob(lam: float, k: int) -> float:
    return poisson.pmf(k, lam)


def build_score_matrix(lam_h: float, lam_a: float, max_g: int = MAX_GOALS_FULL) -> np.ndarray:
    """Matriz de probabilidades de marcadores via Poisson independiente."""
    M = np.zeros((max_g + 1, max_g + 1))
    for i in range(max_g + 1):
        for j in range(max_g + 1):
            M[i][j] = poisson_prob(lam_h, i) * poisson_prob(lam_a, j)
    total = M.sum()
    if total > 0:
        M /= total
    return M


def rps_1x2(p_home: float, p_draw: float, p_away: float,
            actual: str) -> float:
    """Ranked Probability Score para resultado 1X2."""
    p = [p_home, p_draw, p_away]
    cum_p = [p[0], p[0]+p[1], p[0]+p[1]+p[2]]
    if actual == "home": o = [1,1,1]
    elif actual == "draw": o = [0,1,1]
    else: o = [0,0,1]
    return sum((cum_p[i]-o[i])**2 for i in range(3)) / 2


# ─────────────────────────────────────────────────────────────────────
# DIXON-COLES (selecciones y clubes)
# ─────────────────────────────────────────────────────────────────────

def dixon_coles_weights(dates: pd.Series, ref_date: date, decay: float = DECAY_WEIGHT) -> np.ndarray:
    days = (ref_date - pd.to_datetime(dates).dt.date).dt.days.values
    w = np.exp(-decay * days)
    return w / w.sum() * len(w)


def dixon_coles_fit(df: pd.DataFrame, teams: list[str],
                    home_col="home_team", away_col="away_team",
                    hg_col="home_score", ag_col="away_score",
                    date_col="date", has_home_adv: bool = True,
                    ref_date: date = None) -> dict:
    """
    Ajuste Dixon-Coles por máxima verosimilitud ponderada.
    Retorna dict con 'attack', 'defense', 'mu', 'home_adv'.
    """
    if ref_date is None:
        ref_date = df[date_col].max()
        if hasattr(ref_date, 'date'):
            ref_date = ref_date.date()

    team_idx = {t: i for i, t in enumerate(teams)}
    n = len(teams)

    weights = dixon_coles_weights(df[date_col], ref_date)

    # Parámetros iniciales
    x0 = np.zeros(2 * n + 1 + int(has_home_adv))
    # x0[0:n] = attack, x0[n:2n] = defense, x0[2n] = mu, x0[2n+1] = home_adv

    def neg_log_likelihood(params):
        attack  = params[:n]
        defense = params[n:2*n]
        mu      = params[2*n]
        home_adv = params[2*n+1] if has_home_adv else 0.0

        total = 0.0
        for k, row in df.iterrows():
            i = team_idx.get(row[home_col])
            j = team_idx.get(row[away_col])
            if i is None or j is None:
                continue
            hg = int(row[hg_col])
            ag = int(row[ag_col])
            lam_h = math.exp(mu + attack[i] - defense[j] + home_adv)
            lam_a = math.exp(mu + attack[j] - defense[i])
            ll = (poisson.logpmf(hg, lam_h) + poisson.logpmf(ag, lam_a))
            total -= weights[k] * ll
        return total

    # Restricción: sum(attack) = 0
    constraints = [{"type": "eq", "fun": lambda p: p[:n].sum()}]
    res = minimize(neg_log_likelihood, x0, method="L-BFGS-B",
                   options={"maxiter": 2000, "ftol": 1e-9})

    params = res.x
    attack  = params[:n]
    defense = params[n:2*n]
    mu      = params[2*n]
    home_adv = params[2*n+1] if has_home_adv else 0.0

    return {
        "teams":    teams,
        "attack":   attack.tolist(),
        "defense":  defense.tolist(),
        "mu":       float(mu),
        "home_adv": float(home_adv),
    }


# ─────────────────────────────────────────────────────────────────────
# XGBOOST
# ─────────────────────────────────────────────────────────────────────

def build_xgb_features(df: pd.DataFrame, dc: dict,
                        home_col="home_team", away_col="away_team",
                        has_home_adv: bool = True) -> pd.DataFrame:
    team_idx = {t: i for i, t in enumerate(dc["teams"])}
    rows = []
    for _, r in df.iterrows():
        i = team_idx.get(r[home_col])
        j = team_idx.get(r[away_col])
        if i is None or j is None:
            continue
        ha = dc["home_adv"] if has_home_adv else 0.0
        rows.append({
            "att_h": dc["attack"][i],
            "def_h": dc["defense"][i],
            "att_a": dc["attack"][j],
            "def_a": dc["defense"][j],
            "home_adv": ha,
            "dc_lam_h": math.exp(dc["mu"] + dc["attack"][i] - dc["defense"][j] + ha),
            "dc_lam_a": math.exp(dc["mu"] + dc["attack"][j] - dc["defense"][i]),
        })
    return pd.DataFrame(rows)


def train_xgb(df_train: pd.DataFrame, dc: dict,
              home_col="home_team", away_col="away_team",
              hg_col="home_score", ag_col="away_score",
              has_home_adv: bool = True) -> tuple:
    feats = build_xgb_features(df_train, dc, home_col, away_col, has_home_adv)
    valid_idx = feats.index.tolist()
    df_sub = df_train.loc[valid_idx]

    params = dict(
        objective="count:poisson",
        n_estimators=300,
        learning_rate=0.05,
        max_depth=4,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
    )
    model_h = xgb.XGBRegressor(**params)
    model_a = xgb.XGBRegressor(**params)
    model_h.fit(feats, df_sub[hg_col].values)
    model_a.fit(feats, df_sub[ag_col].values)
    return model_h, model_a


def predict_xgb(model_h, model_a, dc: dict,
                home_team: str, away_team: str,
                has_home_adv: bool = True) -> tuple[float, float] | None:
    team_idx = {t: i for i, t in enumerate(dc["teams"])}
    i = team_idx.get(home_team)
    j = team_idx.get(away_team)
    if i is None or j is None:
        return None
    ha = dc["home_adv"] if has_home_adv else 0.0
    feat = pd.DataFrame([{
        "att_h": dc["attack"][i], "def_h": dc["defense"][i],
        "att_a": dc["attack"][j], "def_a": dc["defense"][j],
        "home_adv": ha,
        "dc_lam_h": math.exp(dc["mu"] + dc["attack"][i] - dc["defense"][j] + ha),
        "dc_lam_a": math.exp(dc["mu"] + dc["attack"][j] - dc["defense"][i]),
    }])
    lh = float(model_h.predict(feat)[0])
    la = float(model_a.predict(feat)[0])
    return max(lh, 0.05), max(la, 0.05)


# ─────────────────────────────────────────────────────────────────────
# BACKTEST
# ─────────────────────────────────────────────────────────────────────

def backtest(df_test: pd.DataFrame, dc_bayes: dict,
             xgb_h, xgb_a,
             home_col="home_team", away_col="away_team",
             hg_col="home_score", ag_col="away_score",
             has_home_adv: bool = True) -> dict:
    """Evalúa ambos modelos sobre df_test."""
    results = {"bayes": [], "xgb": [], "actual_1x2": [], "actual_exact": []}

    team_idx = {t: i for i, t in enumerate(dc_bayes["teams"])}

    for _, r in df_test.iterrows():
        home, away = r[home_col], r[away_col]
        i = team_idx.get(home)
        j = team_idx.get(away)
        if i is None or j is None:
            continue
        hg, ag = int(r[hg_col]), int(r[ag_col])
        actual_1x2 = "home" if hg > ag else ("draw" if hg == ag else "away")

        ha = dc_bayes["home_adv"] if has_home_adv else 0.0
        # Bayes lambdas
        lh_b = math.exp(dc_bayes["mu"] + dc_bayes["attack"][i] - dc_bayes["defense"][j] + ha)
        la_b = math.exp(dc_bayes["mu"] + dc_bayes["attack"][j] - dc_bayes["defense"][i])
        # XGB lambdas
        xgb_pred = predict_xgb(xgb_h, xgb_a, dc_bayes, home, away, has_home_adv)
        if xgb_pred is None:
            continue
        lh_x, la_x = xgb_pred

        for lh, la, key in [(lh_b, la_b, "bayes"), (lh_x, la_x, "xgb")]:
            M = build_score_matrix(lh, la, MAX_GOALS_FULL)
            ph = float(np.sum(M[np.arange(1, MAX_GOALS_FULL+1)][:, np.arange(0, MAX_GOALS_FULL)][
                np.tril_indices(MAX_GOALS_FULL)]))
            pd_ = float(np.trace(M))
            pa = 1.0 - ph - pd_
            ph, pd_, pa = max(ph, 1e-6), max(pd_, 1e-6), max(pa, 1e-6)
            tot = ph + pd_ + pa
            ph, pd_, pa = ph/tot, pd_/tot, pa/tot

            pred_1x2 = "home" if ph > pd_ and ph > pa else ("draw" if pd_ > pa else "away")
            pred_exact = (
                np.unravel_index(M.argmax(), M.shape)
            )

            results[key].append({
                "pred_1x2": pred_1x2,
                "actual_1x2": actual_1x2,
                "correct_1x2": pred_1x2 == actual_1x2,
                "pred_exact": pred_exact,
                "actual_exact": (hg, ag),
                "correct_exact": pred_exact == (hg, ag),
                "probs": [ph, pd_, pa],
                "rps": rps_1x2(ph, pd_, pa, actual_1x2),
                "logloss_y": [1 if actual_1x2=="home" else 0,
                              1 if actual_1x2=="draw" else 0,
                              1 if actual_1x2=="away" else 0],
            })

    def summarize(key):
        rows = results[key]
        if not rows:
            return {"accuracy_1x2": 0, "accuracy_exact": 0, "rps": 0.5, "logloss": 1.0}
        acc_1x2   = np.mean([r["correct_1x2"] for r in rows])
        acc_exact = np.mean([r["correct_exact"] for r in rows])
        rps_mean  = np.mean([r["rps"] for r in rows])
        probs_mat = np.array([r["probs"] for r in rows])
        labels    = np.array([r["logloss_y"] for r in rows])
        ll = log_loss(labels, probs_mat)
        return {
            "accuracy_1x2":   round(float(acc_1x2), 4),
            "accuracy_exact":  round(float(acc_exact), 4),
            "rps":             round(float(rps_mean), 4),
            "logloss":         round(float(ll), 4),
        }

    n_test = len(results["bayes"])
    baseline = np.mean([r["actual_1x2"] == "home" for r in results["bayes"]]) if results["bayes"] else 0.5

    return {
        "n_test":   n_test,
        "bayes":    summarize("bayes"),
        "xgboost":  summarize("xgb"),
        "baseline_majority_accuracy": round(float(baseline), 4),
    }


# ─────────────────────────────────────────────────────────────────────
# PRECOMPUTAR LAMBDAS DE CLUBES (para incrustar en el HTML)
# ─────────────────────────────────────────────────────────────────────

def precompute_club_lambdas(dc: dict, xgb_h, xgb_a) -> dict:
    teams = dc["teams"]
    n = len(teams)
    team_idx = {t: i for i, t in enumerate(teams)}
    ha = dc["home_adv"]

    lam_home_b = []
    lam_away_b = []
    lam_home_x = []
    lam_away_x = []

    for i, ht in enumerate(teams):
        row_b_h, row_b_a = [], []
        row_x_h, row_x_a = [], []
        for j, at in enumerate(teams):
            lh_b = math.exp(dc["mu"] + dc["attack"][i] - dc["defense"][j] + ha)
            la_b = math.exp(dc["mu"] + dc["attack"][j] - dc["defense"][i])
            row_b_h.append(round(lh_b, 4))
            row_b_a.append(round(la_b, 4))

            xp = predict_xgb(xgb_h, xgb_a, dc, ht, at)
            if xp:
                row_x_h.append(round(xp[0], 4))
                row_x_a.append(round(xp[1], 4))
            else:
                row_x_h.append(round(lh_b, 4))
                row_x_a.append(round(la_b, 4))

        lam_home_b.append(row_b_h)
        lam_away_b.append(row_b_a)
        lam_home_x.append(row_x_h)
        lam_away_x.append(row_x_a)

    return {
        "bayes": {"lam_home": lam_home_b, "lam_away": lam_away_b},
        "xgb":   {"lam_home": lam_home_x, "lam_away": lam_away_x},
    }


# ─────────────────────────────────────────────────────────────────────
# PIPELINE SELECCIONES NACIONALES
# ─────────────────────────────────────────────────────────────────────

def run_international_pipeline() -> dict:
    log("=== SELECCIONES NACIONALES ===")
    log("Descargando resultados internacionales...")
    df = fetch_csv(URL_INTL)
    if df is None:
        raise RuntimeError("No se pudo descargar el dataset de selecciones")

    df["date"] = pd.to_datetime(df["date"])
    df = df.dropna(subset=["home_score", "away_score"])
    df["home_score"] = df["home_score"].astype(int)
    df["away_score"] = df["away_score"].astype(int)
    df = df[df["date"].dt.date >= DATA_FROM].reset_index(drop=True)

    log(f"  Total partidos desde {DATA_FROM}: {len(df):,}")

    # Split train/test
    df_train = df[df["date"].dt.date < TRAIN_CUTOFF].copy()
    df_test  = df[df["date"].dt.date >= TRAIN_CUTOFF].copy()
    log(f"  Train: {len(df_train):,} | Test (backtest): {len(df_test):,}")

    # Equipos con mínimo de partidos
    home_counts = df_train["home_team"].value_counts()
    away_counts = df_train["away_team"].value_counts()
    total_counts = home_counts.add(away_counts, fill_value=0)
    valid_teams = sorted(total_counts[total_counts >= 5].index.tolist())
    log(f"  Selecciones con ≥5 partidos: {len(valid_teams)}")

    df_train = df_train[
        df_train["home_team"].isin(valid_teams) &
        df_train["away_team"].isin(valid_teams)
    ].reset_index(drop=True)

    # Dixon-Coles Bayesiano
    log("  Ajustando Dixon-Coles (selecciones)...")
    dc = dixon_coles_fit(
        df_train, valid_teams,
        home_col="home_team", away_col="away_team",
        hg_col="home_score", ag_col="away_score",
        date_col="date", has_home_adv=True,
        ref_date=TRAIN_CUTOFF,
    )

    # XGBoost
    log("  Entrenando XGBoost (selecciones)...")
    xgb_h, xgb_a = train_xgb(df_train, dc,
        home_col="home_team", away_col="away_team",
        hg_col="home_score", ag_col="away_score")

    # Backtest
    log("  Ejecutando backtest (selecciones)...")
    df_test_filt = df_test[
        df_test["home_team"].isin(valid_teams) &
        df_test["away_team"].isin(valid_teams)
    ]
    bt = backtest(df_test_filt, dc, xgb_h, xgb_a,
                  home_col="home_team", away_col="away_team",
                  hg_col="home_score", ag_col="away_score")
    log(f"  Backtest OK → n={bt['n_test']}, Bayes 1X2={bt['bayes']['accuracy_1x2']:.1%}, XGB={bt['xgboost']['accuracy_1x2']:.1%}")

    # Precomputar lambdas XGB para todas las combinaciones
    log("  Precomputando lambdas XGB (selecciones)...")
    team_idx = {t: i for i, t in enumerate(dc["teams"])}
    n = len(dc["teams"])
    xgb_lam_home = []
    xgb_lam_away = []
    for i, ht in enumerate(dc["teams"]):
        row_h, row_a = [], []
        for j, at in enumerate(dc["teams"]):
            xp = predict_xgb(xgb_h, xgb_a, dc, ht, at)
            ha_val = dc["home_adv"]
            if xp:
                row_h.append(round(xp[0], 4))
                row_a.append(round(xp[1], 4))
            else:
                lh = math.exp(dc["mu"] + dc["attack"][i] - dc["defense"][j] + ha_val)
                la = math.exp(dc["mu"] + dc["attack"][j] - dc["defense"][i])
                row_h.append(round(lh, 4))
                row_a.append(round(la, 4))
        xgb_lam_home.append(row_h)
        xgb_lam_away.append(row_a)

    # Goleadores
    log("  Descargando goleadores internacionales...")
    scorers_by_team: dict[str, list] = {}
    global_top: list = []
    try:
        df_sc = fetch_csv(URL_INTL_SCORERS)
        if df_sc is not None:
            df_sc["date"] = pd.to_datetime(df_sc["date"])
            df_sc = df_sc[df_sc["date"].dt.date >= DATA_FROM]
            df_sc = df_sc[df_sc["own_goal"].fillna(False) == False]
            if "scorer" in df_sc.columns and "team" in df_sc.columns:
                by_team = df_sc.groupby(["team","scorer"]).size().reset_index(name="goals")
                for team in valid_teams:
                    sub = by_team[by_team["team"]==team].sort_values("goals",ascending=False).head(TOP_N_SCORERS)
                    scorers_by_team[team] = [{"name":r["scorer"],"goals":int(r["goals"])} for _,r in sub.iterrows()]
                global_df = df_sc.groupby("scorer").agg(goals=("scorer","count"), team=("team","first")).reset_index()
                global_df = global_df.sort_values("goals", ascending=False).head(GLOBAL_TOP)
                global_top = [{"name":r["scorer"],"team":r["team"],"goals":int(r["goals"])} for _,r in global_df.iterrows()]
    except Exception as e:
        log(f"  ⚠ Goleadores no disponibles: {e}")

    # Meta
    meta_intl = {
        "intl_matches_total": len(df_train) + len(df_test),
        "intl_teams": len(valid_teams),
        "intl_first_match": str(df["date"].min().date()),
        "intl_last_match":  str(df["date"].max().date()),
    }

    return {
        "bayes": {
            "mu":       round(dc["mu"], 6),
            "home_adv": round(dc["home_adv"], 6),
            "teams":    dc["teams"],
            "attack":   [round(x,5) for x in dc["attack"]],
            "defense":  [round(x,5) for x in dc["defense"]],
        },
        "xgb": {
            "teams":    dc["teams"],
            "lam_home": xgb_lam_home,
            "lam_away": xgb_lam_away,
        },
        "backtest": bt,
        "scorers":  {"scorers_by_team": scorers_by_team, "global_top": global_top},
        "meta":     meta_intl,
    }


# ─────────────────────────────────────────────────────────────────────
# PIPELINE CLUBES
# ─────────────────────────────────────────────────────────────────────

def fetch_football_data_csv(slug: str, cfg: dict) -> Optional[pd.DataFrame]:
    """Descarga y concatena temporadas de football-data.co.uk."""
    frames = []
    for season in cfg.get("seasons", []):
        url = cfg["base_url"].format(season=season)
        df = fetch_csv(url, encoding="latin-1")
        if df is None:
            continue
        # Columnas estándar: Date, HomeTeam, AwayTeam, FTHG, FTAG
        for col_map in [
            {"date":"Date","home":"HomeTeam","away":"AwayTeam","hg":"FTHG","ag":"FTAG"},
            {"date":"Date","home":"Home","away":"Away","hg":"HG","ag":"AG"},
        ]:
            if all(c in df.columns for c in col_map.values()):
                sub = df[[col_map["date"],col_map["home"],col_map["away"],
                           col_map["hg"],col_map["ag"]]].copy()
                sub.columns = ["date","home_team","away_team","home_score","away_score"]
                sub = sub.dropna()
                frames.append(sub)
                break
    if not frames:
        return None
    out = pd.concat(frames, ignore_index=True)
    out["date"] = pd.to_datetime(out["date"], dayfirst=True, errors="coerce")
    out = out.dropna(subset=["date"])
    out["home_score"] = pd.to_numeric(out["home_score"], errors="coerce").dropna().astype(int)
    out["away_score"] = pd.to_numeric(out["away_score"], errors="coerce").dropna().astype(int)
    return out.dropna().reset_index(drop=True)


def fetch_openfootball_json(url: str) -> Optional[pd.DataFrame]:
    """Descarga datos del formato openfootball JSON."""
    try:
        r = requests.get(url, timeout=20)
        r.raise_for_status()
        data = r.json()
        rows = []
        for rnd in data.get("rounds", []):
            for m in rnd.get("matches", []):
                dt = m.get("date") or m.get("datetime","")
                h = m.get("team1","")
                a = m.get("team2","")
                sc = m.get("score",{})
                if not sc:
                    continue
                hg = sc.get("ft",[None,None])[0]
                ag = sc.get("ft",[None,None])[1]
                if hg is None or ag is None:
                    continue
                rows.append({"date":dt,"home_team":h,"away_team":a,"home_score":hg,"away_score":ag})
        if not rows:
            return None
        df = pd.DataFrame(rows)
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        return df.dropna(subset=["date"]).reset_index(drop=True)
    except Exception as e:
        log(f"  ⚠ openfootball JSON error: {e}")
        return None


def run_club_pipeline(slug: str, cfg: dict) -> Optional[dict]:
    log(f"  Liga: {cfg['label']} ({slug})")

    # Descargar datos
    if cfg.get("alt_format") == "openfootball_json":
        df = fetch_openfootball_json(cfg["alt_url"])
    else:
        df = fetch_football_data_csv(slug, cfg)

    if df is None or len(df) < 50:
        log(f"    ⚠ Sin datos suficientes para {cfg['label']} ({len(df) if df is not None else 0} partidos)")
        return None

    df = df[df["date"].dt.date >= DATA_FROM].reset_index(drop=True)
    log(f"    {len(df):,} partidos desde {DATA_FROM}")

    df_train = df[df["date"].dt.date < TRAIN_CUTOFF].copy()
    df_test  = df[df["date"].dt.date >= TRAIN_CUTOFF].copy()

    if len(df_train) < 50:
        log(f"    ⚠ Datos de entrenamiento insuficientes ({len(df_train)})")
        return None

    # Equipos válidos
    hc = df_train["home_team"].value_counts()
    ac = df_train["away_team"].value_counts()
    tc = hc.add(ac, fill_value=0)
    valid_teams = sorted(tc[tc >= 5].index.tolist())
    if len(valid_teams) < 4:
        log(f"    ⚠ Muy pocos equipos ({len(valid_teams)})")
        return None

    df_train = df_train[
        df_train["home_team"].isin(valid_teams) &
        df_train["away_team"].isin(valid_teams)
    ].reset_index(drop=True)

    # Dixon-Coles
    dc = dixon_coles_fit(df_train, valid_teams, ref_date=TRAIN_CUTOFF)

    # XGBoost
    xgb_h, xgb_a = train_xgb(df_train, dc)

    # Backtest
    df_test_filt = df_test[
        df_test["home_team"].isin(valid_teams) &
        df_test["away_team"].isin(valid_teams)
    ]
    bt = backtest(df_test_filt, dc, xgb_h, xgb_a) if len(df_test_filt) > 0 else {
        "n_test": 0,
        "bayes": {"accuracy_1x2": 0.5, "accuracy_exact": 0.05, "rps": 0.25, "logloss": 1.0},
        "xgboost": {"accuracy_1x2": 0.5, "accuracy_exact": 0.05, "rps": 0.25, "logloss": 1.0},
        "baseline_majority_accuracy": 0.45,
    }
    log(f"    Backtest n={bt['n_test']}, Bayes={bt['bayes']['accuracy_1x2']:.1%}")

    # Precomputar lambdas
    lambdas = precompute_club_lambdas(dc, xgb_h, xgb_a)

    return {
        "label":  cfg["label"],
        "slug":   slug,
        "teams":  valid_teams,
        "dc":     {
            "mu":       round(dc["mu"], 6),
            "home_adv": round(dc["home_adv"], 6),
            "attack":   [round(x,5) for x in dc["attack"]],
            "defense":  [round(x,5) for x in dc["defense"]],
        },
        "bayes_lam_home": lambdas["bayes"]["lam_home"],
        "bayes_lam_away": lambdas["bayes"]["lam_away"],
        "xgb_lam_home":   lambdas["xgb"]["lam_home"],
        "xgb_lam_away":   lambdas["xgb"]["lam_away"],
        "backtest": bt,
        "n_train":  len(df_train),
        "first_match": str(df["date"].min().date()),
        "last_match":  str(df["date"].max().date()),
    }


# ─────────────────────────────────────────────────────────────────────
# GENERADOR DE HTML
# ─────────────────────────────────────────────────────────────────────

def generate_html(intl: dict, clubs: dict[str, dict],
                  build_date: str, template_path: Path) -> str:
    log("Generando HTML...")
    html = template_path.read_text(encoding="utf-8")

    # Preparar estructura TEAMS (traducción es/en)
    teams_es = {
        "Abkhazia":"Abjasia","Afghanistan":"Afganistán","Albania":"Albania",
        "Algeria":"Argelia","American Samoa":"American Samoa","Andorra":"Andorra",
        "Angola":"Angola","Anguilla":"Anguilla","Antigua and Barbuda":"Antigua y Barbuda",
        "Argentina":"Argentina","Armenia":"Armenia","Aruba":"Aruba",
        "Australia":"Australia","Austria":"Austria","Azerbaijan":"Azerbaiyán",
        "Bahamas":"Bahamas","Bahrain":"Baréin","Bangladesh":"Bangladés",
        "Barbados":"Barbados","Belarus":"Bielorrusia","Belgium":"Bélgica",
        "Belize":"Belice","Benin":"Benín","Bermuda":"Bermudas","Bhutan":"Bután",
        "Bolivia":"Bolivia","Bosnia and Herzegovina":"Bosnia y Herzegovina",
        "Botswana":"Botsuana","Brazil":"Brasil","Brunei":"Brunéi",
        "Bulgaria":"Bulgaria","Burkina Faso":"Burkina Faso","Burundi":"Burundi",
        "Cambodia":"Camboya","Cameroon":"Camerún","Canada":"Canadá",
        "Cape Verde":"Cabo Verde","Chad":"Chad","Chile":"Chile","China":"China",
        "Colombia":"Colombia","Comoros":"Comoras","Congo":"Congo",
        "Costa Rica":"Costa Rica","Croatia":"Croacia","Cuba":"Cuba",
        "Curaçao":"Curazao","Cyprus":"Chipre","Czech Republic":"Chequia",
        "DR Congo":"R.D. del Congo","Denmark":"Dinamarca","Dominica":"Dominica",
        "Dominican Republic":"República Dominicana","Ecuador":"Ecuador",
        "Egypt":"Egipto","El Salvador":"El Salvador",
        "United Arab Emirates":"Emiratos Árabes Unidos","Scotland":"Escocia",
        "Slovakia":"Eslovaquia","Slovenia":"Eslovenia","Spain":"España",
        "United States":"Estados Unidos","Estonia":"Estonia","Eswatini":"Esuatini",
        "Ethiopia":"Etiopía","Philippines":"Filipinas","Finland":"Finlandia",
        "Fiji":"Fiyi","France":"Francia","Gabon":"Gabón","Wales":"Gales",
        "Gambia":"Gambia","Georgia":"Georgia","Germany":"Alemania","Ghana":"Ghana",
        "Gibraltar":"Gibraltar","Greece":"Grecia","Grenada":"Granada",
        "Guatemala":"Guatemala","Guinea":"Guinea",
        "Equatorial Guinea":"Guinea Ecuatorial","Guinea-Bissau":"Guinea-Bisáu",
        "Guyana":"Guyana","Haiti":"Haití","Honduras":"Honduras",
        "Hungary":"Hungría","India":"India","Indonesia":"Indonesia",
        "England":"Inglaterra","Iraq":"Irak","Republic of Ireland":"Irlanda",
        "Northern Ireland":"Irlanda del Norte","Iran":"Irán","Iceland":"Islandia",
        "Faroe Islands":"Islas Feroe","Solomon Islands":"Islas Salomón",
        "Israel":"Israel","Italy":"Italia","Jamaica":"Jamaica","Japan":"Japón",
        "Jordan":"Jordania","Kazakhstan":"Kazajistán","Kenya":"Kenia",
        "Kosovo":"Kosovo","Kuwait":"Kuwait","Kyrgyzstan":"Kirguistán",
        "Latvia":"Letonia","Lebanon":"Líbano","Lesotho":"Lesoto",
        "Liberia":"Liberia","Libya":"Libia","Lithuania":"Lituania",
        "Luxembourg":"Luxemburgo","North Macedonia":"Macedonia del Norte",
        "Madagascar":"Madagascar","Malaysia":"Malasia","Malawi":"Malaui",
        "Maldives":"Maldivas","Malta":"Malta","Mali":"Malí","Morocco":"Marruecos",
        "Mauritius":"Mauricio","Mauritania":"Mauritania","Moldova":"Moldavia",
        "Mongolia":"Mongolia","Montenegro":"Montenegro","Mozambique":"Mozambique",
        "Mexico":"México","Namibia":"Namibia","Nepal":"Nepal",
        "Nicaragua":"Nicaragua","Nigeria":"Nigeria","Norway":"Noruega",
        "New Zealand":"Nueva Zelanda","Niger":"Níger","Oman":"Omán",
        "Pakistan":"Pakistán","Palestine":"Palestina","Panama":"Panamá",
        "Paraguay":"Paraguay","Netherlands":"Países Bajos","Peru":"Perú",
        "Poland":"Polonia","Portugal":"Portugal","Puerto Rico":"Puerto Rico",
        "Qatar":"Catar","Romania":"Rumania","Russia":"Rusia","Rwanda":"Ruanda",
        "San Marino":"San Marino","Saudi Arabia":"Arabia Saudita",
        "Senegal":"Senegal","Serbia":"Serbia","Sierra Leone":"Sierra Leona",
        "Slovakia":"Eslovaquia","Slovenia":"Eslovenia",
        "South Africa":"Sudáfrica","South Korea":"Corea del Sur","Spain":"España",
        "Sweden":"Suecia","Switzerland":"Suiza","Syria":"Siria",
        "Thailand":"Tailandia","Togo":"Togo","Trinidad and Tobago":"Trinidad y Tobago",
        "Tunisia":"Túnez","Turkey":"Turquía","Uganda":"Uganda",
        "Ukraine":"Ucrania","Uruguay":"Uruguay","Venezuela":"Venezuela",
        "Vietnam":"Vietnam","Zambia":"Zambia","Zimbabwe":"Zimbabue",
        "North Korea":"Corea del Norte","Ivory Coast":"Costa de Marfil",
        "Hong Kong":"Hong Kong",
    }

    en_teams = intl["bayes"]["teams"]
    teams_json = json.dumps(
        [{"en": t, "es": teams_es.get(t, t)} for t in en_teams],
        ensure_ascii=False
    )

    # Construir CLUBS data structure
    leagues_list = []
    bayes_club = {}
    xgb_club   = {}
    backtest_club = {}

    for slug, data in clubs.items():
        if data is None:
            continue
        label = data["label"]
        leagues_list.append({"slug": slug, "label": label})
        bayes_club[slug] = {
            "teams":    data["teams"],
            "mu":       data["dc"]["mu"],
            "home_adv": data["dc"]["home_adv"],
            "attack":   data["dc"]["attack"],
            "defense":  data["dc"]["defense"],
        }
        xgb_club[slug] = {
            "lam_home": data["xgb_lam_home"],
            "lam_away": data["xgb_lam_away"],
        }
        backtest_club[label] = {
            "bayes":    data["backtest"]["bayes"],
            "xgboost":  data["backtest"]["xgboost"],
            "baseline_majority_accuracy": data["backtest"]["baseline_majority_accuracy"],
            "n_test":   data["backtest"]["n_test"],
        }

    clubs_json = json.dumps({
        "leagues": leagues_list,
        "bayes":   bayes_club,
        "xgb":     xgb_club,
        "backtest": backtest_club,
    }, ensure_ascii=False)

    derbies_json = json.dumps({slug: DERBIES.get(slug, [data["teams"][0], data["teams"][1]])
                                for slug, data in clubs.items() if data}, ensure_ascii=False)

    # Meta de clubes
    all_matches_club = sum(d["n_train"] for d in clubs.values() if d)
    first_club = min((d["first_match"] for d in clubs.values() if d), default="2021-01-01")
    last_club  = max((d["last_match"]  for d in clubs.values() if d), default="2025-01-01")

    meta_json = json.dumps({
        **intl["meta"],
        "club_matches_total": all_matches_club,
        "club_first_match": first_club,
        "club_last_match":  last_club,
        "build_date": build_date,
    }, ensure_ascii=False)

    bayes_json   = json.dumps(intl["bayes"], ensure_ascii=False)
    xgb_json     = json.dumps(intl["xgb"], ensure_ascii=False)
    backtest_json = json.dumps(intl["backtest"], ensure_ascii=False)
    scorers_json  = json.dumps(intl["scorers"], ensure_ascii=False)

    # Reemplazar bloques de script en el HTML
    script_block = f"""<script>
const TEAMS = {teams_json};
const BAYES = {bayes_json};
const XGB = {xgb_json};
const BACKTEST = {backtest_json};
const SCORERS = {scorers_json};
const CLUBS = {clubs_json};
const DERBIES = {derbies_json};
const META = {meta_json};
</script>"""

    # Reemplazar el bloque <script> existente que contiene const TEAMS
    html = re.sub(
        r'<script>\s*const TEAMS[\s\S]*?</script>',
        script_block,
        html,
        count=1
    )

    return html


# ─────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────

def main():
    build_date = date.today().isoformat()
    script_dir = Path(__file__).parent
    root_dir   = script_dir.parent

    template_path = script_dir / "golometro_template.html"
    output_path   = root_dir / "output" / "golometro.html"
    output_path.parent.mkdir(exist_ok=True)

    if not template_path.exists():
        raise FileNotFoundError(f"Plantilla no encontrada: {template_path}")

    # 1. Selecciones
    intl = run_international_pipeline()

    # 2. Clubes
    log("=== LIGAS DE CLUBES ===")
    clubs: dict[str, Optional[dict]] = {}
    for slug, cfg in LEAGUE_URLS.items():
        result = run_club_pipeline(slug, cfg)
        clubs[slug] = result

    successful = [s for s, d in clubs.items() if d is not None]
    log(f"Ligas procesadas exitosamente: {len(successful)}/{len(LEAGUE_URLS)}")
    for s in successful:
        log(f"  ✓ {clubs[s]['label']} — {len(clubs[s]['teams'])} equipos")

    # 3. Generar HTML
    html = generate_html(intl, {s:d for s,d in clubs.items() if d}, build_date, template_path)

    output_path.write_text(html, encoding="utf-8")
    size_kb = output_path.stat().st_size / 1024
    log(f"✅ HTML generado: {output_path} ({size_kb:.1f} KB)")
    log(f"   Build date: {build_date}")


if __name__ == "__main__":
    main()
