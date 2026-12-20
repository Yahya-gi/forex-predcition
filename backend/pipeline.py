"""
FX Forecasting — pipeline complet, format cellules (#%%) exécutable cellule par cellule
(VS Code / Spyder / PyCharm) ou en bloc : python -m backend.pipeline [TICKER] [--fast]

Plan : 0 Config | 1 Données (stockage local incrémental) | 2 EDA | 3 INDICATEURS & KPI | 4 Dataset & anti-leakage
       5 Modèles | 6 Évaluation & validation | 7 Backtest | 8 Payload dashboard | 9 Orchestrateur
"""

#%%
# ═══════════════════════════════════════════════════════════════════════════
# SECTION 0 — CONFIGURATION (tout est centralisé : changer ici = tout suit)
# ═══════════════════════════════════════════════════════════════════════════
import os, sys, json, time, warnings, logging
from pathlib import Path
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("fx")

ROOT = Path(__file__).resolve().parent.parent
ART = Path(os.environ.get("FX_ARTIFACTS", ROOT / "artifacts"))
ART.mkdir(parents=True, exist_ok=True)

# Cinq paires (tickers Yahoo Finance standards). Reproductible sur n'importe quel autre ticker "XXXYYY=X".
PAIRS = {"EURUSD=X": "EUR/USD", "GBPUSD=X": "GBP/USD", "USDJPY=X": "USD/JPY",
         "USDCHF=X": "USD/CHF", "AUDUSD=X": "AUD/USD"}
DEFAULT_PAIR = "EURUSD=X"

# 1h x 730j = ~12 000 barres : maximum que Yahoo autorise en intrabar (5m = 60j seulement).
INTERVAL, PERIOD = "1h", "730d"
BARS_PER_DAY = {"5m": 288, "15m": 96, "30m": 48, "1h": 24, "1d": 1}
BARS_PER_YEAR = BARS_PER_DAY[INTERVAL] * 252      # annualisation cohérente avec INTERVAL

# Variables exogènes (corrélées au FX) : dollar index, VIX (risk-off), taux US 10 ans, or.
EXOG = {"DXY": "DX-Y.NYB", "VIX": "^VIX", "US10Y": "^TNX", "GOLD": "GC=F"}

SEED = 42
SPLIT = (0.70, 0.15, 0.15)   # train / val / test, STRICTEMENT chronologique
EMBARGO = 24                  # barres écartées entre splits (purge : évite le chevauchement d'infos)
LOOKBACK = 24                 # fenêtre LSTM (1 jour de barres)
COST_BPS = 1.0                # coût aller (spread ~1 pip ≈ 1 bp sur EUR/USD)
BAND = 0.02                   # zone neutre autour du seuil : en dessous de cette confiance -> pas de trade
np.random.seed(SEED)


#%%
# ═══════════════════════════════════════════════════════════════════════════
# SECTION 1 — RÉCUPÉRATION & NETTOYAGE DES DONNÉES (Yahoo Finance)
# Volume : ~12k barres FX + 4 séries exogènes + 10 ans de daily (contexte de régime).
# Justification : plus d'observations = moins de sur-apprentissage ; l'exogène apporte
# un signal macro ; le daily long donne la tendance de fond que 2 ans de 1h ne voient pas.
# ═══════════════════════════════════════════════════════════════════════════
try:
    from . import store, bands, trust
except ImportError:               # exécution directe, cellule par cellule (dossier backend dans le path)
    import store, bands, trust


def clean_ohlc(raw):
    """Nettoyage : doublons, UTC, prix invalides, ticks aberrants (spike qui revient)."""
    rep = {"raw_rows": int(len(raw))}
    df = raw[~raw.index.duplicated(keep="last")].sort_index()
    rep["duplicates_removed"] = int(len(raw) - len(df))
    df.index = pd.to_datetime(df.index, utc=True)
    df = df[["Open", "High", "Low", "Close"]].astype(float)      # le volume FX est nul chez Yahoo
    bad = (df <= 0).any(axis=1) | (df["High"] < df["Low"]) | df.isna().any(axis=1)
    rep["invalid_removed"] = int(bad.sum()); df = df[~bad]
    r = np.log(df["Close"]).diff()
    sig = 1.4826 * (r - r.median()).abs().median()               # écart-type robuste (MAD)
    spike = (r.abs() > 8 * sig) & (np.sign(r) * np.sign(r.shift(-1)) < 0) & (r.shift(-1).abs() > 0.5 * r.abs())
    rep["spikes_removed"] = int(spike.sum()); df = df[~spike]
    gaps = df.index.to_series().diff() > 2 * pd.Timedelta(INTERVAL)
    rep.update(clean_rows=int(len(df)), gaps_gt_2bars=int(gaps.sum()),
               zero_return_pct=float((np.log(df["Close"]).diff() == 0).mean() * 100),
               start=str(df.index[0]), end=str(df.index[-1]))
    return df, rep


def load_exog(idx, period=PERIOD, refresh=True):
    """Rendements exogènes alignés sur l'index FX. On propage le NIVEAU (ffill) puis on différencie :
    propager des rendements répéterait le même mouvement sur plusieurs barres."""
    cols = {}
    for name, tk in EXOG.items():
        try:
            c = store.load_or_refresh(tk, INTERVAL, [period, "365d", "60d"], refresh)["Close"].dropna()
            c.index = pd.to_datetime(c.index, utc=True)
            c = c[~c.index.duplicated()].sort_index()
            lvl = c.reindex(idx, method="ffill", limit=24)
            cols[f"x_{name}"] = np.log(lvl).diff().fillna(0.0)
        except Exception as e:
            log.warning("exogène %s indisponible (%s) -> ignorée", name, e)
    return pd.DataFrame(cols, index=idx)


def daily_context(ticker, idx, refresh=True):
    """Contexte de régime (10 ans de daily). Décalé de +1 jour : la barre daily du jour D n'est
    complète qu'à la fin de D -> utilisable seulement à partir de D+1 (sinon : data leakage)."""
    try:
        c = store.load_or_refresh(ticker, "1d", ["10y", "5y", "2y"], refresh)["Close"].dropna()
        c.index = pd.to_datetime(c.index, utc=True).normalize()
        f = pd.DataFrame({"d_dist_sma200": np.log(c / c.rolling(200).mean()),
                          "d_vol20": np.log(c).diff().rolling(20).std(),
                          "d_ret5": np.log(c / c.shift(5))})
        f = f[~f.index.duplicated()]
        f.index = f.index + pd.Timedelta(days=1)
        day = idx.normalize()
        return f.reindex(f.index.union(day.unique())).ffill().reindex(day).set_axis(idx)
    except Exception as e:
        log.warning("contexte daily indisponible (%s) -> ignoré", e)
        return pd.DataFrame(index=idx)


def fetch_all(ticker, period=PERIOD, refresh=True):
    """Lit le stockage local (data/raw) et ne télécharge QUE les nouvelles barres si refresh=True."""
    raw = store.load_or_refresh(ticker, INTERVAL, [period, "365d", "60d"], refresh)
    df, rep = clean_ohlc(raw)
    return df, load_exog(df.index, period, refresh), daily_context(ticker, df.index, refresh), rep


#%%
# ═══════════════════════════════════════════════════════════════════════════
# SECTION 2 — EDA STATISTIQUE (chiffres exportés vers le dashboard, pas de plots lourds)
# ═══════════════════════════════════════════════════════════════════════════
def eda_stats(df):
    from statsmodels.tsa.stattools import adfuller
    from statsmodels.stats.diagnostic import acorr_ljungbox
    from scipy import stats
    r = np.log(df["Close"]).diff().dropna()
    adf = adfuller(r)
    lb = lambda x: float(acorr_ljungbox(x, lags=[24], return_df=True)["lb_pvalue"].iloc[0])
    return {"adf_stat": float(adf[0]), "adf_p": float(adf[1]),          # p<0.05 -> rendements stationnaires
            "ljungbox_p_returns": lb(r),                                  # p<0.05 -> autocorrélation linéaire exploitable
            "ljungbox_p_squared": lb(r ** 2),                             # p<0.05 -> clustering de volatilité (motive GARCH)
            "skew": float(r.skew()), "kurtosis": float(r.kurt()),         # kurtosis >> 0 -> queues épaisses (≠ normale)
            "jarque_bera_p": float(stats.jarque_bera(r)[1])}


#%%
# ╔═════════════════════════════════════════════════════════════════════════╗
# ║  SECTION 3 — INDICATEURS & KPI  (section dédiée, regroupée, commentée)   ║
# ╚═════════════════════════════════════════════════════════════════════════╝
# 3A. INDICATEURS TECHNIQUES. Chacun est normalisé par le prix (invariant d'échelle) -> comparables entre paires.
INDICATORS = {}


def indicator(group, why):
    def deco(fn):
        INDICATORS[fn.__name__] = {"fn": fn, "group": group, "why": why}
        return fn
    return deco


def _ret(df): return np.log(df["Close"]).diff()


@indicator("Autocorrélation", "Rendements retardés : accès direct au passé récent (microstructure, rebond bid-ask).")
def ret_lags(df): return pd.DataFrame({f"ret_l{k}": _ret(df).shift(k) for k in range(5)})


@indicator("Momentum", "Rendement cumulé 24h/120h : tendance court/moyen terme (momentum vs retour à la moyenne).")
def mom(df):
    c = df["Close"]; return pd.DataFrame({"mom_24": np.log(c / c.shift(24)), "mom_120": np.log(c / c.shift(120))})


@indicator("Momentum", "RSI(14, Wilder) : surachat >70 / survente <30 ; signal non linéaire de retournement.")
def rsi_14(df):
    d = df["Close"].diff()
    up = d.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    return (100 - 100 / (1 + up / dn.replace(0, np.nan))).rename("rsi_14")


@indicator("Momentum", "MACD (EMA12-EMA26, signal 9) / prix : accélération de la tendance ; l'histogramme anticipe les croisements.")
def macd(df):
    c = df["Close"]; m = (c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()) / c
    s = m.ewm(span=9, adjust=False).mean(); return pd.DataFrame({"macd": m, "macd_signal": s, "macd_hist": m - s})


@indicator("Retour à la moyenne", "Bollinger %b et largeur : position dans la bande (extrêmes) et compression de volatilité.")
def bollinger(df):
    c = df["Close"]; mid = c.rolling(20).mean(); sd = c.rolling(20).std().replace(0, np.nan)
    return pd.DataFrame({"bb_pct_b": (c - mid) / (4 * sd) + 0.5, "bb_width": 4 * sd / mid})


@indicator("Retour à la moyenne", "Distance à la SMA50 : force de rappel vers la moyenne.")
def dist_sma50(df): return np.log(df["Close"] / df["Close"].rolling(50).mean()).rename("dist_sma50")


@indicator("Volatilité", "ATR(14)/prix : amplitude réelle (gaps inclus) ; dimensionne le risque et le stop.")
def atr_14(df):
    pc = df["Close"].shift(1)
    tr = pd.concat([df["High"] - df["Low"], (df["High"] - pc).abs(), (df["Low"] - pc).abs()], axis=1).max(axis=1)
    return (tr.ewm(alpha=1 / 14, adjust=False).mean() / df["Close"]).rename("atr_14")


@indicator("Volatilité", "Vol réalisée 24h et ratio court/long (6h/24h) : détecte les changements de régime de volatilité.")
def vol(df):
    r = _ret(df); v24 = r.rolling(24).std()
    return pd.DataFrame({"vol_24": v24, "vol_ratio": r.rolling(6).std() / v24.replace(0, np.nan)})


@indicator("Volatilité", "Range (H-L)/C de la barre : intensité intra-barre, complète la vol close-to-close.")
def range_pct(df): return ((df["High"] - df["Low"]) / df["Close"]).rename("range_pct")


@indicator("Saisonnalité", "Heure/jour (sin/cos) + chevauchement Londres-NY (13-17h UTC) : le FX est dominé par les sessions.")
def session(df):
    h, d = df.index.hour, df.index.dayofweek
    return pd.DataFrame({"hour_sin": np.sin(2 * np.pi * h / 24), "hour_cos": np.cos(2 * np.pi * h / 24),
                         "dow_sin": np.sin(2 * np.pi * d / 5), "dow_cos": np.cos(2 * np.pi * d / 5),
                         "ldn_ny_overlap": ((h >= 13) & (h < 17)).astype(float)}, index=df.index)


EXTRA_WHY = {"x_*": "Rendements DXY/VIX/US10Y/Or : contexte macro & appétit pour le risque (co-mouvements avec le FX).",
             "d_*": "Contexte daily 10 ans (SMA200, vol 20j, ret 5j) décalé +1j : régime de fond sans leakage.",
             "garch_vol": "Prévision GARCH(1,1) de la volatilité de la barre suivante (entrée du LSTM/LightGBM)."}


def build_features(df):
    parts = []
    for name, spec in INDICATORS.items():
        out = spec["fn"](df); parts.append(out.to_frame(name) if isinstance(out, pd.Series) else out)
    return pd.concat(parts, axis=1).replace([np.inf, -np.inf], np.nan)


def build_matrix(df, exog, daily):
    return build_features(df).join(exog).join(daily)


# 3B. KPI — chaque KPI a une explication (exportée en JSON pour les infobulles du dashboard).
KPI_DOC = {
    "last_price": "Dernier cours : point de départ de toute projection.",
    "period_return_pct": "Rendement sur la période : contexte de tendance (pas un signal).",
    "ann_vol_pct": "Volatilité annualisée : taille du risque ; base du dimensionnement de position.",
    "max_drawdown_pct": "Pire baisse pic->creux : risque de ruine historique de la série.",
    "kurtosis": "Kurtosis >0 : queues épaisses ; la loi normale (Black-Scholes) sous-estime les chocs.",
    "accuracy": "Part de directions correctes. À comparer à la classe majoritaire, pas à 50%.",
    "balanced_accuracy": "Moyenne des rappels haut/bas : insensible au déséquilibre de classes.",
    "recall_up": "Sensibilité haussière : part des vraies hausses détectées.",
    "recall_down": "Sensibilité baissière : part des vraies baisses détectées. Un écart fort avec recall_up = biais directionnel.",
    "auc": "ROC-AUC : qualité du classement des probabilités, indépendante du seuil (0.5 = hasard).",
    "mcc": "Matthews corr. : corrélation prédiction/réalité, robuste au déséquilibre (0 = hasard).",
    "p_value": "Test binomial vs 50% : p<0.05 = la précision n'est probablement pas due au hasard.",
    "rmse": "Erreur quadratique du rendement prédit (pénalise les gros écarts).",
    "mae": "Erreur absolue moyenne du rendement prédit.",
    "sharpe": "Rendement/risque annualisé de la stratégie, coûts inclus. >1 = intéressant, >0 = minimum.",
    "total_return_pct": "Performance cumulée nette de coûts sur le test.",
    "win_rate": "Part des barres gagnantes quand en position.",
    "profit_factor": "Gains bruts / pertes brutes. >1 = rentable.",
    "n_trades": "Nombre de changements de position : proxy du coût de transaction payé.",
    "exposure": "Part du temps en position : faible = sélectif.",
    "garch_persistence": "alpha+beta : mémoire de la volatilité (proche de 1 = chocs très persistants).",
    "garch_qlike_gain": "Gain QLIKE vs vol constante : >0 = GARCH prévoit mieux le risque qu'une vol fixe.",
}


def market_kpis(df):
    r = _ret(df).dropna(); c = df["Close"]
    return {"last_price": float(c.iloc[-1]), "period_return_pct": float((c.iloc[-1] / c.iloc[0] - 1) * 100),
            "ann_vol_pct": float(r.std() * np.sqrt(BARS_PER_YEAR) * 100),
            "max_drawdown_pct": float((c / c.cummax() - 1).min() * 100),
            "skew": float(r.skew()), "kurtosis": float(r.kurt()), "n_bars": int(len(c))}


#%%
# ═══════════════════════════════════════════════════════════════════════════
# SECTION 4 — DATASET, SPLIT CHRONOLOGIQUE & TESTS ANTI-LEAKAGE
# Cible : rendement de la barre SUIVANTE (y_ret) ; direction y_dir = 1 si >0.
# On exclut les cibles qui traversent un week-end/gap (non prédictibles) et les rendements nuls (barres figées).
# ═══════════════════════════════════════════════════════════════════════════
def make_target(df):
    y = _ret(df).shift(-1)
    t = df.index.to_series()
    y[((t.shift(-1) - t) > 2 * pd.Timedelta(INTERVAL)).values] = np.nan
    y[y == 0] = np.nan
    return y.rename("y_ret")


def chrono_masks(index):
    n = len(index); a, b = int(n * SPLIT[0]), int(n * (SPLIT[0] + SPLIT[1]))
    cuts = (index[a - 1], index[a + EMBARGO], index[b - 1], index[b + EMBARGO])
    return (index <= cuts[0]), ((index >= cuts[1]) & (index <= cuts[2])), (index >= cuts[3])


GARCH_ORDER = ["mu", "omega", "alpha[1]", "beta[1]", "nu"]   # ordre arch : moyenne, variance, loi t


def garch_fit(r_train):
    from arch import arch_model
    res = arch_model(r_train.dropna() * 100, vol="GARCH", p=1, q=1, dist="t").fit(disp="off")  # ×100 : stabilité de l'optimiseur
    return {k: float(v) for k, v in res.params.items()}


def garch_next_vol(df, params):
    """σ(t+1|t) : prévision à UNE barre, calculée avec l'info ≤ t seulement. Paramètres figés (fit sur train)."""
    from arch import arch_model
    r100 = (_ret(df) * 100).dropna()
    am = arch_model(r100, vol="GARCH", p=1, q=1, dist="t")
    cond = am.fix([params[k] for k in GARCH_ORDER]).conditional_volatility
    nxt = np.sqrt(params["omega"] + params["alpha[1]"] * (r100 - params["mu"]) ** 2 + params["beta[1]"] * cond ** 2) / 100
    return nxt.reindex(df.index).rename("garch_vol")


def leakage_tests(df, ds, feats, m_tr, m_va):
    """Chaque test = un risque différent. Un échec doit bloquer la validation du modèle."""
    import lightgbm as lgb
    out = []
    # 1) Lookahead : recalculer les features sur des données tronquées doit donner les MÊMES valeurs.
    cut = int(len(df) * 0.6)
    f_full, f_cut = build_features(df), build_features(df.iloc[:cut])
    ok = np.allclose(f_full.loc[f_cut.index[-5:]].values, f_cut.iloc[-5:].values, equal_nan=True)
    out.append({"name": "Lookahead (features recalculées sur données tronquées)", "passed": bool(ok),
                "detail": "Identiques" if ok else "Une feature utilise le futur !"})
    # 2) Ordre chronologique + embargo.
    i_tr, i_va, i_te = ds.index[m_tr], ds.index[m_va], ds.index[chrono_masks(ds.index)[2]]
    ok = i_tr.max() < i_va.min() and i_va.max() < i_te.min()
    out.append({"name": "Split chronologique + embargo", "passed": bool(ok), "detail": f"train<val<test, embargo={EMBARGO} barres"})
    # 3) Corrélation feature/cible anormalement haute = fuite probable.
    mx = ds.loc[m_tr, feats].corrwith(ds.loc[m_tr, "y_ret"]).abs()
    out.append({"name": "Corrélation feature↔cible < 0.20", "passed": bool(mx.max() < 0.20),
                "detail": f"max={mx.max():.3f} ({mx.idxmax()})"})
    # 4) Labels permutés : le modèle ne doit PAS faire mieux que le hasard (sinon pipeline/validation biaisés).
    rng = np.random.default_rng(SEED); y = (ds["y_ret"] > 0).astype(int)
    m = lgb.LGBMClassifier(n_estimators=100, random_state=SEED, verbose=-1).fit(ds.loc[m_tr, feats], rng.permutation(y[m_tr].values))
    acc = float((m.predict(ds.loc[m_va, feats]) == y[m_va].values).mean())
    out.append({"name": "Labels permutés ≈ hasard", "passed": abs(acc - 0.5) < 0.05, "detail": f"acc={acc:.3f}"})
    # 5) Hygiène : NaN/inf, doublons d'index.
    ok = bool(np.isfinite(ds[feats].values).all() and ds.index.is_unique)
    out.append({"name": "Pas de NaN/inf/doublons", "passed": ok, "detail": "OK" if ok else "Données sales"})
    # 6) Autres risques (non automatisables, rappelés pour mémoire) :
    out.append({"name": "Rappel : sur-ajustement du test", "passed": True,
                "detail": "Le test n'est lu qu'UNE fois ; grille & seuil choisis sur train/val uniquement."})
    return out


#%%
# ═══════════════════════════════════════════════════════════════════════════
# SECTION 5 — MODÈLES (pour chacun : CE QUE l'on modélise et POURQUOI)
# ═══════════════════════════════════════════════════════════════════════════
MODEL_DOC = {
    "Majorité": {"target": "Direction de la barre suivante", "why": "Plancher : toujours la classe la plus fréquente du train. Toute accuracy doit le dépasser."},
    "Persistance (RW)": {"target": "Direction = signe du dernier rendement", "why": "Marche aléatoire adaptée à la direction (RW pur prédit 0 : RMSE de référence). <50% = rebond bid-ask."},
    "ARIMA": {"target": "Rendement suivant (linéaire)", "why": "Teste l'hypothèse d'efficience : si la structure linéaire du passé ne bat pas la RW, pas d'information exploitable."},
    "GARCH": {"target": "Volatilité (variance conditionnelle) — PAS le rendement", "why": "Capture le clustering de volatilité ; sert au risque, aux bandes de prévision et d'entrée aux modèles ML."},
    "LightGBM": {"target": "P(hausse) + rendement suivant", "why": "Arbres boostés : interactions non linéaires entre indicateurs, robuste, rapide, interprétable (importance)."},
    "LSTM": {"target": "P(hausse) sur séquence de 24 barres", "why": "Mémoire séquentielle : dynamiques temporelles que les features figées captent mal."},
    "Ensemble": {"target": "Moyenne des P(hausse) LightGBM+LSTM", "why": "Réduit la variance des modèles ; souvent plus stable hors-échantillon."},
}


def cls_metrics(y, yhat, proba=None):
    from sklearn.metrics import balanced_accuracy_score, recall_score, precision_score, matthews_corrcoef, roc_auc_score
    from scipy.stats import binomtest
    y, yhat = np.asarray(y), np.asarray(yhat)
    m = {"n": int(len(y)), "accuracy": float((y == yhat).mean()),
         "balanced_accuracy": float(balanced_accuracy_score(y, yhat)),
         "recall_up": float(recall_score(y, yhat, pos_label=1, zero_division=0)),
         "recall_down": float(recall_score(y, yhat, pos_label=0, zero_division=0)),
         "precision_up": float(precision_score(y, yhat, pos_label=1, zero_division=0)),
         "mcc": float(matthews_corrcoef(y, yhat)), "pct_pred_up": float(yhat.mean()),
         "p_value": float(binomtest(int((y == yhat).sum()), len(y), 0.5).pvalue)}
    if proba is not None and len(set(y)) > 1:
        m["auc"] = float(roc_auc_score(y, proba))
    return m


def reg_metrics(y, yhat):
    return {"rmse": float(np.sqrt(np.mean((np.asarray(y) - np.asarray(yhat)) ** 2))),
            "mae": float(np.mean(np.abs(np.asarray(y) - np.asarray(yhat))))}


def best_threshold(y, p):
    """Seuil de décision tuné sur VALIDATION (maximise balanced accuracy) : corrige un biais directionnel."""
    from sklearn.metrics import balanced_accuracy_score
    g = np.arange(0.40, 0.601, 0.005)
    s = [balanced_accuracy_score(y, (p > t).astype(int)) - 0.0005 * abs(t - 0.5) for t in g]
    return float(g[int(np.argmax(s))])


def train_arima(y_train, fast):
    """ARIMA(p,0,q) sur les rendements (d=0 : déjà stationnaires, cf. ADF). Ordre choisi par AIC."""
    from statsmodels.tsa.arima.model import ARIMA
    import itertools
    warnings.simplefilter("ignore")
    y = np.asarray(y_train)[-3000:]; rng = range(2) if fast else range(3); best = (np.inf, (0, 0, 0), None)
    for p, q in itertools.product(rng, rng):
        try:
            res = ARIMA(y, order=(p, 0, q)).fit()
            if res.aic < best[0]: best = (res.aic, (p, 0, q), res)
        except Exception:
            continue
    return best[2], best[1]


def train_lgbm(Xtr, ytr_dir, ytr_ret, fast):
    """Grid Search avec validation croisée temporelle (TimeSeriesSplit + gap) : jamais de futur dans le fit."""
    import lightgbm as lgb
    from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
    grid = ({"num_leaves": [15], "learning_rate": [0.05], "n_estimators": [150], "min_child_samples": [100]} if fast else
            {"num_leaves": [7, 15, 31], "learning_rate": [0.03, 0.08], "n_estimators": [150, 300], "min_child_samples": [50, 150]})
    base = dict(subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, random_state=SEED, verbose=-1)
    gs = GridSearchCV(lgb.LGBMClassifier(**base), grid, cv=TimeSeriesSplit(3, gap=EMBARGO), scoring="roc_auc", n_jobs=1)
    gs.fit(Xtr, ytr_dir)
    sd = float(np.std(ytr_ret)); reg = lgb.LGBMRegressor(**base, **gs.best_params_).fit(Xtr, np.clip(ytr_ret, -5 * sd, 5 * sd))
    return gs.best_estimator_, reg, gs.best_params_, float(gs.best_score_)


def _lstm_net(nf, h=32):
    import torch.nn as nn
    class Net(nn.Module):
        def __init__(self):
            super().__init__(); self.lstm = nn.LSTM(nf, h, batch_first=True); self.drop = nn.Dropout(0.2); self.fc = nn.Linear(h, 1)
        def forward(self, x):
            o, _ = self.lstm(x); return self.fc(self.drop(o[:, -1])).squeeze(-1)
    return Net()


def make_seq(Xs, pos, L=LOOKBACK):
    from numpy.lib.stride_tricks import sliding_window_view
    W = sliding_window_view(Xs, L, axis=0).transpose(0, 2, 1)      # (n-L+1, L, F)
    pos = np.asarray(pos); ok = pos >= L - 1
    return W[pos[ok] - (L - 1)].astype(np.float32), ok


def train_lstm(Xtr, ytr, Xva, yva, nf, epochs):
    """LSTM 1 couche (32 unités), BCE, early stopping sur la perte de validation (patience 4)."""
    import torch, torch.nn as nn
    torch.manual_seed(SEED)
    net = _lstm_net(nf); opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-5); lf = nn.BCEWithLogitsLoss()
    Xt, yt, Xv, yv = torch.tensor(Xtr), torch.tensor(ytr, dtype=torch.float32), torch.tensor(Xva), torch.tensor(yva, dtype=torch.float32)
    best, state, pat, ep = 1e9, None, 0, 0
    for ep in range(epochs):
        net.train(); perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), 256):
            b = perm[i:i + 256]; opt.zero_grad(); lf(net(Xt[b]), yt[b]).backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
        net.eval()
        with torch.no_grad(): vl = lf(net(Xv), yv).item()
        if vl < best - 1e-4: best, state, pat = vl, {k: v.clone() for k, v in net.state_dict().items()}, 0
        else:
            pat += 1
            if pat >= 4: break
    if state: net.load_state_dict(state)
    return net, {"val_loss": float(best), "epochs": ep + 1}


def lstm_proba(net, X):
    import torch
    net.eval()
    with torch.no_grad(): return torch.sigmoid(net(torch.tensor(X))).numpy()


#%%
# ═══════════════════════════════════════════════════════════════════════════
# SECTION 6 — ÉVALUATION, CRITÈRES DE VALIDATION & AIDE AU DÉBOGAGE
# ═══════════════════════════════════════════════════════════════════════════
def signals(p, thr, band=BAND):
    return np.where(p > thr + band, 1, np.where(p < thr - band, -1, 0))


def backtest(pos, y_ret, cost_bps=None):
    """pnl_t = position_t × rendement_{t+1} − coût × |Δposition|. Rendements log -> cumul additif."""
    pos, y = np.asarray(pos, float), np.asarray(y_ret)
    turn = np.abs(np.diff(pos, prepend=0.0)); pnl = pos * y - turn * (COST_BPS if cost_bps is None else cost_bps) / 1e4
    eq = np.cumsum(pnl); curve = np.exp(eq); act = pos != 0
    gp, gl = pnl[pnl > 0].sum(), -pnl[pnl < 0].sum()
    return {"total_return_pct": float((curve[-1] - 1) * 100),
            "sharpe": float(pnl.mean() / pnl.std() * np.sqrt(BARS_PER_YEAR)) if pnl.std() > 0 else 0.0,
            "max_drawdown_pct": float((curve / np.maximum.accumulate(curve) - 1).min() * 100),
            "win_rate": float((pnl[act] > 0).mean()) if act.any() else 0.0,
            "profit_factor": float(gp / gl) if gl > 0 else None,
            "n_trades": int((turn > 0).sum()), "exposure": float(act.mean())}, curve


def validate(m, bt, maj_acc, gap, leak_ok):
    """Critères de validation. Un modèle FX 1h réaliste : accuracy 51-54%. >60% = suspect (leakage)."""
    checks = [("Accuracy > majorité + 0.5 pt", m["accuracy"] > maj_acc + 0.005),
              ("p-value < 0.05 (vs 50%)", m["p_value"] < 0.05),
              ("Recalls haut & bas ≥ 0.45", min(m["recall_up"], m["recall_down"]) >= 0.45),
              ("Écart recalls < 0.15", abs(m["recall_up"] - m["recall_down"]) < 0.15),
              ("MCC > 0.02", m["mcc"] > 0.02), ("AUC > 0.52", m.get("auc", 1) > 0.52),
              ("Sharpe net de coûts > 0", bt["sharpe"] > 0),
              ("Écart train-test < 5 pts", gap < 0.05), ("Tests anti-leakage OK", leak_ok),
              ("Accuracy < 60% (sinon suspect)", m["accuracy"] < 0.60)]
    s = sum(ok for _, ok in checks) / len(checks)
    return {"checks": [{"name": n, "ok": bool(o)} for n, o in checks], "score": s,
            "verdict": "VALIDÉ" if s >= 0.8 else "À AMÉLIORER" if s >= 0.5 else "REJETÉ"}


def debug_hints(m, gap):
    h = []
    if abs(m["recall_up"] - m["recall_down"]) > 0.15 or not 0.3 < m["pct_pred_up"] < 0.7:
        h.append("Biais directionnel : retuner le seuil sur validation, class_weight='balanced', calibrer (isotonic), vérifier l'équilibre des classes.")
    if m["accuracy"] < 0.51:
        h.append("Signal quasi nul : ajouter des features (exogènes, sessions), allonger l'horizon (4h/1j), ou cibler la volatilité (plus prévisible).")
    if gap > 0.05:
        h.append("Sur-apprentissage : réduire num_leaves/hidden, augmenter min_child_samples/dropout/weight_decay, moins de features.")
    if m["accuracy"] > 0.60:
        h.append("Précision >60% en FX intraday : chercher une fuite (cible décalée, scaler fit sur tout le jeu, feature du futur).")
    if m.get("auc", 0.5) < 0.52:
        h.append("AUC ≈ 0.5 : les probabilités ne classent pas mieux que le hasard ; le seuil ne peut pas corriger cela.")
    return h or ["Aucun signal d'alerte majeur. Confirmer en walk-forward sur d'autres périodes/paires avant toute décision."]


#%%
# ═══════════════════════════════════════════════════════════════════════════
# SECTION 7 — SAUVEGARDE / CHARGEMENT & PRÉDICTION (utilisé par l'API : bouton « Prédire »)
# ═══════════════════════════════════════════════════════════════════════════
def _safe(o):
    if isinstance(o, dict): return {str(k): _safe(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [_safe(v) for v in o]
    if isinstance(o, (np.floating, float)): return float(o) if np.isfinite(o) else None
    if isinstance(o, (np.integer,)): return int(o)
    if isinstance(o, (np.bool_,)): return bool(o)
    if isinstance(o, np.ndarray): return _safe(o.tolist())
    return o


def art_dir(ticker): d = ART / ticker.replace("=", "_"); d.mkdir(parents=True, exist_ok=True); return d


def is_trained(ticker): return (art_dir(ticker) / "current.json").exists()


def current_dir(ticker):
    """Dossier de la version « championne » (pointée par current.json)."""
    f = art_dir(ticker) / "current.json"
    if not f.exists(): raise FileNotFoundError(f"{ticker} non entraîné")
    return art_dir(ticker) / "versions" / json.loads(f.read_text())["version"]


def load_artifacts(ticker):
    import joblib
    d = current_dir(ticker)
    a = {"meta": json.loads((d / "meta.json").read_text()), "clf": joblib.load(d / "lgbm_clf.joblib"),
         "scaler": joblib.load(d / "scaler.joblib"), "lstm": None,
         "bands": joblib.load(d / "bands.joblib") if (d / "bands.joblib").exists() else None}
    if (d / "lstm.pt").exists():
        try:
            import torch
            net = _lstm_net(len(a["meta"]["features"])); net.load_state_dict(torch.load(d / "lstm.pt")); a["lstm"] = net
        except Exception as e:
            log.warning("LSTM non chargé (%s)", e)
    return a


def garch_cone(sig1, g, H):
    om, pers = g["omega"], g["alpha[1]"] + g["beta[1]"]; v1 = (sig1 * 100) ** 2
    vinf = om / (1 - pers) if pers < 1 else v1
    return np.sqrt(np.cumsum([vinf + pers ** h * (v1 - vinf) for h in range(H)])) / 100


def live_frames(ticker, meta, refresh=True, tail=3000):
    """Matrice de features « live » : indicateurs RECALCULÉS à partir des données locales (+ refresh incrémental)."""
    df, exog, daily, _ = fetch_all(ticker, refresh=refresh)
    df = df.tail(tail); F = build_matrix(df, exog.reindex(df.index), daily.reindex(df.index))
    F["garch_vol"] = garch_next_vol(df, meta["garch"])
    for c in meta["features"]:
        if c not in F: F[c] = 0.0
    return df, F


def predict_from_matrix(art, df, F, model="Ensemble", horizon=12, conf=0.9, band=BAND):
    """Signal 1 barre (probabilité + seuil tuné) ; bande CONFORME multi-horizon (qband, médiane = trajectoire) ;
    cône GARCH (cone) en alternative. μ₁ ≈ 2(p−seuil)·E|r|, E|r| = σ₁·√(2/π) (signe cohérent avec le signal)."""
    from scipy.stats import norm
    meta = art["meta"]; Fv = F[meta["features"]].dropna().tail(LOOKBACK)
    if len(Fv) < LOOKBACK: raise ValueError("Historique insuffisant pour prédire")
    probs = {"LightGBM": float(art["clf"].predict_proba(Fv.tail(1))[:, 1][0])}
    if art["lstm"] is not None:
        Xs = np.clip(art["scaler"].transform(Fv), -5, 5).astype(np.float32)
        probs["LSTM"] = float(lstm_proba(art["lstm"], Xs[None])[0]); probs["Ensemble"] = (probs["LightGBM"] + probs["LSTM"]) / 2
    else:
        probs["Ensemble"] = probs["LightGBM"]
    if model not in probs: model = "LightGBM"
    p, thr = probs[model], meta["thresholds"].get(model, 0.5)
    sig = 1 if p > thr + band else -1 if p < thr - band else 0
    s1 = float(F["garch_vol"].iloc[-1]); last = float(df["Close"].iloc[-1]); mu = 2 * (p - thr) * s1 * np.sqrt(2 / np.pi)
    H = int(min(max(1, horizon), 24)); z = float(norm.ppf((1 + conf) / 2)); cum = garch_cone(s1, meta["garch"], H)
    cone = [{"h": i + 1, "mid": last * np.exp(mu), "lo": last * np.exp(mu - z * c), "hi": last * np.exp(mu + z * c)} for i, c in enumerate(cum)]
    qband = bands.predict_band(art["bands"], Fv.tail(1), last, conf, H) if art.get("bands") else []
    return _safe({"asof": str(df.index[-1]), "last_price": last, "model": model, "prob_up": p, "probs": probs,
                  "threshold": thr, "band": band, "signal": {1: "LONG", -1: "SHORT", 0: "NEUTRE"}[sig],
                  "expected_return_bp": mu * 1e4, "vol_next_bp": s1 * 1e4, "horizon": H, "confidence": conf,
                  "cone": cone, "qband": qband, "generated_at": time.strftime("%Y-%m-%d %H:%M:%S")})


def predict_latest(ticker, model=None, horizon=12, conf=0.9, band=BAND, refresh=True):
    art = load_artifacts(ticker); df, F = live_frames(ticker, art["meta"], refresh)
    return predict_from_matrix(art, df, F, model or art["meta"].get("best_model", "Ensemble"), horizon, conf, band)


#%%
# ═══════════════════════════════════════════════════════════════════════════
# SECTION 8 — DONNÉES DES 4 GRAPHIQUES DU DASHBOARD
#  1) Série complète + prévision (bouton Prédire)   2) Courbes de capital (test) vs Buy&Hold
#  3) Volatilité GARCH vs réalisée                  4) Comparaison des modèles (barres de métriques)
# ═══════════════════════════════════════════════════════════════════════════
def _stamps(idx, k): return list(idx[::k].strftime("%Y-%m-%d %H:%M"))


def chart_payload(df, ds, m_te, curves, n_price=4000, n_test=700):
    kp = max(1, len(df) // n_price); k = max(1, int(m_te.sum()) // n_test); te = ds[m_te]
    price = [[t, round(float(v), 6)] for t, v in zip(_stamps(df.index, kp), df["Close"].values[::kp])]
    return {"price": {"series": price, "test_start": str(te.index[0])},
            "equity": {"t": _stamps(te.index, k), "series": {n: np.round(c[::k], 5) for n, c in curves.items()}},
            "vol": {"t": _stamps(te.index, k), "garch": np.round(te["garch_vol"].values[::k] * 100, 5),
                    "realized": np.round(te["vol_24"].values[::k] * 100, 5)}}


#%%
# ═══════════════════════════════════════════════════════════════════════════
# SECTION 9 — ORCHESTRATEUR : run_pipeline(ticker) — reproductible sur toute paire
# ═══════════════════════════════════════════════════════════════════════════
LAST_CTX = {}     # contexte du dernier entraînement (lu par lifecycle pour comparer champion/challenger)


def run_pipeline(ticker=DEFAULT_PAIR, progress=None, fast=False, frames=None, out_dir=None, version="v001", refresh=True):
    """Entraîne UNE version candidate dans out_dir. La promotion (champion/challenger) est gérée par lifecycle.train."""
    import joblib
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import balanced_accuracy_score
    t0 = time.time(); P = lambda p, s: (log.info("[%3d%%] %s", p, s), progress and progress(p, s))
    d = Path(out_dir) if out_dir else art_dir(ticker) / "versions" / version; d.mkdir(parents=True, exist_ok=True)

    P(3, "Données : refresh incrémental du stockage local (FX, exogènes, daily)")
    df, exog, daily, quality = frames if frames else fetch_all(ticker, refresh=refresh)
    P(20, "EDA & indicateurs")
    eda = eda_stats(df); mk = market_kpis(df)
    F = build_matrix(df, exog, daily); y = make_target(df)
    ds0 = F.join(y).dropna()
    if len(ds0) < 600: raise ValueError(f"Pas assez de données exploitables ({len(ds0)})")
    P(28, "GARCH (volatilité)")
    tr0, _, _ = chrono_masks(ds0.index)
    g = garch_fit(_ret(df)[:ds0.index[tr0][-1]])
    F["garch_vol"] = garch_next_vol(df, g)
    ds = F.join(y).dropna(); feats = [c for c in ds.columns if c != "y_ret"]
    m_tr, m_va, m_te = chrono_masks(ds.index)
    yd = (ds["y_ret"] > 0).astype(int).values; yr = ds["y_ret"].values
    X = ds[feats]; Xtr, Xva, Xte = X[m_tr], X[m_va], X[m_te]

    P(36, "Tests anti-leakage")
    leaks = leakage_tests(df, ds, feats, m_tr, m_va); leak_ok = all(t["passed"] for t in leaks)

    P(42, "Baselines : Majorité, Persistance, ARIMA")
    maj = int(yd[m_tr].mean() >= 0.5); out = {}
    out["Majorité"] = {**cls_metrics(yd[m_te], np.full(m_te.sum(), maj)), **reg_metrics(yr[m_te], np.zeros(m_te.sum()))}
    pers = (ds.loc[m_te, "ret_l0"].values >= 0).astype(int)
    out["Persistance (RW)"] = {**cls_metrics(yd[m_te], pers), **reg_metrics(yr[m_te], np.zeros(m_te.sum()))}
    ar, order = train_arima(yr[m_tr], fast); ar_pred = ar.apply(yr[m_te], refit=False).fittedvalues
    out["ARIMA"] = {**cls_metrics(yd[m_te], (ar_pred > 0).astype(int)), **reg_metrics(yr[m_te], ar_pred), "order": list(order)}

    P(52, "LightGBM + Grid Search (CV temporelle)")
    clf, reg, best, cv_auc = train_lgbm(Xtr, yd[m_tr], yr[m_tr], fast)
    P(66, "LSTM")
    scaler = StandardScaler().fit(Xtr); Xs = np.clip(scaler.transform(X), -5, 5)     # scaler fit sur TRAIN seulement
    pr = {"LightGBM": (clf.predict_proba(Xva)[:, 1], clf.predict_proba(Xte)[:, 1], clf.predict_proba(Xtr)[:, 1])}
    lstm_info, net = None, None
    try:
        pos = {k: np.where(m)[0] for k, m in (("tr", m_tr), ("va", m_va), ("te", m_te))}
        sq = {k: make_seq(Xs, p) for k, p in pos.items()}
        net, lstm_info = train_lstm(sq["tr"][0], yd[m_tr][sq["tr"][1]], sq["va"][0], yd[m_va][sq["va"][1]], len(feats), 8 if fast else 25)
        pr["LSTM"] = tuple(lstm_proba(net, sq[k][0]) for k in ("va", "te", "tr"))
        lg, ls = pr["LightGBM"], pr["LSTM"]          # train LSTM plus court (fenêtre) -> on aligne sur la fin
        pr["Ensemble"] = ((lg[0] + ls[0]) / 2, (lg[1] + ls[1]) / 2, (lg[2][-len(ls[2]):] + ls[2]) / 2)
    except ImportError:
        log.warning("torch absent : LSTM/Ensemble ignorés")

    P(76, "Bandes de prédiction (quantiles LightGBM + calibration conforme)")
    bmods, band_eval = bands.fit_bands(df, ds, feats, m_tr, m_va, m_te, SEED, fast, INTERVAL)

    P(82, "Évaluation, validation & backtest")
    thr, curves, val_bal, yte = {}, {}, {}, yr[m_te]
    for name, (pva, pte, ptr) in pr.items():
        thr[name] = best_threshold(yd[m_va], pva); val_bal[name] = float(balanced_accuracy_score(yd[m_va], (pva > thr[name]).astype(int)))
        m = cls_metrics(yd[m_te], (pte > thr[name]).astype(int), pte)
        bt, cv = backtest(signals(pte, thr[name]), yte); curves[name] = cv
        gap = float(((ptr > thr[name]).astype(int) == yd[m_tr][-len(ptr):]).mean() - m["accuracy"])
        extra = reg_metrics(yte, np.clip(reg.predict(Xte), -5 * yr[m_tr].std(), 5 * yr[m_tr].std())) if name == "LightGBM" else {}
        out[name] = {**m, **extra, "threshold": thr[name], "val_balanced_accuracy": val_bal[name], "backtest": bt, "train_test_gap": gap,
                     "validation": validate(m, bt, out["Majorité"]["accuracy"], gap, leak_ok), "hints": debug_hints(m, gap)}
    out["Persistance (RW)"]["backtest"], curves["Persistance (RW)"] = backtest(np.where(pers == 1, 1, -1), yte)
    curves["Buy & Hold"] = np.exp(np.cumsum(yte))
    thr.setdefault("LightGBM", 0.5)

    v = ds.loc[m_te, "garch_vol"].values ** 2; v0 = yr[m_tr].var()           # GARCH vs vol constante (QLIKE, plus bas = mieux)
    ql = lambda var: float(np.mean(np.log(var) + yte ** 2 / var))
    out["GARCH"] = {"params": g, "persistence": g["alpha[1]"] + g["beta[1]"], "qlike": ql(v), "qlike_const_vol": ql(np.full_like(v, v0)),
                    "qlike_gain": ql(np.full_like(v, v0)) - ql(v), "corr_var_vs_sq_ret": float(np.corrcoef(v, yte ** 2)[0, 1])}

    P(90, "Indices de confiance (walk-forward, calibration, coûts, régimes)")
    cands = [n for n in ("LightGBM", "LSTM", "Ensemble") if n in out]; best_m = max(cands, key=lambda n: val_bal[n])   # choisi sur VAL, jamais sur test
    trs = trust.compute(ds, feats, (m_tr, m_va, m_te), best, SEED, out, best_m, pr[best_m][1], thr[best_m], band_eval, leaks, backtest, signals)

    P(95, "Sauvegarde & dashboard")
    imp = dict(zip(feats, clf.booster_.feature_importance("gain"))); tot = sum(imp.values()) or 1
    imp = dict(sorted(((k, v / tot) for k, v in imp.items()), key=lambda kv: -kv[1])[:15])
    why = {k: v["why"] for k, v in INDICATORS.items()}; groups = {k: v["group"] for k, v in INDICATORS.items()}
    cov = next((r for r in band_eval["coverage"] if r["h"] == 1 and r["conf"] == 0.9), None)
    kpi = {"market": mk, "best_model": best_m, "model": {k: out[best_m].get(k) for k in ("accuracy", "balanced_accuracy", "recall_up", "recall_down", "auc", "mcc", "p_value", "rmse", "mae")},
           "trading": out[best_m]["backtest"], "garch": {"persistence": out["GARCH"]["persistence"], "qlike_gain": out["GARCH"]["qlike_gain"]},
           "trust": {"score": trs["score"], "grade": trs["grade"]}, "band_h1_90": cov, "doc": KPI_DOC}
    meta = {"ticker": ticker, "version": version, "features": feats, "thresholds": thr, "garch": g, "interval": INTERVAL, "lookback": LOOKBACK,
            "best_model": best_m, "trust_score": trs["score"], "trust_grade": trs["grade"], "trained_end": str(df.index[-1]), "n_bars": len(df),
            "psi_ref": trust.psi_reference(Xtr[list(imp)[:10]])}
    joblib.dump(clf, d / "lgbm_clf.joblib"); joblib.dump(reg, d / "lgbm_reg.joblib"); joblib.dump(scaler, d / "scaler.joblib"); joblib.dump(bmods, d / "bands.joblib")
    if net is not None:
        import torch; torch.save(net.state_dict(), d / "lstm.pt")
    (d / "meta.json").write_text(json.dumps(_safe(meta)))
    (d / "kpi.json").write_text(json.dumps(_safe(kpi)))               # KPI exploitables seuls (BI / autres dashboards)
    pred = predict_from_matrix({"meta": meta, "clf": clf, "scaler": scaler, "lstm": net, "bands": bmods}, df, F, best_m)
    payload = {"ticker": ticker, "label": PAIRS.get(ticker, ticker), "version": version, "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
               "train_seconds": round(time.time() - t0, 1), "data": {"n_bars": len(df), "start": str(df.index[0]), "end": str(df.index[-1])},
               "kpi": kpi, "models": out, "trust": trs, "band": band_eval, "charts": chart_payload(df, ds, m_te, curves), "prediction": pred,
               "info": {"model_doc": MODEL_DOC, "indicator_why": why, "indicator_group": groups, "extra_why": EXTRA_WHY,
                "features": feats, "importance": imp, "leakage_tests": leaks, "data_quality": quality, "eda": eda, "lgbm_params": best, "lgbm_cv_auc": cv_auc,
                "lstm": lstm_info, "arima_order": list(order),
                "split": {"train": int(m_tr.sum()), "val": int(m_va.sum()), "test": int(m_te.sum()), "embargo": EMBARGO, "test_start": str(ds.index[m_te][0])},
                "config": {"interval": INTERVAL, "period": PERIOD, "cost_bps": COST_BPS, "band": BAND, "lookback": LOOKBACK, "fast": fast}}}
    (d / "dashboard.json").write_text(json.dumps(_safe(payload)))
    LAST_CTX.clear(); LAST_CTX.update(ds=ds, m_te=m_te, feats=feats)
    P(100, f"Terminé en {time.time() - t0:.0f}s — modèle retenu (validation) : {best_m} · confiance {trs['score']}/100")
    return payload


#%%
if __name__ == "__main__":
    try:
        from . import lifecycle
    except ImportError:
        import lifecycle
    tk = next((a for a in sys.argv[1:] if not a.startswith("--")), DEFAULT_PAIR)
    print(lifecycle.train(tk, fast="--fast" in sys.argv, force="--force" in sys.argv))
