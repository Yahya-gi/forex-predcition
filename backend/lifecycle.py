"""
Cycle de vie : refresh -> (ré)entraînement -> champion/challenger -> versions & historique
+ journal des prédictions (précision LIVE), dérive (PSI), instantané des indicateurs. Détails : DATA_LIFECYCLE.md
"""
import json, shutil, time
import numpy as np
import pandas as pd

try:
    from . import pipeline as P, trust as T
except ImportError:
    import pipeline as P, trust as T
from llm_analyst.alerts import rule_alerts

RETRAIN_BARS = 500       # réentraînement proposé/lancé après N nouvelles barres
KEEP_VERSIONS = 2        # versions promues conservées sur disque (champion + précédente)


# ── historique des versions ─────────────────────────────────────────────────
def history(t):
    f = P.art_dir(t) / "metrics_history.json"
    return json.loads(f.read_text()) if f.exists() else []


def _next_version(t):
    vd = P.art_dir(t) / "versions"
    n = [int(p.name[1:]) for p in vd.glob("v*")] if vd.exists() else []
    n += [int(e["version"][1:]) for e in history(t)]
    return f"v{max(n, default=0) + 1:03d}"


def _same_window(ticker, ctx):
    """Champion évalué sur la fenêtre de TEST du challenger : ni l'un ni l'autre ne l'ont vue à l'entraînement."""
    import joblib
    from sklearn.metrics import balanced_accuracy_score, roc_auc_score
    cur = P.current_dir(ticker); meta = json.loads((cur / "meta.json").read_text()); ds, m = ctx["ds"], ctx["m_te"]
    if any(f not in ds for f in meta["features"]): return None
    p = joblib.load(cur / "lgbm_clf.joblib").predict_proba(ds.loc[m, meta["features"]])[:, 1]
    y = (ds.loc[m, "y_ret"] > 0).astype(int).values; thr = meta["thresholds"].get("LightGBM", 0.5)
    bt, _ = P.backtest(P.signals(p, thr), ds.loc[m, "y_ret"].values)
    return {"balanced_accuracy": float(balanced_accuracy_score(y, (p > thr).astype(int))), "auc": float(roc_auc_score(y, p)),
            "sharpe": bt["sharpe"], "n": int(len(y)), "start": str(ds.index[m][0])}


def decide(ticker, payload, ctx, force):
    ch = payload["models"]["LightGBM"]
    new = {"balanced_accuracy": ch["balanced_accuracy"], "auc": ch.get("auc") or 0.5, "sharpe": ch["backtest"]["sharpe"]}
    if force: return True, "Promotion forcée", None
    if not P.is_trained(ticker): return True, "Premier modèle", None
    old = _same_window(ticker, ctx); verdict = ch["validation"]["verdict"]
    cmp_ = {"champion": old, "challenger": new}
    if verdict == "REJETÉ": return False, "Challenger rejeté par les critères de validation", cmp_
    if old is None: return True, "Features incompatibles avec le champion : challenger promu", cmp_
    ok = new["balanced_accuracy"] + new["auc"] >= old["balanced_accuracy"] + old["auc"]
    return ok, ("Challenger ≥ champion sur la même fenêtre de test" if ok else "Champion conservé : challenger moins bon sur la même fenêtre"), cmp_


def _prune(t, keep_current):
    promoted = [e["version"] for e in history(t) if e.get("promoted")][-(KEEP_VERSIONS - 1):] + [keep_current]
    for p in (P.art_dir(t) / "versions").glob("v*"):
        if p.name not in promoted: shutil.rmtree(p, ignore_errors=True)


def train(ticker, progress=None, fast=False, refresh=True, force=False, frames=None):
    """Entraîne un challenger sur les données locales accumulées ; le promeut seulement s'il est au moins aussi bon."""
    ver = _next_version(ticker); out = P.art_dir(ticker) / "versions" / ver
    payload = P.run_pipeline(ticker, progress, fast, frames, out_dir=out, version=ver, refresh=refresh)
    promote, reason, cmp_ = decide(ticker, payload, P.LAST_CTX, force)
    best = payload["kpi"]["best_model"]; m = payload["models"][best]
    entry = {"version": ver, "trained_at": payload["trained_at"], "n_bars": payload["data"]["n_bars"], "data_end": payload["data"]["end"][:16],
             "best_model": best, "accuracy": m["accuracy"], "balanced_accuracy": m["balanced_accuracy"], "auc": m.get("auc"),
             "sharpe": m["backtest"]["sharpe"], "trust": payload["trust"]["score"], "verdict": m["validation"]["verdict"],
             "promoted": bool(promote), "reason": reason, "comparison": cmp_}
    h = history(ticker); h.append(entry)
    (P.art_dir(ticker) / "metrics_history.json").write_text(json.dumps(P._safe(h)))
    if promote:
        (P.art_dir(ticker) / "current.json").write_text(json.dumps({"version": ver, "promoted_at": time.strftime("%Y-%m-%d %H:%M:%S")}))
        _prune(ticker, ver)
    else:
        shutil.rmtree(out, ignore_errors=True)
    return {"version": ver, "promoted": bool(promote), "reason": reason,
            "message": f"{ver} promu ({reason})" if promote else f"{ver} non promu : {reason}"}


# ── journal des prédictions & précision LIVE ────────────────────────────────
def _log_path(t): return P.art_dir(t) / "pred_log.csv"


def last_signal(t):
    f = _log_path(t)
    if not f.exists(): return None
    d = pd.read_csv(f)
    return None if d.empty else d.sort_values("asof").iloc[-1]["signal"]


def log_prediction(t, pred, version):
    q = pred["qband"][0] if pred.get("qband") else {}
    row = pd.DataFrame([{"asof": pred["asof"], "version": version, "model": pred["model"], "prob_up": pred["prob_up"], "threshold": pred["threshold"],
                         "signal": pred["signal"], "last_price": pred["last_price"], "lo1": q.get("lo"), "hi1": q.get("hi"), "conf": pred["confidence"]}])
    f = _log_path(t); d = pd.concat([pd.read_csv(f), row]) if f.exists() else row
    d.drop_duplicates(["asof", "model"], keep="last").to_csv(f, index=False)


def live_stats(t, df):
    """Compare chaque prédiction loguée à ce qui s'est réellement passé sur la barre suivante (preuve hors-échantillon)."""
    f = _log_path(t)
    if not f.exists(): return {"n_logged": 0, "n_evaluated": 0}
    d = pd.read_csv(f); d["ts"] = pd.to_datetime(d["asof"], utc=True); c = df["Close"]; rows = []
    for _, r in d.iterrows():
        if r["ts"] not in c.index: continue
        i = c.index.get_loc(r["ts"])
        if i + 1 >= len(c): continue
        rows.append({**r, "ret": float(np.log(c.iloc[i + 1] / c.iloc[i])), "nxt": float(c.iloc[i + 1])})
    if not rows: return {"n_logged": int(len(d)), "n_evaluated": 0}
    e = pd.DataFrame(rows); s = e[e["signal"].isin(["LONG", "SHORT"])]
    hit = float(((np.where(s["signal"] == "LONG", 1, -1) * s["ret"]) > 0).mean()) if len(s) else None
    cov = e.dropna(subset=["lo1", "hi1"]); cv = float(((cov["nxt"] >= cov["lo1"]) & (cov["nxt"] <= cov["hi1"])).mean()) if len(cov) else None
    return {"n_logged": int(len(d)), "n_evaluated": int(len(e)), "n_signals": int(len(s)), "hit_rate": hit, "band_coverage_1bar": cv}


# ── live : statut, dérive, instantané des indicateurs ───────────────────────
def snapshot(F):
    r = F.iloc[-1]; g = F["garch_vol"].tail(500); get = lambda k: None if k not in F or pd.isna(r[k]) else float(r[k])
    rsi = get("rsi_14"); bb = get("bb_pct_b"); mh = get("macd_hist")
    return {"values": {k: get(k) for k in ("rsi_14", "macd_hist", "bb_pct_b", "atr_14", "vol_24", "vol_ratio", "mom_24", "dist_sma50", "garch_vol")},
            "garch_ratio": float(g.iloc[-1] / g.median()) if g.median() else None,
            "states": {"RSI": None if rsi is None else "surachat" if rsi > 70 else "survente" if rsi < 30 else "neutre",
                       "Bollinger": None if bb is None else "extrême haut" if bb > 1 else "extrême bas" if bb < 0 else "dans la bande",
                       "MACD": None if mh is None else "haussier" if mh > 0 else "baissier"}}


def status(df, meta, F):
    n = int((df.index > pd.Timestamp(meta["trained_end"])).sum())
    psi = T.psi_score(meta.get("psi_ref", {}), F.tail(500)); top = sorted(psi.items(), key=lambda kv: -kv[1])[:3]
    return {"version": meta["version"], "data_end": str(df.index[-1])[:16], "n_bars": int(len(df)), "trained_end": meta["trained_end"][:16],
            "bars_since_train": n, "retrain_due": n >= RETRAIN_BARS, "retrain_threshold": RETRAIN_BARS,
            "psi_max": max(psi.values()) if psi else None, "psi_top": [{"feature": k, "psi": v} for k, v in top]}


def live(ticker, refresh=False, model=None, horizon=12, conf=0.9, band=P.BAND, log=True):
    art = P.load_artifacts(ticker); meta = art["meta"]; df, F = P.live_frames(ticker, meta, refresh)
    prev = last_signal(ticker)
    pred = P.predict_from_matrix(art, df, F, model or meta["best_model"], horizon, conf, band)
    if log: log_prediction(ticker, pred, meta["version"])
    st, sn = status(df, meta, F), snapshot(F)
    return {"status": st, "snapshot": sn, "prediction": pred, "live_stats": live_stats(ticker, df), "prev_signal": prev,
            "alerts": rule_alerts(sn, pred, st, meta.get("trust_score"), prev)}
