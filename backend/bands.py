"""
Bandes de prédiction : régression quantile LightGBM (q05/q50/q95) + calibration CONFORME (CQR, Romano et al. 2019).
La calibration se fait sur la VALIDATION : elle ajuste la largeur pour viser la couverture demandée (80/90/95 %).
Un niveau de confiance quelconque est possible : il suffit de relire le quantile des scores stockés.
La médiane par horizon sert de « trajectoire prédite » (modèles directs, pas de récursion -> pas d'erreur cumulée).
"""
import numpy as np
import pandas as pd

HORIZONS = [1, 4, 12, 24]          # barres (1h)
EVAL_CONFS = (0.8, 0.9, 0.95)


def horizon_target(df, h, interval):
    """Rendement log cumulé sur h barres ; NaN si la fenêtre traverse un week-end/gap."""
    c = np.log(df["Close"]); y = c.shift(-h) - c; t = df.index.to_series()
    y[((t.shift(-h) - t) > (h + 2) * pd.Timedelta(interval)).values] = np.nan
    return y


def qhat(scores, conf):
    n = len(scores)
    return float(np.quantile(scores, min(1.0, conf * (1 + 1 / n)), method="higher"))


def _pred(mods, X):
    lo, med, hi = (mods[k].predict(X) for k in ("lo", "med", "hi"))
    return np.minimum(lo, med), med, np.maximum(hi, med)        # évite le croisement des quantiles


def fit_bands(df, ds, feats, m_tr, m_va, m_te, seed, fast, interval):
    import lightgbm as lgb
    models, cover, path = {}, [], []
    X = ds[feats]
    for h in HORIZONS:
        y = horizon_target(df, h, interval).reindex(ds.index).values
        ok = ~np.isnan(y); tr, va, te = m_tr & ok, m_va & ok, m_te & ok
        if tr.sum() < 300 or va.sum() < 100 or te.sum() < 50: continue
        sd = np.std(y[tr]); yc = np.clip(y, -5 * sd, 5 * sd)
        base = dict(n_estimators=80 if fast else 150, learning_rate=0.05, num_leaves=15, min_child_samples=100,
                    subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=seed, verbose=-1)
        mods = {n: lgb.LGBMRegressor(objective="quantile", alpha=a, **base).fit(X[tr], yc[tr])
                for n, a in (("lo", 0.05), ("med", 0.5), ("hi", 0.95))}
        lo, med, hi = _pred(mods, X[va])
        scores = np.sort(np.maximum(lo - y[va], y[va] - hi))     # score de non-conformité (CQR)
        models[h] = {**mods, "scores": scores}
        lo, med, hi = _pred(mods, X[te]); yt = y[te]             # évaluation sur le TEST (jamais vu)
        for c in EVAL_CONFS:
            q = qhat(scores, c)
            cover.append({"h": h, "conf": c, "picp": float(np.mean((yt >= lo - q) & (yt <= hi + q))),
                          "width_bp": float(np.mean(hi - lo + 2 * q) * 1e4),
                          "raw_picp": float(np.mean((yt >= lo) & (yt <= hi))) if c == 0.9 else None})
        maj = int(np.mean(y[tr] > 0) >= 0.5)
        path.append({"h": h, "dir_acc": float(np.mean(np.sign(med) == np.sign(yt))),
                     "majority_acc": float(np.mean((yt > 0) == maj)), "n": int(te.sum())})
    return models, {"coverage": cover, "path": path, "horizons": list(models)}


def predict_band(models, Xrow, last, conf, H):
    hs = sorted(models); L, U, M = [], [], []
    for h in hs:
        m = models[h]; lo, med, hi = (float(v[0]) for v in _pred(m, Xrow)); q = qhat(m["scores"], conf)
        L.append(lo - q); U.append(hi + q); M.append(med)
    H = int(min(H, hs[-1])); x = np.arange(1, H + 1)
    l, u, md = (np.interp(x, hs, v) for v in (L, U, M))
    return [{"h": int(i), "mid": float(last * np.exp(b)), "lo": float(last * np.exp(a)), "hi": float(last * np.exp(c))}
            for i, a, b, c in zip(x, l, md, u)]
