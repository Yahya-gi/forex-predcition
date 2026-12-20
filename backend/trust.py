"""
Indices de CONFIANCE : un bon chiffre ne prouve rien, la cohérence oui.
walk-forward · calibration · sensibilité aux coûts · régimes de volatilité · couverture des bandes · dérive (PSI).
"""
import numpy as np
import pandas as pd


def walk_forward(ds, feats, params, seed, n_chunks=6, embargo=24):
    """Fenêtre extensible : entraîne sur les blocs passés, teste sur le bloc suivant (seuil 0.5, sans tuning)."""
    import lightgbm as lgb
    from sklearn.metrics import roc_auc_score, balanced_accuracy_score, matthews_corrcoef
    y = (ds["y_ret"] > 0).astype(int).values; e = np.linspace(0, len(ds), n_chunks + 1).astype(int); rows = []
    for i in range(2, n_chunks):
        tr, te = np.arange(0, e[i] - embargo), np.arange(e[i], e[i + 1])
        m = lgb.LGBMClassifier(**params, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                               random_state=seed, verbose=-1).fit(ds.iloc[tr][feats], y[tr])
        p = m.predict_proba(ds.iloc[te][feats])[:, 1]; pr = (p > 0.5).astype(int); maj = int(y[tr].mean() >= 0.5)
        rows.append({"fold": i - 1, "start": str(ds.index[te[0]])[:10], "n": int(len(te)), "accuracy": float((pr == y[te]).mean()),
                     "majority_acc": float((y[te] == maj).mean()), "balanced_accuracy": float(balanced_accuracy_score(y[te], pr)),
                     "auc": float(roc_auc_score(y[te], p)), "mcc": float(matthews_corrcoef(y[te], pr))})
    a = np.array([r["auc"] for r in rows])
    return {"folds": rows, "mean_auc": float(a.mean()), "std_auc": float(a.std()), "share_auc_pos": float((a > 0.5).mean()),
            "mean_bal_acc": float(np.mean([r["balanced_accuracy"] for r in rows])),
            "share_beats_majority": float(np.mean([r["accuracy"] > r["majority_acc"] for r in rows]))}


def calibration(y, p, bins=10):
    q = np.quantile(p, np.linspace(0, 1, bins + 1)); idx = np.clip(np.digitize(p, q[1:-1]), 0, bins - 1)
    rows = [{"pred": float(p[idx == b].mean()), "obs": float(y[idx == b].mean()), "n": int((idx == b).sum())} for b in range(bins) if (idx == b).any()]
    return {"bins": rows, "ece": float(sum(r["n"] * abs(r["pred"] - r["obs"]) for r in rows) / len(y)), "brier": float(np.mean((p - y) ** 2))}


def cost_sensitivity(p, thr, yte, bt_fn, sig_fn, costs=(0, 1, 2, 3, 5)):
    out = []
    for c in costs:
        bt, _ = bt_fn(sig_fn(p, thr), yte, c); out.append({"cost_bps": c, "sharpe": bt["sharpe"], "total_return_pct": bt["total_return_pct"]})
    return out


def regimes(ds, m_tr, m_te, p, y):
    from sklearn.metrics import roc_auc_score, balanced_accuracy_score
    v = ds["vol_24"].values; q1, q2 = np.quantile(v[m_tr], [1 / 3, 2 / 3]); vt = v[m_te]; out = []
    for name, mk in (("Vol faible", vt <= q1), ("Vol moyenne", (vt > q1) & (vt <= q2)), ("Vol forte", vt > q2)):
        if mk.sum() < 30: continue
        both = len(set(y[mk])) > 1; pr = (p[mk] > 0.5).astype(int)
        out.append({"name": name, "n": int(mk.sum()), "accuracy": float((pr == y[mk]).mean()),
                    "balanced_accuracy": float(balanced_accuracy_score(y[mk], pr)) if both else None,
                    "auc": float(roc_auc_score(y[mk], p[mk])) if both else None})
    return out


def psi_reference(X, bins=10):
    ref = {}
    for c in X:
        q = np.unique(np.quantile(X[c], np.linspace(0, 1, bins + 1)[1:-1]))
        ref[c] = {"edges": q.tolist(), "p": (np.bincount(np.digitize(X[c], q), minlength=len(q) + 1) / len(X)).tolist()}
    return ref


def psi_score(ref, recent):
    """Population Stability Index : <0.1 stable, 0.1-0.25 à surveiller, >0.25 dérive."""
    out = {}
    for c, r in ref.items():
        if c not in recent: continue
        a = np.bincount(np.digitize(recent[c].dropna(), r["edges"]), minlength=len(r["p"])) / max(1, recent[c].notna().sum())
        a, e = np.clip(a, 1e-4, None), np.clip(np.array(r["p"]), 1e-4, None); out[c] = float(np.sum((a - e) * np.log(a / e)))
    return out


def compute(ds, feats, masks, best_params, seed, models, best, p_test, thr, band_eval, leaks, bt_fn, sig_fn):
    m_tr, m_va, m_te = masks
    y = (ds["y_ret"] > 0).astype(int).values; yte_ret = ds["y_ret"].values[m_te]
    wf = walk_forward(ds, feats, best_params, seed); cal = calibration(y[m_te], p_test)
    cs = cost_sensitivity(p_test, thr, yte_ret, bt_fn, sig_fn); rg = regimes(ds, m_tr, m_te, p_test, y[m_te])
    m, maj, pers = models[best], models["Majorité"]["accuracy"], models["Persistance (RW)"]["accuracy"]
    cov = [r for r in band_eval["coverage"] if r["conf"] == 0.9]
    s2 = next((r["sharpe"] for r in cs if r["cost_bps"] == 2), -1)
    reg_ok = sum((r["balanced_accuracy"] or 0) > 0.5 for r in rg)
    it = [("Edge : accuracy > majorité & persistance, p<0.01", 20, m["accuracy"] > max(maj, pers) + 0.003 and m["p_value"] < 0.01, f"acc {m['accuracy']:.3f} vs maj {maj:.3f} / pers {pers:.3f}, p={m['p_value']:.3f}"),
          ("Walk-forward : ≥60 % des blocs AUC>0.5 et AUC moyen>0.51", 20, wf["share_auc_pos"] >= 0.6 and wf["mean_auc"] > 0.51, f"AUC {wf['mean_auc']:.3f}±{wf['std_auc']:.3f}, blocs>0.5 : {wf['share_auc_pos']:.0%}"),
          ("Calibration : ECE < 0.05", 10, cal["ece"] < 0.05, f"ECE {cal['ece']:.3f}, Brier {cal['brier']:.3f}"),
          ("Robustesse aux coûts : Sharpe net > 0 à 2 pb", 15, s2 > 0, f"Sharpe@2pb {s2:.2f}"),
          ("Équilibre directionnel & MCC > 0", 10, abs(m["recall_up"] - m["recall_down"]) < 0.15 and m["mcc"] > 0, f"recalls {m['recall_up']:.2f}/{m['recall_down']:.2f}, MCC {m['mcc']:.3f}"),
          ("Bandes : couverture à 90 % ±3 pts (tous horizons)", 10, bool(cov) and all(abs(r["picp"] - 0.9) < 0.03 for r in cov), ", ".join(f"h{r['h']}:{r['picp']:.0%}" for r in cov) or "n/a"),
          ("Anti-leakage OK & accuracy < 60 %", 10, all(t["passed"] for t in leaks) and m["accuracy"] < 0.6, "tests automatiques"),
          ("Stabilité par régime de volatilité (≥2/3 > 50 %)", 5, reg_ok >= 2, f"{reg_ok}/{len(rg)} régimes")]
    score = round(100 * sum(w for _, w, ok, _ in it if ok) / sum(w for _, w, _, _ in it))
    return {"score": score, "grade": "ÉLEVÉE" if score >= 75 else "MOYENNE" if score >= 50 else "FAIBLE" if score >= 30 else "NON FIABLE",
            "items": [{"name": n, "weight": w, "ok": bool(ok), "detail": d} for n, w, ok, d in it],
            "walk_forward": wf, "calibration": cal, "cost_sensitivity": cs, "regimes": rg}
