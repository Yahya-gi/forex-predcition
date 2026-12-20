"""Digest COMPACT (~3k tokens) envoyé au LLM : uniquement des agrégats, jamais les séries brutes."""
import json
from backend import pipeline as P, lifecycle as L


def _r(o, n=4):
    if isinstance(o, dict): return {k: _r(v, n) for k, v in o.items()}
    if isinstance(o, list): return [_r(v, n) for v in o]
    return round(o, n) if isinstance(o, float) else o


def build(ticker, live):
    d = json.loads((P.current_dir(ticker) / "dashboard.json").read_text())
    best = d["kpi"]["best_model"]; m = d["models"][best]; tr = d["trust"]; wf = tr["walk_forward"]; pr = live["prediction"]
    band = [r for r in d["band"]["coverage"] if r["conf"] == 0.9]
    dig = {"pair": d["label"], "version": d["version"], "trained_at": d["trained_at"], "data": d["data"],
           "market": {k: d["kpi"]["market"][k] for k in ("ann_vol_pct", "max_drawdown_pct", "kurtosis")},
           "best_model": best, "baselines_acc": {k: d["models"][k]["accuracy"] for k in ("Majorité", "Persistance (RW)", "ARIMA")},
           "test": {k: m.get(k) for k in ("accuracy", "balanced_accuracy", "recall_up", "recall_down", "auc", "mcc", "p_value", "train_test_gap")},
           "validation": {"verdict": m["validation"]["verdict"], "failed": [c["name"] for c in m["validation"]["checks"] if not c["ok"]]},
           "leakage_failed": [t["name"] for t in d["info"]["leakage_tests"] if not t["passed"]],
           "trust": {"score": tr["score"], "grade": tr["grade"], "failed": [i["name"] for i in tr["items"] if not i["ok"]],
                     "walk_forward": {k: wf[k] for k in ("mean_auc", "std_auc", "share_auc_pos", "share_beats_majority")},
                     "ece": tr["calibration"]["ece"], "sharpe_by_cost": {str(c["cost_bps"]): c["sharpe"] for c in tr["cost_sensitivity"]},
                     "regimes": [{"n": r["name"], "bal_acc": r["balanced_accuracy"]} for r in tr["regimes"]]},
           "backtest": m["backtest"], "band_90": [{"h": r["h"], "picp": r["picp"], "width_bp": r["width_bp"]} for r in band],
           "live_record": live["live_stats"], "status": live["status"],
           "prediction": {k: pr[k] for k in ("signal", "prob_up", "threshold", "band", "expected_return_bp", "vol_next_bp", "model")},
           "indicators": live["snapshot"], "rule_alerts": live["alerts"],
           "recent_versions": [{k: e[k] for k in ("version", "balanced_accuracy", "auc", "trust", "promoted")} for e in L.history(ticker)[-3:]]}
    return _r(dig)
