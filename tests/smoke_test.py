"""Test de fumée SANS réseau : données synthétiques -> toute la chaîne (hors Yahoo/OpenAI).
Couvre : pipeline, bandes conformes, confiance, versions champion/challenger, journal live, alertes, analyste (LLM simulé), JSON strict, stockage incrémental.
Usage : python tests/smoke_test.py"""
import os, sys, tempfile, json, pathlib
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
os.environ["FX_ARTIFACTS"] = tempfile.mkdtemp(); os.environ["FX_DATA"] = tempfile.mkdtemp()
import numpy as np, pandas as pd
from backend import pipeline as p, lifecycle as L, store
from llm_analyst import analyst as A

def synth(n, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-01-01", periods=n * 7 // 5, freq="1h", tz="UTC"); idx = idx[idx.dayofweek < 5][:n]
    r = rng.standard_normal(n) * 0.0003 * (1 + 0.5 * np.sin(np.arange(n) / 300)); c = 1.1 * np.exp(np.cumsum(r)); o = np.r_[c[0], c[:-1]]
    df = pd.DataFrame({"Open": o, "High": np.maximum(o, c) * 1.0002, "Low": np.minimum(o, c) * 0.9998, "Close": c}, index=idx)
    return (df, pd.DataFrame({"x_DXY": rng.standard_normal(n) * 1e-3}, index=idx),
            pd.DataFrame({"d_dist_sma200": np.sin(np.arange(n) / 500), "d_vol20": 0.005, "d_ret5": 0.0}, index=idx), {"raw_rows": n})

# 1) stockage incrémental (téléchargeur simulé) : pas de doublon, la barre en cours est retirée
full = synth(800)[0]; calls = []
def fake(ticker, interval, periods=None, start=None):
    calls.append(start); return full.iloc[:600] if start is None else full[full.index >= pd.Timestamp(start, tz="UTC")]
store._download = fake
a = store.load_or_refresh("TEST=X", "1h", ["730d"]); b = store.load_or_refresh("TEST=X", "1h", ["730d"])
assert len(a) == 600 and len(b) >= 600 and b.index.is_unique and calls[0] is None and calls[1] is not None, "store"
print("store incrémental OK :", len(a), "->", len(b), "barres")

# 2) entraînement v001 puis v002 (données accumulées) -> champion/challenger
f1 = synth(6000); r1 = L.train("TEST=X", fast=True, frames=f1)
f2 = synth(6600); r2 = L.train("TEST=X", fast=True, frames=f2)
print(r1["message"]); print(r2["message"])
h = L.history("TEST=X"); assert len(h) == 2 and h[1]["comparison"] is not None
d = json.loads((p.current_dir("TEST=X") / "dashboard.json").read_text())
print("trust:", d["trust"]["score"], d["trust"]["grade"], "| modèles:", {k: round(v["accuracy"], 3) for k, v in d["models"].items() if "accuracy" in v})
print("bandes:", [(r["h"], r["conf"], round(r["picp"], 2)) for r in d["band"]["coverage"] if r["conf"] == 0.9])
assert d["models"]["LightGBM"]["accuracy"] < 0.6 and all(t["passed"] for t in d["info"]["leakage_tests"]), "leakage ?"

# 3) live : prédiction, journal, alertes (frames locales simulées)
df, exog, daily, _ = f2
p.fetch_all = lambda t, period=p.PERIOD, refresh=True: (df, exog, daily, {})
live = L.live("TEST=X", refresh=False); live2 = L.live("TEST=X", refresh=False)
assert live["prediction"]["qband"] and live["prediction"]["cone"] and live["status"]["bars_since_train"] >= 0
print("signal:", live["prediction"]["signal"], "| alertes:", [a["type"] for a in live["alerts"]], "| live_stats:", live2["live_stats"])

# 4) analyste LLM simulé (aucun appel réseau) : cache + rapport
A._call = lambda *a, **k: json.dumps({"trust_level": "low", "trust_reason": "x", "strengths": [], "risks": ["r"], "anomalies": [], "what_changed": [],
    "actions": [{"priority": 1, "action": "a"}], "alert_notes": [], "stance": {"bias": "flat", "confidence": "low", "conditions": "c", "invalidation": "i"}, "summary": "ok"})
r = A.analyze("TEST=X", live=live); r2 = A.analyze("TEST=X", live=live)
assert r["cached"] is False and r2["cached"] is True and "Rapport" in A.report_md("TEST=X")
print("analyste (LLM simulé) OK, cache OK")

# 4b) routes API (sérialisation JSON stricte des réponses, y compris refresh/prédiction/analyste)
from fastapi.testclient import TestClient
from backend import api
c = TestClient(api.app); body = {"ticker": "TEST=X", "refresh": False, "horizon": 24, "confidence": 0.95}
for url, fn in (("/api/pairs", lambda: c.get("/api/pairs")), ("/api/dashboard/TEST=X", lambda: c.get("/api/dashboard/TEST=X")),
                ("/api/refresh", lambda: c.post("/api/refresh", json=body)), ("/api/predict", lambda: c.post("/api/predict", json=body)),
                ("/api/analyst", lambda: c.get("/api/analyst/TEST=X?cached_only=true")), ("/api/report", lambda: c.get("/api/report/TEST=X"))):
    r = fn(); assert r.status_code == 200, (url, r.status_code, r.text[:200])
assert len(c.post("/api/predict", json=body).json()["qband"]) == 24
print("API routes OK")

# 5) JSON strict (NaN interdit côté navigateur)
for f in pathlib.Path(os.environ["FX_ARTIFACTS"]).rglob("*.json"):
    json.loads(f.read_text(), parse_constant=lambda c: (_ for _ in ()).throw(ValueError(f"{f.name}: {c}")))
print("SMOKE OK")
