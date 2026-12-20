"""
Analyste LLM (OpenAI). Clé : variable d'environnement OPENAI_API_KEY (lue côté serveur uniquement, jamais envoyée au navigateur).
Modèle : OPENAI_MODEL (défaut ci-dessous, à vérifier/adapter dans votre compte). Aucune dépendance : simple HTTPS (urllib).
Le LLM raisonne UNIQUEMENT sur le digest ; les alertes viennent des règles déterministes (alerts.py).
Usage CLI : python -m llm_analyst.analyst EURUSD=X [--force] [--report]
"""
import hashlib, json, os, sys, time, urllib.error, urllib.request
from backend import pipeline as P, lifecycle as L
from . import digest as D

DEFAULT_MODEL = "gpt-4o-mini"
URL = "https://api.openai.com/v1/chat/completions"

SYSTEM = """Tu es un analyste de risque de modèles quantitatifs pour un dashboard de prévision FX (barres 1h).
RÈGLES : utilise UNIQUEMENT les chiffres du JSON fourni ; n'invente aucune donnée ; sois sceptique (en FX 1h, 51-54% d'accuracy est déjà un bon résultat,
>60% est suspect) ; ne promets rien ; ce n'est pas un conseil financier ; respecte les alertes de règles (rule_alerts) sans les contredire.
Réponds en JSON strict avec les clés : trust_level ("high"|"medium"|"low"|"not_trusted"), trust_reason (string),
strengths (string[]), risks (string[]), anomalies (string[]), what_changed (string[], depuis digest.diff si présent),
actions ([{priority:1-3, action:string}]), alert_notes ([{rule:string, comment:string}]),
stance ({bias:"long"|"short"|"flat", confidence:"low"|"medium"|"high", conditions:string, invalidation:string}), summary (≤120 mots).
Si la confiance du modèle n'est pas élevée, le biais doit être "flat" ou assorti d'une taille réduite explicitée dans conditions. Langue : français."""

CHAT = "Tu es l'analyste du dashboard. Réponds en français, brièvement, UNIQUEMENT à partir du digest JSON. Si l'info manque, dis-le. Pas de conseil financier."


def _call(messages, json_mode=True, timeout=90):
    key = os.environ.get("OPENAI_API_KEY")
    if not key: raise RuntimeError("Variable d'environnement OPENAI_API_KEY absente")
    body = {"model": os.environ.get("OPENAI_MODEL", DEFAULT_MODEL), "messages": messages}
    if json_mode: body["response_format"] = {"type": "json_object"}
    req = urllib.request.Request(URL, json.dumps(body).encode(), {"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r: return json.loads(r.read())["choices"][0]["message"]["content"]
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"OpenAI HTTP {e.code} : {e.read().decode()[:300]}")


def _flat(o, p=""):
    for k, v in o.items():
        if isinstance(v, dict): yield from _flat(v, f"{p}{k}.")
        elif isinstance(v, (int, float)) and not isinstance(v, bool): yield f"{p}{k}", v


def _diff(old, new):
    a, out = dict(_flat(old)), []
    for k, v in _flat(new):
        if k in a and abs(v - a[k]) > max(0.01, 0.05 * abs(a[k])): out.append({"path": k, "old": round(a[k], 4), "new": round(v, 4)})
    return out[:12]


def _cache_path(t): return P.art_dir(t) / "llm_cache.json"


def analyze(ticker, force=False, cached_only=False, live=None):
    f = _cache_path(ticker); cache = json.loads(f.read_text()) if f.exists() else None
    if cached_only: return cache
    dig = D.build(ticker, live or L.live(ticker, refresh=False, log=False))
    h = hashlib.sha256(json.dumps(dig, sort_keys=True).encode()).hexdigest()[:16]
    if cache and cache["hash"] == h and not force: return {**cache, "cached": True}     # rien de neuf -> pas d'appel (économie)
    if cache: dig["diff"] = _diff(cache["digest"], dig)
    res = json.loads(_call([{"role": "system", "content": SYSTEM}, {"role": "user", "content": json.dumps(dig)}]))
    out = {"hash": h, "at": time.strftime("%Y-%m-%d %H:%M:%S"), "model": os.environ.get("OPENAI_MODEL", DEFAULT_MODEL), "digest": dig, "result": res, "cached": False}
    f.write_text(json.dumps(out)); return out


def chat(ticker, question):
    dig = D.build(ticker, L.live(ticker, refresh=False, log=False))
    return _call([{"role": "system", "content": CHAT}, {"role": "user", "content": f"DIGEST:\n{json.dumps(dig)}\n\nQUESTION : {question}"}], json_mode=False)


def report_md(ticker, force=False):
    a = analyze(ticker, force); r, d = a["result"], a["digest"]
    ul = lambda xs: "\n".join("- " + x for x in xs) or "- –"
    acts = ["P%s — %s" % (x["priority"], x["action"]) for x in r["actions"]]
    alerts = ["[%s] %s" % (x["level"], x["text"]) for x in d["rule_alerts"]]
    head = "# Rapport %s — %s\n\nModèle %s (%s) · confiance **%s/100 (%s)** · LLM : %s\n\n" % (
        d["pair"], a["at"], d["best_model"], d["version"], d["trust"]["score"], d["trust"]["grade"], r["trust_level"])
    return (head + "## Synthèse\n" + r["summary"] + "\n\n## Points forts\n" + ul(r["strengths"]) + "\n\n## Risques\n" + ul(r["risks"]) +
            "\n\n## Anomalies\n" + ul(r["anomalies"]) + "\n\n## Changements\n" + ul(r["what_changed"]) + "\n\n## Actions\n" + ul(acts) +
            "\n\n## Position suggérée\n" + json.dumps(r["stance"], ensure_ascii=False) + "\n\n## Alertes (règles)\n" + ul(alerts) +
            "\n\n_Outil d'analyse, pas un conseil financier._\n")


if __name__ == "__main__":
    tk = next((a for a in sys.argv[1:] if not a.startswith("--")), P.DEFAULT_PAIR)
    if "--report" in sys.argv:
        out = P.ART / "reports"; out.mkdir(exist_ok=True); fp = out / f"{tk.replace('=', '_')}_{time.strftime('%Y-%m-%d')}.md"
        fp.write_text(report_md(tk, "--force" in sys.argv), encoding="utf-8"); print(fp)
    else:
        print(json.dumps(analyze(tk, "--force" in sys.argv)["result"], indent=2, ensure_ascii=False))
