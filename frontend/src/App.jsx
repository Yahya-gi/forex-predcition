import React, { useEffect, useMemo, useRef, useState } from "react";
import { ResponsiveContainer, ComposedChart, LineChart, BarChart, Line, Area, Bar, XAxis, YAxis, Tooltip, CartesianGrid, Legend, ReferenceLine } from "recharts";
import { LivePanel, AlertsPanel, AnalystPanel, TrustTab, VersionsTab, MultiPairTab } from "./Extras.jsx";

const api = async (url, opts) => {
  const r = await fetch(url, opts);
  if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || `HTTP ${r.status}`);
  return r.json();
};
const post = (b) => ({ method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(b) });
const pct = (v, d = 1) => (v == null ? "–" : (v * 100).toFixed(d) + "%");
const num = (v, d = 2) => (v == null ? "–" : Number(v).toFixed(d));
const COLORS = { "Buy & Hold": "#8a98a6", LightGBM: "#1f5fbf", LSTM: "#0f8b6d", Ensemble: "#5b3fd0", "Persistance (RW)": "#b7791f" };
const axis = { fontSize: 11, fill: "#5f6f7e" };

function Kpi({ label, value, doc, tone }) {
  return <div className="krow" title={doc}><span>{label}</span><b className={tone}>{value}</b></div>;
}

function Overlay({ job, ticker, label, typical }) {
  return (
    <div className="overlay"><div className="ov panel">
      <h2>{job?.status === "error" ? "Entraînement impossible" : `Entraînement ${label} en cours`}</h2>
      {job?.status === "error" ? <p className="err">{job.error}</p> : <>
        <p className="small">{job?.stage || "Démarrage…"}</p>
        <div className="prog"><div style={{ width: `${job?.progress || 2}%` }} /></div>
        <p className="small">{job?.progress || 0}% · {Math.round(job?.elapsed || 0)} s écoulées · durée habituelle : {typical}</p>
        <p className="small">Téléchargement Yahoo, tests anti-leakage, grille LightGBM, LSTM, backtest. Cette page se met à jour toute seule.</p>
      </>}
    </div></div>
  );
}

function PriceChart({ d, pred }) {
  const [range, setRange] = useState(300), [bt, setBt] = useState("both"), [path, setPath] = useState(true);
  const dec = d.kpi.market.last_price > 20 ? 3 : 5;
  const data = useMemo(() => {
    const s = d.charts.price.series, rows = s.slice(-range).map(([t, c]) => ({ t, close: c }));
    if (pred) {
      const t0 = new Date(pred.asof.replace(" ", "T").slice(0, 19) + "Z");
      const lab = (h) => new Date(t0.getTime() + h * 3600e3).toISOString().slice(0, 16).replace("T", " ");
      const a = [pred.last_price, pred.last_price];
      rows.push({ t: lab(0), path: pred.last_price, bandC: a, bandG: a });
      const Q = pred.qband || [];
      (pred.cone || []).forEach((g, i) => { const q = Q[i]; rows.push({ t: lab(g.h), path: q ? q.mid : g.mid, bandC: q ? [q.lo, q.hi] : undefined, bandG: [g.lo, g.hi] }); });
    }
    return rows;
  }, [d, pred, range]);
  const cov = d.band?.coverage?.find((r) => r.h === 1 && r.conf === 0.9);
  return (
    <div className="panel">
      <div className="ranges">{[["1S", 120], ["1M", 500], ["6M", 3000], ["Tout", 99999]].map(([l, n]) =>
        <button key={l} className={range === n ? "on" : ""} onClick={() => setRange(n)}>{l}</button>)}</div>
      <h2>Cours {d.label} et bande de prévision</h2>
      <div className="hint">Bleu : bande conforme (couverture mesurée{cov ? `, ${pct(cov.picp, 0)} obtenu pour 90 % visé à 1 h` : ""}). Violet : cône GARCH. Pointillé : trajectoire médiane (modèles directs).</div>
      <div className="row small" style={{ marginBottom: 6 }}>Bande :
        <select value={bt} onChange={(e) => setBt(e.target.value)}><option value="both">les deux</option><option value="conformal">conforme</option><option value="garch">GARCH</option><option value="none">aucune</option></select>
        <label><input type="checkbox" checked={path} onChange={(e) => setPath(e.target.checked)} /> trajectoire</label></div>
      <ResponsiveContainer width="100%" height={340}>
        <ComposedChart data={data}>
          <CartesianGrid stroke="#e6ebf0" vertical={false} />
          <XAxis dataKey="t" tick={axis} minTickGap={50} tickFormatter={(v) => v.slice(5, 16)} />
          <YAxis domain={["auto", "auto"]} tick={axis} width={60} tickFormatter={(v) => v.toFixed(dec - 1)} />
          <Tooltip formatter={(v) => (Array.isArray(v) ? v.map((x) => x.toFixed(dec)).join(" – ") : v.toFixed(dec))} />
          {(bt === "garch" || bt === "both") && <Area dataKey="bandG" stroke="none" fill="#5b3fd0" fillOpacity={0.14} name="Cône GARCH" isAnimationActive={false} />}
          {(bt === "conformal" || bt === "both") && <Area dataKey="bandC" stroke="none" fill="#1f5fbf" fillOpacity={0.22} name="Bande conforme" isAnimationActive={false} />}
          <Line dataKey="close" stroke="#14202b" dot={false} strokeWidth={1.4} name="Clôture" isAnimationActive={false} />
          {path && <Line dataKey="path" stroke="#5b3fd0" strokeDasharray="5 4" dot={false} strokeWidth={2} name="Trajectoire médiane" isAnimationActive={false} />}
        </ComposedChart>
      </ResponsiveContainer>
    </div>
  );
}

function PredictPanel({ d, ticker, pred, setPred }) {
  const models = ["Ensemble", "LightGBM", "LSTM"].filter((m) => d.models[m]);
  const [p, setP] = useState({ model: d.kpi.best_model, horizon: 12, confidence: 0.9, band: d.info.config.band });
  const [busy, setBusy] = useState(false), [err, setErr] = useState("");
  const run = async () => {
    setBusy(true); setErr("");
    try { setPred(await api("/api/predict", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ ticker, ...p }) })); }
    catch (e) { setErr(e.message); } finally { setBusy(false); }
  };
  return (
    <div className="panel side">
      <h2>Prédiction</h2><div className="hint">Télécharge les dernières barres et recalcule le signal.</div>
      <label>Modèle</label>
      <select value={p.model} onChange={(e) => setP({ ...p, model: e.target.value })}>{models.map((m) => <option key={m}>{m}</option>)}</select>
      <label>Horizon du cône : {p.horizon} h</label>
      <input type="range" min="1" max="24" value={p.horizon} onChange={(e) => setP({ ...p, horizon: +e.target.value })} />
      <label>Niveau de confiance</label>
      <select value={p.confidence} onChange={(e) => setP({ ...p, confidence: +e.target.value })}>{[0.8, 0.9, 0.95].map((c) => <option key={c} value={c}>{c * 100}%</option>)}</select>
      <label>Zone neutre ±{(p.band * 100).toFixed(1)} pts autour du seuil</label>
      <input type="range" min="0" max="0.1" step="0.005" value={p.band} onChange={(e) => setP({ ...p, band: +e.target.value })} />
      <button className="go" onClick={run} disabled={busy}>{busy ? "Calcul en cours…" : "Lancer la prédiction"}</button>
      {err && <div className="err">{err}</div>}
      {pred && <div className="sig">
        <div className={`big ${pred.signal}`}>{pred.signal}</div>
        <div className="meter"><i className="t" style={{ left: `${pred.threshold * 100}%` }} /><i style={{ left: `calc(${pred.prob_up * 100}% - 1px)` }} /></div>
        <div className="small">P(hausse) {pct(pred.prob_up)} · seuil {pct(pred.threshold)} (trait violet)</div>
        <div className="small">Mouvement attendu {num(pred.expected_return_bp)} pb · vol prochaine barre {num(pred.vol_next_bp)} pb</div>
        <div className="small">Données au {pred.asof.slice(0, 16)} UTC · {pred.model}</div>
      </div>}
    </div>
  );
}

function Equity({ d }) {
  const { t, series } = d.charts.equity;
  const data = t.map((x, i) => Object.fromEntries([["t", x], ...Object.entries(series).map(([k, v]) => [k, v[i]])]));
  return (
    <div className="panel"><h2>Capital sur la période de test</h2>
      <div className="hint">Base 1, coûts inclus ({d.info.config.cost_bps} pb). Test jamais vu à l'entraînement.</div>
      <ResponsiveContainer width="100%" height={250}>
        <LineChart data={data}><CartesianGrid stroke="#e6ebf0" vertical={false} />
          <XAxis dataKey="t" tick={axis} minTickGap={40} tickFormatter={(v) => v.slice(5, 10)} />
          <YAxis domain={["auto", "auto"]} tick={axis} width={42} tickFormatter={(v) => v.toFixed(3)} /><Tooltip /><Legend />
          {Object.keys(series).map((k) => <Line key={k} dataKey={k} dot={false} stroke={COLORS[k] || "#888"} strokeWidth={k === "Buy & Hold" ? 1.2 : 2} isAnimationActive={false} />)}
          <ReferenceLine y={1} stroke="#aab6c1" />
        </LineChart>
      </ResponsiveContainer></div>
  );
}

function Vol({ d }) {
  const v = d.charts.vol, data = v.t.map((t, i) => ({ t, GARCH: v.garch[i], Réalisée: v.realized[i] }));
  const g = d.models.GARCH;
  return (
    <div className="panel"><h2>Volatilité : GARCH vs réalisée</h2>
      <div className="hint">% par barre. Gain QLIKE vs vol constante : {num(g.qlike_gain, 3)} · persistance {num(g.persistence, 3)}.</div>
      <ResponsiveContainer width="100%" height={250}>
        <LineChart data={data}><CartesianGrid stroke="#e6ebf0" vertical={false} />
          <XAxis dataKey="t" tick={axis} minTickGap={40} tickFormatter={(x) => x.slice(5, 10)} />
          <YAxis tick={axis} width={42} tickFormatter={(x) => x.toFixed(2)} /><Tooltip /><Legend />
          <Line dataKey="Réalisée" stroke="#aab6c1" dot={false} isAnimationActive={false} />
          <Line dataKey="GARCH" stroke="#b3261e" dot={false} strokeWidth={2} isAnimationActive={false} />
        </LineChart>
      </ResponsiveContainer></div>
  );
}

const METRICS = { accuracy: "Accuracy", balanced_accuracy: "Accuracy équilibrée", recall_up: "Sensibilité hausse", recall_down: "Sensibilité baisse", auc: "AUC", mcc: "MCC" };
function Compare({ d }) {
  const [m, setM] = useState("balanced_accuracy");
  const data = Object.entries(d.models).filter(([, v]) => v[m] != null).map(([k, v]) => ({ name: k.replace(" (RW)", ""), v: v[m] }));
  return (
    <div className="panel"><h2>Comparaison des modèles (test)</h2>
      <div className="hint"><select value={m} onChange={(e) => setM(e.target.value)}>{Object.entries(METRICS).map(([k, l]) => <option key={k} value={k}>{l}</option>)}</select> {m !== "mcc" && "· repère à 50% = hasard"}</div>
      <ResponsiveContainer width="100%" height={250}>
        <BarChart data={data}><CartesianGrid stroke="#e6ebf0" vertical={false} />
          <XAxis dataKey="name" tick={axis} interval={0} /><YAxis tick={axis} width={42} domain={m === "mcc" ? ["auto", "auto"] : [0.4, "auto"]} tickFormatter={(x) => (m === "mcc" ? x.toFixed(2) : (x * 100).toFixed(0) + "%")} />
          <Tooltip formatter={(x) => (m === "mcc" ? x.toFixed(3) : pct(x, 2))} />
          {m !== "mcc" && <ReferenceLine y={0.5} stroke="#b3261e" strokeDasharray="4 3" />}
          <Bar dataKey="v" fill="#1f5fbf" radius={[4, 4, 0, 0]} isAnimationActive={false} />
        </BarChart>
      </ResponsiveContainer></div>
  );
}

function ModelInfo({ d, pairs }) {
  const [tab, setTab] = useState("Métriques");
  const I = d.info, ML = Object.entries(d.models).filter(([k]) => k !== "GARCH");
  const imp = Object.entries(I.importance), mx = imp[0]?.[1] || 1;
  const why = (f) => I.indicator_why[f] || (f.startsWith("x_") ? I.extra_why["x_*"] : f.startsWith("d_") ? I.extra_why["d_*"] : I.extra_why[f] || "");
  const vc = (v) => (v === "VALIDÉ" ? "V0" : v === "REJETÉ" ? "V2" : "V1");
  const tabs = ["Métriques", "Validation", "Confiance", "Anti-leakage", "Débogage", "Variables", "Données", "Versions", "Multi-paires"];
  return (
    <details className="panel" style={{ padding: 0 }}>
      <summary>Modèle & métriques · modèle retenu sur validation : {d.kpi.best_model}</summary>
      <div className="dtabs">{tabs.map((t) => <button key={t} className={tab === t ? "on" : ""} onClick={() => setTab(t)}>{t}</button>)}</div>
      <div className="dbody">
        {tab === "Métriques" && <table><thead><tr><th>Modèle</th><th>Accuracy</th><th>Équilibrée</th><th>Sens. hausse</th><th>Sens. baisse</th><th>AUC</th><th>MCC</th><th>p-value</th><th>RMSE</th><th>Sharpe</th><th>Rend. %</th></tr></thead>
          <tbody>{ML.map(([k, m]) => <tr key={k}><td title={I.model_doc[k]?.why}>{k}</td><td>{pct(m.accuracy)}</td><td>{pct(m.balanced_accuracy)}</td><td>{pct(m.recall_up)}</td><td>{pct(m.recall_down)}</td><td>{num(m.auc, 3)}</td><td>{num(m.mcc, 3)}</td><td>{num(m.p_value, 3)}</td><td>{m.rmse != null ? m.rmse.toExponential(2) : "–"}</td><td>{num(m.backtest?.sharpe)}</td><td>{num(m.backtest?.total_return_pct)}</td></tr>)}</tbody></table>}
        {tab === "Métriques" && <div className="cols" style={{ marginTop: 14 }}>{Object.entries(I.model_doc).map(([k, v]) => <div key={k}><b>{k}</b><div className="small">Cible : {v.target}. {v.why}</div></div>)}</div>}
        {tab === "Validation" && <div className="cols">{ML.filter(([, m]) => m.validation).map(([k, m]) => <div key={k}>
          <b>{k}</b> <span className={`verdict ${vc(m.validation.verdict)}`}>{m.validation.verdict} · {(m.validation.score * 100).toFixed(0)}%</span>
          {m.validation.checks.map((c) => <div className="chk" key={c.name}><span className={c.ok ? "ok" : "ko"}>{c.ok ? "✓" : "✗"}</span>{c.name}</div>)}</div>)}</div>}
        {tab === "Anti-leakage" && I.leakage_tests.map((t) => <div className="chk" key={t.name}><span className={t.passed ? "ok" : "ko"}>{t.passed ? "✓" : "✗"}</span><b>{t.name}</b><span className="small">— {t.detail}</span></div>)}
        {tab === "Débogage" && <div className="cols">{ML.filter(([, m]) => m.hints).map(([k, m]) => <div key={k}><b>{k}</b>{m.hints.map((h, i) => <p key={i} className="small">• {h}</p>)}</div>)}</div>}
        {tab === "Variables" && <div className="cols"><div><b>Importance LightGBM (gain)</b>{imp.map(([f, v]) => <div key={f} title={why(f)} style={{ margin: "6px 0" }}><div className="small">{f} · {pct(v)}</div><div className="bar" style={{ width: `${(v / mx) * 100}%` }} /></div>)}</div>
          <div><b>Pourquoi ces indicateurs</b>{Object.entries(I.indicator_why).map(([k, v]) => <p key={k} className="small"><b>{k}</b> ({I.indicator_group[k]}) : {v}</p>)}{Object.entries(I.extra_why).map(([k, v]) => <p key={k} className="small"><b>{k}</b> : {v}</p>)}</div></div>}
        {tab === "Confiance" && <TrustTab d={d} />}
        {tab === "Versions" && <VersionsTab d={d} />}
        {tab === "Multi-paires" && <MultiPairTab pairs={pairs} ticker={d.ticker} />}
        {tab === "Données" && <div className="cols">
          <div><b>Qualité</b>{Object.entries(I.data_quality).map(([k, v]) => <div key={k} className="small">{k} : {typeof v === "number" ? num(v, v % 1 ? 2 : 0) : v}</div>)}</div>
          <div><b>Découpage & config</b>{Object.entries({ ...I.split, ...I.config }).map(([k, v]) => <div key={k} className="small">{k} : {String(v)}</div>)}</div>
          <div><b>Statistiques</b>{Object.entries(I.eda).map(([k, v]) => <div key={k} className="small">{k} : {num(v, 4)}</div>)}</div></div>}
      </div>
    </details>
  );
}

export default function App() {
  const [pairs, setPairs] = useState([]), [ticker, setTicker] = useState(null), [d, setD] = useState(null);
  const [pred, setPred] = useState(null), [job, setJob] = useState(null), [err, setErr] = useState("");
  const [live, setLive] = useState(null), [busy, setBusy] = useState(false), [notice, setNotice] = useState(""), [tick, setTick] = useState(0);
  const [auto, setAuto] = useState(false), [autoRetrain, setAutoRetrain] = useState(true);
  const timer = useRef(null);
  const stop = () => clearInterval(timer.current);

  const load = async (t) => {
    stop(); setErr(""); setJob(null);
    try { const x = await api(`/api/dashboard/${encodeURIComponent(t)}`); setD(x); setPred(x.prediction); refreshPairs(); api("/api/refresh", post({ ticker: t, refresh: false })).then(setLive).catch(() => {}); }
    catch (e) {
      setD(null);
      try { const j = await api(`/api/train/${encodeURIComponent(t)}`, { method: "POST" }); poll(t, j.id); }
      catch (e2) { setErr(e2.message); }
    }
  };
  const poll = (t, id) => {
    stop(); const tick = async () => {
      try { const j = await api(`/api/jobs/${id}`); setJob(j); if (j.status === "done") { stop(); setNotice(j.result?.message || ""); load(t); } if (j.status === "error") stop(); }
      catch { /* API momentanément occupée : on réessaie */ }
    }; tick(); timer.current = setInterval(tick, 2000);
  };
  const refreshNow = async () => {
    if (!ticker || !d) return; setBusy(true); setErr("");
    try {
      const r = await api("/api/refresh", post({ ticker, refresh: true, auto_retrain: autoRetrain, model: pred?.model || d.kpi.best_model, horizon: pred?.horizon || 12, confidence: pred?.confidence || 0.9 }));
      setLive(r); setPred(r.prediction); setTick((x) => x + 1); if (r.retrain_job) poll(ticker, r.retrain_job.id);
    } catch (e) { setErr(e.message); } finally { setBusy(false); }
  };
  const retrain = async () => { try { const j = await api(`/api/train/${encodeURIComponent(ticker)}`, { method: "POST" }); setNotice(""); poll(ticker, j.id); } catch (e) { setErr(e.message); } };
  useEffect(() => { if (!auto || !d) return; const id = setInterval(refreshNow, 300000); return () => clearInterval(id); }, [auto, d, pred, autoRetrain]);
  const refreshPairs = () => api("/api/pairs").then((r) => setPairs(r.pairs));
  useEffect(() => { api("/api/pairs").then((r) => { setPairs(r.pairs); pick(r.default); }).catch((e) => setErr("API injoignable : lancez `uvicorn backend.api:app --port 8000`. " + e.message)); return stop; }, []);
  const pick = (t) => { setTicker(t); setLive(null); setNotice(""); load(t); };

  const best = d?.models[d?.kpi.best_model], M = d?.kpi.market, doc = d?.kpi.doc || {};
  const typical = d?.train_seconds ? `~${Math.max(1, Math.round(d.train_seconds / 60))} min` : "3 à 8 min (CPU)";
  const label = pairs.find((p) => p.ticker === ticker)?.label || ticker;
  const download = () => { const a = document.createElement("a"); a.href = URL.createObjectURL(new Blob([JSON.stringify(d.kpi, null, 2)], { type: "application/json" })); a.download = `kpi_${ticker}.json`; a.click(); };

  return (
    <div className="wrap">
      <header>
        <div><h1>{label}</h1><div className="sub">{d ? `${M.last_price.toFixed(M.last_price > 20 ? 3 : 5)} · ${d.version} entraîné le ${d.trained_at} · intervalle ${d.info.config.interval}` : "Prévision directionnelle & volatilité"}</div></div>
        <div className="tabs" role="tablist">{pairs.map((p) => <button key={p.ticker} role="tab" className={`tab ${p.ticker === ticker ? "on" : ""}`} onClick={() => pick(p.ticker)}><span className={`dot ${p.trained ? "ok" : ""}`} />{p.label}</button>)}</div>
      </header>
      {err && <p className="err">{err}</p>}
      {d && <div className="toolbar">
        <button className="mini pri" onClick={refreshNow} disabled={busy}>{busy ? "Actualisation…" : "Actualiser les données"}</button>
        <label><input type="checkbox" checked={auto} onChange={(e) => setAuto(e.target.checked)} /> auto (5 min)</label>
        <label><input type="checkbox" checked={autoRetrain} onChange={(e) => setAutoRetrain(e.target.checked)} /> réentraîner auto (≥ {live?.status?.retrain_threshold || 500} nouvelles barres)</label>
        <button className="mini" onClick={retrain} disabled={!!job}>Réentraîner maintenant</button>
        {live && <span className="small">Données jusqu'au {live.status.data_end} UTC · +{live.status.bars_since_train} barres depuis l'entraînement{live.status.retrain_due ? " · réentraînement conseillé" : ""}</span>}
      </div>}
      {d && job && <div className="banner">{job.status === "error" ? <span className="err">Réentraînement en échec : {job.error}</span> : <>Réentraînement d'un challenger : {job.stage} ({job.progress}%)<div className="prog"><div style={{ width: `${job.progress}%` }} /></div></>}</div>}
      {d && notice && <div className="banner">{notice}</div>}
      {!d && ticker && !err && <Overlay job={job} ticker={ticker} label={label} typical={typical} />}
      {d && <>
        <div className="panel kpis">
          <div className="kgrp"><h3>Marché</h3>
            <Kpi label="Rendement période" value={num(M.period_return_pct) + "%"} doc={doc.period_return_pct} tone={M.period_return_pct >= 0 ? "pos" : "neg"} />
            <Kpi label="Volatilité annualisée" value={num(M.ann_vol_pct) + "%"} doc={doc.ann_vol_pct} />
            <Kpi label="Drawdown max" value={num(M.max_drawdown_pct) + "%"} doc={doc.max_drawdown_pct} tone="neg" />
            <Kpi label="Kurtosis" value={num(M.kurtosis, 1)} doc={doc.kurtosis} /></div>
          <div className="kgrp"><h3>Modèle {d.kpi.best_model} (test)</h3>
            <Kpi label="Accuracy" value={pct(best.accuracy)} doc={doc.accuracy} />
            <Kpi label="Sensibilité hausse / baisse" value={`${pct(best.recall_up, 0)} / ${pct(best.recall_down, 0)}`} doc={doc.recall_down} />
            <Kpi label="AUC" value={num(best.auc, 3)} doc={doc.auc} />
            <Kpi label="Confiance modèle" value={`${d.trust.score}/100 · ${d.trust.grade}`} doc="Score composite : edge, walk-forward, calibration, coûts, bandes, leakage (onglet Confiance)" tone={d.trust.score >= 50 ? "pos" : "neg"} /></div>
          <div className="kgrp"><h3>Stratégie (nette de coûts)</h3>
            <Kpi label="Sharpe" value={num(best.backtest.sharpe)} doc={doc.sharpe} tone={best.backtest.sharpe > 0 ? "pos" : "neg"} />
            <Kpi label="Rendement" value={num(best.backtest.total_return_pct) + "%"} doc={doc.total_return_pct} />
            <Kpi label="Drawdown max" value={num(best.backtest.max_drawdown_pct) + "%"} doc={doc.max_drawdown_pct} tone="neg" />
            <Kpi label="Transactions" value={best.backtest.n_trades} doc={doc.n_trades} />
            <button className="ranges" style={{ float: "none", marginTop: 8, cursor: "pointer", border: "1px solid var(--line)", background: "#fff", borderRadius: 6, padding: "3px 9px" }} onClick={download}>Exporter KPI (JSON)</button></div>
        </div>
        <div className="grid main"><PriceChart d={d} pred={pred} /><PredictPanel d={d} ticker={ticker} pred={pred} setPred={setPred} /></div>
        <div className="grid three"><LivePanel live={live} /><AlertsPanel live={live} /><AnalystPanel ticker={ticker} tick={tick} /></div>
        <div className="grid three"><Equity d={d} /><Vol d={d} /><Compare d={d} /></div>
        <ModelInfo d={d} pairs={pairs} />
        <p className="small">Outil d'étude, pas un conseil financier. Les performances passées (même hors-échantillon) ne garantissent rien.</p>
      </>}
    </div>
  );
}
