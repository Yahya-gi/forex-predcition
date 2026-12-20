import React, { useEffect, useState } from "react";
import { ResponsiveContainer, LineChart, Line, XAxis, YAxis, Tooltip, CartesianGrid } from "recharts";

const api = async (url, opts) => {
  const r = await fetch(url, opts);
  if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || `HTTP ${r.status}`);
  return r.json();
};
const pct = (v, d = 1) => (v == null ? "–" : (v * 100).toFixed(d) + "%");
const num = (v, d = 2) => (v == null ? "–" : Number(v).toFixed(d));
const axis = { fontSize: 11, fill: "#5f6f7e" };
const ok = (b) => <span className={b ? "ok" : "ko"}>{b ? "✓" : "✗"}</span>;

export function LivePanel({ live }) {
  if (!live) return <div className="panel"><h2>Indicateurs en direct</h2><div className="hint">Chargement…</div></div>;
  const v = live.snapshot.values, s = live.snapshot.states, st = live.status, ls = live.live_stats;
  const rows = [["RSI (14)", num(v.rsi_14, 0), s.RSI], ["MACD hist.", v.macd_hist != null ? (v.macd_hist * 1e4).toFixed(2) + " pb" : "–", s.MACD], ["Bollinger %b", num(v.bb_pct_b), s.Bollinger],
    ["ATR (14)", v.atr_14 != null ? (v.atr_14 * 1e4).toFixed(1) + " pb" : "–"], ["Vol 24h", v.vol_24 != null ? (v.vol_24 * 1e4).toFixed(1) + " pb/barre" : "–"],
    ["Vol GARCH suivante", v.garch_vol != null ? (v.garch_vol * 1e4).toFixed(1) + " pb" : "–", live.snapshot.garch_ratio ? `${num(live.snapshot.garch_ratio, 1)}× médiane` : null],
    ["Momentum 24h", pct(v.mom_24, 2)], ["Écart SMA50", pct(v.dist_sma50, 2)]];
  return (
    <div className="panel"><h2>Indicateurs en direct</h2>
      <div className="hint">Recalculés sur les données locales à chaque actualisation (non stockés).</div>
      {rows.map(([k, val, chip]) => <div className="krow" key={k} style={{ cursor: "default" }}><span>{k}</span><b>{val} {chip && <span className="chip">{chip}</span>}</b></div>)}
      <div className="small" style={{ marginTop: 8 }}>
        Données : {st.data_end} UTC · {st.n_bars} barres · +{st.bars_since_train} depuis l'entraînement<br />
        Dérive (PSI max) : <b className={st.psi_max > 0.25 ? "neg" : ""}>{num(st.psi_max)}</b>{st.psi_top?.[0] && ` (${st.psi_top[0].feature})`}<br />
        Précision LIVE : {ls.n_evaluated ? `${pct(ls.hit_rate)} sur ${ls.n_signals} signaux · bande 1 barre ${pct(ls.band_coverage_1bar, 0)}` : `${ls.n_logged} prédiction(s) loguée(s), en attente de la barre suivante`}
      </div>
    </div>
  );
}

export function AlertsPanel({ live }) {
  const A = live?.alerts || [];
  return (
    <div className="panel"><h2>Alertes</h2>
      <div className="hint">Règles déterministes (sans IA). Un signal n'est un candidat achat/vente que si la confiance modèle ≥ 50.</div>
      {!A.length && <div className="small">Aucune alerte.</div>}
      {A.map((a, i) => <div key={i} className={`alert ${a.level}`}><b>{a.type.replaceAll("_", " ")}</b><div>{a.text}</div></div>)}
    </div>
  );
}

const List = ({ t, xs }) => xs?.length ? <div><b>{t}</b>{xs.map((x, i) => <div className="small" key={i}>• {x}</div>)}</div> : null;

export function AnalystPanel({ ticker, tick }) {
  const [res, setRes] = useState(null), [busy, setBusy] = useState(false), [err, setErr] = useState(""), [auto, setAuto] = useState(true);
  const [q, setQ] = useState(""), [ans, setAns] = useState("");
  const run = async (force) => {
    setBusy(true); setErr("");
    try { setRes(await api(`/api/analyst/${encodeURIComponent(ticker)}?force=${force}`)); } catch (e) { setErr(e.message); } finally { setBusy(false); }
  };
  useEffect(() => { setRes(null); setAns(""); api(`/api/analyst/${encodeURIComponent(ticker)}?cached_only=true`).then((r) => r && setRes(r)).catch(() => {}); }, [ticker]);
  useEffect(() => { if (auto && tick > 0) run(false); }, [tick]);
  const ask = async () => {
    if (!q.trim()) return; setBusy(true); setErr("");
    try { setAns((await api("/api/analyst/chat", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ ticker, question: q }) })).answer); }
    catch (e) { setErr(e.message); } finally { setBusy(false); }
  };
  const r = res?.result;
  return (
    <div className="panel"><h2>Analyste IA (OpenAI)</h2>
      <div className="hint">Reçoit un digest chiffré compact, jamais les séries brutes. N'invente pas de chiffres ; ne remplace pas les alertes.</div>
      <div className="row">
        <button className="mini" disabled={busy} onClick={() => run(false)}>{busy ? "Analyse…" : "Analyser"}</button>
        <button className="mini" disabled={busy} onClick={() => run(true)}>Forcer</button>
        <a className="mini" href={`/api/report/${encodeURIComponent(ticker)}`} target="_blank" rel="noreferrer">Rapport .md</a>
        <label className="small"><input type="checkbox" checked={auto} onChange={(e) => setAuto(e.target.checked)} /> auto après actualisation</label>
      </div>
      {err && <div className="err">{err.includes("OPENAI_API_KEY") ? "Clé absente : définissez la variable d'environnement OPENAI_API_KEY puis relancez l'API." : err}</div>}
      {r && <div className="ai">
        <div><span className={`pill T_${r.trust_level}`}>confiance {r.trust_level}</span> <span className="small">{res.model} · {res.at}{res.cached ? " · en cache" : ""}</span></div>
        <p>{r.summary}</p>
        <div className="stance"><b>Position suggérée : {r.stance?.bias} ({r.stance?.confidence})</b><div className="small">{r.stance?.conditions}</div><div className="small">Invalidation : {r.stance?.invalidation}</div></div>
        <List t="Points forts" xs={r.strengths} /><List t="Risques" xs={r.risks} /><List t="Anomalies" xs={r.anomalies} /><List t="Changements" xs={r.what_changed} />
        <List t="Actions" xs={r.actions?.map((a) => `P${a.priority} — ${a.action}`)} /><List t="Alertes commentées" xs={r.alert_notes?.map((a) => `${a.rule} : ${a.comment}`)} />
      </div>}
      <div className="row" style={{ marginTop: 10 }}>
        <input className="txt" placeholder="Question sur le modèle…" value={q} onChange={(e) => setQ(e.target.value)} onKeyDown={(e) => e.key === "Enter" && ask()} />
        <button className="mini" disabled={busy} onClick={ask}>Demander</button>
      </div>
      {ans && <p className="small" style={{ whiteSpace: "pre-wrap" }}>{ans}</p>}
    </div>
  );
}

export function TrustTab({ d }) {
  const T = d.trust, wf = T.walk_forward, cal = T.calibration;
  const bins = cal.bins.map((b) => ({ ...b, ideal: b.pred }));
  return (
    <div className="cols">
      <div><b>Score de confiance : {T.score}/100 · {T.grade}</b>
        {T.items.map((i) => <div className="chk" key={i.name}>{ok(i.ok)}<div>{i.name} <span className="small">({i.weight} pts) — {i.detail}</span></div></div>)}
        <p className="small">Un bon chiffre isolé ne prouve rien : la confiance vient de la cohérence (blocs, régimes, coûts, calibration) et du suivi LIVE.</p></div>
      <div><b>Walk-forward (fenêtre extensible)</b>
        <table><thead><tr><th>Bloc</th><th>Début</th><th>Acc.</th><th>Maj.</th><th>AUC</th></tr></thead><tbody>
          {wf.folds.map((f) => <tr key={f.fold}><td>{f.fold}</td><td>{f.start}</td><td>{pct(f.accuracy)}</td><td>{pct(f.majority_acc)}</td><td>{num(f.auc, 3)}</td></tr>)}</tbody></table>
        <p className="small">AUC {num(wf.mean_auc, 3)} ± {num(wf.std_auc, 3)} · blocs AUC&gt;0.5 : {pct(wf.share_auc_pos, 0)}</p>
        <b>Sensibilité aux coûts</b>
        <table><thead><tr><th>Coût (pb)</th><th>Sharpe</th><th>Rend. %</th></tr></thead><tbody>{T.cost_sensitivity.map((c) => <tr key={c.cost_bps}><td>{c.cost_bps}</td><td>{num(c.sharpe)}</td><td>{num(c.total_return_pct)}</td></tr>)}</tbody></table></div>
      <div><b>Calibration (prédit vs observé) · ECE {num(cal.ece, 3)}</b>
        <ResponsiveContainer width="100%" height={190}><LineChart data={bins}><CartesianGrid stroke="#e6ebf0" />
          <XAxis dataKey="pred" tick={axis} tickFormatter={(x) => x.toFixed(2)} /><YAxis tick={axis} width={36} domain={["auto", "auto"]} tickFormatter={(x) => x.toFixed(2)} /><Tooltip formatter={(x) => x.toFixed(3)} />
          <Line dataKey="ideal" stroke="#aab6c1" strokeDasharray="4 3" dot={false} isAnimationActive={false} /><Line dataKey="obs" stroke="#5b3fd0" strokeWidth={2} isAnimationActive={false} /></LineChart></ResponsiveContainer>
        <b>Régimes de volatilité</b>
        <table><thead><tr><th>Régime</th><th>n</th><th>Acc.</th><th>Équil.</th></tr></thead><tbody>{T.regimes.map((r) => <tr key={r.name}><td>{r.name}</td><td>{r.n}</td><td>{pct(r.accuracy)}</td><td>{pct(r.balanced_accuracy)}</td></tr>)}</tbody></table></div>
      <div><b>Bandes conformes : couverture mesurée sur le test</b>
        <table><thead><tr><th>h</th><th>Visé</th><th>Obtenu</th><th>Largeur pb</th></tr></thead><tbody>{d.band.coverage.map((r, i) => <tr key={i}><td>{r.h}</td><td>{pct(r.conf, 0)}</td><td className={Math.abs(r.picp - r.conf) < 0.03 ? "pos" : "neg"}>{pct(r.picp)}</td><td>{num(r.width_bp, 1)}</td></tr>)}</tbody></table>
        <b>Trajectoire médiane : direction</b>
        <table><thead><tr><th>h</th><th>Acc.</th><th>Majorité</th></tr></thead><tbody>{d.band.path.map((r) => <tr key={r.h}><td>{r.h}</td><td>{pct(r.dir_acc)}</td><td>{pct(r.majority_acc)}</td></tr>)}</tbody></table></div>
    </div>
  );
}

export function VersionsTab({ d }) {
  const H = [...(d.history || [])].reverse();
  return (
    <div><table><thead><tr><th>Version</th><th>Entraînée</th><th>Barres</th><th>Modèle</th><th>Équil.</th><th>AUC</th><th>Sharpe</th><th>Confiance</th><th>Verdict</th><th>Décision</th></tr></thead>
      <tbody>{H.map((e) => <tr key={e.version}><td>{e.version}{e.version === d.version && " ★"}</td><td>{e.trained_at.slice(0, 16)}</td><td>{e.n_bars}</td><td>{e.best_model}</td><td>{pct(e.balanced_accuracy)}</td><td>{num(e.auc, 3)}</td><td>{num(e.sharpe)}</td><td>{e.trust}</td><td>{e.verdict}</td><td title={e.reason}>{e.promoted ? "promu" : "rejeté"}</td></tr>)}</tbody></table>
      <p className="small">★ = champion actuel. Un challenger n'est promu que s'il est au moins aussi bon que le champion sur la MÊME fenêtre de test (jamais vue par l'un ni l'autre) ET non rejeté par les critères de validation.</p></div>
  );
}

export function MultiPairTab({ pairs, ticker }) {
  return (
    <div><table><thead><tr><th>Paire</th><th>Version</th><th>Modèle</th><th>Équil.</th><th>AUC</th><th>Sharpe</th><th>Confiance</th></tr></thead>
      <tbody>{pairs.filter((p) => p.trained).map((p) => <tr key={p.ticker}><td>{p.label}{p.ticker === ticker && " ◂"}</td><td>{p.version}</td><td>{p.best_model}</td><td>{pct(p.balanced_accuracy)}</td><td>{num(p.auc, 3)}</td><td>{num(p.sharpe)}</td><td>{p.trust} · {p.grade}</td></tr>)}</tbody></table>
      <p className="small">Un vrai signal se retrouve sur plusieurs paires. Un score élevé sur une seule paire et nul ailleurs est suspect (sur-ajustement ou hasard).</p></div>
  );
}
