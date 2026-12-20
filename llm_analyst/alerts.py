"""Alertes DÉTERMINISTES (sans LLM, sans clé API). Le LLM ne fait qu'expliquer/prioriser : il ne crée ni ne modifie ces règles."""
MIN_TRUST = 50      # en dessous, un signal n'est qu'une information, jamais un candidat achat/vente


def rule_alerts(snap, pred, st, trust_score, prev_signal):
    A = []; add = lambda level, kind, text: A.append({"level": level, "type": kind, "text": text})
    sig, v = pred["signal"], snap["values"]; trusted = trust_score is not None and trust_score >= MIN_TRUST
    if sig in ("LONG", "SHORT"):
        side = "ACHAT" if sig == "LONG" else "VENTE"
        if trusted: add("signal", side, f"Candidat {side} : P(hausse)={pred['prob_up']:.1%} (seuil {pred['threshold']:.1%} ± {pred['band']:.1%}), confiance modèle {trust_score}/100.")
        else: add("warn", "CONFIANCE_FAIBLE", f"Signal {sig} mais confiance modèle {trust_score}/100 < {MIN_TRUST} : information seulement.")
    if prev_signal and prev_signal != sig: add("info", "CHANGEMENT_SIGNAL", f"Signal passé de {prev_signal} à {sig}.")
    rsi = v.get("rsi_14")
    if rsi is not None and ((sig == "LONG" and rsi > 70) or (sig == "SHORT" and rsi < 30)):
        add("warn", "CONFLIT_RSI", f"RSI {rsi:.0f} contredit le signal {sig} (surachat/survente).")
    if (snap.get("garch_ratio") or 0) > 2: add("warn", "VOLATILITE", f"Volatilité prévue {snap['garch_ratio']:.1f}× sa médiane récente : réduire la taille de position.")
    if (st.get("psi_max") or 0) > 0.25: add("warn", "DERIVE", f"Dérive des données (PSI max {st['psi_max']:.2f} > 0.25) : le modèle voit un marché différent de l'entraînement.")
    if st.get("retrain_due"): add("info", "REENTRAINEMENT", f"{st['bars_since_train']} nouvelles barres depuis l'entraînement : réentraînement conseillé.")
    return A
