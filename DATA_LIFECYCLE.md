# Cycle de vie des données, des modèles et de l'analyse IA

## 1. Statique vs live
| Couche | Contenu | Quand ça change |
|---|---|---|
| **Statique (lente)** | historique brut local, modèles entraînés (`versions/vNNN`), métriques d'évaluation | à l'entraînement / promotion |
| **Live (rapide)** | indicateurs (RSI, MACD, Bollinger, ATR, vol, GARCH…), prédiction, bande, alertes, PSI | à chaque « Actualiser » |

Les indicateurs sont des fonctions pures des barres OHLC : **on ne les stocke pas, on les recalcule** (jamais périmés).

## 2. Disposition sur disque
```
data/raw/<ticker>_<interval>.parquet   # historique cumulé (FX 1h, exogènes, daily) ; repli .csv sans pyarrow
artifacts/<paire>/
  current.json                         # pointeur vers la version CHAMPIONNE
  versions/v001/ …                     # meta.json, kpi.json, dashboard.json, lgbm_*.joblib, bands.joblib, scaler.joblib, lstm.pt
  metrics_history.json                 # toutes les tentatives (promues ou non) avec comparaison champion/challenger
  pred_log.csv                         # journal des prédictions + issue réelle (précision LIVE)
  llm_cache.json                       # dernière analyse LLM (évite les appels inutiles)
```

## 3. Refresh incrémental (`backend/store.py`)
1. Lit la dernière date locale, télécharge depuis (dernière date − 3 jours) : les dernières barres, parfois révisées, sont corrigées.
2. Fusionne, supprime les doublons (on garde la plus récente), trie. **La barre en cours n'est jamais stockée.**
3. Yahoo limite le 1h à ~730 jours : en cumulant localement, l'historique dépasse cette limite avec le temps.
4. Si Yahoo est injoignable, les données locales sont utilisées (avertissement dans les logs).

## 4. Réentraînement (champion / challenger, `backend/lifecycle.py`)
- **Déclencheurs** : bouton « Réentraîner maintenant », ou automatique après ≥ 500 nouvelles barres (case à cocher), `RETRAIN_BARS` modifiable.
- Un **challenger** est entraîné sur toutes les données accumulées dans `versions/vNNN`.
- **Comparaison équitable** : le champion et le challenger sont évalués sur la *fenêtre de test du challenger*, que ni l'un ni l'autre n'ont vue à l'entraînement (les nouvelles données sont toujours postérieures).
- **Promotion** si : validation non « REJETÉ » ET (accuracy équilibrée + AUC) ≥ celles du champion. Sinon le champion est conservé et la version rejetée est supprimée.
- **Mise à jour des métriques** : à la promotion, `current.json` pointe la nouvelle version, donc `dashboard.json` / `kpi.json` (métriques, confiance, KPI) changent. `metrics_history.json` garde l'évolution (onglet *Versions*).
- Seules 2 versions promues sont gardées sur disque.

## 5. Comment juger qu'un modèle est fiable (onglet *Confiance*, score /100)
Edge vs majorité & persistance (p<0.01) · walk-forward (blocs AUC>0.5) · calibration (ECE) · Sharpe net à 2 pb · équilibre hausse/baisse & MCC · couverture des bandes (90 % ±3) · anti-leakage · stabilité par régime de volatilité.
S'y ajoutent la comparaison **multi-paires**, la **précision LIVE** (`pred_log.csv`, seule vraie preuve hors-échantillon) et la dérive **PSI** (>0.25 = marché différent de l'entraînement).
FX 1h : une accuracy de 51-54 % est déjà un bon résultat ; > 60 % est suspect.

## 6. Bandes de prédiction
- **Bande conforme** (défaut) : régression quantile LightGBM (q05/q50/q95) + calibration conforme (CQR) sur la validation. La couverture réelle est mesurée sur le test (tableau dans *Confiance*).
- **Cône GARCH** : alternative paramétrique. Les deux sont sélectionnables dans le graphique.
- **Trajectoire médiane** : modèles directs aux horizons 1/4/12/24 h, interpolés (pas de récursion, donc pas d'erreur cumulée). Horizon max 24 h.

## 7. Analyste IA (`llm_analyst/`)
- Lit `OPENAI_API_KEY` (et optionnellement `OPENAI_MODEL`, défaut `gpt-4o-mini`, **à vérifier dans votre compte**) dans l'environnement du serveur. La clé n'atteint jamais le navigateur.
- Envoie un **digest chiffré compact** (≈3k tokens) : métriques, confiance, indicateurs live, alertes, changements depuis la dernière analyse. Jamais les séries brutes.
- Appel uniquement si le digest a changé (cache). Sortie JSON stricte : niveau de confiance, forces, risques, anomalies, changements, actions, position suggérée avec condition d'invalidation, synthèse.
- **Alertes achat/vente = règles déterministes** (`alerts.py`) : candidat ACHAT/VENTE seulement si signal hors zone neutre ET confiance modèle ≥ 50 ; conflit RSI, pic de volatilité, dérive, changement de signal, réentraînement conseillé. Le LLM les commente, ne les crée pas.
- Extras : question libre sur le modèle, rapport Markdown (`/api/report/<t>` ou `python -m llm_analyst.analyst EURUSD=X --report`).
- Limites : le LLM ne voit que le digest, ne peut pas vérifier le modèle lui-même, et n'est pas un conseil financier.

## 8. Commandes utiles
```bash
python -m backend.pipeline EURUSD=X [--fast] [--force]     # entraîne un challenger (--force = promotion forcée)
uvicorn backend.api:app --port 8000                          # API (depuis la racine du projet)
set OPENAI_API_KEY=...        (Windows)   |   export OPENAI_API_KEY=...   (Linux/Mac)
python tests/smoke_test.py                                   # test sans réseau (données synthétiques, LLM simulé)
```
