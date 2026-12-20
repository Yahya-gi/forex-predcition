# FX Forecast — pipeline Data Science + dashboard React + analyste IA

## Lancement
```bash
pip install -r requirements.txt            # torch optionnel (sinon LSTM ignoré)
set OPENAI_API_KEY=sk-...                  # optionnel : active l'analyste IA (export sous Linux/Mac)
uvicorn backend.api:app --port 8000        # depuis la racine ; 1er lancement : EUR/USD s'entraîne tout seul
cd frontend && npm install && npm run dev  # http://localhost:5173
```
Autre paire : cliquer son onglet → entraînement automatique. Autre ticker : l'ajouter dans `PAIRS` (`backend/pipeline.py`).

## Structure
- `backend/pipeline.py` : cellules `#%%` (Config · Données · EDA · **Indicateurs & KPI** · Dataset/anti-leakage · Modèles · Évaluation · Prédiction · Graphiques · Orchestrateur)
- `backend/store.py` (stockage local incrémental) · `bands.py` (bandes conformes) · `trust.py` (indices de confiance) · `lifecycle.py` (versions, champion/challenger, journal live) · `api.py` (FastAPI)
- `llm_analyst/` : alertes par règles + analyste OpenAI (léger, sans dépendance)
- `frontend/` : Vite + React + Recharts · `tests/smoke_test.py` · **`DATA_LIFECYCLE.md` : détails du cycle de vie**

## Points d'attention
- Yahoo : 1h limité à ~730 j (le stockage local fait grandir l'historique). Un exogène indisponible est ignoré (warning).
- FX 1h : accuracy réaliste 51-54 %. > 60 % = suspect. Outil d'étude, pas un conseil financier.
