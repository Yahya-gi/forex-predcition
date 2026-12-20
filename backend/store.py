"""
Stockage local incrémental des séries Yahoo (Parquet si pyarrow installé, sinon CSV).
- 1er appel : téléchargement complet ; appels suivants : seulement les nouvelles barres (+3 j de recouvrement
  qui corrigent les dernières barres révisées). L'historique peut ainsi dépasser les 730 j de Yahoo.
- La barre en cours (non terminée) n'est JAMAIS stockée.
"""
import os, logging
from pathlib import Path
import pandas as pd

log = logging.getLogger("fx")
DATA = Path(os.environ.get("FX_DATA", Path(__file__).resolve().parent.parent / "data" / "raw"))
try:
    import pyarrow  # noqa
    EXT = "parquet"
except ImportError:
    EXT = "csv"
OVERLAP = pd.Timedelta(days=3)
COLS = ["Open", "High", "Low", "Close"]


def _path(ticker, interval):
    DATA.mkdir(parents=True, exist_ok=True)
    safe = "".join(c if c.isalnum() or c == "." else "_" for c in ticker).strip("_")
    return DATA / f"{safe}_{interval}.{EXT}"


def _read(p):
    if not p.exists(): return None
    df = pd.read_parquet(p) if EXT == "parquet" else pd.read_csv(p, index_col=0)
    df.index = pd.to_datetime(df.index, utc=True); return df


def _download(ticker, interval, periods=None, start=None):
    import yfinance as yf
    tries = [{"start": start}] if start else [{"period": p} for p in periods]
    last = None
    for t in tries:
        try:
            d = yf.download(ticker, interval=interval, auto_adjust=False, progress=False, threads=False, **t)
            if isinstance(d.columns, pd.MultiIndex): d.columns = d.columns.get_level_values(0)
            if len(d): return d
        except Exception as e:
            last = e
    raise ValueError(f"Yahoo Finance : aucune donnée pour {ticker} ({last})")


def _norm(d, interval):
    d = d[[c for c in COLS if c in d.columns]].astype(float)
    d.index = pd.to_datetime(d.index, utc=True)
    d = d[~d.index.duplicated(keep="last")].sort_index()
    return d[d.index + pd.Timedelta(interval) <= pd.Timestamp.now(tz="UTC")]   # retire la barre en cours


def load_or_refresh(ticker, interval, periods, refresh=True):
    p = _path(ticker, interval); old = _read(p)
    if old is not None and not refresh: return old
    try:
        if old is None: new = _download(ticker, interval, periods=periods)
        else: new = _download(ticker, interval, start=(old.index[-1] - OVERLAP).strftime("%Y-%m-%d"))
    except Exception as e:
        if old is not None:
            log.warning("refresh %s échoué (%s) -> données locales", ticker, e); return old
        raise
    new = _norm(new, interval)
    df = new if old is None else pd.concat([old, new])
    df = df[~df.index.duplicated(keep="last")].sort_index()
    p.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(p) if EXT == "parquet" else df.to_csv(p)
    return df
