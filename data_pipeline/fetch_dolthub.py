"""
Historique d'options AAPL / MSFT / NVDA depuis DoltHub (base publique post-no-preference/options).

Deux tables :
  - volatility_history : vol implicite (ATM ~30j) et vol historique, quotidiennes
  - option_chain       : bid / ask / vol implicite / greeks, ~3-4 maturités courtes par jour

L'API SQL de DoltHub renvoie au plus 1000 lignes et coupe les requêtes longues : on interroge
donc par trimestre (volatility_history) puis date par date (option_chain). Le téléchargement est
reprenable : chaque date est stockée dans son propre fichier, déjà présent = sauté.

Usage :
    python3 data_pipeline/fetch_dolthub.py                    # tout depuis 2019
    python3 data_pipeline/fetch_dolthub.py --start 2024-01-01
"""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

import pandas as pd
import yfinance as yf

API = "https://www.dolthub.com/api/v1alpha1/post-no-preference/options/master"
TICKERS = ["AAPL", "MSFT", "NVDA"]
ROOT = Path(__file__).resolve().parent.parent / "data" / "dolthub"
NUM_COLS = ["strike", "bid", "ask", "vol", "delta", "gamma", "theta", "vega", "rho"]


def sql(query, retries=4):
    for attempt in range(retries):
        try:
            with urlopen(f"{API}?{urlencode({'q': query})}", timeout=120) as r:
                d = json.load(r)
            status = d.get("query_execution_status")
            if status in ("Success", "RowLimit"):
                return d.get("rows", []), status == "RowLimit"
            raise RuntimeError(d.get("query_execution_message", status))
        except Exception as e:
            if attempt == retries - 1:
                raise
            time.sleep(2 * (attempt + 1))
    return [], False


def symbols_sql(tickers):
    return ", ".join(f"'{t}'" for t in tickers)


def fetch_vol_history(start, end, tickers):
    """Par trimestre : petite table, clé primaire (date, act_symbol)."""
    rows = []
    for q_start in pd.date_range(start, end, freq="QS").union([pd.Timestamp(start)]):
        q_end = min(q_start + pd.offsets.QuarterEnd(0), pd.Timestamp(end))
        chunk, capped = sql(
            f"SELECT * FROM volatility_history WHERE date BETWEEN '{q_start.date()}' "
            f"AND '{q_end.date()}' AND act_symbol IN ({symbols_sql(tickers)})")
        if capped:  # ne devrait pas arriver (3 tickers x ~63 jours)
            raise RuntimeError(f"limite de 1000 lignes atteinte sur {q_start.date()}")
        rows += chunk
    df = pd.DataFrame(rows).drop_duplicates(["date", "act_symbol"])
    df["date"] = pd.to_datetime(df["date"])
    for c in df.columns:
        if c.startswith(("hv_", "iv_")) and not c.endswith("_date"):
            df[c] = pd.to_numeric(df[c])
    df = df.sort_values(["date", "act_symbol"])
    out = ROOT / "volatility_history.csv"
    df.to_csv(out, index=False)
    print(f"[vol history] {len(df)} lignes, {df.date.nunique()} dates "
          f"({df.date.min().date()} -> {df.date.max().date()}) -> {out}")
    return sorted(df.date.dt.strftime("%Y-%m-%d").unique())


def fetch_chain_day(date, tickers):
    out = ROOT / "option_chain" / date[:4] / f"{date}.csv"
    if out.exists():
        return date, None
    rows, capped = sql(f"SELECT * FROM option_chain WHERE date='{date}' "
                       f"AND act_symbol IN ({symbols_sql(tickers)})")
    if capped:  # trop de lignes : un ticker à la fois
        rows = []
        for t in tickers:
            r, capped_t = sql(f"SELECT * FROM option_chain WHERE date='{date}' AND act_symbol='{t}'")
            if capped_t:
                raise RuntimeError(f"{date} {t}: plus de 1000 contrats")
            rows += r
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    return date, len(rows)


def consolidate():
    files = sorted((ROOT / "option_chain").glob("*/*.csv"))
    frames = [pd.read_csv(f) for f in files if f.stat().st_size > 1]
    df = pd.concat(frames, ignore_index=True)
    df[NUM_COLS] = df[NUM_COLS].apply(pd.to_numeric)
    df = df.sort_values(["act_symbol", "date", "expiration", "call_put", "strike"])
    for t, g in df.groupby("act_symbol"):
        # Les strikes / primes DoltHub sont bruts (non ajustés des splits), alors que les prix
        # Yahoo le sont. split_factor = produit des splits postérieurs à la date de cotation ;
        # strike_adj, bid_adj, ask_adj sont exprimés dans l'échelle de prix actuelle.
        splits = yf.Ticker(t).splits
        splits.index = splits.index.tz_localize(None)
        dates = pd.to_datetime(g["date"])
        g = g.assign(split_factor=[float(splits[splits.index > d].prod()) for d in dates])
        for c in ("strike", "bid", "ask"):
            g[f"{c}_adj"] = g[c] / g["split_factor"]
        g.to_csv(ROOT / f"{t}_option_chain_history.csv.gz", index=False)
        print(f"[chaînes] {t}: {len(g)} contrats, {g.date.nunique()} dates "
              f"({g.date.min()} -> {g.date.max()}), maturités/jour ≈ "
              f"{g.groupby('date').expiration.nunique().median():.0f}")
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2019-01-01")
    ap.add_argument("--end", default=pd.Timestamp.today().strftime("%Y-%m-%d"))
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)

    dates = fetch_vol_history(args.start, args.end, TICKERS)
    todo = [d for d in dates if not (ROOT / "option_chain" / d[:4] / f"{d}.csv").exists()]
    print(f"[chaînes] {len(dates)} dates, {len(todo)} à télécharger")
    failed = []
    with ThreadPoolExecutor(args.workers) as ex:
        futs = {ex.submit(fetch_chain_day, d, TICKERS): d for d in todo}
        for i, f in enumerate(as_completed(futs), 1):
            try:
                f.result()
            except Exception as e:
                failed.append(futs[f])
                print(f"   ! {futs[f]}: {e}")
            if i % 100 == 0:
                print(f"   {i}/{len(todo)}")
    if failed:
        print(f"{len(failed)} dates en échec, relancer le script pour les reprendre : {failed[:10]}")
    consolidate()


if __name__ == "__main__":
    main()
