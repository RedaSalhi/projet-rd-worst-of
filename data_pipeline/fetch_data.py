"""
Pipeline de données — Worst-of call : corrélation & volatilité (historique / locale / stochastique)

Ce que le script récupère et construit :
  1. Prix historiques (Close, Adj Close, dividendes, splits)   -> Yahoo Finance
  2. Indices de vol implicite (VIX, VIX3M, VXN, VXAPL) + snapshot
     des indices de corrélation implicite Cboe (COR1M..COR1Y)   -> Yahoo Finance
  3. Courbe des taux US Treasury + SOFR                         -> FRED (CSV public, sans clé)
  4. Chaînes d'options complètes (calls + puts, toutes maturités) -> Yahoo Finance
  5. Surface de volatilité implicite NETTOYÉE et recalculée :
       - forward et dividende implicite par maturité (parité call-put)
       - vol implicite Black-76 sur les prix mid des options OTM
       - fit SVI par maturité + grille lisse (K/S0, T) prête pour Dupire / Heston
  6. Statistiques historiques : vols, corrélations, covariances,
     corrélations glissantes 30/60/90 j, vol EWMA

Usage :
    python3 data_pipeline/fetch_data.py                 # tickers par défaut AAPL MSFT NVDA
    python3 data_pipeline/fetch_data.py --tickers AAPL MSFT --start 2015-01-01

Relancer le script chaque jour de bourse archive un nouveau snapshot d'options
dans data/options/<date>/ : c'est ce qui permet ensuite de backtester le hedging.
"""

import argparse
import io
import json
import warnings
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd
import yfinance as yf
from scipy.optimize import brentq, least_squares
from scipy.stats import norm

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent / "data"
DEFAULT_TICKERS = ["AAPL", "MSFT", "NVDA"]
VOL_INDICES = ["^VIX", "^VIX3M", "^VXN", "^VXAPL"]
COR_INDICES = ["^COR1M", "^COR3M", "^COR6M", "^COR1Y"]
FRED_SERIES = {  # tenor en années -> série FRED (Treasury constant maturity, % bond-equivalent)
    1 / 12: "DGS1MO", 0.25: "DGS3MO", 0.5: "DGS6MO", 1: "DGS1", 2: "DGS2",
    3: "DGS3", 5: "DGS5", 7: "DGS7", 10: "DGS10",
}
TRADING_DAYS = 252


# --------------------------------------------------------------------------- #
# 1. Prix historiques
# --------------------------------------------------------------------------- #
def fetch_prices(tickers, start):
    out = ROOT / "prices"
    out.mkdir(parents=True, exist_ok=True)
    raw = yf.download(tickers, start=start, auto_adjust=False, actions=True,
                      progress=False, group_by="column")
    adj = raw["Adj Close"][tickers].dropna(how="all")
    close = raw["Close"][tickers].dropna(how="all")
    adj.to_csv(out / "adj_close.csv")
    close.to_csv(out / "close.csv")
    raw["Volume"][tickers].to_csv(out / "volume.csv")

    divs = {}
    for t in tickers:
        d = yf.Ticker(t).dividends
        d.index = d.index.tz_localize(None)
        divs[t] = d[d.index >= start]
    pd.DataFrame(divs).to_csv(out / "dividends.csv")
    print(f"[prix] {len(adj)} jours, {adj.index.min().date()} -> {adj.index.max().date()}")
    return adj, close, divs


# --------------------------------------------------------------------------- #
# 2. Indices de vol / corrélation implicite
# --------------------------------------------------------------------------- #
def fetch_implied_indices(start):
    out = ROOT / "implied_indices"
    out.mkdir(parents=True, exist_ok=True)
    hist = {}
    for s in VOL_INDICES:
        h = yf.Ticker(s).history(start=start)
        if len(h):
            h.index = h.index.tz_localize(None).normalize()
            hist[s.lstrip("^")] = h["Close"]
    pd.DataFrame(hist).to_csv(out / "vol_indices_history.csv")

    cor = {}
    for s in COR_INDICES:
        h = yf.Ticker(s).history(period="5d")  # Yahoo n'expose pas l'historique des COR
        if len(h):
            cor[s.lstrip("^")] = {"date": str(h.index[-1].date()), "value": float(h["Close"].iloc[-1]),
                                  "n_obs_available": int(len(h))}
    with open(out / "cboe_implied_correlation_snapshot.json", "w") as f:
        json.dump(cor, f, indent=2)
    print(f"[indices implicites] vol: {list(hist)} | corrélation: {cor}")
    return cor


# --------------------------------------------------------------------------- #
# 3. Taux
# --------------------------------------------------------------------------- #
def _fred(series_id):
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    df = pd.read_csv(io.StringIO(urlopen(url, timeout=30).read().decode()))
    df.columns = ["date", series_id]
    df["date"] = pd.to_datetime(df["date"])
    df[series_id] = pd.to_numeric(df[series_id], errors="coerce")
    return df.set_index("date")[series_id]


def fetch_rates(start):
    out = ROOT / "rates"
    out.mkdir(parents=True, exist_ok=True)
    series = {sid: _fred(sid) for sid in list(FRED_SERIES.values()) + ["SOFR"]}
    hist = pd.DataFrame(series)
    hist = hist[hist.index >= start]
    hist.to_csv(out / "rates_history_pct.csv")

    # Courbe zéro-coupon du jour en taux continu (approx : CMT semi-annuel -> continu)
    last = hist[list(FRED_SERIES.values())].ffill().iloc[-1]
    curve = pd.DataFrame({
        "tenor_years": list(FRED_SERIES.keys()),
        "series": list(FRED_SERIES.values()),
        "yield_pct": [last[s] for s in FRED_SERIES.values()],
    })
    curve["r_cont"] = 2 * np.log(1 + curve["yield_pct"] / 200)
    curve.attrs["asof"] = str(hist[list(FRED_SERIES.values())].dropna(how="all").index[-1].date())
    curve.to_csv(out / "zero_curve_today.csv", index=False)
    print(f"[taux] courbe au {curve.attrs['asof']} :",
          ", ".join(f"{s}={y:.2f}%" for s, y in zip(curve.series, curve.yield_pct)))
    return curve


def rate(curve, T):
    """Taux continu interpolé linéairement (extrapolation plate)."""
    return float(np.interp(T, curve["tenor_years"], curve["r_cont"]))


# --------------------------------------------------------------------------- #
# 4. Chaînes d'options brutes
# --------------------------------------------------------------------------- #
def fetch_option_chains(tickers, snap_dir):
    snap_dir.mkdir(parents=True, exist_ok=True)
    chains, spots = {}, {}
    for t in tickers:
        tk = yf.Ticker(t)
        spot = float(tk.history(period="1d")["Close"].iloc[-1])
        spots[t] = spot
        frames = []
        for exp in tk.options:
            try:
                ch = tk.option_chain(exp)
            except Exception as e:  # une maturité qui échoue ne bloque pas le reste
                print(f"   ! {t} {exp}: {e}")
                continue
            for kind, df in (("C", ch.calls), ("P", ch.puts)):
                df = df.copy()
                df["type"], df["expiry"] = kind, exp
                frames.append(df)
        raw = pd.concat(frames, ignore_index=True)
        raw["underlying"], raw["spot"] = t, spot
        raw.to_csv(snap_dir / f"{t}_chain_raw.csv", index=False)
        chains[t] = raw
        print(f"[options] {t}: spot={spot:.2f}, {raw.expiry.nunique()} maturités, {len(raw)} contrats")
    return chains, spots


# --------------------------------------------------------------------------- #
# 5. Surface de vol implicite
# --------------------------------------------------------------------------- #
def black76(F, K, T, sigma, df, is_call):
    if sigma <= 0 or T <= 0:
        return df * max((F - K) if is_call else (K - F), 0.0)
    sd = sigma * np.sqrt(T)
    d1 = (np.log(F / K) + 0.5 * sd * sd) / sd
    d2 = d1 - sd
    if is_call:
        return df * (F * norm.cdf(d1) - K * norm.cdf(d2))
    return df * (K * norm.cdf(-d2) - F * norm.cdf(-d1))


def implied_vol(price, F, K, T, df, is_call):
    intrinsic = df * max((F - K) if is_call else (K - F), 0.0)
    if price <= intrinsic + 1e-8:
        return np.nan
    try:
        return brentq(lambda s: black76(F, K, T, s, df, is_call) - price, 1e-4, 5.0, xtol=1e-8)
    except ValueError:
        return np.nan


def implied_forward(calls, puts, spot, df):
    """Forward implicite via parité C - P = DF (F - K), sur les strikes proches de la monnaie."""
    m = calls.merge(puts, on="strike", suffixes=("_c", "_p"))
    m = m[(m.bid_c > 0) & (m.bid_p > 0)]
    if len(m) < 3:
        return np.nan
    m = m.assign(dist=(m.strike - spot).abs()).nsmallest(8, "dist")
    fwd = m.strike + (m.mid_c - m.mid_p) / df
    return float(np.median(fwd))


def svi_total_var(k, a, b, rho, m, s):
    return a + b * (rho * (k - m) + np.sqrt((k - m) ** 2 + s ** 2))


def fit_svi(k, iv, T, iv_spread):
    """SVI brut (Gatheral) : w(k) = a + b(rho(k-m) + sqrt((k-m)^2 + s^2)), w = sigma^2 T.
    Résidus en points de vol, pondérés par l'inverse de la fourchette bid/ask, multi-start
    (le problème est non convexe)."""
    w = iv ** 2 * T
    wt = 1.0 / np.clip(iv_spread, 0.005, 0.10)
    wt = wt / wt.mean()

    def resid(p):
        return wt * (np.sqrt(np.clip(svi_total_var(k, *p), 1e-10, None) / T) - iv)

    lb = [-w.max(), 1e-6, -0.999, -1.0, 1e-3]
    ub = [w.max() * 2, 5.0, 0.999, 1.0, 2.0]
    best = None
    for rho0 in (-0.7, -0.3, 0.2):
        for m0 in (-0.1, 0.0, 0.1):
            for s0 in (0.05, 0.2, 0.5):
                x0 = [max(w.min() * 0.5, 1e-6), 0.1, rho0, m0, s0]
                res = least_squares(resid, x0, bounds=(lb, ub))
                if best is None or res.cost < best.cost:
                    best = res
    a, b, rho, m, s = best.x
    ok = (a + b * s * np.sqrt(1 - rho ** 2)) >= 0  # variance minimale positive
    fit_iv = np.sqrt(np.clip(svi_total_var(k, *best.x), 1e-10, None) / T)
    return best.x, bool(ok), float(np.sqrt(np.mean((fit_iv - iv) ** 2)))


def build_surface(ticker, raw, spot, curve, now, out_dir,
                  min_days=7, max_spread=0.5, k_bounds=(-0.6, 0.5)):
    df = raw.copy()
    df["expiry_dt"] = pd.to_datetime(df["expiry"]) + pd.Timedelta(hours=21)  # 16h ET ~ 21h UTC
    df["T"] = (df["expiry_dt"] - now.replace(tzinfo=None)).dt.total_seconds() / (365.0 * 86400)
    df["mid"] = (df["bid"] + df["ask"]) / 2
    df = df[(df["T"] > min_days / 365) & (df["bid"] > 0) & (df["ask"] > df["bid"])]
    df = df[(df["ask"] - df["bid"]) / df["mid"] <= max_spread]

    rows, fwd_rows, svi_rows = [], [], []
    for exp, g in df.groupby("expiry"):
        T = g["T"].iloc[0]
        r = rate(curve, T)
        disc = np.exp(-r * T)
        F = implied_forward(g[g.type == "C"], g[g.type == "P"], spot, disc)
        if np.isfinite(F):
            fwd_rows.append({"expiry": exp, "T": T, "r": r, "df": disc, "forward": F})
    fwd = pd.DataFrame(fwd_rows).sort_values("T")
    # Spot implicite : le spot Yahoo et les cotations d'options ne sont pas synchrones
    # (décalage de quelques minutes, gênant un jour de forte variation). On l'infère des
    # 3 maturités les plus courtes : S = F * DF (dividendes négligeables à < 1 mois).
    spot_impl = float(np.median((fwd.forward * fwd.df).head(3)))
    fwd["spot_implied"] = spot_impl
    fwd["q_implied"] = fwd.r - np.log(fwd.forward / spot_impl) / fwd["T"]  # dividende + borrow
    fwd.to_csv(out_dir / f"{ticker}_forwards_dividends.csv", index=False)

    for _, fr in fwd.iterrows():
        exp, T, r, disc, F, q_impl = fr.expiry, fr["T"], fr.r, fr.df, fr.forward, fr.q_implied
        g = df[df.expiry == exp]
        calls, puts = g[g.type == "C"], g[g.type == "P"]

        # OTM uniquement : puts sous le forward, calls au-dessus (limite la prime d'exercice américain)
        otm = pd.concat([puts[puts.strike < F], calls[calls.strike >= F]])
        for _, o in otm.iterrows():
            iv = implied_vol(o["mid"], F, o["strike"], T, disc, o["type"] == "C")
            iv_bid = implied_vol(o["bid"], F, o["strike"], T, disc, o["type"] == "C")
            iv_ask = implied_vol(o["ask"], F, o["strike"], T, disc, o["type"] == "C")
            rows.append({
                "expiry": exp, "T": T, "type": o["type"], "strike": o["strike"],
                "moneyness_S": o["strike"] / spot_impl, "log_moneyness_F": np.log(o["strike"] / F),
                "bid": o["bid"], "ask": o["ask"], "mid": o["mid"],
                "volume": o.get("volume"), "open_interest": o.get("openInterest"),
                "forward": F, "r": r, "q_implied": q_impl,
                "iv_mid": iv, "iv_bid": iv_bid, "iv_ask": iv_ask,
                "iv_yahoo": o.get("impliedVolatility"),
            })

    surf = pd.DataFrame(rows).dropna(subset=["iv_mid"])
    surf = surf[(surf.log_moneyness_F > k_bounds[0]) & (surf.log_moneyness_F < k_bounds[1])
                & (surf.iv_mid > 0.03) & (surf.iv_mid < 3)]
    surf.to_csv(out_dir / f"{ticker}_iv_surface_points.csv", index=False)

    # --- fit SVI par maturité
    for exp, g in surf.groupby("expiry"):
        if len(g) < 6:
            continue
        k = g.log_moneyness_F.values
        spread = (g.iv_ask - g.iv_bid).fillna(0.05).values
        params, ok, rmse = fit_svi(k, g.iv_mid.values, g["T"].iloc[0], spread)
        svi_rows.append({"expiry": exp, "T": g["T"].iloc[0], "forward": g.forward.iloc[0],
                         "a": params[0], "b": params[1], "rho": params[2], "m": params[3],
                         "sigma": params[4], "n_points": len(g), "rmse_vol": rmse,
                         "median_bidask_vol": float(np.median(spread)),
                         "valid": bool(ok),
                         "atm_iv": float(np.sqrt(svi_total_var(0.0, *params) / g["T"].iloc[0]))})
    svi = pd.DataFrame(svi_rows).sort_values("T")
    svi.to_csv(out_dir / f"{ticker}_svi_params.csv", index=False)

    # --- grille lisse (K/S0, T) : interpolation linéaire en variance totale à k fixé (en forward)
    grid = svi_grid(svi[svi.valid], spot_impl)
    grid.to_csv(out_dir / f"{ticker}_iv_grid.csv")
    print(f"[surface] {ticker}: spot implicite {spot_impl:.2f} (Yahoo {spot:.2f}), {len(surf)} points, {len(svi)} slices SVI "
          f"(RMSE moy. {svi.rmse_vol.mean():.2%} vs bid/ask {svi.median_bidask_vol.mean():.2%}), "
          f"vol ATM 1M≈{np.interp(1/12, svi['T'], svi.atm_iv):.1%}, 1Y≈{np.interp(1, svi['T'], svi.atm_iv):.1%}")
    return surf, svi, fwd, grid, spot_impl


def svi_grid(svi, spot,
             moneyness=np.round(np.arange(0.5, 1.51, 0.05), 2),
             tenors=(1/12, 2/12, 3/12, 6/12, 9/12, 1.0, 1.5, 2.0)):
    """Vol implicite sur une grille K/S0 x T, interpolée en variance totale entre slices SVI."""
    Ts = svi["T"].values
    # q implicite interpolé pour reconstruire le forward aux tenors de la grille
    q_by_T = np.log(svi["forward"].values / spot)  # = (r - q) T
    out = pd.DataFrame(index=moneyness, columns=[f"{t:.3f}" for t in tenors], dtype=float)
    out.index.name = "K_over_S0"
    for t in tenors:
        if t > Ts.max() * 1.05:
            continue
        carry = np.interp(t, Ts, q_by_T / Ts) * t
        F = spot * np.exp(carry)
        for mny in moneyness:
            k = np.log(mny * spot / F)
            w_slices = np.array([svi_total_var(k, *row[["a", "b", "rho", "m", "sigma"]].values)
                                 for _, row in svi.iterrows()])
            if t <= Ts[0]:
                w = w_slices[0] * t / Ts[0]
            else:
                w = np.interp(t, Ts, w_slices)
            out.loc[mny, f"{t:.3f}"] = np.sqrt(max(w, 0) / t)
    return out


# --------------------------------------------------------------------------- #
# 6. Statistiques historiques
# --------------------------------------------------------------------------- #
def historical_stats(adj, tickers):
    out = ROOT / "historical_stats"
    out.mkdir(parents=True, exist_ok=True)
    rets = np.log(adj / adj.shift(1)).dropna()
    rets.to_csv(out / "log_returns.csv")

    summary = {}
    end = rets.index.max()
    windows = {"full": rets.index.min(), "5y": end - pd.DateOffset(years=5),
               "3y": end - pd.DateOffset(years=3), "1y": end - pd.DateOffset(years=1),
               "6m": end - pd.DateOffset(months=6)}
    for name, s in windows.items():
        r = rets[rets.index > s]
        vol = r.std() * np.sqrt(TRADING_DAYS)
        corr = r.corr()
        cov = r.cov() * TRADING_DAYS
        corr.to_csv(out / f"corr_{name}.csv")
        cov.to_csv(out / f"cov_annualized_{name}.csv")
        summary[name] = {"n_obs": len(r), "vol": vol.round(4).to_dict(),
                         "drift_ann": (r.mean() * TRADING_DAYS).round(4).to_dict(),
                         "corr": corr.round(4).to_dict()}

    # corrélations et vols glissantes
    pairs = [(a, b) for i, a in enumerate(tickers) for b in tickers[i + 1:]]
    roll = {}
    for w in (30, 60, 90, 252):
        for a, b in pairs:
            roll[f"{a}_{b}_{w}d"] = rets[a].rolling(w).corr(rets[b])
    pd.DataFrame(roll).dropna(how="all").to_csv(out / "rolling_correlations.csv")
    rv = {f"{t}_{w}d": rets[t].rolling(w).std() * np.sqrt(TRADING_DAYS)
          for w in (30, 60, 90, 252) for t in tickers}
    pd.DataFrame(rv).dropna(how="all").to_csv(out / "rolling_vols.csv")

    # vol EWMA RiskMetrics (lambda = 0.94)
    ewma = (rets ** 2).ewm(alpha=1 - 0.94, adjust=False).mean().pipe(np.sqrt) * np.sqrt(TRADING_DAYS)
    ewma.to_csv(out / "ewma_vol.csv")

    with open(out / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("[historique] vol 1Y :", summary["1y"]["vol"])
    print("[historique] corr 1Y :\n", rets[rets.index > windows["1y"]].corr().round(3))
    return rets, summary


def dividend_estimates(divs, spots):
    """Rendement en dividende forward : somme des dividendes des 12 derniers mois / spot."""
    est = {}
    for t, d in divs.items():
        last12 = d[d.index > d.index.max() - pd.DateOffset(months=12)] if len(d) else d
        est[t] = {"last_dividend": float(d.iloc[-1]) if len(d) else 0.0,
                  "last_ex_date": str(d.index[-1].date()) if len(d) else None,
                  "ttm_dividends": float(last12.sum()),
                  "ttm_yield_cont": float(np.log(1 + last12.sum() / spots[t]))}
    return est


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tickers", nargs="+", default=DEFAULT_TICKERS)
    ap.add_argument("--start", default="2015-01-01")
    ap.add_argument("--skip-history", action="store_true",
                    help="ne récupère que le snapshot d'options (pour l'archivage quotidien)")
    args = ap.parse_args()
    tickers = args.tickers
    now = datetime.now(timezone.utc)
    snap_dir = ROOT / "options" / now.strftime("%Y-%m-%d")

    curve = fetch_rates(args.start)
    if not args.skip_history:
        adj, close, divs = fetch_prices(tickers, args.start)
        cor = fetch_implied_indices(args.start)
        rets, summary = historical_stats(adj, tickers)
    chains, spots = fetch_option_chains(tickers, snap_dir)
    curve.to_csv(snap_dir / "zero_curve.csv", index=False)

    surf_summary = {}
    for t in tickers:
        surf, svi, fwd, grid, spot_impl = build_surface(t, chains[t], spots[t], curve, now, snap_dir)
        surf_summary[t] = {
            "spot_yahoo": spots[t],
            "spot_implied_from_options": spot_impl,
            "atm_iv_term_structure": dict(zip(svi.expiry, svi.atm_iv.round(4))),
            "q_implied_by_expiry": dict(zip(fwd.expiry, fwd.q_implied.round(4))),
        }

    meta = {"snapshot_utc": now.isoformat(), "tickers": tickers, "spots": spots,
            "rates_asof": curve.attrs.get("asof"), "surfaces": surf_summary}
    if not args.skip_history:
        meta["dividends"] = dividend_estimates(divs, spots)
        meta["cboe_implied_correlation"] = cor
    with open(snap_dir / "metadata.json", "w") as f:
        json.dump(meta, f, indent=2, default=str)
    print(f"\nTerminé. Snapshot options : {snap_dir}")


if __name__ == "__main__":
    main()
