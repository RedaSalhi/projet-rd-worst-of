"""
Phase 2 — toutes les expériences numériques, panier AAPL / MSFT / NVDA :

    python3 experiments/run_all.py            # ~10-15 min
    python3 experiments/run_all.py --quick    # version rapide pour tester

Sorties : results/figures/*.pdf|png, results/tables/*.csv, results/summary.json
Graines aléatoires fixées : résultats reproductibles.
"""

import argparse
import json
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from worstof import (TICKERS, Market, OUCorr, PriceCurve, price_closed_form, price_mc,  # noqa: E402
                     price_conditional, match_mean_correlation, expected_rho_bar, correlation_gamma,
                     correlation_vega, delta_constant)
from worstof.calibration import estimate_ou  # noqa: E402
from worstof.hedging import hedge_pnl  # noqa: E402

FIG = ROOT / "results" / "figures"
TAB = ROOT / "results" / "tables"
RAW = ROOT / "results" / "raw"
FIG.mkdir(parents=True, exist_ok=True)
RAW.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)

SUMMARY = {}
N_STEPS = 52  # grille hebdomadaire


# --------------------------------------------------------------------------- #
def exp_validation(mkt, quick):
    """E0 : formule fermée vs Monte-Carlo ; convergence en N ; convergence en pas de temps."""
    rows = []
    for K in (0.9, 1.0, 1.1):
        for rho in (-0.3, 0.0, 0.5, 0.9):
            m = replace(mkt, K=K)
            cf = price_closed_form(m, rho)
            mc, se = price_mc(m, rho, n_paths=150_000 if quick else 1_000_000, n_steps=1, seed=7)
            rows.append({"K": K, "rho": rho, "formule": cf, "mc": mc, "se": se, "z": (mc - cf) / se})
    t = pd.DataFrame(rows)
    t.to_csv(TAB / "T1_validation_mc_vs_formule.csv", index=False)
    SUMMARY["validation_max_abs_z"] = float(t.z.abs().max())

    cf = price_closed_form(mkt, 0.5)
    Ns = [1_000, 4_000, 16_000, 64_000, 256_000] + ([] if quick else [1_024_000])
    conv = []
    for N in Ns:
        errs = [price_mc(mkt, 0.5, N, 1, seed=s)[0] - cf for s in range(20 if N < 500_000 else 8)]
        conv.append({"N": N, "rmse": float(np.sqrt(np.mean(np.square(errs)))),
                     "se": price_mc(mkt, 0.5, N, 1, seed=99)[1]})
    conv = pd.DataFrame(conv)
    conv.to_csv(TAB / "T1b_convergence_N.csv", index=False)

    curve = PriceCurve(mkt)
    rows = []
    for n in (4, 12, 52, 252):
        c = match_mean_correlation(OUCorr(kappa=2.0, eta=1.0), 0.5, mkt.T, n)
        p, se, _ = price_conditional(mkt, c, 100_000 if quick else 400_000, n, seed=5, curve=curve)
        rows.append({"n_steps": n, "price": p, "se": se, "theta_matched": c.theta})
    pd.DataFrame(rows).to_csv(TAB / "T6_convergence_dt.csv", index=False)


# --------------------------------------------------------------------------- #
def exp_h1(mkt):
    """E1 (H1) : prix et convexité en fonction de l'équicorrélation (tableau + courbes brutes)."""
    rhos = np.linspace(-0.45, 0.95, 57)
    rows, curves = [], {"rho": rhos}
    for K in (0.9, 1.0, 1.1):
        m = replace(mkt, K=K)
        curves[f"price_{K}"] = np.array([price_closed_form(m, r) for r in rhos])
        curves[f"gamma_{K}"] = np.array([correlation_gamma(m, r) for r in rhos])
        for r in (0.0, 0.5, 0.9):
            rows.append({"K": K, "rho": r, "price": price_closed_form(m, r),
                         "corr_vega": correlation_vega(m, r), "corr_gamma": correlation_gamma(m, r)})
    pd.DataFrame(rows).to_csv(TAB / "T2_prix_sensibilites_rho.csv", index=False)
    np.savez(RAW / "h1_curves.npz", **curves)


# --------------------------------------------------------------------------- #
def exp_h2(mkt, quick):
    """E2 (H2) : écart stochastique - constant à E[rho_bar] fixé ; approximation de Jensen."""
    rho0 = 0.5
    curve = PriceCurve(mkt)
    v0 = float(curve(rho0))
    gam = correlation_gamma(mkt, rho0)
    N = 100_000 if quick else 400_000
    rows = []
    for kappa in (0.5, 2.0, 5.0):
        for eta in [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0]:
            if eta == 0:
                rows.append({"kappa": kappa, "eta": 0.0, "price": v0, "se": 0.0, "premium": 0.0,
                             "var_rho_bar": 0.0, "jensen": 0.0, "theta": float(np.arctanh(1 / 3))})
                continue
            c = match_mean_correlation(OUCorr(kappa=kappa, eta=eta), rho0, mkt.T, N_STEPS)
            p, se, rb = price_conditional(mkt, c, N, N_STEPS, seed=21, curve=curve)
            rows.append({"kappa": kappa, "eta": eta, "price": p, "se": se, "premium": p - v0,
                         "var_rho_bar": float(rb.var()), "jensen": 0.5 * gam * rb.var(),
                         "theta": c.theta, "mean_rho_bar_mc": float(rb.mean())})
    t = pd.DataFrame(rows)
    t["premium_pct_price"] = 100 * t.premium / v0
    t.to_csv(TAB / "T3_prime_correlation_stochastique.csv", index=False)


    rows = []
    for K in (0.9, 1.0, 1.1):
        m = replace(mkt, K=K)
        cK = PriceCurve(m)
        for r0 in (0.2, 0.5, 0.8):
            c = match_mean_correlation(OUCorr(kappa=2.0, eta=1.0), r0, m.T, N_STEPS)
            p, se, rb = price_conditional(m, c, N, N_STEPS, seed=22, curve=cK)
            v = float(cK(r0))
            rows.append({"K": K, "rho_mean": r0, "price_const": v, "price_stoch": p, "se": se,
                         "premium": p - v, "premium_pct": 100 * (p - v) / v,
                         "jensen": 0.5 * correlation_gamma(m, r0) * rb.var()})
    pd.DataFrame(rows).to_csv(TAB / "T3b_prime_vs_niveau_et_strike.csv", index=False)


# --------------------------------------------------------------------------- #
def exp_calibration():
    r = pd.read_csv(ROOT / "data/historical_stats/log_returns.csv", index_col=0, parse_dates=True)[list(TICKERS)]
    rows, est = [], {}
    for w in (21, 63, 126):
        e = estimate_ou(r, w)
        est[w] = e
        rows.append({k: v for k, v in e.items() if k not in ("rho_series", "rho_pairs")})
    pd.DataFrame(rows).to_csv(TAB / "T4_calibration_ou.csv", index=False)

    pairs = [(a, b) for i, a in enumerate(TICKERS) for b in TICKERS[i + 1:]]
    est[63]["rho_series"].to_csv(RAW / "calibration_windows_63d.csv", header=["rho"])
    SUMMARY["calibration_63d"] = {k: v for k, v in est[63].items() if k not in ("rho_series", "rho_pairs")}
    last5 = r[r.index > r.index.max() - pd.DateOffset(years=5)]
    SUMMARY["pair_corr_5y"] = {f"{a}-{b}": float(last5[[a, b]].corr().iloc[0, 1]) for a, b in pairs}
    return est[63]


# --------------------------------------------------------------------------- #
def exp_calibrated_case(mkt, cal, quick):
    corr = OUCorr(kappa=cal["kappa"], theta=cal["theta"], eta=cal["eta"])
    rho_c = expected_rho_bar(corr, mkt.T, N_STEPS)
    curve = PriceCurve(mkt)
    v_const = float(curve(rho_c))
    N = 100_000 if quick else 400_000
    p_cond, se_cond, rb = price_conditional(mkt, corr, N, N_STEPS, seed=31, curve=curve)
    rows = [{"model": "constant rho = E[rho_bar]", "lam": np.nan, "price": v_const, "se": 0.0},
            {"model": "stochastique (MC conditionnel)", "lam": 0.0, "price": p_cond, "se": se_cond}]
    samples = {lam: price_mc(mkt, replace(corr, lam=lam), N, N_STEPS, seed=32, return_samples=True)
               for lam in (-0.5, -0.25, 0.0, 0.25, 0.5)}
    base = samples[0.0][2]
    for lam, (p, se, x) in samples.items():
        d = x - base
        rows.append({"model": "stochastique (MC complet)", "lam": lam, "price": p, "se": se,
                     "diff_vs_lam0": float(d.mean()), "se_diff": float(d.std(ddof=1) / np.sqrt(len(d)))})
    t = pd.DataFrame(rows)
    t["ecart_vs_const_pct"] = 100 * (t.price - v_const) / v_const
    t.to_csv(TAB / "T5_cas_calibre_prix.csv", index=False)

    # deltas en t = 0 : modèle constant (= stochastique à l'ordre 1) vs stochastique exact E[Delta(rho_bar)]
    d_c = delta_constant(mkt, np.ones(3), mkt.T, rho_c)
    sub = rb[:20_000]
    d_s = delta_constant(mkt, np.ones((len(sub), 3)), mkt.T, sub).mean(axis=0)
    pd.DataFrame([{"model": "constant (= stochastique ordre 1 en t=0)",
                   **{f"delta_{k}": float(v) for k, v in zip(TICKERS, d_c)}, "corr_vega": correlation_vega(mkt, rho_c)},
                  {"model": "stochastique exact E[Delta(rho_bar)]",
                   **{f"delta_{k}": float(v) for k, v in zip(TICKERS, d_s)}, "corr_vega": np.nan}]
                 ).to_csv(TAB / "T5b_deltas_t0.csv", index=False)
    SUMMARY["calibrated_case"] = {"rho_c": rho_c, "price_const": v_const, "price_stoch": p_cond, "se": se_cond,
                                  "std_rho_bar": float(rb.std()),
                                  "rho_bar_q05_q95": [float(np.quantile(rb, .05)), float(np.quantile(rb, .95))],
                                  "max_delta_gap_order1": float(np.abs(d_s - d_c).max())}
    return corr, rho_c, p_cond


# --------------------------------------------------------------------------- #
def exp_hedging(mkt, corr, rho_c, v_stoch, quick):
    n_paths = 2_000 if quick else 10_000
    v_const = price_closed_form(mkt, rho_c)
    t0 = time.time()
    prem = {"const": v_const, "const_live": v_const, "stoch": v_stoch}
    ctrl = hedge_pnl(mkt, rho_c, ["const"], n_paths, N_STEPS, {"const": v_const}, rho_c, seed=50)[0]["const"]
    res, rho_bar_real = hedge_pnl(mkt, corr, list(prem), n_paths, N_STEPS, prem, rho_c, corr=corr, seed=60)

    names = {"temoin": "Témoin : ρ constant, delta exact",
             "const": "ρ stochastique, delta ρ constant",
             "const_live": r"ρ stochastique, delta $\rho_t$ observé",
             "stoch": "ρ stochastique, delta modèle stochastique"}
    allres = {"temoin": ctrl, **res}
    rows = []
    for k, x in allres.items():
        q05 = np.quantile(x, 0.05)
        rows.append({"strategie": names[k], "mean": x.mean(), "se_mean": x.std() / np.sqrt(len(x)),
                     "std": x.std(), "q05": q05, "q01": np.quantile(x, 0.01),
                     "es05": x[x <= q05].mean(), "std_vs_temoin": x.std() / ctrl.std()})
    t = pd.DataFrame(rows)
    t.to_csv(TAB / "T7_couverture_pnl.csv", index=False)

    reg = {}
    for k in res:
        A = np.vstack([np.ones_like(rho_bar_real), rho_bar_real - rho_c]).T
        coef, *_ = np.linalg.lstsq(A, res[k], rcond=None)
        reg[k] = {"slope": float(coef[1]), "r2": float(1 - (res[k] - A @ coef).var() / res[k].var())}
    SUMMARY["hedging"] = {"table": t.to_dict(orient="records"), "regression_on_rho_bar": reg,
                          "n_paths": n_paths, "seconds": time.time() - t0}
    np.savez(RAW / "hedging.npz", rho_bar=rho_bar_real, rho_c=rho_c, **allres)



# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    mkt = Market()
    SUMMARY["market"] = asdict(mkt)
    for name, f in [("validation", lambda: exp_validation(mkt, args.quick)),
                    ("H1", lambda: exp_h1(mkt)),
                    ("H2", lambda: exp_h2(mkt, args.quick))]:
        s = time.time()
        f()
        print(f"[{name}] {time.time() - s:.0f}s", flush=True)
    s = time.time()
    cal = exp_calibration()
    corr, rho_c, v_stoch = exp_calibrated_case(mkt, cal, args.quick)
    print(f"[calibration + cas calibré] {time.time() - s:.0f}s", flush=True)
    s = time.time()
    exp_hedging(mkt, corr, rho_c, v_stoch, args.quick)
    print(f"[couverture] {time.time() - s:.0f}s", flush=True)
    with open(ROOT / "results" / "summary.json", "w") as f:
        json.dump(SUMMARY, f, indent=2, default=float)
    import figures
    figures.main()
    print(f"Terminé en {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
