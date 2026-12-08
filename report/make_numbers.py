"""
Génère report/generated/numbers.tex (macros \\Num...) et les tableaux LaTeX à partir de results/.
Aucun chiffre du rapport n'est saisi à la main : relancer ce script après experiments/run_all.py.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
TAB = ROOT / "results" / "tables"
OUT = ROOT / "report" / "generated"
OUT.mkdir(parents=True, exist_ok=True)
S = json.load(open(ROOT / "results" / "summary.json"))


def fr(x, d=2):
    """Nombre au format français, signe moins typographique."""
    if round(x, d) == 0:
        x = 0.0
    s = f"{x:,.{d}f}".replace(",", "\\,").replace(".", "{,}")
    return s.replace("-", "$-$") if x < 0 else s


def pct(x, d=1):
    return fr(100 * x, d) + "\\,\\%"


macros = {}
m = S["market"]
macros["SigA"] = pct(m["sigmas"][0])
macros["SigB"] = pct(m["sigmas"][1])
macros["SigC"] = pct(m["sigmas"][2])
pc = S["pair_corr_5y"]
macros.update(CorrAB=fr(pc["AAPL-MSFT"]), CorrAC=fr(pc["AAPL-NVDA"]), CorrBC=fr(pc["MSFT-NVDA"]))
macros["Rate"] = pct(m["r"], 2)
macros["MaxZ"] = fr(S["validation_max_abs_z"], 1)

# calibration
cal = pd.read_csv(TAB / "T4_calibration_ou.csv").set_index("window_days")
c63 = cal.loc[63]
macros.update(KappaCal=fr(c63.kappa), ThetaCal=fr(c63.theta), EtaCal=fr(c63.eta),
              HalfLife=fr(12 * c63.half_life_years, 1), RhoMeanHist=fr(c63.rho_mean_realized),
              NobsCal=str(int(c63.n_obs)), KappaShort=fr(cal.loc[21].kappa, 1),
              KappaLong=fr(cal.loc[126].kappa, 1), RhoMinHist=fr(c63.rho_min), RhoMaxHist=fr(c63.rho_max))

# H1
t2 = pd.read_csv(TAB / "T2_prix_sensibilites_rho.csv")
atm = t2[t2.K == 1.0].set_index("rho")
macros.update(PriceRhoZero=pct(atm.loc[0.0].price, 2), PriceRhoHalf=pct(atm.loc[0.5].price, 2),
              PriceRhoNine=pct(atm.loc[0.9].price, 2), CorrVegaHalf=pct(atm.loc[0.5].corr_vega, 2),
              CorrGammaHalf=pct(atm.loc[0.5].corr_gamma, 2), CorrGammaNine=pct(atm.loc[0.9].corr_gamma, 1))

# H2
t3 = pd.read_csv(TAB / "T3_prime_correlation_stochastique.csv")
nz = t3[t3.eta > 0]
r = nz[(nz.kappa == 2.0) & (nz.eta == 1.0)].iloc[0]
w = nz.loc[nz.premium_pct_price.idxmin()]
rel_err = ((nz.jensen - nz.premium).abs() / nz.premium.abs())
macros.update(PremKtwoEone=fr(r.premium_pct_price, 2) + "\\,\\%", PremKtwoEoneAbs=fr(1e4 * r.premium, 1),
              PremWorst=fr(w.premium_pct_price, 1) + "\\,\\%", PremWorstKappa=fr(w.kappa, 1),
              PremWorstEta=fr(w.eta, 1), JensenMaxRelErr=fr(100 * rel_err.max(), 0) + "\\,\\%",
              JensenMedRelErr=fr(100 * rel_err.median(), 0) + "\\,\\%",
              ThetaShift=fr(r.theta - np.arctanh(1 / 3), 2))

# cas calibré
cc = S["calibrated_case"]
t5 = pd.read_csv(TAB / "T5_cas_calibre_prix.csv")
full = t5[t5.model == "stochastique (MC complet)"].set_index("lam")
v_c = cc["price_const"]
macros.update(RhoC=fr(cc["rho_c"]), PriceConstCal=pct(v_c, 2), PriceStochCal=pct(cc["price_stoch"], 2),
              PremCal=fr(100 * (cc["price_stoch"] - v_c) / v_c, 2) + "\\,\\%",
              PremCalAbs=fr(1e4 * (cc["price_stoch"] - v_c), 1),
              StdRhoBar=fr(cc["std_rho_bar"]), RhoBarQlow=fr(cc["rho_bar_q05_q95"][0]),
              RhoBarQhigh=fr(cc["rho_bar_q05_q95"][1]),
              LamNegEffect=fr(100 * full.loc[-0.5].diff_vs_lam0 / v_c, 1) + "\\,\\%",
              LamPosEffect=fr(100 * full.loc[0.5].diff_vs_lam0 / v_c, 1) + "\\,\\%",
              LamSe=fr(100 * full.loc[0.5].se_diff / v_c, 2) + "\\,\\%")
d = pd.read_csv(TAB / "T5b_deltas_t0.csv").set_index("model")
dc, ds = d.iloc[0], d.iloc[1]
macros.update(DeltaAconst=fr(dc.delta_AAPL, 3), DeltaBconst=fr(dc.delta_MSFT, 3), DeltaCconst=fr(dc.delta_NVDA, 3),
              DeltaAstoch=fr(ds.delta_AAPL, 3), DeltaBstoch=fr(ds.delta_MSFT, 3), DeltaCstoch=fr(ds.delta_NVDA, 3),
              DeltaGap=fr(cc["max_delta_gap_order1"], 4))

# couverture
t7 = pd.read_csv(TAB / "T7_couverture_pnl.csv")
h = S["hedging"]
macros.update(HedgeN=f"{h['n_paths']:,}".replace(",", "\\,"),
              StdTemoin=pct(t7.iloc[0]["std"], 2),
              StdRatioConst=fr(100 * (t7.iloc[1].std_vs_temoin - 1), 0) + "\\,\\%",
              StdRatioLive=fr(100 * (t7.iloc[2].std_vs_temoin - 1), 0) + "\\,\\%",
              StdRatioStoch=fr(100 * (t7.iloc[3].std_vs_temoin - 1), 0) + "\\,\\%",
              RtwoStoch=fr(h["regression_on_rho_bar"]["stoch"]["r2"], 2),
              SlopeStoch=fr(h["regression_on_rho_bar"]["stoch"]["slope"] * 100, 1))

# convergence dt
t6 = pd.read_csv(TAB / "T6_convergence_dt.csv").set_index("n_steps")
macros["DtSpread"] = fr(1e4 * (t6.price.max() - t6.price.min()), 1)

with open(OUT / "numbers.tex", "w") as f:
    for k, v in macros.items():
        f.write(f"\\newcommand{{\\Num{k}}}{{{v}}}\n")


# ---------------------------------------------------------------- tableaux
def write(name, body):
    (OUT / name).write_text(body)


lines = []
for (K, g) in pd.read_csv(TAB / "T3b_prime_vs_niveau_et_strike.csv").groupby("K"):
    for _, x in g.iterrows():
        lines.append(f"{fr(100*K,0)}\\,\\% & {fr(x.rho_mean,1)} & {fr(100*x.price_const,2)} & "
                     f"{fr(100*x.price_stoch,2)} & {fr(1e4*x.premium,1)} & {fr(1e4*x.jensen,1)} & "
                     f"{fr(x.premium_pct,2)}\\,\\% \\\\")
    lines.append("\\addlinespace")
write("tab_prime.tex", "\n".join(lines[:-1]))

lines = []
for _, x in pd.read_csv(TAB / "T7_couverture_pnl.csv").iterrows():
    name = x.strategie.replace("$\\rho_t$", "ρ_t").replace("ρ_t", "$\\rho_t$").replace("ρ", "$\\rho$")
    lines.append(f"{name} & {fr(100*x['mean'],2)} & {fr(100*x['std'],2)} & {fr(100*x.q05,2)} & "
                 f"{fr(100*x.es05,2)} & {fr(x.std_vs_temoin,2)} \\\\")
write("tab_hedge.tex", "\n".join(lines))

lines = []
for lam, x in full.iterrows():
    lines.append(f"{fr(lam,2)} & {fr(100*x.price,2)} & {fr(1e4*x.diff_vs_lam0,1)} & {fr(1e4*x.se_diff,1)} & "
                 f"{fr(100*(x.price - v_c)/v_c,2)}\\,\\% \\\\")
write("tab_lambda.tex", "\n".join(lines))

lines = []
for wd, x in cal.iterrows():
    lines.append(f"{wd} j & {int(x.n_obs)} & {fr(x.kappa,2)} & {fr(x.theta,2)} & {fr(x.eta,2)} & "
                 f"{fr(0.25 * (1 + 3 * np.tanh(x.theta)),2)} & {fr(12*x.half_life_years,1)} \\\\")
write("tab_calib.tex", "\n".join(lines))

lines = []
for n, x in t6.iterrows():
    lines.append(f"{n} & {fr(100*x.price,3)} & {fr(1e4*x.se,1)} \\\\")
write("tab_dt.tex", "\n".join(lines))
print(f"{len(macros)} macros, tableaux écrits dans {OUT}")
