"""
Figures du rapport, construites à partir de results/ (tables, raw, summary.json) : aucun calcul lourd.

    python3 experiments/figures.py

Style : police du rapport (Source Sans 3), formats calés sur la largeur du texte LaTeX (17 cm),
pas de titre dans les figures (les légendes LaTeX s'en chargent), étiquettes directes plutôt que
légendes, palette catégorielle validée (ordre fixe), encres neutres pour le contexte.
"""

import glob
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.ticker import FuncFormatter, MultipleLocator  # noqa: E402
from scipy.stats import gaussian_kde  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
FIG, TAB, RAW = RES / "figures", RES / "tables", RES / "raw"

# ------------------------------------------------------------------ style
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK2, MUTED, GRID, AXIS = "#191919", "#5c5c5c", "#9a9a9a", "#ececec", "#bdbdbd"
BAND = "#dbe8f8"
TEXTW = 6.69  # largeur du texte LaTeX, en pouces (17 cm)

for f in glob.glob("/usr/local/texlive/*/texmf-dist/fonts/opentype/adobe/sourcesans/SourceSans3-*.otf"):
    font_manager.fontManager.addfont(f)
FONT = "Source Sans 3" if any(f.name == "Source Sans 3" for f in font_manager.fontManager.ttflist) else "DejaVu Sans"

plt.rcParams.update({
    "font.family": FONT, "font.size": 8.5, "mathtext.fontset": "custom",
    "mathtext.rm": FONT, "mathtext.it": f"{FONT}:style=italic", "mathtext.bf": f"{FONT}:weight=bold",
    "mathtext.cal": FONT, "mathtext.sf": FONT, "mathtext.tt": FONT,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.6, "axes.labelcolor": INK2, "axes.labelsize": 8.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6,
    "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": 7.8, "ytick.labelsize": 7.8,
    "xtick.major.size": 2.5, "ytick.major.size": 0, "xtick.major.width": 0.6,
    "lines.linewidth": 1.6, "lines.solid_capstyle": "round",
    "legend.frameon": False, "legend.fontsize": 7.8, "legend.labelcolor": INK, "legend.handlelength": 1.8,
    "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "figure.dpi": 150,
    "axes.formatter.use_locale": False,
})

fr = FuncFormatter(lambda x, _: f"{x:g}".replace(".", ",").replace("-", "−"))


def pct_fmt(d=0):
    return FuncFormatter(lambda x, _: f"{x:.{d}f}".replace(".", ",").replace("-", "−") + " %")


def panel(ax, letter):
    ax.text(-0.02, 1.04, letter, transform=ax.transAxes, fontsize=9.5, fontweight="bold",
            color=INK, ha="right", va="bottom")


def end_label(ax, x, y, text, color=INK, dy=0):
    ax.annotate(text, (x, y), xytext=(5, dy), textcoords="offset points", va="center",
                fontsize=7.8, color=color)


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf")
    fig.savefig(FIG / f"{name}.png", dpi=200)
    plt.close(fig)


S = json.load(open(RES / "summary.json"))
RB_LO, RB_HI = S["calibrated_case"]["rho_bar_q05_q95"]


# ------------------------------------------------------------------ F1
def fig_correlation_history():
    r = pd.read_csv(ROOT / "data/historical_stats/log_returns.csv", index_col=0, parse_dates=True)
    tick = ["AAPL", "MSFT", "NVDA"]
    pairs = [(a, b) for i, a in enumerate(tick) for b in tick[i + 1:]]
    roll = pd.DataFrame({f"{a}-{b}": r[a].rolling(63).corr(r[b]) for a, b in pairs}).dropna()
    avg = roll.mean(axis=1)
    win = pd.read_csv(RAW / "calibration_windows_63d.csv", index_col=0, parse_dates=True)["rho"]
    mean = S["calibration_63d"]["rho_mean_realized"]

    fig, ax = plt.subplots(figsize=(TEXTW, 2.45))
    ax.fill_between(roll.index, roll.min(axis=1), roll.max(axis=1), color=BAND, lw=0,
                    label="Étendue des trois paires")
    ax.plot(avg.index, avg, color=BLUE, lw=1.2, label="Corrélation moyenne du panier (63 jours glissants)")
    ax.plot(win.index, win, "o", color=ORANGE, ms=3.6, mec="white", mew=0.6,
            label="Fenêtres disjointes de 63 jours (calibration)")
    ax.axhline(mean, color=MUTED, lw=0.8, ls=(0, (4, 3)))
    end_label(ax, roll.index[-1], mean, f"moyenne {mean:.2f}".replace(".", ","), MUTED)
    for date, y, txt in [("2020-03-20", 0.97, "Covid-19"), ("2022-06-15", 0.93, "Resserrement\nmonétaire"),
                         ("2026-08-01", -0.17, "Décorrélation\n2026")]:
        ax.annotate(txt, (pd.Timestamp(date), y), ha="center", va="center", fontsize=7.2, color=INK2,
                    linespacing=0.95)
    ax.set_ylim(-0.3, 1.05)
    ax.set_ylabel("Corrélation")
    ax.yaxis.set_major_formatter(fr)
    ax.margins(x=0.01)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, borderaxespad=0.2, columnspacing=1.4)
    save(fig, "F1_correlation_historique")


# ------------------------------------------------------------------ F2
def fig_price_vs_rho():
    d = np.load(RAW / "h1_curves.npz")
    rho = d["rho"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(TEXTW, 2.55), gridspec_kw={"wspace": 0.32})
    for ax in (a, b):
        ax.axvspan(RB_LO, RB_HI, color=BAND, lw=0, zorder=0)
    a.text((RB_LO + RB_HI) / 2, 0.97, "90 % des ρ̄\nsimulés", transform=a.get_xaxis_transform(),
           ha="center", va="top", fontsize=7, color=BLUE, linespacing=0.95)
    styles = [(0.9, AQUA, "-"), (1.0, BLUE, "-"), (1.1, ORANGE, "-")]
    for K, c, ls in styles:
        p = 100 * d[f"price_{K}"]
        a.plot(rho, p, color=c, ls=ls)
        end_label(a, rho[-1], p[-1], f"K = {K * 100:.0f} %")
        mask = (rho >= -0.4) & (rho <= 0.9)
        b.plot(rho[mask], 100 * d[f"gamma_{K}"][mask], color=c, ls=ls)
        end_label(b, rho[mask][-1], 100 * d[f"gamma_{K}"][mask][-1], f"K = {K * 100:.0f} %")
    b.axhline(0, color=AXIS, lw=0.8, zorder=1)
    a.set_xlabel("Équicorrélation ρ")
    a.set_ylabel("Prix (% du nominal)")
    b.set_xlabel("Équicorrélation ρ")
    b.set_ylabel("∂²V/∂ρ²  (% du nominal)")
    for ax in (a, b):
        ax.xaxis.set_major_locator(MultipleLocator(0.25))
        ax.xaxis.set_major_formatter(fr)
        ax.yaxis.set_major_formatter(fr)
    a.set_xlim(-0.48, 1.12)
    b.set_xlim(-0.43, 1.07)
    panel(a, "a")
    panel(b, "b")
    save(fig, "F2_prix_et_convexite_vs_rho")


# ------------------------------------------------------------------ F3
def fig_premium():
    t = pd.read_csv(TAB / "T3_prime_correlation_stochastique.csv")
    v0 = t.price.iloc[0]
    fig, ax = plt.subplots(figsize=(4.3, 2.6))
    for (kappa, c, mk) in [(0.5, BLUE, "o"), (2.0, ORANGE, "s"), (5.0, AQUA, "^")]:
        g = t[t.kappa == kappa]
        ax.plot(g.eta, 100 * g.jensen / v0, color=c, lw=1.0, ls=(0, (3, 2)))
        ax.errorbar(g.eta, 100 * g.premium / v0, yerr=196 * g.se / v0, fmt=mk, color=c, ms=4.2,
                    mec="white", mew=0.6, elinewidth=0.8, capsize=0)
        end_label(ax, g.eta.iloc[-1], 100 * g.premium.iloc[-1] / v0, f"κ = {kappa:g}".replace(".", ","))
    ax.axhline(0, color=AXIS, lw=0.8)
    ax.set_xlabel("Volatilité de la corrélation η")
    ax.set_ylabel("Écart au prix à ρ constant (% du prix)")
    ax.xaxis.set_major_formatter(fr)
    ax.yaxis.set_major_formatter(fr)
    ax.set_xlim(-0.08, 2.35)
    ax.plot([], [], "o", color=INK2, ms=4, label="Monte-Carlo conditionnel (IC 95 %)")
    ax.plot([], [], color=INK2, lw=1.0, ls=(0, (3, 2)), label="Approximation de Jensen")
    ax.legend(loc="lower left")
    save(fig, "F3_prime_vs_eta")


# ------------------------------------------------------------------ F4
def fig_hedging():
    d = np.load(RAW / "hedging.npz")
    rb, rho_c = d["rho_bar"], float(d["rho_c"])
    fig, (a, b) = plt.subplots(1, 2, figsize=(TEXTW, 2.6), gridspec_kw={"wspace": 0.28})

    grid = np.linspace(-9, 8, 400)
    tem = gaussian_kde(100 * d["temoin"])(grid)
    a.fill_between(grid, tem, color="#e4e4e4", lw=0)
    a.plot(grid, tem, color=MUTED, lw=1.0)
    a.plot(grid, gaussian_kde(100 * d["const"])(grid), color=ORANGE, ls=(0, (4, 2)))
    a.plot(grid, gaussian_kde(100 * d["stoch"])(grid), color=BLUE)
    a.annotate("Témoin : ρ réellement\nconstant", (0.9, tem.max() * 0.93), xytext=(2.6, tem.max() * 0.98),
               fontsize=7.4, color=INK2, va="top", arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6))
    a.plot([], [], color=BLUE, label="ρ stochastique, delta du modèle stochastique")
    a.plot([], [], color=ORANGE, ls=(0, (4, 2)), label="ρ stochastique, delta à ρ constant")
    a.legend(loc="lower left", bbox_to_anchor=(0, 1.0), borderaxespad=0.2)
    a.set_xlabel("P&L final du vendeur couvert (% du nominal)")
    a.set_ylabel("Densité")
    a.set_yticks([])
    a.spines["left"].set_visible(False)
    a.grid(False)
    a.xaxis.set_major_formatter(fr)

    # P&L moyen et dispersion par décile de corrélation réalisée
    pnl = 100 * d["stoch"]
    q = np.quantile(rb, np.linspace(0, 1, 11))
    idx = np.clip(np.searchsorted(q, rb, side="right") - 1, 0, 9)
    xm = np.array([rb[idx == k].mean() for k in range(10)])
    p25 = np.array([np.quantile(pnl[idx == k], 0.25) for k in range(10)])
    p75 = np.array([np.quantile(pnl[idx == k], 0.75) for k in range(10)])
    mu = np.array([pnl[idx == k].mean() for k in range(10)])
    b.fill_between(xm, p25, p75, color=BAND, lw=0, label="Écart interquartile")
    b.plot(xm, mu, "-o", color=BLUE, ms=3.8, mec="white", mew=0.6, label="P&L moyen")
    b.axhline(0, color=AXIS, lw=0.8)
    b.axvline(rho_c, color=MUTED, lw=0.8, ls=(0, (4, 3)))
    b.annotate(f"corrélation utilisée\npour la prime ({rho_c:.2f})".replace(".", ","), (rho_c, 0.97),
               xycoords=("data", "axes fraction"), xytext=(4, 0), textcoords="offset points",
               fontsize=7.2, color=INK2, va="top")
    r2 = S["hedging"]["regression_on_rho_bar"]["stoch"]["r2"]
    b.text(0.98, 0.04, f"R² linéaire = {r2:.2f}".replace(".", ","), transform=b.transAxes, ha="right",
           fontsize=7.4, color=INK2)
    b.set_xlabel("Corrélation moyenne réalisée ρ̄ (par décile)")
    b.set_ylabel("P&L (% du nominal)")
    b.xaxis.set_major_formatter(fr)
    b.yaxis.set_major_formatter(fr)
    b.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, borderaxespad=0.2)
    panel(a, "a")
    panel(b, "b")
    save(fig, "F4_couverture_pnl")


# ------------------------------------------------------------------ F6
def fig_convergence():
    c = pd.read_csv(TAB / "T1b_convergence_N.csv")
    fig, ax = plt.subplots(figsize=(3.6, 2.4))
    ax.loglog(c.N, c.se, "-", color=ORANGE, lw=1.2, label=r"Erreur-type théorique ($\propto N^{-1/2}$)")
    ax.loglog(c.N, c.rmse, "o", color=BLUE, ms=4.2, mec="white", mew=0.6,
              label="Erreur observée (RMSE sur graines indépendantes)")
    ax.set_xlabel("Nombre de trajectoires N")
    ax.set_ylabel("Erreur de prix (part du nominal)")
    ax.grid(True, which="major", axis="both")
    ax.legend(loc="lower left", fontsize=7.2)
    save(fig, "F6_convergence_mc")


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    fig_correlation_history()
    fig_price_vs_rho()
    fig_premium()
    fig_hedging()
    fig_convergence()
    print(f"Figures écrites dans {FIG}")


if __name__ == "__main__":
    main()
