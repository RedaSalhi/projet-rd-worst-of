"""
Modèles et moteurs de valorisation — panier de trois actions (AAPL, MSFT, NVDA).

Modèle de référence : dS_i/S_i = r dt + sigma_i dW_i, d<W_i, W_j> = rho dt (équicorrélation constante).
Corrélation stochastique : dX = kappa (theta - X) dt + eta dB,  rho_t = g(X_t) = (1 + 3 tanh X_t) / 4.
  g envoie R sur (-1/2, 1) : c'est exactement le domaine où la matrice d'équicorrélation 3x3 est
  définie positive (valeurs propres 1 + 2 rho et 1 - rho). Corrélation entre B et W_1 : `lam`.

Discrétisation : rho constant sur chaque pas (valeur en début de pas), OU simulé exactement,
log-prix exacts sachant rho.
"""

from dataclasses import dataclass, replace

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq

from .analytic import put_on_min3, put_on_min3_delta

TICKERS = ("AAPL", "MSFT", "NVDA")


@dataclass(frozen=True)
class Market:
    # vols implicites ATM 1 an (snapshot du 07/12/2026)
    sigmas: tuple = (0.276, 0.354, 0.509)
    r: float = 0.0466   # Treasury 1 an, taux continu
    T: float = 1.0
    K: float = 1.0      # strike en performance


@dataclass(frozen=True)
class OUCorr:
    kappa: float = 2.0
    theta: float = 0.5
    eta: float = 0.5
    x0: float = None    # None -> x0 = theta
    lam: float = 0.0    # corr(dB, dW_1)

    @property
    def start(self):
        return self.theta if self.x0 is None else self.x0


def g(x):
    """Facteur latent -> équicorrélation dans (-1/2, 1)."""
    return 0.25 * (1.0 + 3.0 * np.tanh(x))


def g_inv(rho):
    return np.arctanh((4.0 * np.asarray(rho) - 1.0) / 3.0)


# --------------------------------------------------------------------------- #
# Simulation
# --------------------------------------------------------------------------- #
def simulate_ou(corr, T, n_steps, n_paths, rng, z_b=None):
    dt = T / n_steps
    e = np.exp(-corr.kappa * dt)
    sd = corr.eta * np.sqrt((1 - e * e) / (2 * corr.kappa))
    if z_b is None:
        z_b = rng.standard_normal((n_paths, n_steps))
    X = np.empty((n_paths, n_steps + 1))
    X[:, 0] = corr.start
    for k in range(n_steps):
        X[:, k + 1] = corr.theta + (X[:, k] - corr.theta) * e + sd * z_b[:, k]
    return X


def equicorr_shocks(z, rho):
    """W = A Z avec A = sqrt(1-rho) I + c 11', racine symétrique de la matrice d'équicorrélation :
    c = (sqrt(1+2 rho) - sqrt(1-rho)) / 3. z : (..., 3), rho : (...)."""
    a = np.sqrt(1 - rho)
    c = (np.sqrt(1 + 2 * rho) - a) / 3
    return a[..., None] * z + c[..., None] * z.sum(axis=-1, keepdims=True)


def simulate_paths(mkt, corr, n_steps, n_paths, rng):
    """Simulation jointe des trois performances (S_i(0) = 1) et de X.
    corr = float (équicorrélation constante) ou OUCorr. Retourne S (n_paths, n_steps+1, 3), X ou None."""
    dt = mkt.T / n_steps
    z = rng.standard_normal((n_paths, n_steps, 3))
    if isinstance(corr, OUCorr):
        z3 = rng.standard_normal((n_paths, n_steps))
        rho_pre = np.zeros((n_paths, n_steps))
        # B corrélé au choc de W_1 ; W_1 dépend de rho, d'où une construction pas à pas
        X = np.empty((n_paths, n_steps + 1))
        X[:, 0] = corr.start
        e = np.exp(-corr.kappa * dt)
        sd = corr.eta * np.sqrt((1 - e * e) / (2 * corr.kappa))
        w = np.empty_like(z)
        for k in range(n_steps):
            rho_pre[:, k] = g(X[:, k])
            w[:, k] = equicorr_shocks(z[:, k], rho_pre[:, k])
            zb = corr.lam * w[:, k, 0] + np.sqrt(1 - corr.lam**2) * z3[:, k]
            X[:, k + 1] = corr.theta + (X[:, k] - corr.theta) * e + sd * zb
    else:
        X = None
        w = equicorr_shocks(z, np.full((n_paths, n_steps), float(corr)))
    sig = np.asarray(mkt.sigmas)
    lr = (mkt.r - 0.5 * sig**2) * dt + sig * np.sqrt(dt) * w
    S = np.exp(np.concatenate([np.zeros((n_paths, 1, 3)), np.cumsum(lr, axis=1)], axis=1))
    return S, X


def payoff(mkt, ST):
    return np.maximum(mkt.K - ST.min(axis=-1), 0.0)


def _mc_stats(x):
    return float(x.mean()), float(x.std(ddof=1) / np.sqrt(len(x)))


# --------------------------------------------------------------------------- #
# Prix
# --------------------------------------------------------------------------- #
def price_closed_form(mkt, rho, tau=None):
    tau = mkt.T if tau is None else tau
    return put_on_min3((1.0, 1.0, 1.0), mkt.K, tau, mkt.sigmas, rho, mkt.r, 128, 128)


class PriceCurve:
    """V(rho) pour rho dans [-0.49, 0.995], tabulée par la formule fermée puis interpolée (spline
    cubique) : permet d'évaluer E[V(rho_bar)] sur des centaines de milliers de scénarios."""

    def __init__(self, mkt, n=241):
        self.grid = np.linspace(-0.49, 0.995, n)
        self.values = put_on_min3((1.0, 1.0, 1.0), mkt.K, mkt.T, mkt.sigmas, self.grid, mkt.r, 96, 96)
        self.spline = CubicSpline(self.grid, self.values)

    def __call__(self, rho):
        return self.spline(np.clip(rho, self.grid[0], self.grid[-1]))


def price_mc(mkt, corr, n_paths, n_steps, seed=0, chunk=40_000, return_samples=False):
    """Monte-Carlo complet. À graine égale, mêmes tirages (écarts appariés)."""
    rng = np.random.default_rng(seed)
    vals = []
    for start in range(0, n_paths, chunk):
        m = min(chunk, n_paths - start)
        S, _ = simulate_paths(mkt, corr, n_steps, m, rng)
        vals.append(np.exp(-mkt.r * mkt.T) * payoff(mkt, S[:, -1]))
    vals = np.concatenate(vals)
    return (*_mc_stats(vals), vals) if return_samples else _mc_stats(vals)


def rho_bar_samples(corr, T, n_steps, n_paths, seed=0):
    X = simulate_ou(corr, T, n_steps, n_paths, np.random.default_rng(seed))
    return g(X[:, :-1]).mean(axis=1)


def price_conditional(mkt, corr, n_paths, n_steps, seed=0, curve=None):
    """Monte-Carlo conditionnel (lam = 0) : sachant la trajectoire de rho, les trois log-prix sont
    gaussiens de covariance sigma_i sigma_j T rho_bar (la même corrélation pour toutes les paires)
    => V = E[ V_formule(rho_bar) ]."""
    if corr.lam != 0:
        raise ValueError("Le MC conditionnel suppose B indépendant des actions")
    curve = curve or PriceCurve(mkt)
    rb = rho_bar_samples(corr, mkt.T, n_steps, n_paths, seed)
    p, se = _mc_stats(curve(rb))
    return p, se, rb


def correlation_gamma(mkt, rho, h=2e-3):
    f = lambda x: price_closed_form(mkt, x)
    return float((f(rho + h) - 2 * f(rho) + f(rho - h)) / h**2)


def correlation_vega(mkt, rho, h=1e-4):
    f = lambda x: price_closed_form(mkt, x)
    return float((f(rho + h) - f(rho - h)) / (2 * h))


# --------------------------------------------------------------------------- #
# Niveau moyen de corrélation
# --------------------------------------------------------------------------- #
_GH_X, _GH_W = np.polynomial.hermite_e.hermegauss(40)
_GH_W = _GH_W / _GH_W.sum()


def expected_rho_bar(corr, T, n_steps):
    """E[(1/n) sum_k g(X_{t_k})], X_t gaussien : quadrature de Gauss-Hermite (sans simulation)."""
    t = np.arange(n_steps) * T / n_steps
    m = corr.theta + (corr.start - corr.theta) * np.exp(-corr.kappa * t)
    v = corr.eta**2 * (1 - np.exp(-2 * corr.kappa * t)) / (2 * corr.kappa)
    return float((g(m[:, None] + np.sqrt(v)[:, None] * _GH_X) @ _GH_W).mean())


def conditional_mean_rho_bar(corr, x, tau, n_rem):
    """E[rho_bar_{t,T} | X_t = x] sur les n_rem pas restants (vectorisé en x)."""
    x = np.asarray(x, dtype=float)
    s = np.arange(n_rem) * tau / n_rem
    e = np.exp(-corr.kappa * s)
    v = corr.eta**2 * (1 - e**2) / (2 * corr.kappa)
    m = corr.theta + (x[..., None] - corr.theta) * e                       # (..., n_rem)
    vals = g(m[..., None] + np.sqrt(v)[:, None] * _GH_X) @ _GH_W           # (..., n_rem)
    return vals.mean(axis=-1)


def match_mean_correlation(corr, target, T, n_steps):
    """Ajuste theta (x0 = theta) pour que E[rho_bar] = target : comparaison à niveau moyen égal."""
    f = lambda th: expected_rho_bar(replace(corr, theta=th), T, n_steps) - target
    return replace(corr, theta=brentq(f, -6, 6))


# --------------------------------------------------------------------------- #
# Deltas
# --------------------------------------------------------------------------- #
def delta_constant(mkt, S, tau, rho, n_outer=32, n_inner=48):
    """S : (..., 3). Retourne (..., 3)."""
    d = put_on_min3_delta([S[..., i] for i in range(3)], mkt.K, tau, mkt.sigmas, rho, mkt.r,
                          n_outer, n_inner)
    return np.stack(d, axis=-1)
