"""Tests de validation. Lancer : python3 -m pytest tests  (ou python3 tests/test_worstof.py)."""
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.stats import multivariate_normal, norm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from worstof import (Market, OUCorr, PriceCurve, bvn_cdf, tvn_cdf, put_on_min, put_on_min3,  # noqa: E402
                     price_closed_form, price_mc, price_conditional, expected_rho_bar,
                     conditional_mean_rho_bar, rho_bar_samples, match_mean_correlation, delta_constant)

MKT = Market()


def bs_put(K, T, sigma, r):
    d1 = (np.log(1 / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    return K * np.exp(-r * T) * norm.cdf(-d1 + sigma * np.sqrt(T)) - norm.cdf(-d1)


def test_bvn_against_scipy():
    rng = np.random.default_rng(1)
    for _ in range(200):
        a, b = rng.uniform(-4, 4, 2)
        rho = rng.uniform(-0.99, 0.99)
        ref = multivariate_normal(mean=[0, 0], cov=[[1, rho], [rho, 1]]).cdf([a, b])
        assert abs(bvn_cdf(a, b, rho) - ref) < 1e-7


def test_tvn_against_scipy():
    rng = np.random.default_rng(2)
    n = 0
    while n < 60:
        r12, r13, r23 = rng.uniform(-0.6, 0.95, 3)
        C = np.array([[1, r12, r13], [r12, 1, r23], [r13, r23, 1]])
        if np.linalg.eigvalsh(C).min() < 0.05:
            continue
        h = rng.uniform(-2.5, 2.5, 3)
        ref = multivariate_normal(np.zeros(3), C, abseps=1e-8, releps=1e-8, maxpts=10**6).cdf(h)
        assert abs(tvn_cdf(*h, r12, r13, r23) - ref) < 2e-6, (h, C)
        n += 1


def test_three_assets_reduce_to_stulz():
    """Si S3 est très au-dessus des deux autres, le minimum ne porte que sur S1, S2."""
    for rho in (-0.3, 0.2, 0.7):
        p3 = put_on_min3((1.0, 1.0, 80.0), 1.0, 1.0, MKT.sigmas, rho, MKT.r, 128, 128)
        p2 = put_on_min(1.0, 1.0, 1.0, 1.0, MKT.sigmas[0], MKT.sigmas[1], rho, MKT.r)
        assert abs(p3 - p2) < 1e-9


def test_formula_against_monte_carlo():
    for K in (0.9, 1.0, 1.1):
        m = replace(MKT, K=K)
        for rho in (-0.3, 0.0, 0.5, 0.9):
            cf = price_closed_form(m, rho)
            mc, se = price_mc(m, rho, n_paths=600_000, n_steps=1, seed=7)
            assert abs(mc - cf) < 4 * se, (K, rho, cf, mc, se)


def test_arbitrage_bounds():
    puts = [bs_put(MKT.K, MKT.T, s, MKT.r) for s in MKT.sigmas]
    for rho in np.linspace(-0.45, 0.95, 15):
        p = price_closed_form(MKT, rho)
        assert max(puts) - 1e-9 <= p <= sum(puts) + 1e-9


def test_delta_against_finite_differences():
    for S, rho in [((1.0, 1.0, 1.0), 0.5), ((0.9, 1.1, 1.05), 0.2), ((1.2, 0.85, 0.95), 0.8)]:
        d = delta_constant(MKT, np.array(S), 0.5, rho, 128, 128)
        for i in range(3):
            up, dn = list(S), list(S)
            up[i] += 1e-5
            dn[i] -= 1e-5
            f = lambda s: put_on_min3(s, MKT.K, 0.5, MKT.sigmas, rho, MKT.r, 128, 128)
            assert abs(d[i] - (f(up) - f(dn)) / 2e-5) < 1e-5


def test_fast_delta_accuracy():
    """Les deltas de couverture utilisent une quadrature réduite (32 x 48) : erreur < 1e-8."""
    rng = np.random.default_rng(4)
    S = np.exp(rng.normal(0, 0.25, (200, 3)))
    rho = rng.uniform(-0.2, 0.95, 200)
    tau = rng.uniform(0.02, 1.0, 200)
    fast = delta_constant(MKT, S, tau, rho)
    ref = delta_constant(MKT, S, tau, rho, 128, 128)
    assert np.abs(fast - ref).max() < 1e-8


def test_price_curve_interpolation():
    curve = PriceCurve(MKT)
    for rho in (-0.33, 0.123, 0.5, 0.871, 0.97):
        assert abs(curve(rho) - price_closed_form(MKT, rho)) < 1e-8


def test_expected_rho_bar_quadrature():
    c = OUCorr(kappa=1.5, theta=0.4, eta=0.8, x0=0.1)
    rb = rho_bar_samples(c, 1.0, 52, 200_000, seed=3)
    assert abs(rb.mean() - expected_rho_bar(c, 1.0, 52)) < 4 * rb.std() / np.sqrt(len(rb))
    assert abs(conditional_mean_rho_bar(c, 0.1, 1.0, 52) - expected_rho_bar(c, 1.0, 52)) < 1e-12


def test_conditional_equals_full_monte_carlo():
    c = match_mean_correlation(OUCorr(kappa=1.0, eta=1.0), 0.5, MKT.T, 52)
    full, se_f = price_mc(MKT, c, n_paths=300_000, n_steps=52, seed=11)
    cond, se_c, _ = price_conditional(MKT, c, n_paths=200_000, n_steps=52, seed=12)
    assert abs(full - cond) < 4 * np.hypot(se_f, se_c), (full, cond)


def test_zero_vol_of_correlation_recovers_constant():
    c = OUCorr(kappa=2.0, theta=float(np.arctanh((4 * 0.5 - 1) / 3)), eta=1e-9)
    cond, _, _ = price_conditional(MKT, c, n_paths=1000, n_steps=52)
    assert abs(cond - price_closed_form(MKT, 0.5)) < 1e-7


if __name__ == "__main__":
    fails = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"OK    {name}")
            except AssertionError as e:
                fails += 1
                print(f"FAIL  {name}: {e}")
    sys.exit(1 if fails else 0)
