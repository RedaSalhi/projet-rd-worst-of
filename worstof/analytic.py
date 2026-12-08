"""
Formules fermées pour l'option sur le minimum de deux actifs lognormaux (Stulz 1982),
version vectorisée (numpy) pour pouvoir l'évaluer sur des millions de scénarios.

Notations : S1, S2 niveaux (ou performances S_i(t)/S_i(0)), K strike, tau maturité résiduelle,
r taux sans risque continu, sigma1, sigma2 volatilités, rho corrélation. Pas de dividendes.
"""

import numpy as np
from scipy.special import ndtr  # fonction de répartition de N(0,1), vectorisée

# Gauss-Legendre sur [-1, 1]
_GL_X, _GL_W = np.polynomial.legendre.leggauss(128)
_LOWER = -9.0  # P(Z < -9) ~ 1e-19 : négligeable


def bvn_cdf(a, b, rho):
    """P(X <= a, Y <= b) pour (X, Y) gaussiens centrés réduits de corrélation rho.

    M(a, b, rho) = int_{-inf}^{a} phi(x) N((b - rho x) / sqrt(1 - rho^2)) dx,
    intégrée par Gauss-Legendre (128 points) sur [-9, a]. Précision ~1e-12 pour |rho| <= 0.99
    (vérifiée contre scipy dans les tests). Arguments diffusés (broadcast) entre eux.
    """
    a, b, rho = np.broadcast_arrays(*(np.asarray(v, dtype=float) for v in (a, b, rho)))
    rho = np.clip(rho, -0.9999, 0.9999)
    s = np.sqrt(1.0 - rho * rho)
    hi = np.maximum(a, _LOWER)
    half = 0.5 * (hi - _LOWER)
    mid = 0.5 * (hi + _LOWER)
    x = mid[..., None] + half[..., None] * _GL_X  # (..., n)
    f = np.exp(-0.5 * x * x) / np.sqrt(2 * np.pi) * ndtr((b[..., None] - rho[..., None] * x) / s[..., None])
    return half * (f @ _GL_W)


def _common(S1, S2, K, tau, sigma1, sigma2, rho, r):
    sq = np.sqrt(tau)
    sig = np.sqrt(np.maximum(sigma1**2 + sigma2**2 - 2 * rho * sigma1 * sigma2, 1e-14))
    d = (np.log(S1 / S2) + 0.5 * sig**2 * tau) / (sig * sq)
    y1 = (np.log(S1 / K) + (r + 0.5 * sigma1**2) * tau) / (sigma1 * sq)
    y2 = (np.log(S2 / K) + (r + 0.5 * sigma2**2) * tau) / (sigma2 * sq)
    rho1 = (sigma1 - rho * sigma2) / sig
    rho2 = (sigma2 - rho * sigma1) / sig
    return sq, sig, d, y1, y2, rho1, rho2


def call_on_min(S1, S2, K, tau, sigma1, sigma2, rho, r):
    """Call européen sur min(S1, S2) — Stulz (1982)."""
    sq, sig, d, y1, y2, rho1, rho2 = _common(S1, S2, K, tau, sigma1, sigma2, rho, r)
    return (S1 * bvn_cdf(y1, -d, -rho1)
            + S2 * bvn_cdf(y2, d - sig * sq, -rho2)
            - K * np.exp(-r * tau) * bvn_cdf(y1 - sigma1 * sq, y2 - sigma2 * sq, rho))


def pv_min(S1, S2, tau, sigma1, sigma2, rho):
    """Valeur actuelle du flux min(S1(T), S2(T)) = S1 - Margrabe(S1 contre S2)."""
    sig = np.sqrt(np.maximum(sigma1**2 + sigma2**2 - 2 * rho * sigma1 * sigma2, 1e-14))
    d = (np.log(S1 / S2) + 0.5 * sig**2 * tau) / (sig * np.sqrt(tau))
    return S1 * ndtr(-d) + S2 * ndtr(d - sig * np.sqrt(tau))


def put_on_min(S1, S2, K, tau, sigma1, sigma2, rho, r):
    """Put worst-of européen : payoff (K - min(S1(T), S2(T)))^+.
    Parité : P = C - PV(min) + K e^{-r tau}."""
    return (call_on_min(S1, S2, K, tau, sigma1, sigma2, rho, r)
            - pv_min(S1, S2, tau, sigma1, sigma2, rho) + K * np.exp(-r * tau))


def put_on_min_delta(S1, S2, K, tau, sigma1, sigma2, rho, r):
    """Deltas analytiques (dP/dS1, dP/dS2) du put worst-of.
    Le prix est homogène de degré 1 en (S1, S2, K) : les deltas du call sur min sont les
    coefficients de S1 et S2 dans la formule de Stulz ; ceux de PV(min) sont N(-d), N(d - sig sqrt(tau))."""
    sq, sig, d, y1, y2, rho1, rho2 = _common(S1, S2, K, tau, sigma1, sigma2, rho, r)
    d1 = bvn_cdf(y1, -d, -rho1) - ndtr(-d)
    d2 = bvn_cdf(y2, d - sig * sq, -rho2) - ndtr(d - sig * sq)
    return d1, d2


# =========================================================================== #
# Trois actifs (Johnson 1987) — équicorrélation rho entre les trois browniens
# =========================================================================== #
_GL_CACHE = {}


def _gl(n):
    if n not in _GL_CACHE:
        _GL_CACHE[n] = np.polynomial.legendre.leggauss(n)
    return _GL_CACHE[n]


def bvn_cdf_n(a, b, rho, n=128):
    """Comme bvn_cdf, avec un nombre de noeuds n réglable."""
    x_gl, w_gl = _gl(n)
    a, b, rho = np.broadcast_arrays(*(np.asarray(v, dtype=float) for v in (a, b, rho)))
    rho = np.clip(rho, -0.9999, 0.9999)
    s = np.sqrt(1.0 - rho * rho)
    hi = np.maximum(a, _LOWER)
    half = 0.5 * (hi - _LOWER)
    x = (0.5 * (hi + _LOWER))[..., None] + half[..., None] * x_gl
    f = np.exp(-0.5 * x * x) / np.sqrt(2 * np.pi) * ndtr((b[..., None] - rho[..., None] * x) / s[..., None])
    return half * (f @ w_gl)


def tvn_cdf(h1, h2, h3, r12, r13, r23, n_outer=64, n_inner=64):
    """P(X1 <= h1, X2 <= h2, X3 <= h3), vecteur gaussien centré réduit de corrélations r_ij.

    Phi3 = int_{-inf}^{h1} phi(x) Phi2( (h2 - r12 x)/s12, (h3 - r13 x)/s13 ; r23.1 ) dx,
    avec la corrélation partielle r23.1 = (r23 - r12 r13) / (s12 s13). Quadrature de Gauss-Legendre
    imbriquée (n_outer x n_inner noeuds), vectorisée."""
    x_gl, w_gl = _gl(n_outer)
    h1, h2, h3, r12, r13, r23 = np.broadcast_arrays(
        *(np.asarray(v, dtype=float) for v in (h1, h2, h3, r12, r13, r23)))
    r12 = np.clip(r12, -0.9999, 0.9999)
    r13 = np.clip(r13, -0.9999, 0.9999)
    s12, s13 = np.sqrt(1 - r12**2), np.sqrt(1 - r13**2)
    r231 = np.clip((r23 - r12 * r13) / (s12 * s13), -0.9999, 0.9999)
    hi = np.maximum(h1, _LOWER)
    half = 0.5 * (hi - _LOWER)
    x = (0.5 * (hi + _LOWER))[..., None] + half[..., None] * x_gl
    inner = bvn_cdf_n((h2[..., None] - r12[..., None] * x) / s12[..., None],
                      (h3[..., None] - r13[..., None] * x) / s13[..., None],
                      r231[..., None], n=n_inner)
    f = np.exp(-0.5 * x * x) / np.sqrt(2 * np.pi) * inner
    return half * (f @ w_gl)


def _put_min3_terms(S, K, tau, sig, rho, r, n_outer, n_inner):
    """Décomposition (K - m)^+ = K 1{m <= K} - sum_i S_i 1{S_i = m <= K}, m = min_i S_i(T).
    Retourne (proba risque-neutre Q(m <= K), [q_i]) avec q_i = Q^i(S_i = m, S_i <= K) sous la
    mesure de numéraire S_i. Par homogénéité, dP/dS_i = -q_i."""
    S = [np.asarray(s, dtype=float) for s in S]
    rho = np.asarray(rho, dtype=float)
    sq = np.sqrt(tau)
    d2 = [(np.log(S[j] / K) + (r - 0.5 * sig[j]**2) * tau) / (sig[j] * sq) for j in range(3)]
    q_all_above = tvn_cdf(d2[0], d2[1], d2[2], rho, rho, rho, n_outer, n_inner)
    qs = []
    for i in range(3):
        j, k = [m for m in range(3) if m != i]
        sij = np.sqrt(sig[i]**2 + sig[j]**2 - 2 * rho * sig[i] * sig[j])
        sik = np.sqrt(sig[i]**2 + sig[k]**2 - 2 * rho * sig[i] * sig[k])
        f = -(np.log(S[i] / K) + (r + 0.5 * sig[i]**2) * tau) / (sig[i] * sq)
        ej = (np.log(S[j] / S[i]) - 0.5 * sij**2 * tau) / (sij * sq)
        ek = (np.log(S[k] / S[i]) - 0.5 * sik**2 * tau) / (sik * sq)
        r_vj = (sig[i] - rho * sig[j]) / sij
        r_vk = (sig[i] - rho * sig[k]) / sik
        r_jk = (rho * sig[j] * sig[k] - rho * sig[i] * sig[j] - rho * sig[i] * sig[k] + sig[i]**2) / (sij * sik)
        qs.append(tvn_cdf(f, ej, ek, r_vj, r_vk, r_jk, n_outer, n_inner))
    return 1.0 - q_all_above, qs


def put_on_min3(S, K, tau, sig, rho, r, n_outer=64, n_inner=64):
    """Put européen worst-of sur trois actifs, équicorrélation rho (formule fermée)."""
    q_min_below, qs = _put_min3_terms(S, K, tau, sig, rho, r, n_outer, n_inner)
    return K * np.exp(-r * tau) * q_min_below - sum(np.asarray(S[i]) * qs[i] for i in range(3))


def put_on_min3_delta(S, K, tau, sig, rho, r, n_outer=32, n_inner=48):
    """Deltas (dP/dS_1, dP/dS_2, dP/dS_3) = (-q_1, -q_2, -q_3)."""
    _, qs = _put_min3_terms(S, K, tau, sig, rho, r, n_outer, n_inner)
    return [-q for q in qs]
