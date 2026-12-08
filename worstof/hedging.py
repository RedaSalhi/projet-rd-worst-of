"""
Expérience de couverture dynamique — panier de trois actions.

Le vendeur du put worst-of encaisse une prime puis réplique avec S1, S2, S3 et du cash (taux r),
rééquilibré à chaque pas. P&L final = valeur du portefeuille - payoff. Stratégies de delta :

  - 'const'      : formule fermée avec la corrélation figée rho_c = E[rho_bar]
  - 'const_live' : formule fermée avec la corrélation instantanée observée rho_t
  - 'stoch'      : modèle stochastique à l'ordre 1 : formule fermée évaluée en
                   rho_eff = E[rho_bar_{t,T} | X_t] (espérance exacte par Gauss-Hermite).
                   Justification : le prix stochastique est E[V(rho_bar)] et l'écart à V(E[rho_bar])
                   est un terme de Jensen d'ordre Var(rho_bar), petit (vérifié en t = 0).
"""

import numpy as np

from .models import conditional_mean_rho_bar, delta_constant, g, payoff, simulate_paths


def hedge_pnl(mkt, world, strategies, n_paths, n_steps, premiums, rho_c, corr=None, seed=0, chunk=2_500):
    """Retourne ({stratégie: P&L final actualisé, par unité de nominal}, rho_bar réalisé)."""
    rng = np.random.default_rng(seed)
    S, X = simulate_paths(mkt, world, n_steps, n_paths, rng)
    dt = mkt.T / n_steps
    growth = np.exp(mkt.r * dt)
    pay = payoff(mkt, S[:, -1])
    out = {}
    for name in strategies:
        cash = np.full(n_paths, premiums[name], dtype=float)
        h = np.zeros((n_paths, 3))
        for j in range(n_steps):
            tau = mkt.T - j * dt
            if name == "const":
                rho = np.full(n_paths, rho_c)
            elif name == "const_live":
                rho = g(X[:, j])
            elif name == "stoch":
                rho = conditional_mean_rho_bar(corr, X[:, j], tau, n_steps - j)
            else:
                raise ValueError(name)
            d = np.concatenate([delta_constant(mkt, S[a:a + chunk, j], tau, rho[a:a + chunk])
                                for a in range(0, n_paths, chunk)])
            cash -= ((d - h) * S[:, j]).sum(axis=1)
            h = d
            cash *= growth
        out[name] = (cash + (h * S[:, -1]).sum(axis=1) - pay) * np.exp(-mkt.r * mkt.T)
    rho_bar = g(X[:, :-1]).mean(axis=1) if X is not None else np.full(n_paths, float(world))
    return out, rho_bar
