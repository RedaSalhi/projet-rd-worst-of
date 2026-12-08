"""
Estimation de l'OU de corrélation sur le panier AAPL / MSFT / NVDA.

Méthode :
  1. sur des fenêtres NON chevauchantes de n jours, corrélation moyenne des trois paires : rho_k ;
  2. passage à l'échelle du facteur latent : z_k = g^{-1}(rho_k) = atanh((4 rho_k - 1) / 3) ;
  3. z_k = X observé + bruit d'échantillonnage. Variance du bruit (méthode delta) :
       Var(rho_k) <= (1 - rho^2)^2 / n   (borne : les trois estimateurs de paire parfaitement corrélés)
       Var(z_k) ~ Var(rho_k) * (dz/drho)^2,  dz/drho = (4/3) / (1 - y^2),  y = (4 rho - 1)/3 ;
  4. AR(1) sur z : b = exp(-kappa dt) estimé par MCO puis corrigé du biais d'atténuation
     (ratio de fiabilité Var(X)/Var(z)) ; theta = moyenne ; eta^2 = 2 kappa Var(X).

Limites : rendements non gaussiens (bruit sous-estimé), peu d'observations, équicorrélation
supposée (les trois paires n'ont pas exactement la même corrélation).
"""

import numpy as np
import pandas as pd

from .models import g_inv


def estimate_ou(returns, window=63, trading_days=252):
    df = returns.dropna()
    cols = list(df.columns)
    pairs = [(a, b) for i, a in enumerate(cols) for b in cols[i + 1:]]
    n_win = len(df) // window
    rho_pairs, rho = [], []
    for k in range(n_win):
        c = df.iloc[k * window:(k + 1) * window].corr()
        rp = [c.loc[a, b] for a, b in pairs]
        rho_pairs.append(rp)
        rho.append(np.mean(rp))
    rho = np.array(rho)
    z = g_inv(np.clip(rho, -0.49, 0.995))
    dt = window / trading_days

    rbar = rho.mean()
    y = (4 * rbar - 1) / 3
    noise_var = (1 - rbar**2) ** 2 / window * ((4 / 3) / (1 - y**2)) ** 2
    var_z = z.var(ddof=1)
    var_x = max(var_z - noise_var, 1e-6)
    b_ols = np.polyfit(z[:-1], z[1:], 1)[0]
    b = min(b_ols * var_z / var_x, 0.999)
    kappa = -np.log(max(b, 1e-6)) / dt
    theta = z.mean()
    eta = np.sqrt(2 * kappa * var_x)
    idx = df.index[[(k + 1) * window - 1 for k in range(n_win)]]
    return {
        "window_days": window, "n_obs": int(n_win), "dt_years": dt,
        "kappa": float(kappa), "theta": float(theta), "eta": float(eta),
        "rho_mean_realized": float(rbar), "rho_min": float(rho.min()), "rho_max": float(rho.max()),
        "b_ols": float(b_ols), "b_corrected": float(b), "noise_var": float(noise_var), "var_z": float(var_z),
        "half_life_years": float(np.log(2) / kappa),
        "rho_series": pd.Series(rho, index=idx),
        "rho_pairs": pd.DataFrame(rho_pairs, index=idx, columns=[f"{a}-{b}" for a, b in pairs]),
    }
