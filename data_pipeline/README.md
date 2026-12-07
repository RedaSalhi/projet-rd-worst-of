# Données — Worst-of call : corrélation & volatilité

Lancer : `python3 data_pipeline/fetch_data.py` (options : `--tickers AAPL MSFT NVDA`, `--start 2015-01-01`,
`--skip-history` pour n'archiver que le snapshot d'options du jour).

Les options Yahoo ne sont disponibles **que pour le jour courant** : pour backtester le hedging,
relancer le script chaque jour de bourse (ex. cron à 21h30 Paris). Chaque run crée `data/options/<date>/`.

## Fichiers produits (`data/`)

| Dossier / fichier | Contenu | Usage |
|---|---|---|
| `prices/adj_close.csv`, `close.csv`, `volume.csv`, `dividends.csv` | Prix quotidiens depuis 2015, dividendes versés | Vol & corrélation historiques, backtest |
| `historical_stats/log_returns.csv` | Log-rendements quotidiens | Monte Carlo bootstrap, estimation |
| `historical_stats/corr_{full,5y,3y,1y,6m}.csv` | Matrices de corrélation | Modèle 1 + scénarios de ρ |
| `historical_stats/cov_annualized_*.csv` | Covariances annualisées | Cholesky pour le Monte Carlo |
| `historical_stats/rolling_correlations.csv` | Corrélations glissantes 30/60/90/252 j par paire | Graphiques, stress de ρ |
| `historical_stats/rolling_vols.csv`, `ewma_vol.csv` | Vols réalisées glissantes, EWMA λ=0.94 | Comparaison réalisée vs implicite |
| `historical_stats/summary.json` | Vols, drifts, corrélations par fenêtre | Lecture rapide |
| `implied_indices/vol_indices_history.csv` | VIX, VIX3M, VXN, VXAPL (vol implicite 30j d'Apple) | Historique de vol implicite |
| `implied_indices/cboe_implied_correlation_snapshot.json` | COR1M/3M/6M/1Y (corrélation implicite S&P 500 top 50) | Référence de corrélation implicite marché |
| `rates/rates_history_pct.csv` | Treasury 1M→10Y + SOFR (FRED) | Taux sans risque |
| `rates/zero_curve_today.csv` | Courbe du jour, taux continus | Actualisation, drift risque-neutre |
| `options/<date>/<T>_chain_raw.csv` | Chaîne brute complète (bid/ask/last/vol/OI/IV Yahoo) | Archive |
| `options/<date>/<T>_forwards_dividends.csv` | Forward implicite par maturité (parité C-P), q implicite | Drift (r − q) par maturité |
| `options/<date>/<T>_iv_surface_points.csv` | Vol implicite recalculée (bid/mid/ask), options OTM nettoyées | **Calibration Heston** |
| `options/<date>/<T>_svi_params.csv` | Paramètres SVI (a, b, ρ, m, σ) par maturité | **Surface lisse → Dupire** |
| `options/<date>/<T>_iv_grid.csv` | Vol implicite sur grille K/S0 (0.5→1.5) × T (1M→2Y) | Input direct des modèles |
| `options/<date>/metadata.json` | Spots, structure par terme ATM, q implicites, dividendes | Paramètres du jour |

## Méthodologie surface implicite

1. Filtres : bid > 0, spread relatif ≤ 50 %, maturité > 7 jours, log-moneyness ∈ [−0.6, 0.5].
2. Forward par maturité via parité call-put sur les 8 strikes les plus proches de la monnaie
   → absorbe dividendes **et** coût d'emprunt sans hypothèse.
3. Spot implicite déduit des maturités les plus courtes (le spot Yahoo n'est pas synchrone avec les quotes).
4. Vol implicite Black-76 sur le forward, options **OTM uniquement** (puts K < F, calls K ≥ F) :
   les options US sont américaines, les OTM ont une prime d'exercice anticipé négligeable.
5. Fit SVI brut par maturité, résidus en vol pondérés par 1/(fourchette bid-ask), multi-start.
6. Grille : interpolation linéaire en variance totale entre maturités, à log-moneyness forward fixée.

Limites : pas de contrôle formel d'arbitrage calendaire/papillon (à vérifier avant Dupire : ∂w/∂T ≥ 0) ;
la grille extrapole au-delà des strikes cotés pour les maturités courtes ; les indices COR portent sur
le S&P 500, pas sur le panier AAPL/MSFT/NVDA.

## Historique d'options — DoltHub (`fetch_dolthub.py`)

Source : base publique `post-no-preference/options` (API SQL DoltHub). Lancer :
`python3 data_pipeline/fetch_dolthub.py` (reprenable ; ~2-3 h pour tout l'historique).

| Fichier (`data/dolthub/`) | Contenu |
|---|---|
| `volatility_history.csv` | Vol implicite ATM (~30j) et vol historique quotidiennes, AAPL/MSFT/NVDA, depuis 02/2019 |
| `{AAPL,MSFT,NVDA}_option_chain_history.csv.gz` | Bid/ask, vol implicite, greeks par contrat et par date |
| `option_chain/<année>/<date>.csv` | Fichiers bruts par date (cache de reprise) |

Colonnes `strike_adj`, `bid_adj`, `ask_adj` : ajustées des splits (AAPL 4:1 08/2020, NVDA 4:1 07/2021
et 10:1 06/2024) pour être comparables aux prix Yahoo ; `strike`, `bid`, `ask` sont les valeurs cotées.

Limites : 3-4 maturités courtes par jour (≤ ~6 semaines), ~50 strikes chacune ; fréquence
hebdomadaire en 2019, ~3 jours/semaine (lun/mer/ven) 2020-2024, quotidienne depuis 2025 ;
vol et greeks calculés par la source (méthode non documentée).
