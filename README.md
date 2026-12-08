# Worst-of call : impact de la corrélation et de la volatilité

Projet R&D : pricing et hedging d'un put worst-of sur un panier **AAPL / MSFT / NVDA**, sous corrélation
constante et stochastique (voir la note de cadrage).

**Phase 2 (étude et modélisation)** :
- rapport technique : [report/rapport.pdf](report/rapport.pdf) (source LaTeX `report/rapport.tex`) ;
- journal de bord : [docs/journal_de_bord.md](docs/journal_de_bord.md) ;
- prototype Python : package [worstof/](worstof/) (formule fermée à 3 actifs, Monte-Carlo complet et conditionnel,
  calibration, couverture), tests dans [tests/](tests/) ;
- résultats : `python3 experiments/run_all.py` → [results/](results/) (figures, tableaux, `summary.json`),
  puis `python3 report/make_numbers.py` et `latexmk -pdf rapport.tex` dans `report/`.

La suite de ce document décrit les données de marché (le plan initial à trois modèles de volatilité a été
remplacé par le périmètre de la note de cadrage ; les surfaces implicites restent disponibles en extension).

Payoff étudié :

$$\text{Payoff}_T = N \max\left(\min_i \frac{S_T^i}{S_0^i} - K,\ 0\right)$$

Le projet cherche à répondre à deux questions :
1. Comment la **corrélation** entre les sous-jacents modifie-t-elle le prix du worst-of ?
2. Comment le **modèle de volatilité** choisi modifie-t-il le prix, les sensibilités et le P&L de couverture ?

Pour y répondre, il faut des données de marché sur trois axes : la **dynamique des prix** (pour
estimer volatilités et corrélations), les **prix d'options** (pour la volatilité implicite) et les
**taux et dividendes** (pour actualiser et calculer le forward). Ce document décrit chaque jeu de
données : son contenu, sa provenance et son utilité dans le projet.

---

## Vue d'ensemble

| Donnée | Source | Période | Sert à |
|---|---|---|---|
| Prix des actions | [Yahoo Finance](https://finance.yahoo.com) | 2015 → aujourd'hui, quotidien | Vols et corrélations historiques, backtest |
| Surface de vol implicite (snapshot) | Yahoo Finance (cotations [OPRA](https://www.opraplr.com)) | Jour du téléchargement | Calibration vol locale (Dupire) et Heston |
| Historique d'options | [DoltHub : post-no-preference/options](https://www.dolthub.com/repositories/post-no-preference/options) | 02/2019 → 12/2026 | Évolution de la vol implicite, backtest du hedging |
| Indices de vol implicite | [Cboe](https://www.cboe.com/us/indices/), via Yahoo Finance | 2016 → aujourd'hui | Comparaison vol implicite / réalisée |
| Corrélation implicite | [Cboe COR indices](https://www.cboe.com/us/indices/), via Yahoo Finance | Jour du téléchargement | Ordre de grandeur de la corrélation implicite |
| Taux sans risque | [FRED (Fed de St. Louis)](https://fred.stlouisfed.org) | 2015 → aujourd'hui | Actualisation, drift risque-neutre |
| Dividendes | Yahoo Finance + déduits des options | 2015 → aujourd'hui | Forward, drift risque-neutre |

Toutes ces sources sont **gratuites** et téléchargées par les scripts de [data_pipeline/](data_pipeline/).

---

## 1. Prix historiques des actions

**Fichiers :** [data/prices/](data/prices/) : `adj_close.csv`, `close.csv`, `volume.csv`, `dividends.csv`

**Source :** [Yahoo Finance](https://finance.yahoo.com), via la librairie Python
[yfinance](https://github.com/ranaroussi/yfinance). Ce sont les prix de clôture des bourses
américaines (NASDAQ), ajustés des splits et, pour `adj_close`, des dividendes.

**Pourquoi :** c'est la base du **modèle 1 (volatilité historique)**. À partir des rendements
quotidiens, on estime :
- la volatilité de chaque action : $\sigma_i = \text{Std}(R_i)\sqrt{252}$ ;
- la corrélation entre actions : $\rho_{ij} = \text{Cov}(R_i, R_j) / (\sigma_i \sigma_j)$, le
  paramètre central du worst-of ;
- les trajectoires réelles sur lesquelles on backteste la couverture.

Plus de 10 ans de données couvrent plusieurs régimes de marché : le Covid en 2020, la baisse de 2022,
la décorrélation de 2026.

## 2. Statistiques historiques (calculées)

**Fichiers :** [data/historical_stats/](data/historical_stats/)

Ces fichiers ne viennent pas d'une source externe : **le script les calcule** à partir des prix
ci-dessus.
- `corr_*.csv`, `cov_annualized_*.csv` : matrices de corrélation et de covariance sur 6 mois, 1, 3
  et 5 ans, et sur tout l'historique ;
- `rolling_correlations.csv` : corrélations glissantes sur 30, 60, 90 et 252 jours pour chaque paire ;
- `rolling_vols.csv`, `ewma_vol.csv` : volatilités glissantes et EWMA (RiskMetrics, λ = 0,94).

**Pourquoi :** la corrélation n'est pas stable dans le temps. Les corrélations glissantes montrent
dans quelle plage elle évolue. Ça permet de construire des scénarios réalistes (corrélation faible,
moyenne, forte) et de mesurer le risque d'un hedge calibré sur une corrélation qui change ensuite.

| Corrélation | 5 ans | 2026 |
|---|---|---|
| AAPL–MSFT | 0,53 | 0,18 |
| AAPL–NVDA | 0,45 | 0,10 |
| MSFT–NVDA | 0,54 | 0,23 |

## 3. Surface de volatilité implicite (snapshot du jour)

**Fichiers :** [data/options/\<date\>/](data/options/)

**Source :** les chaînes d'options complètes publiées par
[Yahoo Finance](https://finance.yahoo.com/quote/AAPL/options) : toutes les maturités (jusqu'à environ 2 ans),
calls et puts. Les prix bid/ask sont fixés par les market makers des bourses d'options américaines
(Cboe, Nasdaq PHLX, NYSE Arca…), consolidés par l'[OPRA](https://www.opraplr.com), puis relayés par Yahoo.

**Ce qui est calculé par nos soins :** nous n'utilisons pas la vol implicite de Yahoo, dont la
méthode n'est pas documentée. À partir des bid/ask bruts, le script :
1. déduit le **forward** et le **dividende implicite** de chaque maturité par la parité call-put ;
2. calcule la **vol implicite** (Black-76) sur les options hors de la monnaie ;
3. ajuste un **modèle SVI** par maturité (erreur moyenne ≈ 0,3 point de vol, inférieure à la
   fourchette bid/ask) ;
4. produit une **grille lisse** de vol, avec un strike de 50 % à 150 % du spot et une maturité de 1 mois à 2 ans.

**Pourquoi :** c'est l'entrée des **modèles 2 et 3**.
- **Volatilité locale** : la formule de Dupire extrait $\sigma_{loc}(S,t)$ d'une surface implicite
  lisse ; c'est le rôle de la grille SVI.
- **Heston** : on calibre $(v_0, \kappa, \theta, \xi, \rho_{Sv})$ pour reproduire les vols
  implicites observées (`*_iv_surface_points.csv`).

Le smile, c'est-à-dire une vol plus élevée pour les strikes bas, joue directement sur le prix du
worst-of : le produit est sensible à la baisse de l'action la plus faible.

**Limite :** Yahoo ne fournit que la chaîne **du jour**. Pour constituer un historique, il faut
relancer `python3 data_pipeline/fetch_data.py --skip-history` chaque jour de bourse.

## 4. Historique d'options (DoltHub)

**Fichiers :** [data/dolthub/](data/dolthub/) : `{AAPL,MSFT,NVDA}_option_chain_history.csv.gz`,
`volatility_history.csv`

**Source :** [DoltHub : post-no-preference/options](https://www.dolthub.com/repositories/post-no-preference/options),
une base de données publique et gratuite de chaînes d'options sur les actions américaines, interrogée via son
API SQL.

**Contenu :** environ 190 000 contrats par action de 02/2019 à 12/2026 (bid/ask, vol implicite,
delta, gamma, theta, vega, rho), plus la vol implicite ATM ~30 jours et la vol historique
quotidiennes. Les strikes sont fournis tels que cotés ; les colonnes `*_adj` les ajustent des splits
(AAPL 4:1 en 2020, NVDA 4:1 en 2021 et 10:1 en 2024) pour être comparables aux prix Yahoo.

**Pourquoi :** Yahoo n'a pas d'historique d'options. Pour étudier le **hedging dans le temps**, il
faut savoir comment la volatilité implicite a évolué : un hedge en delta-vega dépend de la vol
implicite à chaque date de rebalancement, pas seulement de celle du jour.

**Limites :**
- 3 à 4 maturités courtes par jour seulement (≤ 6 semaines) ;
- fréquence variable : hebdomadaire en 2019, environ 3 jours par semaine de 2020 à 2024, quotidienne depuis 2025 ;
- vols et greeks calculés par la source, avec une méthode non documentée.

## 5. Indices de volatilité et de corrélation implicites

**Fichiers :** [data/implied_indices/](data/implied_indices/)

**Source :** indices calculés par le [Cboe](https://www.cboe.com/us/indices/) et récupérés via Yahoo
Finance (tickers `^VIX`, `^VIX3M`, `^VXN`, `^VXAPL`, `^COR1M`…`^COR1Y`).

- **VIX / VIX3M** : vol implicite du S&P 500 à 1 et 3 mois ; **VXN** : vol implicite du Nasdaq-100 ;
  **VXAPL** : vol implicite à 30 jours d'Apple. Historique quotidien depuis 2016.
- **COR1M à COR1Y** : corrélation implicite moyenne des 50 plus grandes valeurs du S&P 500, tirée
  des prix d'options. Seule la valeur du jour est disponible gratuitement.

**Pourquoi :** la corrélation historique n'est pas celle que le marché anticipe. Les indices COR
donnent un ordre de grandeur de la **corrélation implicite** à comparer à nos estimations
historiques. Attention : ils portent sur le S&P 500, pas sur notre panier.

## 6. Taux sans risque

**Fichiers :** [data/rates/](data/rates/) : `rates_history_pct.csv`, `zero_curve_today.csv`

**Source :** [FRED](https://fred.stlouisfed.org), la base de données publique de la Réserve
fédérale de St. Louis. Les taux sont publiés par le Trésor américain :
- rendements des bons du Trésor à maturité constante de 1 mois à 10 ans
  ([DGS1MO](https://fred.stlouisfed.org/series/DGS1MO), [DGS3MO](https://fred.stlouisfed.org/series/DGS3MO), …,
  [DGS10](https://fred.stlouisfed.org/series/DGS10)) ;
- [SOFR](https://fred.stlouisfed.org/series/SOFR), le taux au jour le jour qui sert de référence aux
  courbes OIS en dollars.

**Pourquoi :** en probabilité risque-neutre, les actions dérivent au taux $r - q$, et le payoff est
actualisé au taux $r$. La courbe du jour est convertie en taux continus et interpolée à chaque maturité.

## 7. Dividendes

**Fichiers :** `data/prices/dividends.csv`, `data/options/<date>/*_forwards_dividends.csv`

**Sources :** les dividendes versés viennent de Yahoo Finance. Les dividendes implicites sont
**déduits des prix d'options** par la parité call-put : $C - P = e^{-rT}(F - K)$, puis
$q = r - \ln(F/S)/T$.

**Pourquoi :** un dividende fait baisser le cours, donc la valeur d'un call. Le dividende implicite
intègre aussi le coût d'emprunt des titres, ce que l'historique ne montre pas. Les deux mesures sont
cohérentes : AAPL ≈ 0,3–0,6 %, MSFT ≈ 0,7–1,0 %, NVDA ≈ 0,5–0,7 % (snapshot du 07/12/2026).

---

## Lien entre données et modèles

| Modèle | Données utilisées |
|---|---|
| **1. Volatilité historique** | Prix → $\sigma_i$, matrice de corrélation $\rho$ |
| **2. Volatilité locale** | Surface implicite SVI → Dupire $\sigma_{loc}(S,t)$, + $\rho$ historique |
| **3. Heston** | Points de vol implicite → paramètres Heston, + $\rho$ historique entre actifs |
| **Tous** | Courbe de taux, dividendes implicites |
| **Backtest hedging** | Prix historiques + historique d'options DoltHub |

La corrélation entre actifs vient toujours de l'historique. Le marché ne cote aucun produit liquide
sur ce panier précis qui permettrait d'en déduire une corrélation implicite. Elle est donc traitée
comme un **paramètre à stresser** (0 → 0,9), ce qui est l'objet même du projet.

## Reproduire les données

```bash
pip install -r requirements.txt
python3 data_pipeline/fetch_data.py       # prix, taux, indices, surface implicite du jour (~2 min)
python3 data_pipeline/fetch_dolthub.py    # historique d'options DoltHub (~2-3 h, reprenable)
```

Le détail technique (fichiers, colonnes, méthodologie) se trouve dans
[data_pipeline/README.md](data_pipeline/README.md).

## Avertissement

Ces données gratuites conviennent à un usage académique, mais elles ne sont pas de qualité
professionnelle : cotations différées, vols des sources à la méthode non documentée, historique
d'options incomplet. Les données de référence pour la recherche sont celles
d'[OptionMetrics](https://optionmetrics.com) (accessibles via WRDS).
