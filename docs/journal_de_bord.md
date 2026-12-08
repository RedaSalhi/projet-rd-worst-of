# Journal de bord R&D : Corrélation stochastique et options worst-of

Équipe Var Covar, phase 2 « Étude et conception / modélisation » (30 h)

Chaque entrée indique : ce qui a été fait, les décisions prises (et pourquoi), les problèmes
rencontrés et la suite. Les résultats chiffrés renvoient aux fichiers de `results/`.

---

## 07/12/2026 : Constitution des données de marché

**Fait**

- Pipeline `data_pipeline/fetch_data.py` : prix quotidiens AAPL/MSFT/NVDA 2015–2026 (Yahoo Finance),
  taux Treasury + SOFR (FRED), indices de vol implicite (VIX, VXN, VXAPL), chaînes d'options du jour.
- Surface de volatilité implicite recalculée : forward par parité call-put, vol Black-76 sur options
  hors de la monnaie, fit SVI par maturité.
- Historique d'options 2019–2026 depuis DoltHub (`data_pipeline/fetch_dolthub.py`).

**Problèmes et solutions**

- Premier fit SVI de mauvaise qualité (erreur 3–18 points de vol alors que les points bruts étaient
  propres) → l'optimiseur se bloquait dans un minimum local. Solution : résidus exprimés en vol,
  pondérés par 1/(fourchette bid-ask), multi-start. Erreur finale ≈ 0,3 point, inférieure à la fourchette.
- Dividende implicite aberrant à court terme (−42 % pour NVDA) → le spot Yahoo et les cotations
  d'options ne sont pas synchrones. Solution : spot déduit des options sur les maturités courtes.
- Strikes DoltHub non ajustés des splits (NVDA 10:1 en 2024…) → colonnes `*_adj` ajoutées et
  vérifiées autour de chaque split.

**Constat utile pour le projet** : la corrélation AAPL–MSFT varie fortement (0,84 en 2020, 0,18 en
2026). C'est une motivation empirique directe pour une corrélation stochastique.

---

## 08/12/2026 : Alignement sur la note de cadrage et analyse préalable

**Décision** : le plan initial (3 modèles de volatilité : historique, locale, Heston) est abandonné
au profit du périmètre de la note de cadrage : 2 actifs, volatilités constantes, put worst-of,
corrélation constante contre corrélation tanh(OU). Les données de surface implicite restent
disponibles pour un éventuel prolongement.

**Points relevés dans la note**

1. Le payoff $(K - \min(S_1(T), S_2(T)))^+$ sur prix bruts est dominé par l'actif le moins cher → on
   l'écrit en **performances** $S_i(T)/S_i(0)$.
2. Si le bruit $B$ de la corrélation est indépendant des actifs, alors, conditionnellement à la
   trajectoire de $\rho$, les log-prix sont gaussiens de covariance $\sigma_1\sigma_2 T\bar\rho_T$
   → $V = \mathbb{E}[V_{\text{Stulz}}(\bar\rho_T)]$. Cela donne un **Monte-Carlo conditionnel**
   (on ne simule que la corrélation) et une lecture de H2 comme un **effet de Jensen**.
3. « Niveau moyen comparable » : $\mathbb{E}[\tanh X] \ne \tanh(\mathbb{E}X)$ → on calibre $\theta$
   pour que $\mathbb{E}[\bar\rho_T]$ soit identique dans les deux modèles (quadrature de Gauss-Hermite).
4. Avec les seuls sous-jacents comme instruments de couverture, le risque de corrélation n'est pas
   couvrable : H3 est attendue, l'enjeu est de la **quantifier**.

**Point à valider avec le référent** : indépendance $B \perp (W_1, W_2)$ comme cas de base ;
dépendance $\lambda = \mathrm{corr}(dB, dW_1)$ étudiée en extension par Monte-Carlo complet.

---

## 08/12/2026 : Implémentation et validation du moteur

**Fait** (package `worstof/`)

- `analytic.py` : loi normale bivariée vectorisée (Gauss-Legendre, 128 points), formule fermée de
  Stulz (1982) pour le call sur minimum, put par parité, deltas analytiques.
- `models.py` : simulation exacte de l'OU, simulation jointe (S1, S2, X), Monte-Carlo complet,
  Monte-Carlo conditionnel, calcul exact de $\mathbb{E}[\bar\rho]$, appariement du niveau moyen.
- `calibration.py` : estimation de (κ, θ, η) sur AAPL–MSFT.
- `hedging.py` : couverture dynamique en delta, trois stratégies.

**Validation** (`tests/test_worstof.py`, 8 tests à deux actifs, tous passés ; 11 tests après le passage à trois actifs)

- loi bivariée contre scipy (200 cas, écart < 1e-7) ;
- Stulz contre Monte-Carlo, 1 million de trajectoires, 12 couples (K, ρ) : tous à moins de 4 erreurs-types ;
- bornes d'arbitrage : max(put₁, put₂) ≤ put worst-of ≤ put₁ + put₂ ;
- limite σ₁ = σ₂, ρ → 1 : on retrouve le put vanille ;
- deltas analytiques contre différences finies ;
- Monte-Carlo conditionnel = Monte-Carlo complet (λ = 0) ;
- η → 0 : on retrouve le modèle constant.

**Problèmes et solutions**

- Couverture témoin (monde à ρ constant) : la dispersion du P&L est divisée par 2 quand on
  rééquilibre 4 fois plus souvent (0,032 → 0,016 → 0,0075), conforme à la théorie en √Δt. Le moteur
  de couverture est validé avant d'introduire la corrélation stochastique.
- Calibration : κ dépend de la fenêtre d'estimation (≈ 10 sur 21 jours, 2,9 sur 63 jours, 1,8 sur
  126 jours). Interprétation : la corrélation a plusieurs échelles de temps, qu'un seul OU ne capture
  pas. Le bruit d'échantillonnage des corrélations réalisées biaise aussi κ à la hausse ; il est
  corrigé par le ratio de fiabilité. **Choix** : fenêtre de 63 jours comme cas central, sensibilité
  documentée.
- Effet de λ proche du bruit Monte-Carlo → écarts estimés par différences appariées (mêmes tirages).

---

## 08/12/2026 : Passage à un panier de trois actions (AAPL, MSFT, NVDA)

**Décision** : le panier passe de deux à trois actions, ajout de Nvidia. Tout le prototype et le rapport sont
refaits à trois actifs ; la version à deux actifs sert de cas de contrôle dans les tests.

**Problèmes et choix de modélisation**
- Avec trois actifs, un tanh(OU) indépendant par paire peut produire une matrice de corrélation invalide (non
  définie positive). **Choix : équicorrélation** (une seule corrélation $\rho_t$ pour les trois paires), justifiée
  par des corrélations de paires proches sur 5 ans (0,53 / 0,45 / 0,54). Une matrice d'équicorrélation 3x3 est
  valide si et seulement si $\rho > -1/2$ → on remplace $\tanh$ par $g(x) = (1 + 3\tanh x)/4 \in (-1/2, 1)$.
- La formule de Stulz ne vaut que pour deux actifs. Nous avons dérivé la formule à trois actifs (Johnson
  1987) par changement de numéraire : $P = Ke^{-rT}Q(m \le K) - \sum_i S_i\,Q^i(S_i = m \le K)$, avec des
  lois normales trivariées calculées par quadrature imbriquée. **Validation clé** : quand $S_3 \to \infty$, on
  retrouve exactement Stulz à deux actifs (écart < 1e-9).
- Le Monte-Carlo conditionnel reste exact grâce à l'équicorrélation (la matrice de corrélation est linéaire
  en $\rho$, donc la covariance conditionnelle ne dépend que de $\bar\rho$).
- Coût des deltas à trois actifs (lois trivariées) : quadrature réglée à 32 x 48 nœuds (erreur < 1e-8, mesurée).
  Le delta « stochastique » est approché à l'ordre 1 (formule fermée en $E[\bar\rho_{t,T} | X_t]$),
  approximation vérifiée en t = 0.

---

## Suite

- [ ] Valider avec le référent : payoff en performances, indépendance B ⊥ W, interprétation de λ.
- [ ] Couverture delta + « vega de corrélation » avec un 3e instrument (par exemple un worst-of de
  maturité différente) pour mesurer la part de risque couvrable.
- [ ] Sensibilité de la couverture à la fréquence de rééquilibrage dans le monde stochastique.
- [ ] Prolongements : autocallable, Wishart (Da Fonseca et al., 2007), calibration à la surface implicite.
