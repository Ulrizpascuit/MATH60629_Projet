# Audit des fuites d'information (phase 0.4)

Une **fuite** est l'usage, pour prévoir la semaine t → t+1, d'une information qui n'était pas
disponible au moment de la décision, le jeudi t à la clôture (Kaufman et al., 2012). Cet audit couvre
les deux projets fusionnés : l'ancien projet, les expériences d'Anis et les réseaux d'Ulrich.

Il a trois volets :
1. la relecture du code aux endroits où une fuite est possible ;
2. une fiche par variable : source, moment où la valeur est connue, et risque ;
3. des tests automatiques de « perturbation du futur » (`tests/test_non_fuite.py`).

---

## 1. Relecture du code

| Endroit | Ce qui est vérifié | Constat |
|---|---|---|
| Alignement hebdomadaire (`to_thursday`) | Valeur du jeudi t = dernière observation **le jeudi t ou avant**, âgée de 5 jours au plus | ✅ aucun regard vers l'avant |
| Volatilité réalisée (`realized_volatility`) | Rendements quotidiens du jeudi précédent (exclu) au jeudi t (inclus) | ✅ connue le jeudi t à la clôture |
| Valeurs manquantes | Seul le report de la dernière valeur connue (`ffill`) est utilisé, jamais d'interpolation | ✅ |
| Variables techniques (RSI, MACD, Bollinger, volatilités, momentum) | Fenêtres glissantes et moyennes exponentielles tournées vers le passé | ✅ |
| Variables transversales (panel d'Ulrich) | Écart à la moyenne des 5 devises **de la même semaine** | ✅ |
| Cible | `rendement.shift(-1)` : la cible datée t est le rendement de t à t+1 | ✅ (testé) |
| Modèles linéaires, forêt, ACP (ancien projet) | Ré-estimés à chaque semaine i sur les lignes 0 à i−1 seulement ; standardisation (glmnet, ACP) faite à l'intérieur de l'entraînement | ✅ |
| Validation croisée de λ (glmnet) | Plis tirés au hasard **à l'intérieur du passé** : pas de fuite du futur, mais un optimisme possible dû à l'autocorrélation (point P1) | ⚠️ connu, étudié à l'étape 1.2 |
| GARCH | Ré-estimé sur les rendements dont la date de fin est au plus la date prévue | ✅ (testé) |
| HAR (étape 2) | Régression sur les dates s < t, dont la cible est connue à t | ✅ (testé) |
| Sélection de MIXT | R² de validation, sur des lignes toutes antérieures au test | ✅ (testé) |
| Méta-classifieur | Entraîné sur la validation et les jambes **antérieures** à la date | ✅ (testé) ; jambes de validation optimistes (point P2) |
| Réseaux d'Ulrich | Standardisation sur l'entraînement seulement ; arrêt précoce sur les 20 % de semaines les plus récentes de l'entraînement ; entraînement sur les semaines < début du bloc prévu | ✅ (testé) |
| Ridge d'Ulrich (`RidgeCV`) | Pénalité choisie par validation croisée **dans le passé**, mais en mélangeant les semaines | ⚠️ même remarque que P1 ; corrigé à la phase 3 (validation temporelle) |
| Importance par permutation et sélection de variables (Ulrich) | Modèle estimé sur l'entraînement initial, importance mesurée sur la validation | ✅ pas de test utilisé ; résultats de validation de la version « sélectionnée » optimistes |
| Seuils d'abstention (Ulrich) | Quantiles des probabilités de validation | ✅ |
| LSTM (étape 5) | Standardisation et arrêt précoce sur l'entraînement seulement | ✅ (testé) |

**Conclusion de la relecture :** aucune fuite du futur dans le code. Les deux points ⚠️ ne sont pas des
fuites du futur, mais des validations croisées qui mélangent des semaines voisines **dans le passé**.
Ils étaient déjà connus (P1), et la phase 3 les traite.

---

## 2. Fiche par variable

**Moment de la décision :** le jeudi t, à la clôture. Une valeur « connue à t » est une valeur dont la
date d'observation est au plus le jeudi t.

**Le seul risque réel concerne les taux d'intérêt.** Leur valeur du jour t est calculée à partir des
cours de clôture de t, mais les organismes la **publient en général le jour ouvrable suivant** (délai à
confirmer source par source). Le niveau de marché, lui, est observable en temps réel par un
intervenant. Ces variables sont donc considérées comme **douteuses**. Comme le prévoit le guide, leur
effet sera mesuré en les **décalant d'une semaine** : cette analyse est ajoutée à la liste fermée de
robustesse (phases 1 et 4).

> **Résultat sur le test (phase 5, 29 nov. 2026).** Décaler les variables de taux d'une semaine fait
> passer le Sharpe de S3 de 0,88 à −0,62, et celui de la chaîne réseau de 1,39 à 0,31. L'écart apparié
> de R²_OS exclut zéro pour la forêt (2,62 points [0,81 ; 4,60]) et le réseau (1,44 [0,02 ; 2,81]).
> L'analyse est descriptive (amendement A7) : elle ne dit pas si l'effet vient d'une information non
> disponible ou d'un vrai contenu des taux du jour, mais c'est la principale limite du projet
> (`docs/JOURNAL_PROJET.md`, phase 5).

### Les 15 variables de l'ancien projet (par devise)

| Variable | Définition | Source | Connue à t ? | Risque |
|---|---|---|---|---|
| `spread2` | Taux 2 ans de la devise − taux US 2 ans | BCE, BoE, Statistique Canada, Bloomberg ; FRED `DGS2` | valeur de clôture de t ; publication souvent à t+1 | ⚠️ douteuse |
| `spread10` | Même chose à 10 ans | idem ; FRED `DGS10` | idem | ⚠️ douteuse |
| `spread2_diff` | Variation hebdomadaire de `spread2` | idem | idem | ⚠️ douteuse |
| `spread10_diff` | Variation hebdomadaire de `spread10` | idem | idem | ⚠️ douteuse |
| `dgs2_diff` | Variation hebdomadaire du taux US 2 ans | FRED `DGS2` | idem | ⚠️ douteuse |
| `dgs10_diff` | Variation hebdomadaire du taux US 10 ans | FRED `DGS10` | idem | ⚠️ douteuse |
| `gold_return` | Log-rendement hebdomadaire de l'or (jeudi à jeudi) | Yahoo `GC=F` | oui, clôture de t | ✅ |
| `sp500_return` | Log-rendement hebdomadaire du S&P 500 | Yahoo `^GSPC` | oui, clôture de t | ✅ |
| `oil_return` | Log-rendement hebdomadaire du pétrole | Yahoo `CL=F` | oui, clôture de t | ✅ |
| `lag_return` | Log-rendement de la devise, du jeudi t−1 au jeudi t | Yahoo | oui | ✅ |
| `vol_4` | Écart-type des 4 derniers rendements hebdomadaires | Yahoo | oui | ✅ |
| `vol_12` | Écart-type des 12 derniers rendements hebdomadaires | Yahoo | oui | ✅ |
| `rsi` | RSI sur 14 semaines (moyenne de Wilder) | Yahoo | oui | ✅ |
| `macd` | 100 × (EMA 12 / EMA 26 − 1) | Yahoo | oui | ✅ |
| `bb_pctB` | Position du prix dans les bandes de Bollinger (20 semaines, 2 écarts-types) | Yahoo | oui | ✅ |

### Les 14 variables ajoutées par Ulrich

| Variable | Définition | Connue à t ? | Risque |
|---|---|---|---|
| `mom_4`, `mom_12`, `mom_26` | Somme des log-rendements des 4, 12 et 26 dernières semaines | oui | ✅ |
| `rv_1` | Volatilité réalisée quotidienne de la semaine qui se termine à t | oui | ✅ |
| `rv_4` | Moyenne quadratique de `rv_1` sur 4 semaines | oui | ✅ |
| `vol_ratio` | `rv_4` / `vol_12` | oui | ✅ |
| `spread2_chg4`, `spread10_chg4` | Variation sur 4 semaines des écarts de taux | clôture de t, publication à t+1 | ⚠️ douteuse |
| `slope_diff` | `spread10` − `spread2` | idem | ⚠️ douteuse |
| `us2_chg4` | Variation sur 4 semaines du taux US 2 ans | idem | ⚠️ douteuse |
| `sp500_mom4`, `gold_mom4`, `oil_mom4` | Somme des rendements des 4 dernières semaines | oui | ✅ |
| `sp500_rv4` | Volatilité réalisée quotidienne du S&P 500 sur 4 semaines | oui | ✅ |

### Les 4 variables transversales d'Ulrich

| Variable | Définition | Connue à t ? | Risque |
|---|---|---|---|
| `xs_mom_12` | `mom_12` − moyenne des 5 devises la même semaine | oui | ✅ |
| `xs_spread2` | `spread2` − moyenne des 5 devises | clôture de t, publication à t+1 | ⚠️ douteuse |
| `xs_rv_4` | `rv_4` − moyenne des 5 devises | oui | ✅ |
| `xs_lag_return` | `lag_return` − moyenne des 5 devises | oui | ✅ |

### Hors variables

- **Le taux de financement (`DFF`)** ne sert pas à prévoir. Il donne le coût de portage de la semaine
  t → t+1 dans le calcul du rendement de la stratégie. Ce n'est donc pas une fuite.
- **Les contrats à terme de l'or et du pétrole** (`GC=F`, `CL=F`) changent d'échéance : leurs rendements
  contiennent de petits sauts aux dates de roulement. Ce n'est pas une fuite, mais une limite de mesure.

**Bilan :** 33 variables, dont **11 douteuses**, toutes dérivées des taux d'intérêt. Les 22 autres sont
connues avec certitude à la clôture du jeudi t.

---

## 3. Tests automatiques de « perturbation du futur »

`tests/test_non_fuite.py` contient 19 tests. Chacun calcule une valeur connue à une date t, remplace au
hasard toutes les données postérieures à t (et la cible à partir de t), puis vérifie que la valeur à t
ne change pas. Ils utilisent des données simulées : aucune donnée réelle n'est lue.

Ils couvrent :
- l'alignement hebdomadaire et la volatilité réalisée ;
- les variables techniques et les variables de taux ;
- les variables du panel d'Ulrich ;
- la cible et le découpage validation/test ;
- les 5 familles de modèles de rendement en fenêtre croissante ;
- le GARCH et le HAR ;
- le méta-classifieur (ancien projet et étape 3) ;
- les plis de validation croisée temporelle avec tampon ;
- la standardisation des réseaux, les réseaux MLP et GRU, et le LSTM.

**Pouvoir de détection vérifié.** Six fuites ont été introduites volontairement dans le code, une à
la fois, puis le code a été remis en état. Chaque fuite a été détectée :

| Fuite introduite | Tests en échec |
|---|---|
| Standardisation des réseaux sur toutes les semaines | 3 |
| Modèle de rendement entraîné avec la semaine prévue | 5 |
| GARCH avec le rendement de la semaine prévue | 1 |
| HAR avec la cible de la date prévue | 1 |
| Méta-classifieur entraîné avec les jambes de la date | 1 |
| Moyenne mobile centrée (qui regarde le futur) | 1 |

Les tests se lancent avec `.venv/bin/python -m pytest tests`. Avec ceux de la protection du test,
41 tests passent. Au 29 novembre 2026, le dépôt compte 69 tests, qui passent tous.
