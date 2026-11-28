# Pré-enregistrement du projet final (phase 1)

**Rédigé le 28 novembre 2026, avant tout calcul des phases 2 à 5.** Ce document fixe, par écrit, tout
ce qui sera calculé ensuite : les hypothèses, leurs critères, les tests, les choix de modèles, les
analyses de robustesse et les résultats que produira le script final. Il est commité **seul**, pour que
l'horodatage git prouve que ces règles précèdent les résultats.

**Règle de modification.** Toute modification ultérieure est un **amendement** : elle est ajoutée à la
fin de ce document, avec sa date, sa raison et la mention de ce qui avait déjà été calculé à ce
moment. Le texte d'origine n'est jamais effacé. Un amendement ne peut jamais être justifié par un
résultat de test.

**Honnêteté sur le statut des hypothèses.** Les réponses de H1 à H4 sur la période de test sont déjà
connues de l'équipe (ancien projet, travail d'Anis, tableaux d'Ulrich). Ces hypothèses sont donc
pré-enregistrées **après coup** et leurs résultats porteront l'étiquette « test déjà vu ». Seuls sont
vraiment aveugles les contrôles sur données simulées (phase 2), tout ce qui est décidé sur la validation
(phases 3 et 4), ainsi que les nouvelles stratégies de la section 7, jamais calculées sur le test.

---

## 1. Données et périodes

| Période | Lignes | Semaines (jeudis) | Usage |
|---|---|---|---|
| Entraînement initial | 0 à 528 | 529 semaines, jusqu'au 20 novembre 2014 | apprentissage seulement |
| Validation | 529 à 882 | 354 semaines, du 27 novembre 2014 au 2 septembre 2021 | **tous les choix**, et tout le développement |
| Test | 883 à 1142 | 260 semaines, du 9 septembre 2021 au 27 août 2026 | **une seule évaluation**, par `final_test.py` (phase 5) |

Tous les nouveaux scripts lisent les données par `Code/experiments/protection.py`. Le test n'est
accessible qu'au script final (phase 0.3). Toutes les prévisions sont faites en fenêtre croissante :
le modèle qui prévoit la semaine t n'a appris que sur des semaines antérieures.

## 2. Choix fixés par des règles appliquées sur la validation

| Élément | Règle | Résultat (validation seulement) |
|---|---|---|
| **Réseau principal** | Parmi les 4 familles d'Ulrich (MLP ou GRU, perte MSE ou de classement), celle dont l'ensemble de 10 graines a le meilleur IC de rang moyen de validation (critère qu'Ulrich a utilisé pour le réglage) | **MLP à perte MSE** (IC 0,0113). Le MLP à perte de classement le suit de très près (0,0110) : la règle tranche sur un écart négligeable, ce sera écrit dans le rapport, et les deux familles sont rapportées |
| **Filtre non circulaire** (H3, secondaire) | Le classifieur des grands mouvements d'Ulrich dont le gain de log-loss de direction en validation est le meilleur, parmi MLP, GRU et leur ensemble, pour k = 0,5 et k = 1 (règle d'Ulrich) | **Ensemble MLP+GRU, k = 1** (gain 0,0224) |
| **MIXT** | Pour chaque devise, le modèle au meilleur R² de validation (ancien projet) | inchangé |
| **Moyenne** | Moyenne simple des 7 modèles appris mis à jour (étape 1.4) : MCO, pas-à-pas, ACP, Lasso, Ridge et Elastic net (schéma de CV retenu à l'étape 1.2), forêt réglée | inchangé |
| **Forêt réglée** | Réglage retenu sur la validation à l'étape 1.3 | feuilles ≥ 25, 3 variables par nœud |
| **Volatilité** | GARCH(1,1) dans la chaîne principale ; HAR dans la chaîne mise à jour (choisi sur la validation à l'étape 2) | inchangé |

## 3. Hypothèses principales et critères de décision

**Hiérarchie des tests.** Les tests principaux ci-dessous sont corrigés par **Holm**, famille par
famille, au seuil de 5 %. Toutes les analyses secondaires sont corrigées ensemble par
**Benjamini-Hochberg** (taux de fausses découvertes de 5 %). Chaque résultat est rapporté avec une
taille d'effet et son intervalle à 95 %, pas seulement une valeur p.

### H1 — Les modèles ML prévoient mieux que la marche aléatoire
- **Familles principales (4) :** MIXT, Moyenne, forêt réglée, réseau principal (MLP-MSE).
- **Statistique :** R²<sub>OS</sub> calculé sur les **5 devises réunies**, contre la marche aléatoire
  (prévision nulle) :
  R²<sub>OS</sub> = 1 − Σ<sub>devises</sub> Σ<sub>t</sub> (r − r̂)² / Σ<sub>devises</sub> Σ<sub>t</sub> r².
- **Prévision de rendement du réseau :** sa cible est z = r / vol<sub>12</sub>, donc
  r̂ = ẑ × vol<sub>12</sub>(t), la volatilité sur 12 semaines étant connue à t.
- **Test :** chaque semaine, on fait la moyenne sur les 5 devises de l'écart de perte quadratique
  entre le modèle et la marche aléatoire, ce qui tient compte de la corrélation entre devises.
  Clark-West pour MIXT, dont les modèles emboîtent la prévision nulle ; Diebold-Mariano avec la
  correction HLN pour la Moyenne, la forêt et le réseau. Variance de long terme de Newey-West, avec
  ⌊4 (T/100)<sup>2/9</sup>⌋ retards (fonction `dm_test` de l'étape 2). Tests **unilatéraux** :
  le modèle fait-il mieux ?
- **Critère :** H1 est soutenue pour une famille si R²<sub>OS</sub> > 0 et si sa valeur p, corrigée par
  Holm sur les 4 familles, est inférieure à 0,05.
- **Secondaire :** le détail par devise (4 × 5) et la comparaison à la moyenne historique.

### H2 — Le HAR prévoit la volatilité mieux que le GARCH(1,1)
- **Statistique :** QLIKE moyen sur les 5 devises.
- **Test :** Diebold-Mariano HLN unilatéral sur l'écart de QLIKE moyenné chaque semaine sur les 5
  devises. Un seul test principal, au seuil de 5 %.
- **Secondaire :** le détail par devise.

### H3 — Le méta-classifieur distingue les jambes gagnantes des perdantes
- **Données :** les jambes de la chaîne principale (MIXT + GARCH), avec les probabilités du
  méta-classifieur en fenêtre croissante (ancien projet).
- **Statistique :** AUC, pour l'achat et pour la vente.
- **Test :** permutation des étiquettes, 1 000 permutations avec réentraînement complet (comme à
  l'étape 3). Holm sur les 2 côtés, au seuil de 5 %.
- **Secondaire, le filtre non circulaire :** le classifieur d'Ulrich (ensemble, k = 1) note les
  **mêmes jambes** par la probabilité d'un grand mouvement dans le sens de la jambe. Son seuil est
  fixé sur la validation pour garder **la même proportion de jambes** que le méta-classifieur sur la
  validation. On compare l'écart d'AUC et l'écart de Sharpe apparié, avec un placebo pour chaque filtre.

### H4 — La perte de classement et la MSE donnent des IC de rang différents (bilatérale)
- **Comparaisons (2) :** MLP classement contre MLP MSE, et GRU classement contre GRU MSE. Chaque
  famille garde ses hyperparamètres réglés sur la validation par Ulrich.
- **Statistique :** l'écart hebdomadaire d<sub>t</sub> = IC<sub>classement,t</sub> − IC<sub>MSE,t</sub>,
  calculé sur les ensembles de 10 graines.
- **Test :** moyenne de d<sub>t</sub>, avec erreur type de Newey-West (même nombre de retards),
  **bilatéral**. Holm sur les 2 comparaisons, au seuil de 5 %.
- **Critère :** l'écart est significatif après Holm **et** il a le même signe pour au moins 8 paires
  de graines sur 10 (graine s de la perte de classement contre graine s de la MSE).

### Évaluation finale — L'apport de chaque bloc à la stratégie
- **Ablation factorielle 2³ sur la chaîne principale.** Bloc 1 : prévision MIXT, ou prévision naïve
  (rendement de la semaine passée). Bloc 2 : division par la volatilité GARCH, ou pas de division. Bloc 3 :
  filtre du méta-classifieur (entraîné sur les jambes de validation de la même configuration), ou pas
  de filtre. Cela fait 8 combinaisons.
- **Contrastes principaux (3), l'escalier :** S0 (naïf, sans volatilité, sans filtre) → S1 (MIXT) →
  S2 (MIXT + GARCH) → S3 (MIXT + GARCH + filtre). Pour chaque marche : **écart de Sharpe apparié**
  avec la marche précédente. Intervalle à 95 % par bootstrap par blocs apparié (les mêmes semaines
  tirées pour les deux stratégies). Valeur p bilatérale = 2 × min(part des tirages ≤ 0, part des
  tirages ≥ 0), corrigée par Holm sur les 3 marches.
- **Critère pour S3, la stratégie finale :** Deflated Sharpe d'au moins 0,95 avec le N de la
  section 7, **et** placebo p < 0,05 (10 000 filtres au hasard qui gardent autant de jambes de chaque
  côté).
- **Secondaire :** les effets principaux et les interactions des 8 combinaisons ; la chaîne réseau
  (score du MLP-MSE, puis avec le filtre) ; la chaîne mise à jour (Moyenne + HAR) ; le rang parmi
  1 000 stratégies au hasard.

## 4. Règles de trading
- **Score avec un signe** (MIXT, Moyenne, Ridge, réseau MSE) : on achète la devise au score le plus
  haut et on vend celle au score le plus bas ; aucune position quand tous les scores sont négatifs
  (règle d'origine).
- **Score sans signe** (perte de classement, probabilités) : la règle « toujours investie ». Pour toute
  comparaison avec ces scores, MIXT et la Ridge sont aussi évalués avec cette règle, en analyse
  secondaire.
- **Une seule jambe gardée par le filtre :** l'achat seul paie le taux de financement (DFF), la vente
  seule le reçoit (ancien projet).

## 5. Statistiques communes
- Sharpe annualisé : moyenne / écart-type hebdomadaires × √52.
- Bootstrap par blocs de 8 semaines, 2 000 tirages, graine 123. Intervalles à 95 %, percentiles 2,5 %
  et 97,5 %.
- **10 graines** pour chaque modèle aléatoire (forêt réglée et réseaux). On rapporte la moyenne et
  l'écart-type entre graines ; une différence entre deux modèles n'est interprétée que si elle dépasse
  l'écart entre graines (Bouthillier et al., 2021).
- **Équité du réglage :** pour chaque modèle, on rapporte la distribution de la performance de
  validation sur toute sa grille. La Ridge est réglée par validation temporelle (plis chronologiques
  avec un tampon de 26 semaines, comme à l'étape 1.2) ; la version `RidgeCV` d'Ulrich est aussi
  rapportée.

## 6. Contrôles du pipeline (phase 2, données simulées et validation seulement)
- **Signal planté :** les vraies variables sont gardées. La cible devient
  β × (`macd` standardisé) + (vraie cible mélangée dans le temps), avec β fixé pour obtenir un R² de
  1 %, 2 % ou 5 %. `macd` est choisie a priori parce qu'elle est présente dans les 15 variables
  d'origine et dans le panel d'Ulrich. 10 tirages par force de signal. On obtient la proportion de
  tirages où la statistique de H1 (validation, unilatérale, 5 %) détecte le signal : c'est la
  courbe de puissance, pour chacune des 4 familles. Pour le méta-classifieur, on utilise la chaîne
  obtenue avec le signal à 5 %.
- **Cible permutée :** les semaines de la cible sont mélangées (toutes les devises ensemble), 10
  tirages. Attendu : R²<sub>OS</sub> ≤ 0, IC proche de 0, AUC proche de 0,5.
- **Effet minimal détectable** avec 260 semaines, à 5 % unilatéral et avec une puissance de 80 %, pour
  le R²<sub>OS</sub>, l'AUC (erreur type de Hanley et McNeil, 1982) et le Sharpe (erreur type de Lo, 2002).

## 7. Compte des essais pour le Deflated Sharpe
- **N actuel = 113** (registre complet, `experiments/E8_registre/registre_essais.csv`).
- **Nouvelles stratégies prévues (8),** inscrites au registre avec le statut « prévue » avant d'être
  calculées :
  - les 5 combinaisons de l'ablation factorielle qui n'ont jamais été calculées : (naïf, sans
    volatilité, sans filtre), (naïf, GARCH, sans filtre), (naïf, sans volatilité, filtre),
    (naïf, GARCH, filtre), (MIXT, sans volatilité, filtre). Les 3 autres répètent des essais existants ;
  - la chaîne réseau avec la règle d'origine, sans puis avec le filtre (2) ;
  - le filtre non circulaire sur les jambes de la chaîne principale (1).
- **N final = 121.** Les variantes de robustesse et les contrôles ne sont pas des stratégies candidates
  et ne sont pas comptés. Le Deflated Sharpe est tout de même donné avec et sans eux.

## 8. Liste fermée des analyses de robustesse (phase 4)
Elles sont calculées sur la validation pendant le développement, puis sur le test par le script final.
Elles **ne changent aucun choix** et sont toutes rapportées, dans une courbe de spécification
(Simonsohn et al., 2020), pour H1 (R²<sub>OS</sub> des 4 familles) et pour les stratégies S3 et chaîne
réseau :
1. une devise retirée à la fois (5 variantes) ;
2. un bruit gaussien de 10 % de l'écart-type ajouté à chaque variable d'entrée (1 tirage, graine 123) ;
3. la période coupée en deux moitiés égales ;
4. 50 %, 60 % ou 70 % d'entraînement initial pour la validation ;
5. blocs de bootstrap de 4, 8 ou 16 semaines ;
6. seuils du filtre de 0,45, 0,475, 0,5, 0,525 et 0,55 ;
7. les 11 variables dérivées des taux décalées d'une semaine (phase 0.4).

Pour le réseau principal, chaque variante qui demande un réentraînement est refaite avec 10 graines.

## 9. Ce que produira le script final (phase 5)
Lancé une seule fois, `final_test.py` produira, sur le test :
1. le tableau commun de précision (R²<sub>OS</sub> contre la marche aléatoire et la moyenne historique,
   IC de rang) pour les 7 modèles, la forêt réglée, MIXT, la Moyenne, la Ridge et les 4 familles de
   réseaux, et les tests de H1 ;
2. le test de H2 ;
3. les AUC et les tests de H3, avec la comparaison au filtre non circulaire ;
4. les tests de H4 ;
5. l'ablation factorielle, les écarts appariés de l'escalier, le placebo, le Deflated Sharpe et le rang
   parmi 1 000 stratégies au hasard ;
6. la courbe de spécification de la section 8 ;
7. le journal d'exécution, commité tel quel.

## 10. Ce qui n'est pas pré-enregistré
Les autres résultats d'Ulrich et de la V1 (grands mouvements, réseau factorisé, abstention, chaîne mise
à jour) sont rapportés tels quels, avec l'étiquette « test déjà vu ». Ce sont des analyses
complémentaires, jamais des confirmations.

---

## Amendements

### A1 — 28 novembre 2026 : mise en œuvre des contrôles du pipeline (section 6)
**Ce qui avait été calculé à ce moment :** l'effet minimal détectable (calcul analytique et simulation
d'une prévision « oracle », sans aucun modèle estimé) et la vérification interne des réseaux sur un petit
lot. Aucun signal planté ni aucune cible permutée n'avait encore été calculé.

**Raison :** la section 6 ne précisait pas trois détails de mise en œuvre. Ils ont été choisis par Anis
avant tout calcul de contrôle, sans lien avec un résultat de test.
1. **Semaines d'évaluation.** MIXT choisit son modèle sur la validation ; mesurer la détection sur les
   mêmes semaines l'avantagerait. La validation est donc coupée en deux moitiés égales :
   - la **1re moitié** (lignes 529 à 705, 177 semaines) sert au choix de MIXT (meilleur R² par devise
     parmi les 8 méthodes de l'ancien projet) et à l'entraînement initial du méta-classifieur ;
   - **toutes les familles sont évaluées sur la 2e moitié** (lignes 706 à 882, 177 semaines).
   La puissance des contrôles est donc mesurée sur 177 semaines, et non sur les 260 du test.
2. **Fréquence de réestimation : comme le vrai pipeline.** Les modèles linéaires et les forêts sont
   réestimés chaque semaine, et les réseaux toutes les 13 semaines.
3. **Graines de la forêt.** Chaque tirage utilise une graine différente (0 à 9), si bien que la
   variabilité due à la graine est absorbée par les 10 tirages. Le réseau principal garde son ensemble
   de 10 graines. Les 10 graines de la forêt restent prévues pour la phase 3.

**Précisions qui découlent du texte initial :**
- la cible permutée correspond à la force de signal 0 % du même protocole (10 tirages) ;
- MIXT choisit parmi les 8 méthodes de l'ancien projet (dont la forêt d'origine), et la Moyenne fait la
  moyenne des 7 modèles mis à jour (dont la forêt réglée), comme dans les familles de H1 ;
- le méta-classifieur est évalué aux forces 0 % et 5 % (AUC de la 2e moitié, permutation des
  étiquettes) ;
- dans les données simulées, la volatilité réalisée et le taux de financement ne servent pas à
  l'évaluation ; ils sont remplacés par des constantes.

### A2 — 28 novembre 2026 : repli du GARCH dans les contrôles
**Ce qui avait été calculé à ce moment :** le premier passage complet des contrôles (cible permutée,
tirage 0) s'est arrêté avant de produire un résultat. Le GARCH(1,1) ne convergeait pas, et le code
d'origine s'arrête quand la toute première estimation échoue. Aucun résultat de contrôle n'existait.

**Raison :** mélanger les semaines dans le temps détruit le regroupement de la volatilité, que le GARCH
modélise précisément ; sans lui, son estimation n'a pas de solution stable. Ce n'est pas un défaut des
modèles étudiés, mais une conséquence du bruit simulé. Choix d'Anis, sans lien avec un résultat de test :
- **dans les contrôles seulement**, tant qu'aucune estimation du GARCH n'a convergé, la volatilité
  prévue est l'écart-type des rendements passés, qui est la limite du GARCH sans regroupement de
  volatilité ;
- dès qu'une estimation a convergé, on suit la règle du vrai pipeline : une réestimation qui échoue
  reprend les paramètres de la semaine précédente ;
- le nombre de semaines de repli et le nombre de réestimations échouées sont comptés et rapportés pour
  chaque passage.

Le nouveau calcul donne exactement les mêmes prévisions que la fonction d'origine sur les vrais
rendements de validation, où le GARCH converge. Un test de non-fuite lui est consacré dans
`tests/test_non_fuite.py`. Le vrai pipeline, lui, ne change pas.

### A3 — 28 novembre 2026 : mise en œuvre de la phase 3 (répétition générale sur la validation)
**Ce qui avait été calculé à ce moment :** les contrôles de la phase 2 (données simulées). Aucun
résultat de la phase 3 n'existait, et aucune semaine de test n'a été lue depuis la phase 0.3.

**Raison :** la phase 3 applique tout le protocole à la validation, avant le test. Plusieurs détails
n'étaient pas fixés. Ils ont été choisis par Anis avant tout calcul, sans lien avec un résultat de test.
1. **Répétition générale sur deux moitiés.** La 1re moitié de la validation (lignes 529 à 705) joue le
   rôle de la validation, et la 2e moitié (lignes 706 à 882, 177 semaines) celui du test. MIXT, le
   méta-classifieur et les seuils ne voient donc jamais les semaines sur lesquelles ils sont évalués.
2. **Toute règle de choix est réappliquée sur la 1re moitié seulement,** avec la même règle qu'à
   l'origine :
   - MIXT, par devise ;
   - le schéma de validation croisée de λ (étape 1.2) ;
   - le réglage de la forêt (étape 1.3, 12 réglages) ;
   - la volatilité de la chaîne mise à jour (étape 2, plus petit QLIKE) ;
   - la combinaison de la chaîne mise à jour (étape 4, règle emboîtée appliquée aux deux moitiés de la
     période de sélection) ;
   - la grille des réseaux d'Ulrich (IC moyen, 5 graines) et le réseau principal (section 2) ;
   - la grille du classifieur d'Ulrich (gain de log-loss) et le filtre non circulaire (section 2).

   **Vérification :** les mêmes règles, appliquées à toute la validation, doivent retrouver les choix de
   la section 2.
3. **Un seul module de calcul,** `Code/experiments/pipeline_final.py`, qui prend les périodes en
   paramètre. La phase 3 l'appelle avec (1re moitié → 2e moitié), et `final_test.py` l'appellera avec
   (validation → test). Le code du test final est donc exécuté et vérifié avant le gel.
4. **Forêt réglée, 10 graines (0 à 9).** Le test de H1 et la Moyenne utilisent la moyenne des
   prévisions des 10 graines. Le R²<sub>OS</sub> et l'IC de chaque graine sont rapportés (moyenne et
   écart-type). La forêt d'origine, candidate de MIXT, garde sa graine (123).
5. **Ridge d'Ulrich par validation temporelle :**
   - à chaque réestimation (toutes les 13 semaines), λ est choisi sur les semaines d'entraînement par
     *forward-chaining* : 5 plis, tampon de 26 semaines, même grille que `RidgeCV` (25 valeurs de 10⁻¹ à
     10⁵), critère d'erreur quadratique ;
   - les entrées, la cible tronquée à ±4 et la mise en commun des devises sont celles d'Ulrich ;
   - les deux versions sont rapportées.
6. **Ablation des réseaux : plan complet de 12 cellules,** avec 10 graines et une évaluation sur la
   2e moitié. Les choix croisés sont la perte, l'architecture (MLP ou GRU), les 15 ou 33 variables et un
   réseau partagé ou un réseau par devise.
   - La perte de classement compare les 5 devises entre elles. Avec une seule devise, elle est
     constante et n'a pas de gradient : un réseau par devise n'existe donc qu'avec la perte MSE.
   - Le plan compte donc 2³ = 8 cellules pour la MSE (architecture × variables × mise en commun) et
     2² = 4 cellules pour le classement, en réseau partagé.
   - Chaque famille garde, dans toutes ses variantes, la configuration réglée sur la 1re moitié.
7. **Filtre non circulaire.**
   - **Note de chaque jambe :** la probabilité d'un grand mouvement dans son sens, P(z > k) pour un
     achat et P(z < −k) pour une vente.
   - **Seuil, par côté :** il est fixé pour garder, sur les jambes de la période de sélection, la même
     proportion que le méta-classifieur. Cette proportion est mesurée avec les probabilités hors
     échantillon de la période de sélection (`expanding_meta_cv`, 60 % initial, τ = 0,5).
8. **Diagrammes de fiabilité.**
   - Les probabilités sont réparties en 5 groupes de taille égale, avec un intervalle de Wilson à 95 %
     et le score de Brier.
   - Pour le méta-classifieur, l'évènement est le gain de la jambe. Pour le filtre d'Ulrich, c'est
     l'évènement qu'il prévoit : un grand mouvement dans le sens de la jambe.
9. **Effets de l'ablation 2³ (secondaire).**
   - **Effet principal d'un bloc :** la moyenne des Sharpe des 4 combinaisons qui l'incluent, moins celle
     des 4 autres.
   - **Interaction de deux blocs :** le contraste de même forme.
   - **Intervalles :** bootstrap par blocs apparié.
10. **Deflated Sharpe de la répétition.** Les Sharpe de test du registre ne peuvent pas être lus. Dans la
    répétition, la dispersion des Sharpe vient donc des stratégies calculées sur la 2e moitié, avec
    N = 121. Ce n'est qu'une vérification du code : le vrai Deflated Sharpe est celui de la phase 5.

### A4 — 28 novembre 2026 : réseau de H1
**Ce qui avait été calculé à ce moment :** un essai du code de la phase 3 sur 51 semaines de validation,
avec des réglages réduits (20 arbres, 2 graines, grilles partielles), qui ne sert qu'à tester le code.
Aucun résultat de la répétition n'existait.

**Raison :** l'essai a montré une faille de la section 2. La règle « meilleur IC parmi les 4 familles »
peut choisir un réseau à perte de classement. Or la statistique de H1 n'existe pas pour lui : un score de
classement n'a pas d'échelle, il n'y a donc ni prévision de rendement r̂ = ẑ × vol<sub>12</sub>, ni
R²<sub>OS</sub>. Choix d'Anis, sans lien avec un résultat de test :
- **pour H1**, le réseau principal est la famille à perte MSE (MLP ou GRU) au meilleur IC de rang
  moyen de la période de sélection. Ce sont les seules familles qui prévoient un rendement ;
- **la chaîne réseau** garde la règle de la section 2 (meilleur IC parmi les 4 familles) ;
- sur toute la validation, les deux règles donnent le **MLP à perte MSE** : rien ne change pour le test
  final. La répétition le vérifie.

### A5 — 28 novembre 2026 : test secondaire de H1 sur l'IC, contrôles refaits, convention du GARCH
**Ce qui avait été calculé à ce moment :** les contrôles de la phase 2 (E9) et la répétition générale de
la phase 3 sur la validation (E10). Les IC de la répétition étaient donc connus ; aucune semaine de test
n'a été lue. Choix d'Anis.

1. **Test secondaire de H1 sur l'IC de rang.**
   - **Raison :** la stratégie n'utilise que l'ordre des 5 devises (achat de la plus haute, vente de la
     plus basse). La phase 2 (données simulées) montre que l'IC réagit au signal planté alors que le
     R²<sub>OS</sub> reste proche de zéro.
   - **Statistique :** pour chacune des 4 familles de H1 (prévision r̂ de H1, le réseau étant celui de
     A4), IC de Spearman de chaque semaine entre r̂ et les rendements réalisés des 5 devises ; t de la
     moyenne avec l'erreur type de Newey-West (section 5), loi normale, unilatéral (H1 : IC moyen > 0).
     Une semaine où l'IC n'est pas défini (prévisions toutes égales) compte pour 0, comme dans le
     tableau commun.
   - **Correction :** Holm sur les 4 familles. Le test est **secondaire** : il ne change ni H1 ni son
     critère (R²<sub>OS</sub>).
2. **Contrôles de la phase 2 refaits.** La première exécution calculait le Clark-West de MIXT avec une
   erreur type simple, et non celle de Newey-West de la section 5. Diebold-Mariano était déjà conforme.
   - Le script est relancé avec `stats_communes.py`, mêmes graines et même plan ;
   - les prévisions de chaque tirage sont gardées, ce qui permet de recalculer toute statistique ;
   - le test IC du point 1 est ajouté aux taux de détection, ce qui donne son taux de faux positifs à
     0 % et sa puissance ;
   - les deux versions du Clark-West sont rapportées ; les résultats de la première exécution restent
     dans l'historique git (commit ee5b610).
3. **Convention du GARCH au test.** Le GARCH est calculé en **un seul passage** sur les lignes 529 à 1142,
   comme dans la répétition : la première semaine de test part des paramètres de la dernière semaine de
   validation. L'ancien projet faisait un passage séparé sur le test, avec un départ à froid de
   l'optimiseur. Le script final rapporte l'écart maximal entre les deux séries de prévisions du test,
   et le Sharpe S3 peut différer un peu de 0,88.

### A6 — 28 novembre 2026 : mise en œuvre des analyses de robustesse (section 8)
**Ce qui avait été calculé à ce moment :** E9 (avec sa relance) et la répétition E10 sur la validation.
Aucune variante de robustesse n'avait été calculée, et aucune semaine de test n'a été lue. Choix d'Anis.

Principe commun : les choix (MIXT par devise, schéma de λ, réglage de la forêt, configuration du réseau)
sont **ceux de la période de sélection** et ne sont jamais refaits. Seuls les éléments touchés par une
variante sont recalculés. La courbe montre, pour chaque variante, le R²<sub>OS</sub> des 4 familles de
H1 et le Sharpe de S3, de la chaîne réseau sans filtre et de la chaîne réseau avec le méta-classifieur,
avec leurs intervalles à 95 % (bootstrap par blocs de 8 semaines, sauf pour l'analyse 5).

1. **Une devise retirée.** Les modèles par devise gardent leurs prévisions. Le réseau, entraîné sur les
   devises ensemble, est réentraîné sur les 4 autres (10 graines). La stratégie choisit parmi 4 devises,
   et le méta-classifieur est réentraîné sur les jambes à 4 devises de la période de sélection.
2. **Bruit de 10 %.** L'écart-type de chaque variable est calculé, par devise, sur l'entraînement
   initial (lignes 0 à 528) : il n'utilise aucune information future. Un tirage, graine 123, pour chaque
   matrice d'entrées (15 variables par devise, 33 variables du panel). Les cibles, la volatilité de
   normalisation et le GARCH ne changent pas. Tous les modèles utiles sont réestimés.
3. **Deux moitiés.** La période évaluée est coupée en deux moitiés égales, sans réestimation.
4. **Début de la validation.** La validation (période de sélection) commence à la ligne 441, 529 ou 618,
   soit 50 %, 60 % ou 70 % des 883 semaines hors test. MIXT, le GARCH et le réseau sont recalculés depuis
   ce début ; le méta-classifieur est entraîné sur les jambes de cette période. Les modèles par devise
   réestimés chaque semaine donnent les mêmes prévisions sur la période évaluée.
5. **Blocs de 4, 8 ou 16 semaines.** Seuls les intervalles changent.
6. **Seuil τ** de 0,45 à 0,55, le même des deux côtés, pour S3 et la chaîne réseau avec filtre.
7. **Les 11 variables de taux décalées d'une semaine** (`docs/AUDIT_FUITES.md`) : les 6 du jeu de 15
   variables par devise, et les 11 du panel de 33 variables. Chaque colonne prend la valeur de la semaine
   précédente ; la première semaine garde sa valeur. Tous les modèles utiles sont réestimés.

**Deflated Sharpe avec les variantes (section 7) :** N = 121 plus le nombre de stratégies de variantes
distinctes. Une variante dont les rendements sont identiques à ceux de la version de base n'est pas
comptée. La variance des Sharpe inclut alors les variantes.

### A7 — 28 novembre 2026 : écart apparié pour les taux décalés
**Ce qui avait été calculé à ce moment :** les analyses de robustesse sur la validation (E11), dont la
variante des taux décalés : le R²<sub>OS</sub> des 4 familles y baisse, mais les intervalles de chaque
variante se recouvrent. Aucune semaine de test n'a été lue. Choix d'Anis.

**Ajout :** pour l'analyse 7 seulement, l'écart R²<sub>OS</sub>(base) − R²<sub>OS</sub>(taux décalés) de
chacune des 4 familles de H1, avec son intervalle à 95 % par bootstrap par blocs **apparié** (les mêmes
semaines tirées pour les deux versions, blocs de 8 semaines, 2 000 tirages, graine 123). Le dénominateur
du R²<sub>OS</sub> (somme des carrés des rendements) est commun aux deux versions dans chaque tirage.
Cet écart est **descriptif** : il n'a ni valeur p, ni correction, ni critère de décision. Il mesure le
risque de fuite relevé par l'audit (`docs/AUDIT_FUITES.md`).
