# Synthèse finale — pour Ulrich et Rami (V2, 29 novembre 2026)

Ce document est le point d'entrée pour reprendre le projet : ce qui a été fait, ce qu'on a trouvé, où
est chaque chose, et ce qui est prêt pour la présentation et l'affiche. Le détail complet (chaque choix,
chaque résultat, la littérature) est dans [`JOURNAL_PROJET.md`](JOURNAL_PROJET.md).

> **Ce qui a changé depuis la V1** (commit b24d607, branche `Anis`) : les deux études ont été fusionnées
> (l'ablation d'Anis et les réseaux d'Ulrich), toutes les règles ont été pré-enregistrées, le pipeline a
> été contrôlé sur des données où la bonne réponse est connue, puis le test a été lancé **une seule
> fois**, le 29 novembre 2026. Les faiblesses listées dans la section 8 de la V1 ont toutes été traitées
> (section 8 ci-dessous).

**État (second push, 29 novembre 2026, soir) :**
- ☑ test final lancé une fois, résultats dans `experiments/E12_test_final/` ;
- ☑ test final relancé au commit de gel dans un clone propre : 35 fichiers sur 35 identiques ;
- ☑ **reproduction complète (E0 à E11, analyses d'Ulrich, chiffres du rapport) depuis un clone propre :
  terminée. Rien ne change dans les résultats, les chiffres ni les figures ; vous n'avez rien à
  ajuster (section 10)** ;
- ☑ brouillon de rapport complet dans `rapport/` (section 9).

---

## 1. Par où commencer

| Fichier | Ce qu'il contient |
|---|---|
| ce document | la vue d'ensemble et ce qui est prêt pour la présentation |
| [`rapport/main.pdf`](../rapport/main.pdf) | le brouillon de rapport : 13 pages de texte, références APA, annexes |
| [`PREENREGISTREMENT.md`](PREENREGISTREMENT.md) | les hypothèses H1 à H4, les tests et les critères, fixés avant le test (gelé au commit 63c6d82) |
| [`REGISTRE_DECISIONS.md`](REGISTRE_DECISIONS.md) | chaque décision, sa justification, et la preuve qu'elle ne vient pas du test |
| [`AUDIT_FUITES.md`](AUDIT_FUITES.md) | l'audit des fuites d'information, variable par variable |
| [`JOURNAL_PROJET.md`](JOURNAL_PROJET.md) | le journal complet ; l'étape 8 couvre le projet final, phase par phase |
| `experiments/E12_test_final/` | les résultats officiels du test final (CSV, figures) |
| `Code/experiments/` | un script par expérience ; `final_test.py` est le script du test final |
| `run_all.py` | refait tout depuis des clones propres et compare chaque fichier |

## 2. Question et hypothèses

**Question validée par le prof :** des modèles d'apprentissage automatique, combinés à une prévision de
volatilité et à un filtre de classification, peuvent-ils produire un signal ajusté au risque assez
fiable pour bâtir une stratégie long/short hebdomadaire rentable sur cinq grandes devises ?

La stratégie enchaîne trois blocs ML : (1) prévoir le rendement, (2) prévoir la volatilité et diviser
la prévision par celle-ci, (3) filtrer les jambes avec un méta-classifieur. Chaque bloc est évalué seul
avec une métrique ML, puis la stratégie est évaluée par ablation.

| | Hypothèse | Mesure | Test |
|---|---|---|---|
| **H1** | un modèle ML prévoit le rendement mieux que la marche aléatoire | R²_OS, 5 devises réunies (MIXT, moyenne des modèles, forêt réglée, réseau MLP) | Clark-West ou Diebold-Mariano HLN, Holm sur 4 familles |
| **H2** | le HAR prévoit la volatilité mieux que le GARCH | QLIKE | Diebold-Mariano |
| **H3** | le méta-classifieur distingue les bonnes jambes des mauvaises | AUC (achat, vente) | Holm sur 2 côtés |
| **H4** | une perte de classement (ListNet) fait mieux que l'erreur quadratique | IC de rang | Holm sur 2 réseaux (MLP, GRU) |
| **S3** | la stratégie complète est fiable | Sharpe | critère : Deflated Sharpe ≥ 0,95 **et** placebo p < 0,05 |

## 3. Protocole

- **Découpage chronologique :** entraînement initial (lignes 0 à 528), validation (529 à 882, 354
  semaines), test (883 à 1142, 260 semaines, sept. 2021 à août 2026). Tout est réestimé chaque semaine
  en fenêtre croissante.
- **Trois niveaux :** la validation croisée interne choisit les pénalités ; la validation choisit tout le
  reste ; le test ne fait aucun choix.
- **Verrou du test :** les données de test sont coupées dans le dépôt de travail ; seul le script final
  les lit, et seulement avec une variable d'environnement de déverrouillage (DF-04).
- **Tests multiples :** Holm pour les hypothèses principales, Benjamini-Hochberg pour les secondaires,
  Deflated Sharpe avec N = 121 essais (tous ceux du projet, y compris l'ancien projet et les réseaux
  d'Ulrich).
- **Statut de chaque résultat (documents internes seulement) :** le journal distingue ce qui est
  calculé sans le test, les analyses nouvelles lues une seule fois sur le test, et ce que l'ancien projet
  avait déjà évalué sur cette période. **Le rapport n'utilise pas ces étiquettes** : il pose les
  hypothèses, décrit les protections, dit que les analyses propres à l'étude n'avaient jamais été
  calculées sur le test, et signale l'évaluation antérieure dans une phrase neutre des limites
  (section 9).

## 4. Résultats du test final (lancé une fois, commit de gel 63c6d82)

| | Résultat | p de Holm | Soutenue |
|---|---|---|---|
| H1 MIXT | R²_OS −1,33 % [−3,93 ; 1,21] | 0,053 | non |
| H1 moyenne des modèles | +0,12 % [−1,87 ; 2,05] | 0,79 | non |
| H1 forêt réglée | +0,30 % [−1,77 ; 2,34] | 0,79 | non |
| H1 réseau MLP | +0,85 % [−0,87 ; 2,40] | 0,60 | non |
| H2 HAR contre GARCH | QLIKE 0,401 contre 0,415 (p = 0,22) | — | non |
| H3 AUC achat ; vente | 0,531 ; 0,550 | 0,134 ; 0,134 | non |
| H4 classement − MSE (IC) | MLP +0,015 ; GRU −0,019 | 1,0 | non |
| S3 MIXT + GARCH + méta-classifieur | Sharpe 0,88 [0,09 ; 1,83], DSR 0,19, placebo p = 0,11 | | critère non atteint |

**Ce que le protocole pouvait détecter** (contrôles sur la validation seulement, E9) :
- avec 260 semaines, l'effet minimal détectable (test unilatéral à 5 %, puissance de 80 %) est un R²_OS
  de 0,81 %, une AUC de 0,595 et un Sharpe annualisé de 1,12 ;
- sur la validation, un signal planté qui explique 5 % de la variance est détecté 6 fois sur 10 par
  MIXT ; à 0 %, aucun faux positif.

Le résultat négatif dit donc « pas d'effet de cette taille », pas « aucun effet ».

## 5. Ablation et Deflated Sharpe

- **Ablation 2³** (prévision naïve ou MIXT × sans volatilité ou GARCH × sans ou avec filtre) : l'effet du
  filtre est +0,42 [−0,30 ; 1,23] (p = 0,24) ; ceux de la prévision et du GARCH sont presque nuls.
- **Deflated Sharpe :** le Sharpe maximal attendu par hasard sur 121 essais est 1,26, au-dessus de 0,88.
  Le DSR de S3 est donc 0,19 (0,77 avec les 29 essais de l'étude préliminaire).
- **Chaîne réseau** (secondaire) : Sharpe 1,39 sans filtre (DSR 0,61), 1,33 avec le méta-classifieur.
- **Le meilleur prédicteur au sens du R²_OS** est la ridge en panel d'Ulrich (1,10 %), qui n'est pas une
  famille de H1 : c'est un résultat secondaire, à ne pas présenter comme « le meilleur modèle testé ».

## 6. Robustesse : la limite majeure

Décaler les variables de taux d'une semaine (leur valeur du jeudi n'est publiée que le lendemain, voir
l'audit des fuites) fait passer S3 de 0,88 à **−0,62** et la chaîne réseau de 1,39 à 0,31. Pour la forêt
et le réseau, l'écart apparié de R²_OS exclut zéro (forêt 2,62 points [0,81 ; 4,60], réseau 1,44
[0,02 ; 2,81]). C'est descriptif (amendement A7) : la cause n'est pas établie, mais une partie du
résultat repose sur une information peut-être pas disponible au moment de la décision.

Les résultats sont aussi instables : selon la devise retirée, S3 va de 0,25 à 1,12, et les stratégies
font mieux sur la première moitié du test, l'inverse de la validation.

## 7. Réponse à la question

**Non, pas de façon démontrable.** Aucune des quatre hypothèses n'est soutenue, et la stratégie complète
n'atteint pas le critère fixé d'avance. Son Sharpe de 0,88 est compatible avec la chance une fois
comptés les 121 essais du projet, et il dépend des taux du jour. C'est un résultat négatif, mais obtenu
avec un protocole qui aurait pu détecter un effet de taille moyenne, et le barème note la démonstration,
pas la performance.

## 8. Ce qui a été fait pour la rigueur (réponse à la V1)

| Faiblesse de la V1 | Traitement |
|---|---|
| 1. aucun test sur un signal connu | signal planté (0, 1, 2, 5 %) et cible permutée, pipeline complet (E9) |
| 2. puissance non chiffrée | effet minimal détectable pour R²_OS, AUC et Sharpe (E9) |
| 3. robustesse non testée | liste fermée de 7 analyses, répétée sur la validation (E11) puis sur le test (E12) |
| 4. test déjà vu | aucun choix sur le test (registre, 36 décisions), test verrouillé, exécution unique, 113 stratégies antérieures comptées dans le DSR ; dit dans les limites du rapport |
| 5. pré-enregistrement non prouvable | règles commitées seules, sans aucun calcul (commit f285f6f), amendements datés, tout gelé au commit 63c6d82 avant le lancement unique |
| 6. ablation en escalier | ablation factorielle 2³ avec interactions |
| 7. filtre circulaire | filtre non circulaire d'Ulrich comparé au méta-classifieur |
| 8. texte et code en désaccord | marche aléatoire comme référence ; Clark-West pour MIXT (ses modèles emboîtent la prévision nulle), DM-HLN pour les autres ; mention du MCS retirée |
| 9. choix sans sensibilité | seuils 0,45 à 0,55, blocs du bootstrap, entraînement initial de 50 et 70 % |
| 10. aucun test unitaire | 69 tests `pytest` (statistiques, non-fuite, protocole, reproduction) |

## 9. Pour la présentation et l'affiche

Toutes les figures du rapport sont en PDF vectoriel (bonne qualité à toute taille d'impression) dans
[`rapport/figures/`](../rapport/figures/), et ses tableaux en LaTeX dans `rapport/tables/`.

| Figure | Ce qu'elle montre | Message |
|---|---|---|
| `fig3_h1.pdf` | R²_OS des 4 familles avec intervalles ; puissance du contrôle | aucun modèle ne bat la marche aléatoire ; le protocole aurait vu un effet de 5 % |
| `fig4_h2.pdf` | QLIKE du HAR et du GARCH par devise | le HAR est un peu meilleur, sans écart significatif |
| `fig5_h3.pdf` | AUC des filtres ; diagramme de fiabilité | le filtre sépare à peine les bonnes jambes des mauvaises |
| `fig6_h4.pdf` | écart d'IC classement − MSE | la perte de classement n'aide pas |
| `fig7_ablation.pdf` | Sharpe des 8 combinaisons ; effets et interactions | l'essentiel vient du filtre, sans significativité |
| `fig8_robustesse.pdf` | courbe de spécification | les taux décalés effacent le résultat |
| `annexe_*.pdf` | réglage, stabilité de MIXT, importance des variables, LSTM, etc. | compléments |

Les schémas du protocole et de la chaîne sont dessinés en TikZ dans `rapport/main.tex` (figures 1 et 2
du PDF). Le paquet de la V1 (`docs/paquet_equipe/`) contient encore les 21 figures et 8 tableaux de
l'étude préliminaire, régénérés par `e7_paquet_equipe.py`.

**Cinq messages pour l'affiche :**
1. trois blocs ML évalués chacun seul, puis ensemble par ablation ;
2. tout fixé d'avance, test lu une seule fois ;
3. le pipeline détecte un signal planté : le résultat négatif est informatif ;
4. aucune hypothèse soutenue ; Sharpe 0,88, mais DSR 0,19 avec 121 essais ;
5. limite majeure : les taux du jour portent une partie du résultat.

**Le rapport :** `rapport/` est un brouillon complet, rédigé par Anis et Claude. L'équipe rédige son
propre rapport de son côté ; Overleaf n'a pas été modifié. Le professeur a confirmé que les annexes ne
comptent pas dans les 13 pages. Si vous reprenez des chiffres du brouillon, prenez-les dans
`rapport/chiffres.tex` : chaque macro y est générée à partir des CSV par `chiffres_rapport.py`, et
`verifier_chiffres.py` contrôle qu'aucun chiffre n'est tapé à la main. Compiler : `tectonic main.tex`
dans `rapport/` (ou pdfLaTeX avec BibTeX).

**Formulation retenue pour le rapport (à garder dans le vôtre et sur l'affiche).** Le brouillon ne
raconte pas l'historique de l'équipe : il présente la conception, ses hypothèses et ses protections.
L'évaluation antérieure de la période de test est dite une seule fois, dans la limite (i) de la
section 6, en ces termes :
> « La période de test n'est pas entièrement vierge. La stratégie de base (MIXT, GARCH,
> méta-classifieur) et des variantes exploratoires de ses blocs y avaient été évaluées avant cette
> étude. Pour que cela ne puisse pas orienter nos conclusions, aucun choix de modèle, de réglage ou de
> seuil n'utilise le test : tous sont faits sur la validation et justifiés, un à un, par la littérature
> ou par la validation dans un registre des décisions. La conception réunit plusieurs pistes
> méthodologiques explorées par l'équipe ; elles ont été retenues pour leur rôle dans la question de
> recherche, et aucune performance de test n'a servi de critère. Enfin, toutes les stratégies déjà
> évaluées sur cette période sont comptées dans le Deflated Sharpe (N = 121), ce qui pénalise d'autant
> notre résultat principal ; il ne peut toutefois corriger que les essais enregistrés. »

Évitez d'écrire que les résultats des hypothèses étaient inconnus : la stratégie de base avait été
évaluée sur cette période. Ce qui est vrai et vérifiable, c'est qu'aucun choix n'a été fait sur le
test, et que les analyses propres à l'étude (ablation factorielle, filtre non circulaire, chaîne réseau
complète, robustesse) n'avaient jamais été calculées sur le test avant l'exécution unique.

## 10. La reproduction (E13) : à quoi elle sert et ce qu'elle donne

> **☑ Terminée le 29 novembre au soir. Rien à ajuster :** aucun chiffre, tableau ni figure du rapport
> ne change (résultat ci-dessous).

**Ce que c'est.** On refait tout le projet de zéro, dans une copie vierge du dépôt, à partir des seules
données figées et du code : chaque fichier de résultats est d'abord effacé, puis régénéré par les
scripts, et comparé, fichier par fichier, à celui qui est dans le dépôt. Le test final est aussi relancé
à partir du code tel qu'il était au moment du gel (commit 63c6d82).

**À quoi ça sert.** À montrer que les résultats viennent bien du code et des données du dépôt, et de rien
d'autre : pas d'un fichier oublié, d'une étape faite à la main ou d'un ordre d'exécution chanceux. C'est
la reproductibilité que demandent le barème (« conception et exécution de l'étude ») et la liste de
contrôle de Pineau et al. (2021). Elle a déjà servi : le premier passage a révélé deux erreurs dans
l'ordre des étapes du script de reproduction, sans effet sur les résultats officiels, et les a fait
corriger (journal, phase 6.1).

**Ce qu'elle ne fait pas.** Ce n'est pas une nouvelle évaluation sur le test. Les résultats officiels
restent ceux de l'exécution unique du 29 novembre (`experiments/E12_test_final/`) ; si un écart
apparaît, il sera rapporté et expliqué, jamais substitué (DF-32).

**Résultat.** 282 fichiers comparés, **274 identiques** (dont les 35 du test final au commit de gel).
Les 8 autres, expliqués un par un dans le journal (phase 6.1) :
- 6 ne diffèrent qu'à l'arrondi machine, avec un écart d'au plus 8,6 × 10⁻⁸ :
  - les deux fichiers d'Ulrich déjà connus (float32, DF-03) ;
  - l'importance par permutation, calculée en parallèle, et ses 3 figures, où l'écart est invisible ;
- 1 ne diffère que par des durées d'exécution ;
- 1 n'est pas produit par le code : il a été exporté à part, et l'exportation refaite à partir du clone
  redonne le même contenu, à l'identique.

`rapport/chiffres.tex`, les tableaux et les figures 3 à 8 sont identiques à l'octet.

**Pour l'affiche ou la présentation**, si vous voulez le mentionner :
« Reproductibilité : tout le projet est refait automatiquement depuis une copie vierge du dépôt
(`run_all.py`), et chaque fichier régénéré est comparé à celui du dépôt. »
Version avec le résultat : « … 274 fichiers sur 282 identiques ; les autres ne diffèrent qu'à l'arrondi
machine ou par des durées, et aucun résultat ne change. »

## 11. Reproduire

```bash
.venv/bin/python run_all.py --dossier <dossier neuf> [--sans-test | --gel-existant <dossier>]
```

`run_all.py` clone le dépôt, efface tous les fichiers de résultats suivis, refait E0 à E11, les analyses
d'Ulrich, les contrôles du script final et les chiffres du rapport, relance le test final au commit de
gel, puis compare chaque fichier régénéré à celui du dépôt. Durée sur un Mac : environ 10 h, soit
6 h 56 sans le test final, dont 3 h pour les contrôles E9, plus 3 h 09 pour le test final. Le premier
passage a révélé deux erreurs d'ordre dans les étapes (journal, phase 6.1), corrigées ; le second a
tout refait sans erreur (section 10).

## 12. Ce qui reste à faire

- **Anis :** ☑ brouillon `rapport/main.tex` réécrit et poussé (formulation ci-dessus, section 9) ;
  les chiffres ne changent pas.
- **Équipe :** présentation et affiche ; rédaction de votre rapport.
