# Registre des décisions (projet final)

Chaque choix fait à partir de la fusion des deux études est inscrit ici, **avant** d'être appliqué,
avec sa justification.

**Règle :** une justification ne peut venir que de la littérature, de la validation ou d'une contrainte
d'organisation, **jamais d'un résultat de test**. Un coéquipier relit chaque décision et inscrit son
nom dans la dernière colonne.

Les choix des étapes 0 à 7 (V1) sont décrits dans le journal (`docs/JOURNAL_PROJET.md`, sections 3 et
7). Les règles de la phase 1 (hypothèses, tests, réseau principal) y seront ajoutées au moment du
pré-enregistrement.

| N° | Phase | Décision | Justification | Source de la justification | Dépend d'un résultat de test ? | Relue par |
|---|---|---|---|---|---|---|
| DF-01 | 0.1 | Travailler sur une branche locale `projet-final`, créée à partir de `Anis` | La V1 reste un point de référence stable pendant que l'équipe la relit, et tout changement reste comparable à elle | organisation | non | |
| DF-02 | 0.1 | Garder le LaTeX hors de git ; Overleaf reste la source du rapport | Choix d'Ulrich (le `.gitignore` exclut `latex/`) ; deux copies du rapport finiraient par diverger | organisation | non | |
| DF-03 | 0.2 | Garder les fichiers originaux d'Ulrich comme référence, malgré deux fichiers qui diffèrent après relance | Écarts au plus de 9 × 10⁻⁸, dus à l'arrondi de probabilités en float32 ; aucune conclusion ne peut en dépendre | reproduction (sortie masquée) | non | |
| DF-04 | 0.3 | Verrouiller le test : données coupées au 2 septembre 2021, prévisions de test retirées, déverrouillage par `final_test.py` **et** une variable d'environnement | Empêcher toute nouvelle décision fondée sur le test, déjà vu (Cawley et Talbot, 2010 ; Klein et Roodman, 2005) | littérature | non | |
| DF-05 | 0.4 | Ajouter à la liste fermée de robustesse une analyse avec les 11 variables de taux décalées d'une semaine | Leur valeur du jeudi peut n'être publiée que le lendemain : sans preuve de disponibilité au moment de la décision, on mesure l'effet du doute (Kaufman et al., 2012) | audit des fuites | non | |
| DF-06 | 0.5 | Compter dans N toutes les stratégies dont le Sharpe de test a été calculé, quelle que soit leur règle de décision, sauf les doublons exacts : N = 113 | Le Deflated Sharpe doit refléter tous les essais faits (Bailey et López de Prado, 2014). Une règle de décision différente produit une stratégie différente ; un doublon n'est pas un nouvel essai | littérature | non (seule la structure des fichiers a été lue) | |
| DF-07 | 0.5 | Retirer la mention du Model Confidence Set, cité mais jamais appliqué | Holm et Diebold-Mariano couvrent déjà les comparaisons ; le texte doit décrire exactement ce qui est calculé | cohérence du texte | non | |
| DF-08 | 1 | Réseau principal = MLP à perte MSE | Règle : meilleur IC moyen de validation parmi les 4 familles, critère de réglage d'Ulrich. Écart négligeable avec le MLP à perte de classement (0,0113 contre 0,0110) : les deux sont rapportés | validation | non | |
| DF-09 | 1 | Filtre non circulaire = ensemble MLP+GRU d'Ulrich, k = 1, comparé au méta-classifieur à proportion égale de jambes gardées | Règle d'Ulrich (meilleur gain de log-loss de direction en validation) ; la proportion égale isole la qualité du classement de l'effet du nombre de trades | validation | non | |
| DF-10 | 1 | H1 contre la marche aléatoire, sur les 5 devises réunies, 4 familles principales, Holm ; H4 bilatérale | La marche aléatoire est la référence standard en change (Meese et Rogoff, 1983) ; peu de tests principaux préservent la puissance ; H4 bilatérale, parce que le sens est déjà connu (anti-HARKing) | littérature | non | |
| DF-11 | 1 | Critère final sur l'écart de Sharpe apparié entre marches consécutives, et non sur le Sharpe seul | Un Sharpe significatif ne prouve pas qu'un bloc l'a amélioré ; le bootstrap apparié respecte la dépendance entre les deux stratégies | logique de l'ablation | non | |
| DF-12 | 1 | Signal planté sur `macd`, à 1, 2 et 5 % de R², avec 10 tirages ; bruit réaliste (vraie cible mélangée dans le temps) | Variable présente dans les deux ensembles de variables, choisie a priori ; le bruit réel garde les queues épaisses des rendements | conception du contrôle | non | |
| DF-13 | 1 | 8 nouvelles stratégies prévues et inscrites avant d'être calculées ; N final = 121 | Le Deflated Sharpe doit compter tous les essais, y compris les nouveaux (Bailey et López de Prado, 2014) | littérature | non | |
| DF-14 | 3 | Répétition générale : sélection sur la 1re moitié de la validation, évaluation sur la 2e moitié (amendement A3) | Un modèle choisi ou entraîné sur des semaines ne peut pas être évalué sur ces mêmes semaines ; la répétition reproduit la procédure du test final | logique de la validation | non | |
| DF-15 | 3 | Réappliquer toutes les règles de choix (MIXT, CV de λ, forêt, volatilité, combinaison, grilles des réseaux et du classifieur) sur la 1re moitié seulement | Des choix faits sur toute la validation rendraient la 2e moitié optimiste ; appliquées à toute la validation, ces règles doivent retrouver les choix fixés, ce qui vérifie le code | logique de la validation | non | |
| DF-16 | 3 | Un seul module de calcul pour la phase 3 et pour le script final, avec les périodes en paramètre | Le code qui sera lancé sur le test est exécuté et vérifié avant le gel ; aucun écart possible entre répétition et test | reproductibilité | non | |
| DF-17 | 3 | Forêt réglée : moyenne des prévisions de 10 graines pour H1 et pour la Moyenne ; dispersion entre graines rapportée | Même traitement que le réseau ; le résultat ne dépend pas d'une graine choisie (Bouthillier et al., 2021) | littérature | non | |
| DF-18 | 3 | Ridge d'Ulrich réglée par *forward-chaining* (5 plis, tampon de 26 semaines) ; la version `RidgeCV` est aussi rapportée | `RidgeCV` mélange les semaines ; des plis chronologiques respectent l'ordre du temps (Bergmeir et Benítez, 2012) | littérature | non | |
| DF-19 | 3 | Ablation des réseaux en plan complet de 12 cellules (10 graines) : 2³ pour la MSE, 2² pour le classement en réseau partagé | Seul un plan complet sépare l'effet de chaque choix et leurs interactions ; Ulrich n'avait que 9 cellules. La perte de classement n'a pas de sens pour une seule devise (aucun gradient), d'où 12 cellules et non 16 | conception de l'ablation | non | |
| DF-20 | 3 | Filtre non circulaire : seuil par côté, proportion de jambes gardées égale à celle du méta-classifieur sur la période de sélection | Cohérent avec le placebo et l'AUC, calculés par côté ; isole la qualité du classement | conception de la comparaison | non | |
| DF-21 | 3 | Diagrammes de fiabilité en 5 groupes de taille égale, intervalles de Wilson ; chaque filtre jugé sur l'évènement qu'il prévoit | Environ 170 jambes par côté : 10 intervalles fixes laisseraient la plupart des groupes vides | taille des échantillons | non | |
| DF-22 | 3 | Réseau de H1 = meilleure famille à perte MSE (amendement A4) ; la chaîne réseau garde la meilleure des 4 familles | Un score de classement n’a pas d’échelle : H1 (R²_OS de r̂ = ẑ × vol) n’est défini que pour la MSE ; même choix (MLP-MSE) sur toute la validation | cohérence de la statistique | non | |
