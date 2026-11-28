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
