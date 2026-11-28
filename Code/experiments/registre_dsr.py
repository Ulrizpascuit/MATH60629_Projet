"""Sharpe de test des 113 essais déjà calculés du registre (E8), pour le Deflated Sharpe final
(pré-enregistrement, section 7).

Les fichiers sources contiennent des Sharpe de test : ils ne sont lus qu'en mode déverrouillé (script
final). En mode verrouillé, seules les colonnes d'identification sont lues, comme dans e8_registre.py,
pour vérifier que chaque essai du registre est retrouvé dans son fichier.

Unités : `essais_pour_dsr.csv` (E4) donne des Sharpe hebdomadaires ; les fichiers d'Ulrich donnent des
Sharpe annualisés (moyenne / écart-type × √52, Code/nn_analysis.py), divisés ici par √52."""
import numpy as np
import pandas as pd

import protection as pr
from common import EXP, ROOT

NN = ROOT / "outputs" / "nn"
REGISTRE = EXP / "E8_registre" / "registre_essais.csv"


def _lire(chemin, ids, valeurs, test=True):
    cols = ids + (["Period"] if test else []) + (valeurs if pr.deverrouille() else [])
    d = pd.read_csv(chemin, usecols=cols, dtype={c: str for c in ids})
    return d[d["Period"] == "test"] if test else d


def essais(avec_valeurs=False):
    """(étude, variante, Sharpe hebdomadaire ou NaN) de chaque essai calculé, construits comme dans
    e8_registre.py. avec_valeurs=True exige le déverrouillage du test."""
    if avec_valeurs:
        pr.exiger_deverrouillage("les Sharpe de test du registre")
    a = 52 ** 0.5
    v = (lambda r, c, k=1.0: float(r[c]) / k) if avec_valeurs else (lambda r, c, k=1.0: np.nan)
    rows = []
    d = pd.read_csv(EXP / "E4_ablation" / "essais_pour_dsr.csv",
                    usecols=["Essai"] + (["Sharpe_hebdo"] if avec_valeurs else []))
    for _, r in d.iterrows():
        etude, variante = r.Essai.split(" : ", 1)
        rows.append((etude, variante, v(r, "Sharpe_hebdo")))
    for _, r in _lire(NN / "results.csv", ["Model"], ["Sharpe"]).iterrows():
        rows.append(("U1 réseaux", r.Model, v(r, "Sharpe", a)))
    for _, r in _lire(NN / "ablation.csv", ["Variant"], ["Sharpe"]).iterrows():
        rows.append(("U1 ablation", r.Variant, v(r, "Sharpe", a)))
    for _, r in _lire(NN / "cls_results.csv", ["k", "Model"], ["Sharpe", "Sharpe_diff"]).iterrows():
        if r.Model == "garch":
            continue
        rows.append(("U2 grands mouvements", f"{r.Model}, k = {r.k}", v(r, "Sharpe", a)))
        rows.append(("U2 grands mouvements", f"{r.Model}, k = {r.k}, score P(hausse) − P(baisse)",
                     v(r, "Sharpe_diff", a)))
    for _, r in _lire(NN / "cls_abstention.csv", ["Coverage"], ["Sharpe"]).iterrows():
        rows.append(("U2 abstention", f"couverture {r.Coverage} (modèle et k choisis sur la validation)",
                     v(r, "Sharpe", a)))
    regles = {"dir": "direction conditionnelle", "int": "intensité p × q", "exp": "rendement espéré"}
    for _, r in _lire(NN / "cond_results.csv", ["Model", "k", "Features"],
                      [f"Sharpe_{c}" for c in regles]).iterrows():
        for code, nom in regles.items():
            rows.append(("U3 réseau factorisé", f"{r.Model}, k = {r.k}, variables {r.Features}, règle {nom}",
                         v(r, f"Sharpe_{code}", a)))
    m = pd.read_csv(NN / "meta_on_nn.csv", usecols=[0] + ([1] if avec_valeurs else []))
    for _, r in m.iterrows():
        rows.append(("U1 méta-classifieur", f"méta-classifieur d'origine sur {r.iloc[0]}",
                     float(r.iloc[1]) / a if avec_valeurs else np.nan))
    return pd.DataFrame(rows, columns=["étude", "variante", "Sharpe_hebdo"])


def apparier(avec_valeurs=False):
    """Essais calculés du registre, appariés à leur fichier. Vérifie que les 118 lignes calculées du
    registre sont retrouvées une et une seule fois, et que 113 sont comptées dans N."""
    reg = pd.read_csv(REGISTRE)
    reg = reg[reg.statut == "calculée"]
    e = essais(avec_valeurs)
    assert not e.duplicated(["étude", "variante"]).any()
    m = reg.merge(e, on=["étude", "variante"], how="left", validate="one_to_one", indicator=True)
    manquants = m[m._merge != "both"]
    assert manquants.empty, manquants[["id", "étude", "variante"]].to_string()
    assert len(m) == len(e) == 118, (len(m), len(e))
    comptes = m[m["compté_dans_N"] == "oui"]
    assert len(comptes) == 113
    return comptes


def sharpes_registre():
    """Sharpe hebdomadaires de test des 113 essais comptés (script final seulement)."""
    s = apparier(avec_valeurs=True)["Sharpe_hebdo"]
    assert s.notna().all()
    return s.tolist()
