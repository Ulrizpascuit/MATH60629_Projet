"""Phase 0.5 : registre complet des essais du projet (stratégies dont le Sharpe de test a été calculé).

Il sert au compte N du Deflated Sharpe. Le script ne lit que les colonnes d'identification des
fichiers de résultats (noms de modèles, variantes, seuils) : aucune valeur de test n'est chargée.

Règles de compte :
  * une stratégie est un essai dès que son Sharpe de test a été calculé, quelle que soit sa règle de
    décision ;
  * un doublon exact (même stratégie, déjà comptée sous un autre nom) n'est pas recompté ;
  * les analyses de robustesse et les contrôles des phases 2 à 4 ne sont pas des stratégies candidates
    (règle fixée à la phase 1).

Usage : .venv/bin/python Code/experiments/e8_registre.py
Sortie : experiments/E8_registre/registre_essais.csv"""
import json

import pandas as pd

from common import EXP, ROOT, out_dir

DEST = out_dir("E8_registre")
NN = ROOT / "outputs" / "nn"
TOUS = {"conçue_avant_le_test": "oui", "test_déjà_vu": "oui"}


def ids_test(fichier, colonnes):
    """Identifiants des lignes de test, sans charger aucune valeur numérique de résultat."""
    d = pd.read_csv(NN / fichier, usecols=colonnes)
    return d[d["Period"] == "test"].drop(columns="Period").astype(str)


def essais_anis():
    noms = pd.read_csv(EXP / "E4_ablation" / "essais_pour_dsr.csv", usecols=["Essai"])["Essai"]
    rows = []
    for nom in noms:
        auteur = "Ancien projet" if nom.startswith("Ancien projet") else "Anis"
        rows.append({"auteur": auteur, "étude": nom.split(" : ")[0], "variante": nom.split(" : ", 1)[1],
                     "règle_de_décision": "règle d'origine (rien si tout est négatif)"
                     if "corrigee" not in nom else "règle corrigée (rien si tout est de même signe)",
                     "fichier": "experiments/E4_ablation/essais_pour_dsr.csv"})
    return rows


def essais_ulrich():
    rows = []
    inv = "toujours investie : achat du meilleur score, vente du pire"

    def add(etude, variante, regle, fichier, doublon=""):
        rows.append({"auteur": "Ulrich", "étude": etude, "variante": variante, "règle_de_décision": regle,
                     "fichier": f"outputs/nn/{fichier}", "doublon_de": doublon})

    for m in ids_test("results.csv", ["Period", "Model"])["Model"]:
        add("U1 réseaux", m, inv, "results.csv")
    principaux = {"mlp_mse", "mlp_rank", "gru_mse", "gru_rank", "ridge"}
    for v in ids_test("ablation.csv", ["Period", "Variant"])["Variant"]:
        modele, variante = v.split("|")
        doublon = f"U1 réseaux / {modele}" if variante == "33 features, panel" and modele in principaux else ""
        add("U1 ablation", v, inv, "ablation.csv", doublon)
    cls = ids_test("cls_results.csv", ["k", "Period", "Model"])
    for _, r in cls.iterrows():
        if r.Model == "garch":  # amplitude seulement : aucune stratégie
            continue
        add("U2 grands mouvements", f"{r.Model}, k = {r.k}",
            "achat de argmax P(forte hausse), vente de argmax P(forte baisse)", "cls_results.csv")
        add("U2 grands mouvements", f"{r.Model}, k = {r.k}, score P(hausse) − P(baisse)", inv,
            "cls_results.csv")
    for c in ids_test("cls_abstention.csv", ["Coverage", "Period"])["Coverage"]:
        add("U2 abstention", f"couverture {c} (modèle et k choisis sur la validation)",
            "abstention sous les seuils de validation", "cls_abstention.csv")
    regles = {"dir": "direction conditionnelle", "int": "intensité p × q", "exp": "rendement espéré"}
    for _, r in ids_test("cond_results.csv", ["Model", "k", "Features", "Period"]).iterrows():
        for code, nom in regles.items():
            add("U3 réseau factorisé", f"{r.Model}, k = {r.k}, variables {r.Features}, règle {nom}",
                f"règle « {nom} »", "cond_results.csv")
    for m in pd.read_csv(NN / "meta_on_nn.csv", usecols=[0]).iloc[:, 0]:
        add("U1 méta-classifieur", f"méta-classifieur d'origine sur {m}", "filtre du méta-classifieur",
            "meta_on_nn.csv")
    return rows


def essais_prevus():
    """Nouvelles stratégies du pré-enregistrement (docs/PREENREGISTREMENT.md, section 7), inscrites
    avant d'être calculées. Jamais évaluées sur le test : elles sont aveugles."""
    orig = "règle d'origine (rien si tout est négatif)"
    rows = [{"auteur": "Projet final", "étude": "P5 ablation factorielle", "variante": v, "règle_de_décision": orig}
            for v in ["naïf, sans volatilité, sans filtre", "naïf, GARCH, sans filtre",
                      "naïf, sans volatilité, filtre", "naïf, GARCH, filtre", "MIXT, sans volatilité, filtre"]]
    rows += [{"auteur": "Projet final", "étude": "P5 chaîne réseau", "variante": v, "règle_de_décision": orig}
             for v in ["MLP-MSE, sans filtre", "MLP-MSE, filtre du méta-classifieur"]]
    rows += [{"auteur": "Projet final", "étude": "P5 filtre non circulaire",
              "variante": "ensemble MLP+GRU (k = 1) sur les jambes MIXT + GARCH, même taux de jambes gardées",
              "règle_de_décision": "filtre à seuil fixé sur la validation"}]
    for r in rows:
        r.update(fichier="(phase 5)", conçue_avant_le_test="oui", test_déjà_vu="non", statut="prévue (phase 5)")
    return rows


def main():
    calcules = pd.DataFrame(essais_anis() + essais_ulrich())
    calcules["doublon_de"] = calcules.get("doublon_de", "").fillna("")
    for k, v in TOUS.items():
        calcules[k] = v
    calcules["statut"] = "calculée"
    reg = pd.concat([calcules, pd.DataFrame(essais_prevus())], ignore_index=True)
    reg["doublon_de"] = reg["doublon_de"].fillna("")
    reg["compté_dans_N"] = (reg["doublon_de"] == "").map({True: "oui", False: "non (doublon)"})
    reg.insert(0, "id", [f"T{i:03d}" for i in range(1, len(reg) + 1)])
    reg.to_csv(DEST / "registre_essais.csv", index=False)
    compte = reg[reg.compté_dans_N == "oui"]
    resume = compte.groupby(["statut", "auteur", "étude"]).size().rename("essais").reset_index()
    n_actuel = int((compte.statut == "calculée").sum())
    n_final = len(compte)
    (DEST / "resume.json").write_text(json.dumps(
        {"N_actuel": n_actuel, "N_final": n_final, "lignes": len(reg)}, ensure_ascii=False))
    print(resume.to_string(index=False))
    print(f"N actuel = {n_actuel} ; N final prévu = {n_final} (lignes du registre : {len(reg)}, "
          f"dont {len(reg) - n_final} doublons)")


if __name__ == "__main__":
    main()
