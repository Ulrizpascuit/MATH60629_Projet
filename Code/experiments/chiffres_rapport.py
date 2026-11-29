"""Phase 6.2 — Chiffres du rapport, générés à partir des CSV (aucun chiffre tapé à la main).

Écrit :
  rapport/chiffres.tex          : une macro LaTeX par chiffre cité dans le texte (ex. \\SharpeSTrois) ;
  rapport/tables/*.tex          : les tableaux de résultats du rapport ;
  rapport/chiffres_reproduction.tex : les chiffres de la reproduction (E13), à part : run_all.py
                                  régénère chiffres.tex pendant la reproduction, avant d'en écrire le
                                  résultat, qui ne peut donc pas y figurer sans circularité.
Le vérificateur (verifier_chiffres.py) contrôle ensuite que le texte n'en tape aucun à la main.

Sources : E12 (test final), E9 (contrôles), E10 et E11 (validation), E8 (registre) ; E13 (reproduction).
Usage : .venv/bin/python Code/experiments/chiffres_rapport.py"""
import json
import re

import numpy as np
import pandas as pd

from common import EXP, ROOT

RAPPORT = ROOT / "rapport"
E12, E9, E10, E11 = EXP / "E12_test_final", EXP / "E9_controles", EXP / "E10_repetition", EXP / "E11_robustesse"
E13 = EXP / "E13_reproduction"
MOINS = r"\ensuremath{-}"


## ---- format français ----
def fr(x, d=2, signe=False):
    """Nombre au format du rapport : virgule décimale, vrai signe moins, zéro négatif évité."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "--"
    s = f"{abs(x):.{d}f}"
    neg = x < 0 and float(s) != 0
    s = s.replace(".", "{,}")
    return (MOINS if neg else ("+" if signe and x > 0 and float(s.replace("{,}", ".")) != 0 else "")) + s


def pct(x, d=2, signe=False):
    return fr(100 * x, d, signe)


def pv(p):
    """Valeur p : 3 décimales, « < 0,001 » en dessous."""
    return r"\ensuremath{<}\,0{,}001" if p < 0.001 else fr(p, 3)


def ic(bas, haut, f=fr, d=2):
    return f"[{f(bas, d)}\\,; {f(haut, d)}]"


def oui_non(b):
    return "oui" if b else "non"


## ---- macros ----
M = {}


def m(nom, valeur):
    assert re.fullmatch(r"[A-Za-z]+", nom), nom
    assert nom not in M, f"macro en double : {nom}"
    M[nom] = valeur


FAM = {"MIXT": "Mixt", "Moyenne": "Moy", "Foret_reglee": "Foret", "Reseau_principal": "Reseau"}


def macros():
    r = json.loads((E12 / "resume.json").read_text())
    h1 = pd.read_csv(E12 / "h1.csv").set_index("Famille")
    h1ic = pd.read_csv(E12 / "h1_ic.csv").set_index("Famille")
    for f, n in FAM.items():
        m(f"RdeuxOS{n}", pct(h1.R2_OS[f]))
        m(f"RdeuxOS{n}IC", ic(h1.IC95_bas[f], h1.IC95_haut[f], pct))
        m(f"HunP{n}", pv(h1.p_unilateral[f]))
        m(f"HunHolm{n}", pv(h1.p_Holm[f]))
        m(f"ICmoyen{n}", fr(h1ic.IC_moyen[f], 3))
        m(f"ICp{n}", pv(h1ic.p_unilateral[f]))
        m(f"ICHolm{n}", pv(h1ic.p_Holm[f]))
    dev = pd.read_csv(E12 / "h1_devises.csv")
    jpy = dev[(dev.Famille == "MIXT") & (dev.Devise == "JPYUSD")].iloc[0]
    m("RdeuxMixtJPY", pct(jpy.R2_OS))
    bh = pd.read_csv(E12 / "secondaires_BH.csv")
    m("BHMixtJPY", pv(bh[(bh.Analyse == "H1 par devise") & (bh.Element == "MIXT JPYUSD")].p_BH.iloc[0]))
    m("NbSecondaires", str(len(bh)))
    m("NbSecondairesBH", str(int((bh.p_BH < 0.05).sum())))

    h2 = r["h2"]
    m("QlikeHAR", fr(h2["QLIKE_HAR"], 3))
    m("QlikeGARCH", fr(h2["QLIKE_GARCH"], 3))
    m("HdeuxP", pv(h2["p_unilateral"]))
    h2d = pd.read_csv(E12 / "h2_devises.csv").set_index("Devise")
    m("QlikeJPYHAR", fr(h2d.QLIKE_HAR["JPYUSD"], 3))
    m("QlikeJPYGARCH", fr(h2d.QLIKE_GARCH["JPYUSD"], 3))

    h3 = pd.read_csv(E12 / "h3.csv").set_index("Cote")
    fnc = pd.read_csv(E12 / "filtre_non_circulaire.csv").set_index("Cote")
    for c, n in (("Long", "Achat"), ("Short", "Vente")):
        m(f"AUC{n}", fr(h3.AUC[c], 3))
        m(f"AUCp{n}", pv(h3.p_permutation[c]))
        m(f"AUCHolm{n}", pv(h3.p_Holm[c]))
        m(f"AUCUlrich{n}", fr(fnc.AUC_ulrich[c], 3))
        m(f"EcartAUC{n}", fr(fnc.Ecart_AUC[c], 3, signe=True))
        m(f"EcartAUC{n}IC", ic(fnc.IC95_bas[c], fnc.IC95_haut[c], fr, 3))
        m(f"EcartAUCp{n}", pv(fnc.p[c]))
        m(f"PartMeta{n}", pct(fnc.Part_gardee_meta[c], 0))
        m(f"PartUlrich{n}", pct(fnc.Part_gardee_ulrich[c], 0))
    fia = pd.read_csv(E12 / "fiabilite.csv")
    m("BrierMeta", fr(fia[fia.Filtre == "Meta-classifieur"].Brier.mean(), 3))
    filt = pd.read_csv(E12 / "filtres.csv").set_index("Filtre")
    m("SharpeUlrich", fr(filt.Sharpe["Ulrich (ens_k1.0)"]))
    m("PlaceboUlrich", pv(filt.Placebo_p["Ulrich (ens_k1.0)"]))
    m("EcartSharpeFiltres", fr(filt.Ecart_Sharpe_meta_moins_ulrich.iloc[0], signe=True))
    m("EcartSharpeFiltresIC", ic(filt.Ecart_IC95_bas.iloc[0], filt.Ecart_IC95_haut.iloc[0]))
    m("EcartSharpeFiltresP", pv(filt.Ecart_p.iloc[0]))

    h4 = pd.read_csv(E12 / "h4.csv")
    for i, n in enumerate(("MLP", "GRU")):
        m(f"EcartIC{n}", fr(h4.Ecart_IC[i], 3, signe=True))
        m(f"EcartICp{n}", pv(h4.p_bilateral[i]))
        m(f"EcartICHolm{n}", pv(h4.p_Holm[i]))
        m(f"Graines{n}", str(int(h4.Graines_meme_signe[i])))
    prec = pd.read_csv(E12 / "precision.csv").set_index("Modele")
    for mod, n in (("Reseau_mlp_mse", "MlpMse"), ("Reseau_mlp_rank", "MlpRang"), ("Reseau_gru_mse", "GruMse"),
                   ("Reseau_gru_rank", "GruRang"), ("Ridge_panel_forward", "RidgePanel")):
        m(f"IC{n}", fr(prec.IC_moyen[mod], 3))
    m("ICgrainesEtMlpMse", fr(prec.IC_graines_et["Reseau_mlp_mse"], 3))
    m("RdeuxRidgePanel", pct(prec.R2_OS["Ridge_panel_forward"]))
    m("RdeuxNaif", pct(prec.R2_OS["Naive"], 1))

    ab = pd.read_csv(E12 / "ablation.csv").set_index("Combinaison")
    s3 = r["s3"]
    m("SharpeSTrois", fr(s3["Sharpe"]))
    m("SharpeSTroisIC", ic(ab.IC95_bas["MIXT | GARCH | meta"], ab.IC95_haut["MIXT | GARCH | meta"]))
    m("DSRSTrois", fr(s3["DSR"]))
    m("SRzero", fr(s3["SR0_annualise"]))
    m("PlaceboSTrois", pv(s3["Placebo_p"]))
    m("SharpeSZero", fr(ab.Sharpe["naif | sans | sans"]))
    m("SemainesSTrois", pct(ab.Semaines_tradees["MIXT | GARCH | meta"], 0))
    eff = pd.read_csv(E12 / "effets.csv").set_index("Effet")
    for e, n in (("Prevision", "Prevision"), ("Volatilite", "Volatilite"), ("Filtre", "Filtre")):
        m(f"Effet{n}", fr(eff.Valeur[e], signe=True))
        m(f"Effet{n}IC", ic(eff.IC95_bas[e], eff.IC95_haut[e]))
        m(f"Effet{n}P", pv(eff.p[e]))
    esc = pd.read_csv(E12 / "escalier.csv")
    for i, n in enumerate(("Un", "Deux", "Trois")):
        m(f"Marche{n}", fr(esc.ecart[i], signe=True))
        m(f"Marche{n}IC", ic(esc.IC95_bas[i], esc.IC95_haut[i]))
        m(f"Marche{n}Holm", pv(esc.p_Holm[i]))
    st = pd.read_csv(E12 / "strategies.csv").set_index("Strategie")
    m("SharpeReseau", fr(st.Sharpe["Reseau | sans filtre"]))
    m("DSRReseau", fr(st.DSR_N121["Reseau | sans filtre"]))
    m("SharpeReseauMeta", fr(st.Sharpe["Reseau | meta"]))
    m("DSRReseauMeta", fr(st.DSR_N121["Reseau | meta"]))
    m("SharpeMAJ", fr(st.Sharpe["Mise a jour (Moyenne / HAR) | sans filtre"]))
    m("SharpeMAJMeta", fr(st.Sharpe["Mise a jour (Moyenne / HAR) | meta"]))
    reg = pd.read_csv(E12 / "regles.csv")
    m("SharpeReseauToujours", fr(reg[(reg.Modele == "Reseau_mlp_mse") & (reg.Regle == "toujours investie")]
                                 .Sharpe.iloc[0]))
    rob = r["deflated_sharpe_robustesse"]
    m("NVariantes", str(rob["N_avec_variantes"]))
    m("DSRSTroisVariantes", fr(rob["DSR_avec_variantes"]))
    mant, expo = f"{r['garch_vs_ancien_projet']['ecart_relatif_max']:.1e}".split("e")
    m("GarchEcartMax", r"\ensuremath{" + mant.replace(".", "{,}") + r"\times 10^{" + str(int(expo)) + "}}")

    c = pd.read_csv(E12 / "robustesse" / "courbe_specification.csv")
    val = lambda a, v, mes: c[(c.Analyse == a) & (c.Variante == v) & (c.Mesure == mes)].Valeur.iloc[0]
    m("SharpeSTroisTaux", fr(val("7. Taux decales", "taux decales", "Sharpe S3")))
    m("SharpeReseauTaux", fr(val("7. Taux decales", "taux decales", "Sharpe Reseau sans filtre")))
    dv = c[(c.Analyse == "1. Devise retiree") & (c.Mesure == "Sharpe S3")].Valeur
    m("SharpeSTroisDeviseMin", fr(dv.min()))
    m("SharpeSTroisDeviseMax", fr(dv.max()))
    m("SharpeSTroisMoitieUn", fr(val("3. Moities", "1re moitie", "Sharpe S3")))
    m("SharpeSTroisMoitieDeux", fr(val("3. Moities", "2e moitie", "Sharpe S3")))
    tau = c[(c.Analyse == "6. Seuil tau") & (c.Mesure == "Sharpe S3")].Valeur
    m("SharpeSTroisTauMin", fr(tau.min()))
    m("SharpeSTroisTauMax", fr(tau.max()))
    et = pd.read_csv(E12 / "robustesse" / "ecart_taux_decales.csv").set_index("Famille")
    for f, n in (("MIXT", "Mixt"), ("Moyenne", "Moy"), ("Foret_reglee", "Foret"), ("Reseau", "Reseau")):
        m(f"EcartTaux{n}", pct(et.Ecart[f]))
        m(f"EcartTaux{n}IC", ic(et.IC95_bas[f], et.IC95_haut[f], pct))
    et11 = pd.read_csv(E11 / "ecart_taux_decales.csv").set_index("Famille")
    m("EcartTauxForetValid", pct(et11.Ecart["Foret_reglee"]))
    m("EcartTauxForetValidIC", ic(et11.IC95_bas["Foret_reglee"], et11.IC95_haut["Foret_reglee"], pct))

    # contrôles (E9, validation)
    emd = json.loads((E9 / "effet_minimal_detectable.json").read_text())
    m("EMDSharpe", fr(emd["sharpe_annualise_minimal"]))
    m("EMDAUC", fr(emd["auc_minimale"], 3))
    m("EMDRdeux", pct(emd["r2_os_minimal_oracle"]))
    pu = pd.read_csv(E9 / "courbe_puissance.csv")
    cinq = pu[pu.force == 0.05].set_index("famille")
    m("PuissanceRdeuxMixt", str(int(round(10 * cinq.puissance["MIXT"]))))
    m("PuissanceICReseau", str(int(round(10 * cinq.puissance_IC["Reseau_MLP_MSE"]))))
    m("RdeuxPlanteMax", pct(cinq.R2_OS_moyen.max(), 1))
    zero = pu[pu.force == 0.0]
    m("FauxPositifsHun", str(int(round((10 * zero.puissance).sum()))))

    # répétition (E10, validation)
    r10 = json.loads((E10 / "resume.json").read_text())
    m("SharpeSTroisValid", fr(r10["s3"]["Sharpe"]))
    m("HdeuxPValid", pv(r10["h2"]["p_unilateral"]))

    # sélection sur toute la validation
    sel = json.loads((E12 / "scores_selection.json").read_text())
    m("ICvalidMlpMse", fr(sel["ic_reseaux"]["mlp_mse"], 4))
    m("ICvalidMlpRang", fr(sel["ic_reseaux"]["mlp_rank"], 4))
    m("QlikeValidHAR", fr(sel["qlike"]["HAR"], 3))
    m("QlikeValidGARCH", fr(sel["qlike"]["GARCH"], 3))


## ---- tableaux ----
def sci(x):
    """Notation scientifique à 2 chiffres significatifs : 8,6 × 10^{-8}."""
    mant, expo = f"{x:.1e}".split("e")
    return r"\ensuremath{" + mant.replace(".", "{,}") + r"\times 10^{" + str(int(expo)) + "}}"


def macros_reproduction():
    """Chiffres de la reproduction E13 (second passage), écrits dans un fichier à part."""
    r = json.loads((E13 / "resume.json").read_text())
    c = pd.read_csv(E13 / "comparaison.csv")
    identiques = c.statut.str.startswith("identique")
    # Les fichiers environment.json ne contiennent, hors durées, que des réglages : leur écart est une
    # durée d'exécution (journal, phase 6.1), pas un arrondi.
    arrondi = c[(c.statut == "écart numérique") & ~c.fichier.str.endswith("environment.json")]
    gel = c[c.clone == "gel"]
    R = {"ReprodFichiers": str(r["fichiers_compares"]),
         "ReprodIdentiques": str(int(identiques.sum())),
         "ReprodAutres": str(int((~identiques).sum())),
         "ReprodGel": str(len(gel)),
         "ReprodGelIdentiques": str(int(gel.statut.str.startswith("identique").sum())),
         # Les PDF « différents » ont été examinés un par un (journal, phase 6.1) : seules des
         # coordonnées diffèrent, à 10^-10 point près, du fait de l'arrondi du CSV qu'ils tracent.
         "ReprodArrondi": str(len(arrondi) + int((c.statut == "différent (PDF)").sum())),
         "ReprodEcartMax": sci(arrondi.ecart_max.max()),
         "ReprodNonRegeneres": str(int((c.statut == "non régénéré").sum()))}
    assert int(R["ReprodFichiers"]) == len(c)
    return R


def tableau(nom, entete, lignes, alignement, notes=None):
    corps = [r"\begin{tabular}{" + alignement + "}", r"\toprule", " & ".join(entete) + r" \\", r"\midrule"]
    for ligne in lignes:
        corps.append(r"\midrule" if ligne == "---" else " & ".join(ligne) + r" \\")
    corps += [r"\bottomrule", r"\end{tabular}"]
    (RAPPORT / "tables" / f"{nom}.tex").write_text("\n".join(corps) + "\n", encoding="utf-8")


def tableaux():
    (RAPPORT / "tables").mkdir(parents=True, exist_ok=True)
    r = json.loads((E12 / "resume.json").read_text())
    h1 = pd.read_csv(E12 / "h1.csv").set_index("Famille")
    h1ic = pd.read_csv(E12 / "h1_ic.csv").set_index("Famille")
    noms = {"MIXT": "MIXT", "Moyenne": "Moyenne des 7 modèles", "Foret_reglee": "Forêt réglée",
            "Reseau_principal": "Réseau MLP-MSE"}
    L = []
    for f, n in noms.items():
        L.append([f"H1 -- {n}", r"$R^2_{OS}$ = " + pct(h1.R2_OS[f]) + r"\,\% " + ic(h1.IC95_bas[f], h1.IC95_haut[f], pct),
                  pv(h1.p_unilateral[f]), pv(h1.p_Holm[f]), oui_non(h1.H1_soutenue[f])])
    for f, n in noms.items():
        L.append([f"H1 (IC, secondaire) -- {n}", "IC moyen = " + fr(h1ic.IC_moyen[f], 3),
                  pv(h1ic.p_unilateral[f]), pv(h1ic.p_Holm[f]), oui_non(h1ic.IC_positif[f])])
    L.append("---")
    h2 = r["h2"]
    L.append(["H2 -- HAR contre GARCH", "QLIKE " + fr(h2["QLIKE_HAR"], 3) + " contre " + fr(h2["QLIKE_GARCH"], 3),
              pv(h2["p_unilateral"]), "--", oui_non(h2["H2_soutenue"])])
    h3 = pd.read_csv(E12 / "h3.csv").set_index("Cote")
    for c, n in (("Long", "achat"), ("Short", "vente")):
        L.append([f"H3 -- méta-classifieur, {n}", "AUC = " + fr(h3.AUC[c], 3), pv(h3.p_permutation[c]),
                  pv(h3.p_Holm[c]), oui_non(h3.H3_soutenue[c])])
    h4 = pd.read_csv(E12 / "h4.csv")
    for i, n in enumerate(("MLP", "GRU")):
        L.append([f"H4 -- {n}, classement $-$ MSE", r"$\Delta$IC = " + fr(h4.Ecart_IC[i], 3, signe=True)
                  + f" ({int(h4.Graines_meme_signe[i])}/10 graines)", pv(h4.p_bilateral[i]), pv(h4.p_Holm[i]),
                  oui_non(h4.H4_soutenue[i])])
    s3 = r["s3"]
    ab = pd.read_csv(E12 / "ablation.csv").set_index("Combinaison")
    L.append("---")
    L.append(["S3 -- MIXT + GARCH + méta", "Sharpe " + fr(s3["Sharpe"]) + " "
              + ic(ab.IC95_bas["MIXT | GARCH | meta"], ab.IC95_haut["MIXT | GARCH | meta"])
              + r", DSR " + fr(s3["DSR"]), "placebo " + pv(s3["Placebo_p"]), "--", oui_non(s3["Critere_S3"])])
    tableau("hypotheses", ["Hypothèse", "Effet [IC à 95\\,\\%]", "$p$", "$p$ Holm", "Soutenue"], L, "llccc")

    # stratégies : ablation 2^3 et chaînes secondaires
    st = pd.read_csv(E12 / "strategies.csv").set_index("Strategie")
    noms_b = {"naif": "naïve", "MIXT": "MIXT", "sans": "--", "GARCH": "GARCH", "meta": "méta"}
    L = []
    for comb in ab.index:
        a, b, c = comb.split(" | ")
        L.append([noms_b[a], noms_b[b], noms_b[c], fr(ab.Sharpe[comb]), ic(ab.IC95_bas[comb], ab.IC95_haut[comb]),
                  fr(st.DSR_N121[comb]), pct(ab.Semaines_tradees[comb], 0)])
    L.append("---")
    autres = {"Reseau | sans filtre": ("réseau MLP-MSE", "--", "--"),
              "Reseau | meta": ("réseau MLP-MSE", "--", "méta"),
              "Filtre non circulaire (chaine principale)": ("MIXT", "GARCH", "non circulaire"),
              "Mise a jour (Moyenne / HAR) | sans filtre": ("Moyenne", "HAR", "--"),
              "Mise a jour (Moyenne / HAR) | meta": ("Moyenne", "HAR", "méta")}
    for k, (a, b, c) in autres.items():
        L.append([a, b, c, fr(st.Sharpe[k]), "--", fr(st.DSR_N121[k]), "--"])
    tableau("strategies", ["Prévision", "Volatilité", "Filtre", "Sharpe", "IC à 95\\,\\%", "DSR", "Sem. tradées (\\%)"],
            L, "lllcccc")

    # tableau commun de précision
    prec = pd.read_csv(E12 / "precision.csv")
    lab = {"Naive": "Naïf (rendement passé)", "Linear": "MCO", "Stepwise": "Pas-à-pas", "PCA": "ACP",
           "Lasso": "Lasso", "Ridge": "Ridge", "Elastic_Net": "Elastic net", "Random_Forest": "Forêt d'origine",
           "Foret_reglee": "Forêt réglée (10 graines)", "MIXT": "MIXT", "Moyenne": "Moyenne des 7",
           "Ridge_panel_RidgeCV": "Ridge panel (RidgeCV)", "Ridge_panel_forward": "Ridge panel (temporelle)",
           "Reseau_mlp_mse": "MLP, MSE", "Reseau_mlp_rank": "MLP, classement", "Reseau_gru_mse": "GRU, MSE",
           "Reseau_gru_rank": "GRU, classement"}
    L = []
    for row in prec.itertuples():
        r2 = "--" if np.isnan(row.R2_OS) else pct(row.R2_OS)
        r2ic = "--" if np.isnan(row.R2_OS) else ic(row.R2_OS_IC95_bas, row.R2_OS_IC95_haut, pct)
        test = {"Clark-West": "CW", "Diebold-Mariano HLN": "DM"}.get(row.Test, "--")
        L.append([lab[row.Modele], r2, r2ic, test, "--" if np.isnan(row.p_unilateral) else pv(row.p_unilateral),
                  fr(row.IC_moyen, 3), fr(row.IC_t_NW, 2)])
    tableau("precision", ["Modèle", "$R^2_{OS}$ (\\%)", "IC à 95\\,\\%", "Test", "$p$", "IC de rang", "$t$ NW"],
            L, "lcccccc")


def main():
    macros()
    tableaux()
    lignes = ["% Généré par Code/experiments/chiffres_rapport.py : ne pas modifier à la main."]
    lignes += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in M.items()]
    RAPPORT.mkdir(exist_ok=True)
    (RAPPORT / "chiffres.tex").write_text("\n".join(lignes) + "\n", encoding="utf-8")
    print(f"{len(M)} macros, 3 tableaux écrits dans {RAPPORT}")
    if (E13 / "resume.json").exists():
        R = macros_reproduction()
        lignes = ["% Généré par Code/experiments/chiffres_rapport.py à partir de experiments/E13_reproduction/ :",
                  "% ne pas modifier à la main."]
        lignes += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in R.items()]
        (RAPPORT / "chiffres_reproduction.tex").write_text("\n".join(lignes) + "\n", encoding="utf-8")
        print(f"{len(R)} macros de la reproduction écrites")


if __name__ == "__main__":
    main()
