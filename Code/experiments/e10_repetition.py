"""Phase 3 — Répétition générale du protocole sur la validation (pré-enregistrement, amendement A3).

Sélection sur les lignes 529-705, évaluation sur 706-882, avec exactement le code que lancera le script
final (pipeline_final.py et evaluation_finale.py). Aucune semaine de test n'est accessible.

Étapes :
  verification : le module reproduit les prévisions de l'ancien projet, et les règles de choix,
                 appliquées à toute la validation, retrouvent les choix fixés (section 2) ;
  repetition   : prévisions, choix sur la 1re moitié, évaluation sur la 2e moitié.
Option --essai : petite période, grilles et graines réduites, pour tester tout le code en quelques
minutes (résultats jetables, dans un cache à part).

Usage : .venv/bin/python Code/experiments/e10_repetition.py [verification] [repetition] [--essai]
Sorties : experiments/E10_repetition/"""
import json
import sys
import time

import numpy as np
import pandas as pd

import evaluation_finale as ev
import pipeline_final as pf
import protection as pr
from common import EXP, INK2, PAIRS, SERIES, out_dir, plt, save_fig, write_environment
from Function.functions_model import regression_metrics

DEST = out_dir("E10_repetition")


def mode_essai():
    """Réduit tout pour tester le code (les résultats ne servent à rien d'autre)."""
    pf.CACHE = EXP / "E10_pipeline" / "cache_essai"
    pf.N_ARBRES = 20
    pf.GRAINES[:] = [0, 1]
    pf.GRAINES_GRILLE[:] = [0]
    g, cg = pf.grille_reseaux(), pf.grille_classifieur()
    pf.grille_reseaux = lambda: [c for i, c in enumerate(g) if i % 14 == 0]
    pf.grille_classifieur = lambda: [c for i, c in enumerate(cg) if i % 6 == 0]
    pf.GRILLE_FORET = [(25, 3), (100, 5)]
    ev.B_PERM, ev.B_PLACEBO, ev.N_HASARD = 20, 200, 50
    return pf.Periodes(529, 580, 631)


## ---- vérification ----
def verification():
    """Le module reproduit l'ancien projet, et ses règles retrouvent les choix de la section 2."""
    P = pf.Periodes(529, 883, 883)        # sélection = toute la validation (rien n'est évalué)
    d = pf.donnees(pf.REPETITION)
    R = pf.REPETITION
    ref = pr.reference()
    y = d["y"][R.lignes]
    cl = pf.prev_classiques(R, d)
    out = {}
    # 1. prévisions des 8 méthodes = référence E0 (même code, même machine)
    ecarts = {m: float(max(np.abs(cl[m][:, j] - np.asarray(ref["validation_models"][m][p]["predictions"])).max()
                           for j, p in enumerate(PAIRS))) for m in pf.ORIGINE}
    out["ecart_max_classiques_vs_E0"] = ecarts
    # 2. MIXT
    mixt = pf.regle_mixt(y, cl)
    attendu = dict(zip(ref["mixt_selection"].Currency, ref["mixt_selection"].Selected_Model))
    out["mixt"] = {"module": mixt, "ancien_projet": attendu, "identique": mixt == attendu}
    # 3. GARCH = référence E0
    vol = pf.prev_volatilite(R, d)
    g0 = np.column_stack([np.asarray(ref["validation_garch_models"][p]["predictions"]) for p in PAIRS])
    out["ecart_max_garch_vs_E0"] = float(np.abs(vol["GARCH"] - g0).max())
    # 4. schéma de CV de λ (étape 1.2) sur toute la validation
    lt = pf.prev_lambda_temporel(R, d)
    cv12 = pr.cache_experience("E1_2_cv_lambda/models/predictions.pkl")["predictions"]
    out["ecart_max_lambda_vs_E1_2"] = float(max(
        np.abs(lt[(m, s)][:, j] - cv12[(p, m, s, "validation")][0]).max()
        for j, p in enumerate(PAIRS) for m in pf.PENALIZED for s in ("blocs", "forward")))
    penal = {"aleatoire": {m: cl[m] for m in pf.PENALIZED},
             **{s: {m: lt[(m, s)] for m in pf.PENALIZED} for s in ("blocs", "forward")}}
    r2s = {s: float(np.mean([pf.r2_moyen(y, penal[s][m]) for m in pf.PENALIZED])) for s in pf.SCHEMAS}
    choix12 = json.loads((EXP / "E1_2_cv_lambda" / "choix.json").read_text())["schema_retenu"]
    out["schema_cv"] = {"module": pf.regle_schema(r2s), "etape_1_2": choix12,
                        "identique": pf.regle_schema(r2s) == choix12}
    # 5. forêt (étape 1.3) : même code sur la 1re moitié, et règle sur toute la validation
    rf = pr.cache_experience("E1_3_rf_tuning/models/predictions.pkl")
    fg = pf.prev_foret_grille(pf.REPETITION, d)
    n_sel = pf.REPETITION.debut_eval - pf.REPETITION.debut_sel
    out["ecart_max_foret_grille_vs_E1_3"] = float(max(
        np.abs(fg[cfg][:, j] - np.asarray(rf["validation"][(p, *cfg)])[:n_sel]).max()
        for j, p in enumerate(PAIRS) for cfg in pf.GRILLE_FORET))
    r2f = {cfg: pf.r2_moyen(y, np.column_stack([rf["validation"][(p, *cfg)] for p in PAIRS]))
           for cfg in pf.GRILLE_FORET}
    out["foret"] = {"module": list(pf.regle_foret(r2f)), "etape_1_3": list(rf["choix"]),
                    "identique": tuple(pf.regle_foret(r2f)) == tuple(rf["choix"])}
    # 6. volatilité (étape 2)
    q = {m: float(np.mean([pf.qlike(d["cible_vol"][:, j], vol[m][:, j]).mean() for j in range(5)]))
         for m in pf.VOL_MODELS}
    choix2 = json.loads((EXP / "E2_volatilite" / "choix.json").read_text())["modele_volatilite_retenu"]
    out["volatilite"] = {"module": pf.regle_volatilite(q), "etape_2": choix2,
                         "identique": pf.regle_volatilite(q) == choix2}
    # 7. combinaison (étape 4), avec la forêt de l'étape 1.3 (graine 123), comme à l'origine
    membres = {m: cl[m] for m in ["Linear", "Stepwise", "PCA"]}
    membres.update({m: penal[choix12][m] for m in pf.PENALIZED})
    membres["Random_Forest"] = np.column_stack([rf["validation"][(p, *rf["choix"])] for p in PAIRS])
    gagnant, r2c = pf.regle_combinaison(y, membres, cl["Naive"])
    choix4 = json.loads((EXP / "E4_ablation" / "choix.json").read_text())["prevision_mise_a_jour"]
    out["combinaison"] = {"module": gagnant, "etape_4": choix4, "identique": gagnant == choix4,
                          "r2": r2c}
    # 8. réseaux et classifieur d'Ulrich (ses résultats de validation)
    tune = pr.cache_ulrich("tune")
    best = pf.regle_reseaux(tune["results"])
    final = pr.cache_ulrich("final")
    out["reseaux_config"] = {"identique": all(best[f] == final[f]["cfg"] for f in best)}
    ens = {f: np.mean([final[f]["val"][s] for s in final[f]["val"]], 0) for f in final}
    ic = {f: float(np.nanmean(pf.weekly_ic(ens[f], d["y"][529:883]))) for f in ens}
    out["reseau_principal"] = {"module": pf.regle_reseau_principal(ic), "section_2": "mlp_mse",
                               "identique": pf.regle_reseau_principal(ic) == "mlp_mse", "ic": ic}
    ic_mse = {f: v for f, v in ic.items() if f.endswith("_mse")}
    out["reseau_h1"] = {"module": pf.regle_reseau_principal(ic_mse), "amendement_A4": "mlp_mse",
                        "identique": pf.regle_reseau_principal(ic_mse) == "mlp_mse"}
    ctune, cfin = pr.cache_ulrich("cls_tune"), pr.cache_ulrich("cls_final")
    cbest = pf.regle_classifieur(ctune["results"])
    out["classifieur_config"] = {"identique": all(cbest[k] == cfin[k]["cfg"] for k in cbest)}
    logits = {k: cfin[k]["val"] for k in cfin}
    gains = pf.gains_direction(logits, d["pn"]["z"], P)
    out["filtre"] = {"module": pf.regle_filtre(gains), "section_2": "ens_k1.0",
                     "identique": pf.regle_filtre(gains) == "ens_k1.0",
                     "gain": {k: float(v) for k, v in gains.items()}}
    (DEST / "verification.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=str),
                                            encoding="utf-8")
    print(json.dumps({k: (v.get("identique") if isinstance(v, dict) and "identique" in v else v)
                      for k, v in out.items()}, indent=1, ensure_ascii=False, default=str))
    return out


## ---- figures ----
def fig_fiabilite(fiab, dest):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.4), sharey=True)
    for ax, side in zip(axes, ("Long", "Short")):
        ax.plot([0, 1], [0, 1], color=INK2, lw=0.8, ls="--")
        for c, nom in zip(SERIES, ("Meta-classifieur", "Ulrich")):
            g = fiab[(fiab.Filtre == nom) & (fiab.Cote == side)]
            ax.errorbar(g.prob_moyenne, g.frequence, yerr=[g.frequence - g.IC95_bas, g.IC95_haut - g.frequence],
                        fmt="o-", color=c, ms=4, lw=1.2, capsize=2,
                        label=f"{nom} (Brier {g.Brier.iloc[0]:.3f})")
        ax.set_title("Achats" if side == "Long" else "Ventes")
        ax.set_xlabel("Probabilité prévue (5 groupes égaux)")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.legend(frameon=False, loc="upper left")
    axes[0].set_ylabel("Fréquence observée (IC de Wilson à 95 %)")
    save_fig(fig, dest, "fig_fiabilite")


def fig_escalier(marches, perf, dest):
    ordre = ["naif | sans | sans", "MIXT | sans | sans", "MIXT | GARCH | sans", "MIXT | GARCH | meta"]
    p = perf.set_index("Combinaison").loc[ordre]
    fig, ax = plt.subplots(figsize=(6, 3.2))
    x = np.arange(len(ordre))
    ax.errorbar(x, p.Sharpe, yerr=[p.Sharpe - p.IC95_bas, p.IC95_haut - p.Sharpe], fmt="o-",
                color=SERIES[0], capsize=3)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xticks(x, ["S0 naïf", "S1 + MIXT", "S2 + GARCH", "S3 + méta"])
    ax.set_ylabel("Sharpe annualisé (IC à 95 %)")
    save_fig(fig, dest, "fig_escalier")


def fig_grilles(scores, dest):
    fig, axes = plt.subplots(1, 3, figsize=(9, 3.2))
    g = pd.DataFrame(scores["grille_reseaux"])
    fams = [f"{a}_{l}" for a, l in pf.FAMILIES]
    axes[0].boxplot([g[(g.arch + "_" + g.loss) == f].ic for f in fams], tick_labels=fams)
    axes[0].set_title("Réseaux : IC de sélection")
    c = pd.DataFrame(scores["grille_classifieur"])
    keys = [(a, k) for a in ("mlp", "gru") for k in (0.5, 1.0)]
    axes[1].boxplot([c[(c.arch == a) & (c.k == k)].skill for a, k in keys],
                    tick_labels=[f"{a} k={k}" for a, k in keys])
    axes[1].set_title("Classifieur : gain de log-loss")
    axes[2].boxplot([list(scores["r2_foret"].values()), list(scores["r2_schema"].values())],
                    tick_labels=["Forêt (12)", "CV de λ (3)"])
    axes[2].set_title("R² moyen de sélection")
    for ax in axes:
        ax.tick_params(axis="x", rotation=30)
    save_fig(fig, dest, "fig_grilles")


## ---- répétition ----
def repetition(P, dest):
    t0 = time.time()
    R = pf.tout_calculer(P)
    out = ev.evaluer(R)
    for k, v in out.items():
        if isinstance(v, pd.DataFrame):
            v.to_csv(dest / f"{k}.csv", index=False)
    choix = {k: v for k, v in R["choix"].items()}
    choix["foret"] = list(choix["foret"])
    (dest / "choix.json").write_text(json.dumps(choix, indent=1, ensure_ascii=False, default=str),
                                     encoding="utf-8")
    sc_sel = {k: v for k, v in R["scores_sel"].items() if not k.startswith("grille")}
    (dest / "scores_selection.json").write_text(json.dumps(sc_sel, indent=1, ensure_ascii=False,
                                                           default=str), encoding="utf-8")
    pd.DataFrame(R["scores_sel"]["grille_reseaux"]).to_csv(dest / "grille_reseaux.csv", index=False)
    pd.DataFrame(R["scores_sel"]["grille_classifieur"]).to_csv(dest / "grille_classifieur.csv", index=False)
    resume = {"periodes": P.nom, "h2": out["h2"], "s3": out["s3"],
              "garch_reestimations_echouees": R["vol"]["GARCH_echecs"], "secondes": round(time.time() - t0)}
    (dest / "resume.json").write_text(json.dumps(resume, indent=1, ensure_ascii=False, default=float),
                                      encoding="utf-8")
    fig_fiabilite(out["fiabilite"], dest)
    fig_escalier(out["escalier"], out["ablation"], dest)
    fig_grilles(R["scores_sel"], dest)
    return R, out


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    essai = "--essai" in sys.argv
    if essai:
        P = mode_essai()
        dest = out_dir("E10_repetition/essai")
        repetition(P, dest)
        print("Essai terminé :", dest)
    else:
        if "verification" in args or not args:
            verification()
        if "repetition" in args or not args:
            repetition(pf.REPETITION, DEST)
        write_environment(DEST, etapes=args or ["verification", "repetition"])
