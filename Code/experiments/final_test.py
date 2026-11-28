"""Phase 5 — Évaluation finale sur le test, lancée UNE SEULE FOIS (pré-enregistrement, section 9).

Choix sur toute la validation (lignes 529 à 882), évaluation sur le test (lignes 883 à 1142), avec le
même module que la répétition (pipeline_final, evaluation_finale, robustesse). Produit :
  1. le tableau commun de précision et les tests de H1, avec le test secondaire sur l'IC (A5) ;
  2. le test de H2 ;
  3. les AUC et les tests de H3, la comparaison au filtre non circulaire et la fiabilité ;
  4. les tests de H4 ;
  5. l'ablation factorielle, l'escalier, le placebo, le Deflated Sharpe (N = 121, dispersion des Sharpe
     de test du registre, section 7) et le rang parmi 1 000 stratégies au hasard ;
  6. la courbe de spécification (section 8, A6), l'écart apparié des taux décalés (A7) et le Deflated
     Sharpe avec les variantes ;
  7. l'écart entre le GARCH en un seul passage et celui de l'ancien projet au test (A5, point 3).

Garde-fous du lancement réel :
  * le test n'est lu que si ce fichier s'appelle final_test.py ET si MATH60629_DEVERROUILLER_TEST vaut
    « phase-5-script-final » (protection.py) ;
  * aucun fichier suivi par git ne doit être modifié : le code lancé est celui du commit de gel, dont
    l'empreinte est écrite dans les résultats ;
  * le dossier de résultats ne doit pas exister : un second lancement est refusé ;
  * les choix faits sur toute la validation doivent être exactement ceux de la section 2 du
    pré-enregistrement (et de A4) ; sinon, arrêt avant toute évaluation.

Usage :
  vérification, sans le test : .venv/bin/python Code/experiments/final_test.py --verification
  choix à sec, sans le test   : .venv/bin/python Code/experiments/final_test.py --choix-a-sec
  lancement réel (une fois)   : MATH60629_DEVERROUILLER_TEST=phase-5-script-final \\
                                .venv/bin/python Code/experiments/final_test.py \\
                                2>&1 | tee experiments/logs/e12_test_final.log"""
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import evaluation_finale as ev
import pipeline_final as pf
import protection as pr
import registre_dsr as rd
from common import EXP, PAIRS, write_environment
from e10_repetition import fig_escalier, fig_fiabilite, fig_grilles
from e11_robustesse import lancer as lancer_robustesse

DEST = EXP / "E12_test_final"
E10, E11 = EXP / "E10_repetition", EXP / "E11_robustesse"


## ---- garde-fous ----
def choix_attendus():
    """Choix de la section 2 (et de A4), établis sur toute la validation avant le gel."""
    verif = json.loads((E10 / "verification.json").read_text(encoding="utf-8"))
    final, cfin = pr.cache_ulrich("final"), pr.cache_ulrich("cls_final")
    return {"mixt": verif["mixt"]["ancien_projet"], "schema_cv": "aleatoire", "foret": (25, 3),
            "combinaison": "Moyenne", "volatilite": "HAR",
            "reseaux_config": {f: final[f]["cfg"] for f in final},
            "reseau_principal": "mlp_mse", "reseau_h1": "mlp_mse",
            "classifieur_config": {k: cfin[k]["cfg"] for k in cfin}, "filtre": "ens_k1.0"}


def verifier_choix(choix, attendus):
    ecarts = {k: (choix[k], v) for k, v in attendus.items()
              if (tuple(choix[k]) if k == "foret" else choix[k]) != v}
    if ecarts:
        raise RuntimeError(f"Choix différents de la section 2, arrêt avant l'évaluation : {ecarts}")


def etat_git():
    """Empreinte du commit ; refuse si un fichier suivi est modifié."""
    racine = pr.ROOT
    modifies = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=racine,
                              capture_output=True, text=True, check=True).stdout.strip()
    if modifies:
        raise RuntimeError(f"Fichiers suivis modifiés depuis le commit de gel :\n{modifies}")
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=racine, capture_output=True, text=True,
                          check=True).stdout.strip()


## ---- mesures propres au test final ----
def ecart_garch_ancien_projet(R, cle):
    """A5, point 3 : écart relatif entre le GARCH du module (un seul passage) et celui de l'ancien
    projet sur la période évaluée. cle = « garch_models » (test) ou « validation_garch_models »."""
    P = R["P"]
    dates = pd.DatetimeIndex(R["d"]["dates"][P.lignes][P.ev])
    ref = pr.reference()[cle]
    rel = []
    for j, p in enumerate(PAIRS):
        s = pd.Series(np.asarray(ref[p]["predictions"]), index=pd.DatetimeIndex(ref[p]["dates"]))
        r = s.reindex(dates).values
        assert not np.isnan(r).any()
        rel.append(np.abs(R["vol"]["GARCH"][P.ev, j] / r - 1))
    rel = np.concatenate(rel)
    return {"ecart_relatif_max": float(rel.max()), "ecart_relatif_median": float(np.median(rel))}


## ---- exécution ----
def executer(P, dest, final):
    t0 = time.time()
    dest.mkdir(parents=True, exist_ok=not final)
    R = pf.tout_calculer(P)
    choix = R["choix"]
    if final:
        verifier_choix(choix, choix_attendus())
        print("Choix de la section 2 retrouvés sur toute la validation.", flush=True)
    sharpes = rd.sharpes_registre() if final else None
    out = ev.evaluer(R, sharpes_registre=sharpes)
    for k, v in out.items():
        if isinstance(v, pd.DataFrame):
            v.to_csv(dest / f"{k}.csv", index=False)
    choix_json = dict(choix, foret=list(choix["foret"]))
    (dest / "choix.json").write_text(json.dumps(choix_json, indent=1, ensure_ascii=False, default=str),
                                     encoding="utf-8")
    sc_sel = {k: v for k, v in R["scores_sel"].items() if not k.startswith("grille")}
    (dest / "scores_selection.json").write_text(json.dumps(sc_sel, indent=1, ensure_ascii=False, default=str),
                                                encoding="utf-8")
    pd.DataFrame(R["scores_sel"]["grille_reseaux"]).to_csv(dest / "grille_reseaux.csv", index=False)
    pd.DataFrame(R["scores_sel"]["grille_classifieur"]).to_csv(dest / "grille_classifieur.csv", index=False)
    fig_fiabilite(out["fiabilite"], dest)
    fig_escalier(out["escalier"], out["ablation"], dest)
    fig_grilles(R["scores_sel"], dest)
    rob = dest / "robustesse"
    rob.mkdir(exist_ok=not final)
    _, res_rob = lancer_robustesse(R, out["h1"], out["strategies"], rob,
                                   sharpes_hebdo=out["sharpes_hebdo_dsr"])
    resume = {"periodes": P.nom, "h2": out["h2"], "s3": out["s3"],
              "garch_reestimations_echouees": R["vol"]["GARCH_echecs"],
              "garch_vs_ancien_projet": ecart_garch_ancien_projet(
                  R, "garch_models" if final else "validation_garch_models"),
              "deflated_sharpe_robustesse": res_rob["deflated_sharpe"],
              "secondes": round(time.time() - t0)}
    (dest / "resume.json").write_text(json.dumps(resume, indent=1, ensure_ascii=False, default=float),
                                      encoding="utf-8")
    return R, out, resume


def comparer(dossier, reference, fichiers):
    """Fichiers CSV identiques à ceux d'une étape précédente (valeurs à 1e-12 près)."""
    ecarts = {}
    for f in fichiers:
        a, b = pd.read_csv(dossier / f), pd.read_csv(reference / f)
        assert list(a.columns) == list(b.columns) and a.shape == b.shape, f
        num = a.select_dtypes("number").columns
        e = float(np.nanmax(np.abs(a[num].values - b[num].values))) if len(num) else 0.0
        assert a.drop(columns=num).astype(str).equals(b.drop(columns=num).astype(str)), f
        assert np.array_equal(a[num].isna().values, b[num].isna().values), f
        ecarts[f] = e
    return ecarts


def verification(dest):
    """Le script redonne exactement la répétition (E10) et la robustesse (E11), sans lire le test."""
    assert not pr.deverrouille()
    R, _, resume = executer(pf.REPETITION, dest, final=False)
    # le garde-fou des choix doit se déclencher : les choix de la 1re moitié diffèrent de la section 2
    try:
        verifier_choix(R["choix"], choix_attendus())
        garde_fou = "NE S'EST PAS DÉCLENCHÉ"
    except RuntimeError as e:
        garde_fou = str(e)
    assert "mixt" in garde_fou and "combinaison" in garde_fou, garde_fou
    csv10 = sorted(p.name for p in E10.glob("*.csv"))
    csv11 = sorted(p.name for p in E11.glob("*.csv"))
    res = {"E10": comparer(dest, E10, csv10), "E11": comparer(dest / "robustesse", E11, csv11),
           "registre_apparie": len(rd.apparier(avec_valeurs=False)),
           "garch_vs_ancien_projet_validation": resume["garch_vs_ancien_projet"],
           "resume_s3_identique_E10": resume["s3"] == json.loads((E10 / "resume.json").read_text())["s3"],
           "garde_fou_des_choix": garde_fou}
    print(json.dumps(res, indent=1, ensure_ascii=False, default=float))
    (EXP / "E12_verification").mkdir(exist_ok=True)
    (EXP / "E12_verification" / "verification.json").write_text(
        json.dumps(res, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    assert max(max(v.values()) for v in (res["E10"], res["E11"])) < 1e-12
    assert res["resume_s3_identique_E10"]
    return res


def choix_a_sec():
    """Les règles, appliquées par le module à toute la validation (lignes 529 à 882, rien n'est
    évalué), doivent retrouver les choix de la section 2, grilles recalculées comprises."""
    assert not pr.deverrouille()
    R = pf.tout_calculer(pf.Periodes(529, 883, 883))
    verifier_choix(R["choix"], choix_attendus())
    sortie = {"choix": dict(R["choix"], foret=list(R["choix"]["foret"])),
              "scores_selection": {k: v for k, v in R["scores_sel"].items() if not k.startswith("grille")},
              "identiques_section_2": True}
    (EXP / "E12_verification").mkdir(exist_ok=True)
    (EXP / "E12_verification" / "choix_validation_complete.json").write_text(
        json.dumps(sortie, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    print("Choix de la section 2 retrouvés par le module sur toute la validation.")


if __name__ == "__main__":
    if "--choix-a-sec" in sys.argv:
        choix_a_sec()
    elif "--verification" in sys.argv:
        i = sys.argv.index("--verification")
        verification(Path(sys.argv[i + 1]) if len(sys.argv) > i + 1 else EXP / "E12_verification" / "sorties")
    else:
        pr.exiger_deverrouillage("le test final")
        if DEST.exists():
            raise RuntimeError(f"{DEST} existe déjà : le test final ne se lance qu'une fois.")
        commit = etat_git()
        print(f"Test final, commit {commit}", flush=True)
        R, out, resume = executer(pf.FINALE, DEST, final=True)
        resume["commit"] = commit
        (DEST / "resume.json").write_text(json.dumps(resume, indent=1, ensure_ascii=False, default=float),
                                          encoding="utf-8")
        write_environment(DEST, etapes=["test final"])
        print(json.dumps(resume, indent=1, ensure_ascii=False, default=float))
