"""Phase 6.1 — Point d'entrée unique : refait tout à partir des données figées, dans des clones propres
du dépôt, puis compare chaque fichier régénéré à celui du dépôt.

Deux clones (DF-32) :
  * « tete » : le commit courant. On y efface d'abord tous les fichiers de résultats suivis par git,
    pour qu'aucun ne puisse être « identique » faute d'avoir été réécrit. On y relance ensuite, dans
    l'ordre, E0 à E11, les trois scripts d'analyse d'Ulrich (à partir de ses fichiers en cache), les
    figures du journal, les deux contrôles du script final (--verification, --choix-a-sec), puis les
    chiffres, tableaux et figures du rapport, et la vérification de ses chiffres.
  * « gel » : le commit de gel 63c6d82, où E12_test_final n'existe pas encore. On y relance le script
    final tel qu'il a été gelé, avec ses garde-fous intacts. Il lit la référence E0 régénérée dans le
    clone « tete » (fichier .pkl, non suivi par git, qui ne modifie donc aucun fichier suivi).
    C'est une reproduction, pas une nouvelle évaluation : E12 reste le résultat officiel, et tout écart
    est rapporté et expliqué, jamais substitué (DF-32).

Règle de comparaison, fixée avant le lancement : un fichier est « identique » s'il l'est à l'octet
près, ou après retrait des seules durées d'exécution (JSON) et dates de création (PDF). Tout autre
écart est rapporté avec son ampleur (écart numérique maximal pour les CSV, JSON et NPZ).

Le script n'affiche aucun résultat : seulement les étapes, leurs durées et les statuts de comparaison.

Option --gel-existant <dossier d'un passage précédent> : ne relance pas le script final et compare à la
place les sorties du clone « gel » de ce passage (même commit de gel, vérifié : commit et absence de
modification). Sert à ne pas refaire 3 h de calcul déjà reproduites quand une étape du clone « tete »
doit être relancée (phase 6.1, premier passage arrêté à E7).

Usage : .venv/bin/python run_all.py --dossier <dossier qui n'existe pas encore> [--sans-test | --gel-existant <dossier>]
Sorties : experiments/E13_reproduction/ (comparaison.csv, resume.json) ; journaux dans <dossier>/logs/."""
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
GEL = "63c6d8265b84ed1fe0ac516481868246afb1b306"
EXP = "Code/experiments"
REF_PKL = Path("experiments/E0_reference_mac/models/models.pkl")
SORTIE = ROOT / "experiments" / "E13_reproduction"
DEVERROUILLAGE = {"MATH60629_DEVERROUILLER_TEST": "phase-5-script-final"}

ETAPE_E0 = ("E0", [f"{EXP}/e0_reference_mac.py"])
ETAPES = [
    ("E1.1", [f"{EXP}/e1_1_precision.py"]),
    ("E1.2", [f"{EXP}/e1_2_cv_lambda.py"]),
    ("E1.3", [f"{EXP}/e1_3_rf_tuning.py"]),
    ("E1.4", [f"{EXP}/e1_4_combinaison.py"]),
    ("E1.5", [f"{EXP}/e1_5_stabilite_mixt.py"]),
    ("E1.6", [f"{EXP}/e1_6_importance.py"]),
    ("E2", [f"{EXP}/e2_volatilite.py"]),
    ("E3", [f"{EXP}/e3_meta.py"]),
    # Avant E4, qui ajoute les essais du LSTM (E5_lstm/resume.csv) à sa liste pour le DSR.
    ("E5", [f"{EXP}/e5_lstm.py"]),
    ("E4", [f"{EXP}/e4_ablation.py"]),
    ("U1", ["Code/nn_analysis.py"]),
    ("U2", ["Code/nn_cls_analysis.py"]),
    ("U3", ["Code/nn_cond_analysis.py"]),
    # Avant E7, qui copie fig01 du journal dans le paquet de l'équipe.
    ("Figures du journal", ["docs/figures/make_journal_figures.py"]),
    ("E7", [f"{EXP}/e7_paquet_equipe.py"]),
    ("E8", [f"{EXP}/e8_registre.py"]),
    ("E9", [f"{EXP}/e9_controles.py", "emd", "controles", "synthese"]),
    ("E10", [f"{EXP}/e10_repetition.py", "verification", "repetition"]),
    ("E11", [f"{EXP}/e11_robustesse.py"]),
    ("E12 vérification", [f"{EXP}/final_test.py", "--verification"]),
    ("E12 choix à sec", [f"{EXP}/final_test.py", "--choix-a-sec"]),
    ("Rapport : chiffres et tableaux", [f"{EXP}/chiffres_rapport.py"]),
    ("Rapport : figures", [f"{EXP}/figures_rapport.py"]),
    ("Rapport : vérification des chiffres", [f"{EXP}/verifier_chiffres.py"]),
]
ETAPE_FINALE = ("E12 test final (commit de gel)", [f"{EXP}/final_test.py"])


## ---- exécution ----
def git(*args, cwd):
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=True).stdout


def fichiers_resultats(depot):
    """Fichiers de résultats suivis par git : régénérés par les étapes du clone « tete »."""
    suivis = git("ls-files", cwd=depot).splitlines()
    garder = []
    for f in suivis:
        if f.startswith("experiments/") and not f.startswith(("experiments/E12_test_final/",
                                                               "experiments/E13_reproduction/",
                                                               "experiments/logs/")):
            garder.append(f)
        elif f.startswith(("outputs/nn/", "docs/paquet_equipe/")):
            garder.append(f)
        elif f.startswith("docs/figures/") and not f.endswith(".py"):
            garder.append(f)
        elif f == "rapport/chiffres.tex" or f.startswith(("rapport/tables/", "rapport/figures/")):
            garder.append(f)
    return garder


def lancer(nom, commande, clone, logs, durees, env_plus=None):
    env = {k: v for k, v in os.environ.items() if k != "MATH60629_DEVERROUILLER_TEST"}
    env.update(env_plus or {})
    t0 = time.time()
    print(f"[{time.strftime('%H:%M:%S')}] {nom} ...", flush=True)
    log = logs / (re.sub(r"[^A-Za-z0-9.]+", "_", nom) + ".log")
    with open(log, "w", encoding="utf-8") as f:
        r = subprocess.run([sys.executable, *commande], cwd=clone, stdout=f, stderr=subprocess.STDOUT,
                           env=env)
    durees[nom] = round(time.time() - t0)
    print(f"    {durees[nom]} s, code de retour {r.returncode}", flush=True)
    if r.returncode != 0:
        raise RuntimeError(f"Étape « {nom} » en échec (code {r.returncode}) : voir {log}")


## ---- comparaison ----
VOLATILES = {"secondes", "seconds", "etapes"}


def _sans_durees(o):
    if isinstance(o, dict):
        return {k: _sans_durees(v) for k, v in o.items() if k not in VOLATILES}
    if isinstance(o, list):
        return [_sans_durees(v) for v in o]
    return o


def _ecart_json(a, b):
    """Écart numérique maximal entre deux JSON de même structure ; None si la structure diffère."""
    if isinstance(a, dict) and isinstance(b, dict):
        if a.keys() != b.keys():
            return None
        e = [_ecart_json(a[k], b[k]) for k in a]
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return None
        e = [_ecart_json(x, y) for x, y in zip(a, b)]
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        return abs(float(a) - float(b))
    else:
        return 0.0 if a == b else None
    return None if any(x is None for x in e) else max(e, default=0.0)


def _ecart_csv(a, b):
    x, y = pd.read_csv(a), pd.read_csv(b)
    if list(x.columns) != list(y.columns) or x.shape != y.shape:
        return None
    num = x.select_dtypes("number").columns
    if list(num) != list(y.select_dtypes("number").columns):
        return None
    if not x.drop(columns=num).astype(str).equals(y.drop(columns=num).astype(str)):
        return None
    if not np.array_equal(x[num].isna().values, y[num].isna().values):
        return None
    return float(np.nanmax(np.abs(x[num].values - y[num].values))) if len(num) and len(x) else 0.0


def _ecart_npz(a, b):
    x, y = np.load(a, allow_pickle=False), np.load(b, allow_pickle=False)
    if sorted(x.files) != sorted(y.files):
        return None
    e = []
    for k in x.files:
        if x[k].shape != y[k].shape:
            return None
        if np.issubdtype(x[k].dtype, np.number):
            e.append(float(np.nanmax(np.abs(x[k] - y[k]))) if x[k].size else 0.0)
        elif not np.array_equal(x[k], y[k]):
            return None
    return max(e, default=0.0)


def comparer(original, regenere):
    """(statut, écart numérique maximal) d'un fichier régénéré par rapport à l'original."""
    if not regenere.exists():
        return "non régénéré", np.nan
    a, b = original.read_bytes(), regenere.read_bytes()
    if a == b:
        return "identique", 0.0
    s = original.suffix
    if s == ".json":
        ja, jb = _sans_durees(json.loads(a)), _sans_durees(json.loads(b))
        if ja == jb:
            return "identique hors durées", 0.0
        e = _ecart_json(ja, jb)
    elif s == ".pdf":
        motif = rb"/(CreationDate|ModDate) \([^)]*\)"
        if re.sub(motif, b"", a) == re.sub(motif, b"", b):
            return "identique hors dates", 0.0
        return "différent (PDF)", np.nan
    elif s == ".csv":
        e = _ecart_csv(original, regenere)
    elif s == ".npz":
        e = _ecart_npz(original, regenere)
    else:
        return f"différent ({s or 'sans extension'})", np.nan
    if e is None:
        return "différent (structure)", np.nan
    return "écart numérique", e


## ---- programme ----
def gel_reutilisable(precedent):
    """Clone « gel » d'un passage précédent : vérifie qu'il est au commit de gel, sans modification, et
    que le script final y a écrit ses sorties."""
    gel = precedent / "gel"
    if git("rev-parse", "HEAD", cwd=gel).strip() != GEL:
        raise RuntimeError(f"{gel} n'est pas au commit de gel.")
    if git("status", "--porcelain", "--untracked-files=no", cwd=gel).strip():
        raise RuntimeError(f"{gel} a des fichiers suivis modifiés.")
    if not (gel / "experiments" / "E12_test_final" / "resume.json").exists():
        raise RuntimeError(f"{gel} ne contient pas les sorties du script final.")
    return gel


def main(dossier, avec_test, gel_existant=None):
    if avec_test and gel_existant:
        raise RuntimeError("--gel-existant remplace le script final : l'utiliser avec --sans-test.")
    if git("status", "--porcelain", "--untracked-files=no", cwd=ROOT).strip():
        raise RuntimeError("Des fichiers suivis sont modifiés : commiter avant de reproduire.")
    gel_ancien = gel_reutilisable(gel_existant) if gel_existant else None
    if dossier.exists():
        raise RuntimeError(f"{dossier} existe déjà : il faut un dossier neuf.")
    t0 = time.time()
    logs = dossier / "logs"
    logs.mkdir(parents=True)
    tete, gel = dossier / "tete", dossier / "gel"
    commit_tete = git("rev-parse", "HEAD", cwd=ROOT).strip()
    git("clone", "--quiet", str(ROOT), str(tete), cwd=dossier)
    git("checkout", "--quiet", commit_tete, cwd=tete)
    a_comparer = fichiers_resultats(tete)
    for f in a_comparer:                      # chaque résultat doit être réécrit par une étape
        (tete / f).unlink()
    for d in ("latex/figures", "latex/tables"):   # dossier ignoré par git, attendu par les scripts d'Ulrich
        (tete / d).mkdir(parents=True, exist_ok=True)
    durees = {}

    lancer(*ETAPE_E0, tete, logs, durees)
    if avec_test:
        git("clone", "--quiet", str(ROOT), str(gel), cwd=dossier)
        git("checkout", "--quiet", GEL, cwd=gel)
        (gel / REF_PKL).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(tete / REF_PKL, gel / REF_PKL)
        assert not git("status", "--porcelain", "--untracked-files=no", cwd=gel).strip()
        lancer(*ETAPE_FINALE, gel, logs, durees, env_plus=DEVERROUILLAGE)
    for nom, commande in ETAPES:
        lancer(nom, commande, tete, logs, durees)

    lignes = []
    for f in a_comparer:
        statut, e = comparer(ROOT / f, tete / f)
        lignes.append({"fichier": f, "clone": "tete", "statut": statut, "ecart_max": e})
    gel_compare = gel if avec_test else gel_ancien
    if gel_compare is not None:
        final = ROOT / "experiments" / "E12_test_final"
        for p in sorted(final.rglob("*")):
            if p.is_file():
                f = p.relative_to(ROOT)
                statut, e = comparer(p, gel_compare / f)
                lignes.append({"fichier": str(f), "clone": "gel", "statut": statut, "ecart_max": e})
    comp = pd.DataFrame(lignes)
    SORTIE.mkdir(parents=True, exist_ok=True)
    comp.to_csv(SORTIE / "comparaison.csv", index=False)
    resume = {"commit_tete": commit_tete, "commit_gel": GEL if gel_compare is not None else None,
              "gel_reutilise": str(gel_ancien) if gel_ancien is not None else None,
              "fichiers_compares": len(comp), "statuts": comp.statut.value_counts().to_dict(),
              "ecart_numerique_max": float(comp.ecart_max.max(skipna=True)) if comp.ecart_max.notna().any()
              else None,
              "durees_secondes": durees, "secondes": round(time.time() - t0)}
    (SORTIE / "resume.json").write_text(json.dumps(resume, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: resume[k] for k in ("fichiers_compares", "statuts", "ecart_numerique_max")},
                     indent=1, ensure_ascii=False))
    autres = comp[~comp.statut.isin(["identique", "identique hors durées", "identique hors dates"])]
    if len(autres):
        print("Fichiers à expliquer :")
        print(autres.to_string(index=False))


if __name__ == "__main__":
    if "--dossier" not in sys.argv:
        sys.exit(__doc__)
    precedent = (Path(sys.argv[sys.argv.index("--gel-existant") + 1]).resolve()
                 if "--gel-existant" in sys.argv else None)
    main(Path(sys.argv[sys.argv.index("--dossier") + 1]).resolve(), avec_test="--sans-test" not in sys.argv,
         gel_existant=precedent)
