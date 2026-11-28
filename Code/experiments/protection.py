"""Protection du test (phase 0.3 du guide de travail final).

Le test (260 semaines, du 9 septembre 2021 au 27 août 2026) a déjà été vu dans l'ancien projet et
dans les études d'Anis et d'Ulrich. Pour que plus aucune nouvelle décision ne puisse en dépendre,
tous les nouveaux scripts lisent les données par les fonctions de ce module, et jamais directement.

Pendant le développement (mode verrouillé, le mode par défaut) :
  * les données s'arrêtent à la dernière semaine de validation (2 septembre 2021) : un script
    défectueux ne peut donc pas toucher une semaine de test, même par erreur ;
  * les prévisions de test en cache (référence E0, fichiers d'Ulrich) ne sont jamais renvoyées ;
  * toute demande explicite du test lève TestVerrouille.

Le test n'est déverrouillé que par le script final de la phase 5, lancé une seule fois : il doit
s'appeler final_test.py ET définir la variable d'environnement ci-dessous. Les deux conditions sont
exigées, pour qu'aucun autre script ne puisse le faire par inadvertance."""
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from common import REF_PKL, load_frames

ROOT = Path(__file__).resolve().parents[2]
NN_CACHE = ROOT / "Data" / "Models" / "nn"
DEBUT_TEST = pd.Timestamp("2021-09-09")  # première semaine de test
VARIABLE = "MATH60629_DEVERROUILLER_TEST"
VALEUR = "phase-5-script-final"
SCRIPT_FINAL = "final_test.py"

# Clés de la référence E0 qui ne contiennent que de l'entraînement ou de la validation
REFERENCE_AUTORISEE = {
    "test_weeks", "train_ratio", "validation_models", "validation_r2", "mixt_selection",
    "validation_sharpe_models", "validation_garch_models", "long_meta_threshold",
    "short_meta_threshold",
}


class TestVerrouille(RuntimeError):
    """Levée quand un script demande le test pendant le développement."""


def deverrouille():
    """Vrai seulement dans le script final de la phase 5."""
    return (os.environ.get(VARIABLE) == VALEUR
            and Path(sys.argv[0]).name == SCRIPT_FINAL)


def exiger_deverrouillage(quoi="le test"):
    if not deverrouille():
        raise TestVerrouille(
            f"Accès refusé à {quoi} : le test est verrouillé jusqu'à la phase 5 "
            f"(seul {SCRIPT_FINAL} peut le déverrouiller).")


def _n_hors_test(dates):
    """Nombre de semaines antérieures au début du test."""
    n = int(np.sum(pd.DatetimeIndex(dates) < DEBUT_TEST))
    assert n > 0 and pd.DatetimeIndex(dates)[n - 1] < DEBUT_TEST
    return n


## ---- données ----
def frames():
    """Données par paire (même format que common.load_frames).

    Verrouillé : lignes antérieures au test seulement, sans la clé « test »."""
    fr = load_frames()
    if deverrouille():
        return fr
    for f in fr.values():
        n = _n_hors_test(f["dates"])
        assert n == f["test"][0], "la coupure ne tombe pas sur la première ligne de test"
        f["X"], f["y"], f["dates"] = f["X"][:n], f["y"][:n], f["dates"][:n]
        del f["test"]
    return fr


def panel():
    """Panel des réseaux d'Ulrich (même format que Code.nn_experiments.load_panel).

    Verrouillé : semaines antérieures au test seulement."""
    sys.path.insert(0, str(ROOT))
    from Code.nn_experiments import TRAIN, load_panel
    d = load_panel()
    if deverrouille():
        return d
    n = _n_hors_test(d["dates"])
    assert n == TRAIN, "la coupure ne correspond pas à la fin de la validation d'Ulrich"
    for k in ("X", "ret", "z", "vol", "dates"):
        d[k] = d[k][:n]
    return d


def volatilite_realisee():
    """Volatilité réalisée hebdomadaire des 5 devises (Data/Processed/realized_vol.csv).

    Verrouillé : jusqu'au 9 septembre 2021 inclus. Cette dernière valeur mesure la semaine du 2 au
    9 septembre, la cible de la dernière semaine de validation, comme son rendement, déjà dans
    frames(). Aucune semaine décidée pendant le test n'y figure."""
    sys.path.insert(0, str(ROOT))
    from Function.functions import PROCESSED, load_frame
    rv = load_frame(PROCESSED / "realized_vol.csv")
    return rv if deverrouille() else rv.loc[rv.index <= DEBUT_TEST]


def financement():
    """Taux de financement hebdomadaire (DFF, Data/Processed/funding.csv), indexé par la date de
    décision. Verrouillé : semaines antérieures au test."""
    sys.path.insert(0, str(ROOT))
    from Function.functions import PROCESSED, load_frame
    f = load_frame(PROCESSED / "funding.csv")["Funding_weekly"]
    return f if deverrouille() else f.loc[f.index < DEBUT_TEST]


## ---- prévisions en cache ----
def reference():
    """Référence E0 de l'ancien projet. Verrouillé : seulement les clés d'entraînement et de
    validation (les prévisions de test, « sharpe_models » et autres, sont retirées)."""
    with open(REF_PKL, "rb") as f:
        ref = pickle.load(f)
    if deverrouille():
        return ref
    return {k: v for k, v in ref.items() if k in REFERENCE_AUTORISEE}


def _cle_de_test(k):
    """Clé de test : texte qui commence par « test », ou tuple qui contient une telle clé."""
    if isinstance(k, str):
        return k.startswith("test")
    if isinstance(k, tuple):
        return any(_cle_de_test(x) for x in k)
    return False


def _sans_test(obj):
    """Copie d'un objet en cache sans aucune clé de test, à toute profondeur."""
    if isinstance(obj, dict):
        return {k: _sans_test(v) for k, v in obj.items() if not _cle_de_test(k)}
    return obj


def cache_ulrich(nom):
    """Fichier en cache d'Ulrich (Data/Models/nn/<nom>.pkl). Verrouillé : sans les clés de test."""
    with open(NN_CACHE / f"{nom}.pkl", "rb") as f:
        obj = pickle.load(f)
    return obj if deverrouille() else _sans_test(obj)


def cache_experience(chemin):
    """Fichier en cache d'une expérience d'Anis (experiments/<chemin>.pkl). Verrouillé : sans les
    clés de test, y compris les clés en tuple comme (devise, méthode, schéma, « test »)."""
    with open(ROOT / "experiments" / chemin, "rb") as f:
        obj = pickle.load(f)
    return obj if deverrouille() else _sans_test(obj)


def periode(nom):
    """À appeler par tout script qui veut évaluer une période : refuse « test » en mode verrouillé."""
    if nom not in ("entrainement", "validation", "test"):
        raise ValueError(f"période inconnue : {nom}")
    if nom == "test":
        exiger_deverrouillage()
    return nom
