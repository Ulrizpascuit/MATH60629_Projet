"""Tests de la protection du test (phase 0.3).

Ils vérifient qu'en mode verrouillé aucune semaine ni aucune prévision de test n'est accessible, et que
seul le script final peut déverrouiller. Aucun chiffre de test n'est lu : seules les dimensions et
les clés sont vérifiées."""
import sys

import numpy as np
import pandas as pd
import pytest

import protection as pr

N_TOTAL, N_HORS_TEST = 1143, 883
DERNIERE_VALIDATION = pd.Timestamp("2021-09-02")


@pytest.fixture
def verrouille(monkeypatch):
    monkeypatch.delenv(pr.VARIABLE, raising=False)
    monkeypatch.setattr(sys, "argv", ["un_script_de_developpement.py"])


@pytest.fixture
def script_final(monkeypatch):
    monkeypatch.setenv(pr.VARIABLE, pr.VALEUR)
    monkeypatch.setattr(sys, "argv", [pr.SCRIPT_FINAL])


def _cles(obj):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield k
            yield from _cles(v)


## ---- mode verrouillé ----
def test_mode_par_defaut_verrouille(verrouille):
    assert not pr.deverrouille()


def test_frames_s_arretent_avant_le_test(verrouille):
    for pair, f in pr.frames().items():
        assert "test" not in f, pair
        assert len(f["y"]) == len(f["X"]) == len(f["dates"]) == N_HORS_TEST, pair
        assert f["dates"].max() == DERNIERE_VALIDATION, pair
        assert f["validation"][-1] == N_HORS_TEST - 1, pair


def test_panel_s_arrete_avant_le_test(verrouille):
    d = pr.panel()
    for k in ("X", "ret", "z", "vol", "dates"):
        assert d[k].shape[0] == N_HORS_TEST, k
    assert pd.Timestamp(d["dates"][-1]) == DERNIERE_VALIDATION
    with pytest.raises(IndexError):
        d["X"][N_HORS_TEST]


def test_reference_sans_previsions_de_test(verrouille):
    ref = pr.reference()
    assert set(ref) <= pr.REFERENCE_AUTORISEE
    for cle in ("sharpe_models", "garch_models", "vol_metrics", "rmse_comparison"):
        assert cle not in ref


@pytest.mark.parametrize("nom", sorted(p.stem for p in pr.NN_CACHE.glob("*.pkl")))
def test_caches_d_ulrich_sans_cle_de_test(verrouille, nom):
    obj = pr.cache_ulrich(nom)
    assert not [k for k in _cles(obj) if isinstance(k, str) and k.startswith("test")]


def test_demande_du_test_refusee(verrouille):
    assert pr.periode("validation") == "validation"
    with pytest.raises(pr.TestVerrouille):
        pr.periode("test")
    with pytest.raises(pr.TestVerrouille):
        pr.exiger_deverrouillage()


def test_variable_seule_ne_deverrouille_pas(monkeypatch):
    """Définir la variable dans un autre script que le script final ne suffit pas."""
    monkeypatch.setenv(pr.VARIABLE, pr.VALEUR)
    monkeypatch.setattr(sys, "argv", ["autre_script.py"])
    assert not pr.deverrouille()
    with pytest.raises(pr.TestVerrouille):
        pr.periode("test")


def test_nom_seul_ne_deverrouille_pas(monkeypatch):
    """S'appeler final_test.py sans la variable ne suffit pas non plus."""
    monkeypatch.delenv(pr.VARIABLE, raising=False)
    monkeypatch.setattr(sys, "argv", [pr.SCRIPT_FINAL])
    assert not pr.deverrouille()


## ---- script final ----
def test_script_final_deverrouille(script_final):
    """Seules les dimensions sont vérifiées : aucun chiffre de test n'est lu."""
    assert pr.deverrouille()
    f = pr.frames()["EURUSD"]
    assert len(f["y"]) == N_TOTAL and "test" in f
    assert pr.panel()["X"].shape[0] == N_TOTAL
    assert "sharpe_models" in pr.reference()
    assert pr.periode("test") == "test"


## ---- séries de volatilité réalisée et de financement ----
def test_volatilite_et_financement_coupes():
    rv, f = pr.volatilite_realisee(), pr.financement()
    assert rv.index.max() == pr.DEBUT_TEST      # cible de la dernière semaine de validation
    assert f.index.max() < pr.DEBUT_TEST
    assert f.index.max() == pr.frames()["EURUSD"]["dates"][-1]


def test_script_final_series_completes(script_final):
    assert pr.volatilite_realisee().index.max() > pr.DEBUT_TEST
    assert pr.financement().index.max() > pr.DEBUT_TEST


## ---- caches des expériences d'Anis ----
def test_cache_experience_sans_test():
    cv = pr.cache_experience("E1_2_cv_lambda/models/predictions.pkl")["predictions"]
    assert cv and not any("test" in k for k in cv)
    rf = pr.cache_experience("E1_3_rf_tuning/models/predictions.pkl")
    assert "test" not in rf and "validation" in rf


def test_cle_de_test():
    assert pr._cle_de_test("test") and pr._cle_de_test(("EURUSD", "Lasso", "blocs", "test"))
    assert not pr._cle_de_test(("EURUSD", "Lasso", "blocs", "validation"))
