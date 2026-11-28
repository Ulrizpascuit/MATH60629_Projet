"""Tests des données modifiées des analyses de robustesse (A6, points 2 et 7)."""
import numpy as np
import pytest

import pipeline_final as pf
import robustesse as rb
from common import PAIRS


@pytest.fixture(scope="module")
def d():
    return pf.donnees(pf.REPETITION)


def test_taux_decales_seulement_les_11_variables(d):
    dm = rb.donnees_taux_decales(d)
    cfr, cpn = rb.colonnes_taux(d)
    for p in PAIRS:
        X, Xm = d["fr"][p]["X"], dm["fr"][p]["X"]
        autres = [i for i in range(X.shape[1]) if i not in cfr[p]]
        assert np.array_equal(Xm[:, autres], X[:, autres])
        assert np.array_equal(Xm[1:, cfr[p]], X[:-1, cfr[p]]) and np.array_equal(Xm[0], X[0])
        assert dm["fr"][p]["y"] is d["fr"][p]["y"]
    autres = [i for i in range(d["pn"]["X"].shape[2]) if i not in cpn]
    assert np.array_equal(dm["pn"]["X"][..., autres], d["pn"]["X"][..., autres])
    assert np.array_equal(dm["pn"]["X"][1:, :, cpn], d["pn"]["X"][:-1, :, cpn])
    assert np.array_equal(dm["pn"]["z"], d["pn"]["z"])
    # les données d'origine ne sont pas modifiées
    assert not np.array_equal(dm["pn"]["X"], d["pn"]["X"])


def test_bruit_dix_pour_cent_de_l_ecart_type_initial(d):
    dm = rb.donnees_bruitees(d)
    for p in PAIRS:
        e = dm["fr"][p]["X"] - d["fr"][p]["X"]
        sd = d["fr"][p]["X"][:529].std(0, ddof=1)
        assert np.allclose(e.std(0) / sd, 0.10, atol=0.01)
        assert np.array_equal(dm["fr"][p]["y"], d["fr"][p]["y"])
    e = dm["pn"]["X"] - d["pn"]["X"]
    assert np.allclose(e.std(0) / d["pn"]["X"][:529].std(0, ddof=1), 0.10, atol=0.01)
    # même graine : même bruit
    assert np.array_equal(rb.donnees_bruitees(d)["pn"]["X"], dm["pn"]["X"])


def test_ecart_r2_apparie_a_la_main():
    # y = (1, 2), base f = (1, 1) : R² = 0,8 ; variante f = 0 : R² = 0 ; écart 0,8
    y = np.array([[1.0], [2.0]])
    r = rb.ecart_r2_apparie(y, np.array([[1.0], [1.0]]), np.zeros((2, 1)), np.array([[0, 1], [1, 1]]))
    assert r["Ecart"] == pytest.approx(0.8)
    # tirage (1, 1) : 1 − (1 + 1) / (4 + 4) = 0,75 pour la base, 0 pour la variante
    assert (r["IC95_bas"], r["IC95_haut"]) == (pytest.approx(0.75, abs=0.002), pytest.approx(0.8, abs=0.002))
