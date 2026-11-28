"""Tests des statistiques communes (stats_communes.py) contre des valeurs calculées à la main."""
import numpy as np
import pytest

import stats_communes as sc


def test_sharpe_valeur_a_la_main():
    # moyenne 0,0125 ; écart-type (ddof = 1) √(8,75e-4 / 3) = 0,0170783 ; × √52
    assert sc.sharpe([0.01, 0.03, -0.01, 0.02]) == pytest.approx(5.27801, abs=1e-4)


def test_retards_newey_west():
    assert [sc.retards_nw(n) for n in (100, 177, 260, 500)] == [4, 4, 4, 5]


def test_variance_long_terme_a_la_main():
    # u = (−2, −1, 0, 1, 2) : γ0 = 2, γ1 = 0,8, γ2 = −0,2
    assert sc.variance_long_terme([1, 2, 3, 4, 5], 0)[0] == pytest.approx(2.0)
    assert sc.variance_long_terme([1, 2, 3, 4, 5], 1)[0] == pytest.approx(2.8)
    assert sc.variance_long_terme([1, 2, 3, 4, 5], 2)[0] == pytest.approx(2 + 4 / 3 * 0.8 - 2 / 3 * 0.2)


def test_diebold_mariano_hln_a_la_main():
    # n = 5, 2 retards : variance 2,93333 ; t = 3 / √(2,93333 / 5) ; HLN × √(4/5)
    stat, p, L = sc.diebold_mariano([1, 2, 3, 4, 5], np.zeros(5), cote="deux")
    assert L == 2
    assert stat == pytest.approx(3.50325, abs=1e-4)
    stat_u, p_u, _ = sc.diebold_mariano(np.zeros(5), [1, 2, 3, 4, 5], cote="moins")
    assert stat_u == pytest.approx(-3.50325, abs=1e-4)
    assert p_u == pytest.approx(p / 2)


def test_clark_west_a_la_main():
    # écarts ajustés (1, 4), 1 retard : variance 1,125 ; t = 2,5 / √(1,125 / 2) = 3,3333
    t, p, L = sc.clark_west(np.array([[1.0], [2.0]]), np.array([[0.5], [1.0]]))
    assert L == 1
    assert t == pytest.approx(10 / 3)


def test_r2_os_et_ic():
    assert sc.r2_os([1, 2], [1, 1]) == pytest.approx(0.8)
    s = np.array([[1, 2, 3, 4, 5], [5, 4, 3, 2, 1]], float)
    r = np.array([[0.1, 0.2, 0.3, 0.4, 0.5], [0.1, 0.2, 0.3, 0.4, 0.5]])
    assert np.allclose(sc.ic_hebdo(s, r), [1.0, -1.0])


def test_holm_et_benjamini_hochberg_a_la_main():
    p = [0.01, 0.04, 0.03, 0.005]
    assert np.allclose(sc.holm(p), [0.03, 0.06, 0.06, 0.02])
    assert np.allclose(sc.benjamini_hochberg(p), [0.02, 0.04, 0.04, 0.02])
    # monotonie : 0,6 × 2 = 1,2 → 1, puis max(1 ; 0,9) = 1
    assert np.allclose(sc.holm([0.6, 0.9]), [1.0, 1.0])


def test_bootstrap_par_blocs():
    idx = sc.indices_bootstrap(30, B=50, bloc=8, graine=1)
    assert idx.shape == (50, 30) and idx.min() >= 0 and idx.max() <= 29
    # chaque bloc de 8 est fait d'indices consécutifs
    assert np.all(np.diff(idx[:, :8], axis=1) == 1)
    assert np.array_equal(idx, sc.indices_bootstrap(30, B=50, bloc=8, graine=1))


def test_p_bilateral_et_ecart_apparie():
    assert sc.p_bilateral_bootstrap([-1, 1, 2, 3]) == pytest.approx(0.5)
    r = np.random.default_rng(0).normal(0, 0.01, 100)
    res = sc.ecart_sharpe_apparie(r, r, sc.indices_bootstrap(100, B=200))
    assert res["ecart"] == 0 and res["p"] == 1.0


def test_deflated_sharpe():
    # Maximum attendu de 100 normales centrées réduites : environ 2,53
    assert sc.sr0_attendu(100, 1.0) == pytest.approx(2.531, abs=0.005)
    r = np.random.default_rng(1).normal(0.002, 0.01, 260)
    sr = r.mean() / r.std(ddof=1)
    assert sc.deflated_sharpe(r, sr) == pytest.approx(0.5)
    assert sc.deflated_sharpe(r, sr - 0.05) > 0.5 > sc.deflated_sharpe(r, sr + 0.05)


def test_wilson_permutation_brier():
    assert sc.wilson(0, 10)[1] == pytest.approx(0.27753, abs=1e-4)
    bas, haut = sc.wilson(5, 10)
    assert (bas, haut) == (pytest.approx(0.23659, abs=1e-4), pytest.approx(0.76341, abs=1e-4))
    assert sc.p_permutation(0.6, [0.5, 0.7, 0.6]) == pytest.approx(0.75)
    assert sc.brier([0.2, 0.8], [0, 1]) == pytest.approx(0.04)


def test_fiabilite():
    prob = np.linspace(0, 1, 10)
    ev = np.array([0, 0, 0, 0, 1, 0, 1, 1, 1, 1])
    g = sc.fiabilite(prob, ev, groupes=5)
    assert [x["n"] for x in g] == [2] * 5
    assert [x["frequence"] for x in g] == [0, 0, 0.5, 1, 1]


def test_h1_ic_amendement_a5():
    # p = 1 − Φ(t) ; Holm sur les 4 familles ; la famille réseau est celle de A4
    import pandas as pd
    import evaluation_finale as ef
    tab = pd.DataFrame({"Modele": ["MIXT", "Moyenne", "Foret_reglee", "Reseau_mlp_mse", "Reseau_mlp_rank"],
                        "IC_moyen": [0.05, 0.02, -0.01, 0.03, 0.9],
                        "IC_t_NW": [2.326348, 1.0, -1.0, 1.644854, 9.0]})
    out = ef.h1_ic({"choix": {"reseau_h1": "mlp_mse"}}, tab)
    assert list(out.Modele) == ["MIXT", "Moyenne", "Foret_reglee", "Reseau_mlp_mse"]
    assert out.p_unilateral.tolist() == pytest.approx([0.01, 0.158655, 0.841345, 0.05], abs=1e-5)
    assert out.p_Holm.tolist() == pytest.approx([0.04, 0.31731, 0.841345, 0.15], abs=1e-5)
    assert out.IC_positif.tolist() == [True, False, False, False]
