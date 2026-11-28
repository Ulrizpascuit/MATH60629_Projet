"""Tests de non-fuite d'information (phase 0.4).

Principe commun, la « perturbation du futur » : on calcule une quantité connue à une date t, puis on
remplace au hasard toutes les données postérieures à t (et la cible à partir de t) et on recalcule.
La valeur à t doit rester identique. Si elle change, le code utilise une information du futur.

Tous les tests utilisent des données simulées : aucune donnée réelle, et donc aucune semaine de test,
n'est lue."""
import numpy as np
import pandas as pd
import pytest

RNG = np.random.default_rng(2026)
PAIRS = ["EURUSD", "GBPUSD", "CADUSD", "CHFUSD", "JPYUSD"]


def jeudis(n, debut="2010-01-07"):
    return pd.date_range(debut, periods=n, freq="7D")


def bruit(shape, rng):
    return rng.standard_normal(shape)


## ---- données : alignement hebdomadaire et volatilité réalisée ----
def _quotidien(n_jours=400, seed=0):
    rng = np.random.default_rng(seed)
    jours = pd.bdate_range("2010-01-04", periods=n_jours)
    return pd.Series(100 * np.exp(np.cumsum(0.01 * rng.standard_normal(n_jours))), index=jours)


def test_jeudi_et_volatilite_realisee_ignorent_le_futur():
    from Function.functions import realized_volatility, to_thursday
    x = _quotidien()
    coupe = pd.Timestamp("2010-07-01")  # un jeudi
    y = x.copy()
    futur = y.index > coupe
    y[futur] = y[futur] * np.exp(0.2 * RNG.standard_normal(futur.sum()))
    for f in (to_thursday, realized_volatility):
        a, b = f(x), f(y)
        connus = a.index <= coupe
        assert np.allclose(a[connus], b[connus], equal_nan=True), f.__name__


## ---- variables de l'ancien projet ----
def test_variables_techniques_ignorent_le_futur():
    from Function.functions_feature import build_rate_features, build_ti_features
    n, t = 200, 120
    idx = jeudis(n)
    prix = pd.DataFrame({"EURUSD": 1.2 * np.exp(np.cumsum(0.01 * RNG.standard_normal(n)))}, index=idx)
    taux = pd.DataFrame({"US2": 2 + np.cumsum(0.05 * RNG.standard_normal(n)),
                         "US10": 3 + np.cumsum(0.05 * RNG.standard_normal(n)),
                         "EUR2": 1 + np.cumsum(0.05 * RNG.standard_normal(n)),
                         "EUR10": 2 + np.cumsum(0.05 * RNG.standard_normal(n))}, index=idx)

    def calcule(prix, taux):
        rend = np.log(prix).diff().dropna()
        return build_ti_features("EUR", prix, rend), build_rate_features("EUR", taux)

    prix2, taux2 = prix.copy(), taux.copy()
    prix2.iloc[t + 1:] *= np.exp(0.3 * RNG.standard_normal((n - t - 1, 1)))
    taux2.iloc[t + 1:] += RNG.standard_normal((n - t - 1, 4))
    for a, b in zip(calcule(prix, taux), calcule(prix2, taux2)):
        connus = a.index <= idx[t]
        assert np.allclose(a[connus].values, b.loc[a.index[connus]].values, equal_nan=True)


## ---- variables du panel d'Ulrich ----
def test_variables_du_panel_ignorent_le_futur():
    from Code.build_panel import BASE, pair_features
    n, t = 200, 120
    idx = jeudis(n)

    def donnees(rng):
        base = pd.DataFrame(rng.standard_normal((n, len(BASE))), index=idx, columns=BASE)
        base["vol_12"] = np.abs(base["vol_12"]) + 0.5
        fx_ret = pd.DataFrame({"EURUSD": 0.01 * rng.standard_normal(n)}, index=idx)
        fx_rv = pd.DataFrame({"EURUSD": 0.01 + np.abs(0.01 * rng.standard_normal(n))}, index=idx)
        taux = pd.DataFrame({c: 2 + np.cumsum(0.05 * rng.standard_normal(n))
                             for c in ("US2", "US10", "EUR2", "EUR10")}, index=idx)
        macro = pd.DataFrame({f"{m}_return": 0.01 * rng.standard_normal(n)
                              for m in ("sp500", "gold", "oil")}, index=idx)
        sp_rv = pd.Series(0.01 + np.abs(0.01 * rng.standard_normal(n)), index=idx)
        return base, fx_ret, fx_rv, taux, macro, sp_rv

    d1 = donnees(np.random.default_rng(1))
    d2 = [x.copy() for x in d1]
    autre = donnees(np.random.default_rng(99))
    for x, y in zip(d2, autre):  # remplace tout ce qui suit t par d'autres données
        x.iloc[t + 1:] = y.iloc[t + 1:].values
    a, b = pair_features("EURUSD", *d1), pair_features("EURUSD", *d2)
    assert np.allclose(a.iloc[:t + 1].values, b.iloc[:t + 1].values, equal_nan=True)


## ---- cible et découpage ----
def test_cible_est_le_rendement_de_la_semaine_suivante():
    from Function.functions_model import model_data
    idx = jeudis(50)
    rend = pd.Series(RNG.standard_normal(50), index=idx)
    feats = pd.DataFrame({"x": RNG.standard_normal(50)}, index=idx)
    data = model_data(feats, rend.shift(-1).dropna())
    # La cible datée t est le rendement réalisé de t à t + 1 semaine
    assert np.allclose(data["target"].values, rend.values[1:len(data) + 1])


def test_validation_entierement_avant_le_test():
    from Function.functions_model import forecast_rows
    n, ratio = 1143, (1143 - 260 + 0.5) / 1143
    val, test = forecast_rows(n, "validation", ratio), forecast_rows(n, "test", ratio)
    assert val.max() < test.min() and test.min() == 883 and len(test) == 260


## ---- modèles de rendement de l'ancien projet (fenêtre croissante) ----
@pytest.mark.parametrize("methode", ["Linear", "Stepwise", "PCA", "Lasso", "Random_Forest"])
def test_modeles_de_rendement_ignorent_le_futur(methode):
    from Function.functions_model import build_walk_forward_model, forecast_rows
    n, p = 110, 6
    idx = jeudis(n)
    cols = ["lag_return"] + [f"x{j}" for j in range(p - 1)]
    X = pd.DataFrame(RNG.standard_normal((n, p)), index=idx, columns=cols)
    y = pd.Series(RNG.standard_normal(n), index=idx)
    ratio = (n - 20 + 0.5) / n
    rows = forecast_rows(n, "validation", ratio)
    r = rows[len(rows) // 2]  # date de coupure au milieu de la validation
    X2, y2 = X.copy(), y.copy()
    y2.iloc[r:] = RNG.standard_normal(n - r)          # cibles réalisées après la date r
    X2.iloc[r + 1:] = RNG.standard_normal((n - r - 1, p))  # variables des semaines suivantes
    a = build_walk_forward_model(X, y, methode, "validation", ratio)
    b = build_walk_forward_model(X2, y2, methode, "validation", ratio)
    connus = rows <= r
    assert np.allclose(a["predictions"][connus], b["predictions"][connus])


## ---- volatilité : GARCH et HAR ----
def test_garch_ignore_le_futur():
    from Function.functions_model import build_walk_forward_garch_model
    n = 260
    idx = jeudis(n)
    rend = pd.Series(0.01 * RNG.standard_normal(n), index=idx)
    rv = pd.Series(0.01 + np.abs(0.005 * RNG.standard_normal(n)), index=idx)
    dates = idx[200:230]
    coupe = dates[15]
    rend2 = rend.copy()
    rend2[rend2.index >= coupe] = 0.05 * RNG.standard_normal((rend2.index >= coupe).sum())
    a = build_walk_forward_garch_model(rend, rv, dates)["predictions"]
    b = build_walk_forward_garch_model(rend2, rv, dates)["predictions"]
    connus = dates <= coupe
    assert np.allclose(a[connus], b[connus])


def test_har_ignore_le_futur():
    from e2_volatilite import har_forecasts
    n = 200
    idx = jeudis(n)
    rv = pd.Series(0.01 + np.abs(0.005 * RNG.standard_normal(n)), index=idx)
    dates = idx[150:180]
    coupe = dates[10]
    rv2 = rv.copy()
    rv2[rv2.index > coupe] = 0.02 + np.abs(0.01 * RNG.standard_normal((rv2.index > coupe).sum()))
    a, b = har_forecasts(rv, dates, idx[0]), har_forecasts(rv2, dates, idx[0])
    connus = dates <= coupe
    assert np.allclose(a[connus], b[connus])


## ---- méta-classifieur ----
def test_meta_classifieur_ignore_le_futur():
    from Function.functions_strategy import meta_expanding_filtered_returns, strategy_legs
    n_val, n_test = 120, 40
    idx = jeudis(n_val + n_test)
    pred = pd.DataFrame(RNG.standard_normal((len(idx), 5)), index=idx, columns=PAIRS)
    actual = pd.DataFrame(RNG.standard_normal((len(idx), 5)), index=idx, columns=PAIRS)
    funding = pd.Series(0.0005, index=idx)
    val_legs = strategy_legs(pred.iloc[:n_val], actual.iloc[:n_val])
    p_t, a_t = pred.iloc[n_val:], actual.iloc[n_val:]
    coupe = p_t.index[20]
    a2 = a_t.copy()
    a2[a2.index >= coupe] = RNG.standard_normal(((a2.index >= coupe).sum(), 5))
    da = meta_expanding_filtered_returns(p_t, a_t, val_legs, 0.5, 0.5, funding)["decisions"]
    db = meta_expanding_filtered_returns(p_t, a2, val_legs, 0.5, 0.5, funding)["decisions"]
    connus = da["Date"] <= coupe
    assert np.allclose(da.loc[connus, "Probability"], db.loc[connus, "Probability"])
    assert (da.loc[connus, "Accept"] == db.loc[connus, "Accept"]).all()


def test_probabilites_du_meta_en_fenetre_croissante():
    from e3_meta import expanding_probs
    Xv, yv = RNG.standard_normal((150, 3)), RNG.integers(0, 2, 150)
    Xt, yt = RNG.standard_normal((40, 3)), RNG.integers(0, 2, 40)
    k = 15
    yt2 = yt.copy()
    yt2[k:] = 1 - yt2[k:]  # étiquettes des jambes k et suivantes inversées
    a, b = expanding_probs(Xv, yv, Xt, yt), expanding_probs(Xv, yv, Xt, yt2)
    assert np.allclose(a[:k + 1], b[:k + 1])


## ---- validation croisée temporelle (étape 1.2) ----
def test_plis_temporels_avec_tampon():
    from e1_2_cv_lambda import GAP, temporal_folds
    n = 400
    for tr, va in temporal_folds(n, "forward"):
        assert tr.max() < va.min() - GAP + 1
    for tr, va in temporal_folds(n, "blocs"):
        ecart = np.min(np.abs(tr[:, None] - va[None, :]))
        assert ecart > GAP


## ---- réseaux d'Ulrich ----
def test_standardisation_sur_l_entrainement_seulement():
    from Function.functions_nn import standardize
    X = RNG.standard_normal((100, 5, 4))
    X2 = X.copy()
    X2[60:] = 50 + 10 * RNG.standard_normal((40, 5, 4))
    assert np.allclose(standardize(X, 60)[:60], standardize(X2, 60)[:60])


@pytest.mark.parametrize("arch", ["mlp", "gru"])
def test_reseaux_ignorent_le_futur(arch):
    from Function.functions_nn import fit_model, predict
    T, P, F = 120, 5, 6
    X = RNG.standard_normal((T, P, F))
    z = RNG.standard_normal((T, P))
    train, bloc = 90, np.arange(90, 100)
    cfg = {"arch": arch, "loss": "mse", "hidden": (8,) if arch == "mlp" else 8, "dropout": 0.1,
           "weight_decay": 1e-4, "lr": 1e-3, "seq_len": 4}
    X2, z2 = X.copy(), z.copy()
    z2[train:] = RNG.standard_normal((T - train, P))          # cibles réalisées après l'entraînement
    X2[bloc[-1] + 1:] = RNG.standard_normal((T - bloc[-1] - 1, P, F))  # semaines après le bloc
    preds = []
    for XX, zz in ((X, z), (X2, z2)):
        model, Xs, _, _ = fit_model(XX, zz, train, cfg, seed=0, max_epochs=5)
        preds.append(predict(model, Xs, bloc))
    assert np.allclose(preds[0], preds[1])


## ---- LSTM (étape 5) ----
def test_lstm_ignore_le_futur():
    from e5_lstm import fit_predict_lstm
    T, F = 150, 6
    Z, Y = RNG.standard_normal((T, F)), RNG.standard_normal((T, 5))
    train, bloc = 110, np.arange(110, 120)
    Z2, Y2 = Z.copy(), Y.copy()
    Y2[train:] = RNG.standard_normal((T - train, 5))
    Z2[bloc[-1] + 1:] = RNG.standard_normal((T - bloc[-1] - 1, F))
    a, _ = fit_predict_lstm(Z, Y, train, bloc, 8, 4, 0)
    b, _ = fit_predict_lstm(Z2, Y2, train, bloc, 8, 4, 0)
    assert np.allclose(a, b)


## ---- GARCH des contrôles (phase 2, avec le repli de l'amendement A2) ----
def test_garch_des_controles_ignore_le_futur():
    import e9_controles as e
    n = e.FIN
    idx = jeudis(n, "2004-09-16")
    r = 0.01 * RNG.standard_normal(n)   # rendements indépendants : le repli peut s'activer
    coupe = e.VAL0 + 50
    r2 = r.copy()
    r2[coupe:] = 0.05 * RNG.standard_normal(n - coupe)
    a, b = e.garch_sigma(r, idx)[0], e.garch_sigma(r2, idx)[0]
    k = coupe - e.VAL0   # prévisions jusqu'à la date de coupure incluse
    assert np.allclose(a[:k + 1], b[:k + 1])
