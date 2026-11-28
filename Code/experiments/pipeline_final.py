"""Pipeline du projet final : prévisions, choix et évaluation, avec les périodes en paramètre.

Pré-enregistrement (docs/PREENREGISTREMENT.md), amendement A3. Ce module est la seule
implémentation du protocole :
  * la phase 3 l'appelle avec REPETITION : choix sur les lignes 529-705, évaluation sur 706-882 ;
  * le script final de la phase 5 l'appellera avec FINALE : choix sur 529-882, évaluation sur 883-1142.
Toutes les données passent par protection.py : en mode verrouillé, aucune semaine de test n'existe.

Trois couches :
  1. prévisions en fenêtre croissante (mises en cache par période) ;
  2. règles de choix, appliquées à la période de sélection seulement ;
  3. évaluation sur la période d'évaluation (voir evaluation_finale.py)."""
import pickle
import sys
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge, RidgeCV

import protection as pr
from common import EXP, LEARNED, PAIRS, PENALIZED

sys.path.insert(0, str(pr.ROOT))
from Code.nn_classification import base_rates, ensemble_probs, log_losses  # noqa: E402
from Code.nn_classification import grid as grille_classifieur  # noqa: E402
from Code.nn_classification import run as run_classifieur  # noqa: E402
from Code.nn_experiments import FAMILIES, REFIT_EVERY, run_walk_forward, weekly_ic  # noqa: E402
from Code.nn_experiments import grid as grille_reseaux  # noqa: E402
from Function.functions_model import (build_walk_forward_garch_model,  # noqa: E402
                                      fit_predict_model, regression_metrics)
from Function.functions_nn import (add_pair_onehot, refit_blocks, standardize,  # noqa: E402
                                   walk_forward_task)
from e1_2_cv_lambda import walk_forward as walk_forward_lambda  # noqa: E402
from e1_3_rf_tuning import GRID as GRILLE_FORET  # noqa: E402
from e1_4_combinaison import stacking_weights  # noqa: E402
from e2_volatilite import VOL_MODELS, har_forecasts, qlike  # noqa: E402

ORIGINE = ["Naive", "Linear", "Stepwise", "Lasso", "Ridge", "Elastic_Net", "Random_Forest", "PCA"]
SCHEMAS = ["aleatoire", "blocs", "forward"]
GRAINES = list(range(10))          # forêt réglée et réseaux (section 5)
GRAINES_GRILLE = list(range(5))    # grilles d'Ulrich (5 graines)
N_ARBRES = 500
ALPHAS_RIDGE = np.logspace(-1, 5, 25)
PLIS, TAMPON = 5, 26


@dataclass(frozen=True)
class Periodes:
    debut_sel: int     # première semaine prévue (fin de l'entraînement initial)
    debut_eval: int    # première semaine évaluée
    fin_eval: int      # fin (exclue) de la période évaluée

    @property
    def nom(self):
        return f"{self.debut_sel}_{self.debut_eval}_{self.fin_eval}"

    @property
    def lignes(self):
        """Toutes les semaines prévues : sélection puis évaluation."""
        return np.arange(self.debut_sel, self.fin_eval)

    @property
    def sel(self):
        """Positions de la période de sélection dans `lignes`."""
        return slice(0, self.debut_eval - self.debut_sel)

    @property
    def ev(self):
        return slice(self.debut_eval - self.debut_sel, None)


REPETITION = Periodes(529, 706, 883)
FINALE = Periodes(529, 883, 1143)
CACHE = EXP / "E10_pipeline" / "cache"


def en_cache(P, nom, fonction):
    """Résultat en cache pour la période P (calculé une seule fois)."""
    if P.fin_eval > 883:
        pr.exiger_deverrouillage("les prévisions de la période finale")
    chemin = CACHE / P.nom / f"{nom}.pkl"
    if chemin.exists():
        with open(chemin, "rb") as f:
            return pickle.load(f)
    t0 = time.time()
    out = fonction()
    chemin.parent.mkdir(parents=True, exist_ok=True)
    with open(chemin, "wb") as f:
        pickle.dump(out, f)
    print(f"[{P.nom}/{nom}] {time.time() - t0:.0f} s", flush=True)
    return out


## ---- données ----
def donnees(P):
    """Toutes les entrées, lues par protection.py, avec des contrôles d'alignement."""
    fr, pn = pr.frames(), pr.panel()
    n = len(fr[PAIRS[0]]["y"])
    assert P.fin_eval <= n, "la période demandée dépasse les données accessibles"
    dates = fr[PAIRS[0]]["dates"]
    assert list(pn["pairs"]) == PAIRS
    assert pd.DatetimeIndex(pn["dates"]).equals(dates)
    assert all(fr[p]["dates"].equals(dates) for p in PAIRS)
    y = np.column_stack([fr[p]["y"] for p in PAIRS])
    assert np.array_equal(pn["ret"], y) and np.allclose(pn["z"], pn["ret"] / pn["vol"])
    rv = pr.volatilite_realisee()
    cible_vol = rv.shift(-1).reindex(dates[P.lignes])     # volatilité réalisée de la semaine suivante
    assert not cible_vol.isna().any().any()
    dff = pr.financement()
    assert dates[P.lignes].isin(dff.index).all()
    return {"fr": fr, "pn": pn, "dates": dates, "y": y, "rv": rv, "dff": dff,
            "cible_vol": cible_vol[PAIRS].values}


## ---- 1. prévisions ----
def _classique(X, y, cols, methode, lignes):
    return np.array([fit_predict_model(X[:i], y[:i], X[i:i + 1], methode, cols) for i in lignes])


def _foret(X, y, lignes, feuille, mtry, graine):
    out = np.empty(len(lignes))
    for k, i in enumerate(lignes):
        m = RandomForestRegressor(n_estimators=N_ARBRES, min_samples_leaf=feuille, max_features=mtry,
                                  bootstrap=True, random_state=graine, n_jobs=1)
        out[k] = m.fit(X[:i], y[:i]).predict(X[i:i + 1])[0]
    return out


def _empiler(taches, res, n):
    """Résultats de tâches (devise, clé...) -> {clé: matrice semaines × devises}."""
    out = {}
    for t, r in zip(taches, res):
        cle = t[1:] if len(t) > 2 else t[1]
        out.setdefault(cle, np.zeros((n, len(PAIRS))))[:, PAIRS.index(t[0])] = r
    return out


def prev_classiques(P, d):
    """Les 8 méthodes de l'ancien projet, réestimées chaque semaine (sélection + évaluation)."""
    def calc():
        taches = [(p, m) for p in PAIRS for m in ORIGINE]
        taches.sort(key=lambda t: t[1] not in ("Random_Forest", "Stepwise"))
        res = Parallel(n_jobs=-1)(delayed(_classique)(d["fr"][p]["X"], d["fr"][p]["y"],
                                                       d["fr"][p]["columns"], m, P.lignes)
                                  for p, m in taches)
        return _empiler(taches, res, len(P.lignes))
    return en_cache(P, "classiques", calc)


def prev_lambda_temporel(P, d):
    """Lasso, Ridge et Elastic net avec λ choisi par blocs ou par forward-chaining (étape 1.2)."""
    def calc():
        taches = [(p, m, s) for p in PAIRS for m in PENALIZED for s in ("blocs", "forward")]
        res = Parallel(n_jobs=-1)(delayed(walk_forward_lambda)(d["fr"][p]["X"], d["fr"][p]["y"],
                                                               P.lignes, m, s)
                                  for p, m, s in taches)
        return _empiler(taches, [r[0] for r in res], len(P.lignes))
    return en_cache(P, "lambda_temporel", calc)


def prev_foret_grille(P, d):
    """Les 12 réglages de l'étape 1.3 (graine 123), sur la période de sélection seulement."""
    lignes = P.lignes[P.sel]

    def calc():
        taches = [(p, f, m) for p in PAIRS for (f, m) in GRILLE_FORET]
        taches.sort(key=lambda t: (-t[2], t[1]))
        res = Parallel(n_jobs=-1)(delayed(_foret)(d["fr"][p]["X"], d["fr"][p]["y"], lignes, f, m, 123)
                                  for p, f, m in taches)
        return _empiler(taches, res, len(lignes))
    return en_cache(P, "foret_grille", calc)


def prev_foret_reglee(P, d, reglage):
    """Forêt au réglage retenu, 10 graines, sélection + évaluation."""
    f, m = reglage

    def calc():
        taches = [(p, g) for p in PAIRS for g in GRAINES]
        res = Parallel(n_jobs=-1)(delayed(_foret)(d["fr"][p]["X"], d["fr"][p]["y"], P.lignes, f, m, g)
                                  for p, g in taches)
        return {"reglage": reglage, "graines": _empiler(taches, res, len(P.lignes))}
    return en_cache(P, f"foret_reglee_{f}_{m}", calc)


def prev_volatilite(P, d):
    """GARCH(1,1), HAR, volatilité réalisée de la semaine passée, écart-type sur 12 semaines."""
    def calc():
        dates = d["dates"][P.lignes]
        start = d["dates"][0]
        res = Parallel(n_jobs=len(PAIRS))(delayed(build_walk_forward_garch_model)(
            pd.Series(d["fr"][p]["y"], index=d["dates"]), d["rv"][p].shift(-1), dates) for p in PAIRS)
        out = {"GARCH": np.column_stack([r["predictions"] for r in res]),
               "GARCH_echecs": int(sum(r["refit_failed"].sum() for r in res))}
        out["HAR"] = np.column_stack([har_forecasts(d["rv"][p], dates, start) for p in PAIRS])
        out["VR_derniere"] = d["rv"][PAIRS].reindex(dates).values
        out["Ecart_type_12"] = np.column_stack(
            [d["fr"][p]["X"][P.lignes, d["fr"][p]["columns"].index("vol_12")] for p in PAIRS])
        return out
    return en_cache(P, "volatilite", calc)


def _ridge_bloc(X, z, bloc, schema):
    """Ridge d'Ulrich (entrées standardisées, one-hot des devises, cible tronquée à ±4) pour un bloc."""
    n = int(bloc[0])
    Xs = add_pair_onehot(standardize(X, n))
    F = Xs.shape[-1]
    zc = np.clip(z, -4, 4)
    if schema == "RidgeCV":
        m = RidgeCV(alphas=ALPHAS_RIDGE).fit(Xs[:n].reshape(-1, F), zc[:n].reshape(-1))
        return bloc, m.predict(Xs[bloc].reshape(-1, F)).reshape(len(bloc), -1), float(m.alpha_)
    # forward-chaining : 5 plis, tampon de 26 semaines ; standardisation sur l'entraînement du pli
    blocs = np.array_split(np.arange(n), PLIS + 1)
    sse = np.zeros(len(ALPHAS_RIDGE))
    for k in range(1, PLIS + 1):
        fin_tr = max(int(blocs[k][0]) - TAMPON, 0)
        Xk = add_pair_onehot(standardize(X, fin_tr))
        xtr, ytr = Xk[:fin_tr].reshape(-1, F), zc[:fin_tr].reshape(-1)
        xte, yte = Xk[blocs[k]].reshape(-1, F), zc[blocs[k]].reshape(-1)
        for a, alpha in enumerate(ALPHAS_RIDGE):
            sse[a] += np.sum((yte - Ridge(alpha=alpha).fit(xtr, ytr).predict(xte)) ** 2)
    a_best = int(np.flatnonzero(sse <= sse.min())[-1])   # plus grande pénalité au minimum
    m = Ridge(alpha=ALPHAS_RIDGE[a_best]).fit(Xs[:n].reshape(-1, F), zc[:n].reshape(-1))
    return bloc, m.predict(Xs[bloc].reshape(-1, F)).reshape(len(bloc), -1), float(ALPHAS_RIDGE[a_best])


def prev_ridge_panel(P, d):
    """Ridge d'Ulrich sur le panel (33 variables), RidgeCV et forward-chaining, prévoit z."""
    def calc():
        X, z = d["pn"]["X"], d["pn"]["z"]
        blocs = refit_blocks(P.debut_sel, P.fin_eval, REFIT_EVERY)
        out = {}
        for schema in ("RidgeCV", "forward"):
            res = Parallel(n_jobs=-1)(delayed(_ridge_bloc)(X, z, b, schema) for b in blocs)
            pred = np.zeros((len(P.lignes), len(PAIRS)))
            for b, pz, _ in res:
                pred[b - P.debut_sel] = pz
            out[schema] = pred
            out[f"{schema}_alphas"] = [a for _, _, a in res]
        return out
    return en_cache(P, "ridge_panel", calc)


def prev_reseaux_grille(P, d):
    """Grille d'Ulrich (112 configurations, 5 graines), période de sélection seulement."""
    def calc():
        cfgs = grille_reseaux()
        preds = run_walk_forward(d["pn"]["X"], d["pn"]["z"], cfgs, P.debut_sel, P.debut_eval,
                                 GRAINES_GRILLE)
        ret = d["y"][P.debut_sel:P.debut_eval]
        res = []
        for c, cfg in enumerate(cfgs):
            ens = np.mean([preds[c][s] for s in GRAINES_GRILLE], axis=0)
            res.append(dict(cfg, ic=float(np.nanmean(weekly_ic(ens, ret)))))
        return {"cfgs": cfgs, "results": res}
    return en_cache(P, "reseaux_grille", calc)


def prev_reseaux(P, d, meilleurs, nom="reseaux", X=None, debut=None):
    """Configurations retenues, 10 graines : preds[famille][graine] (semaines × devises), en z."""
    X = d["pn"]["X"] if X is None else X
    debut = P.debut_sel if debut is None else debut

    def calc():
        noms = list(meilleurs)
        preds = run_walk_forward(X, d["pn"]["z"], [meilleurs[k] for k in noms], debut, P.fin_eval,
                                 GRAINES)
        return {k: preds[i] for i, k in enumerate(noms)}
    return en_cache(P, nom, calc)


def prev_reseaux_par_devise(P, d, cfg, nom, X):
    """Un réseau par devise (perte MSE), 10 graines, période d'évaluation seulement."""
    def calc():
        z = d["pn"]["z"]
        blocs = refit_blocks(P.debut_eval, P.fin_eval, REFIT_EVERY)
        taches = [(p, s, b) for p in range(len(PAIRS)) for s in GRAINES for b in blocs]
        res = Parallel(n_jobs=-1, batch_size=4)(
            delayed(walk_forward_task)(X[:, [p]], z[:, [p]], b, cfg, s) for p, s, b in taches)
        out = {s: np.zeros((P.fin_eval - P.debut_eval, len(PAIRS))) for s in GRAINES}
        for (p, s, _), (bloc, pz) in zip(taches, res):
            out[s][bloc - P.debut_eval, p] = pz[:, 0]
        return out
    return en_cache(P, nom, calc)


def prev_classifieur_grille(P, d):
    """Grille du classifieur d'Ulrich (48 configurations, 5 graines), période de sélection."""
    def calc():
        cfgs = grille_classifieur()
        preds = run_classifieur(d["pn"]["X"], d["pn"]["z"], cfgs, P.debut_sel, P.debut_eval,
                                GRAINES_GRILLE)
        zs = d["pn"]["z"][P.debut_sel:P.debut_eval]
        res = []
        for c, cfg in enumerate(cfgs):
            p_dir, p_mag = ensemble_probs(preds[c])
            b_dir, b_mag = base_rates(d["pn"]["z"], P.debut_sel, P.debut_eval, cfg["k"])
            ll, llb = log_losses(p_dir, p_mag, zs, cfg["k"]), log_losses(b_dir, b_mag, zs, cfg["k"])
            res.append(dict(cfg, skill_dir=1 - ll[0] / llb[0], skill_mag=1 - ll[1] / llb[1],
                            skill=1 - (ll[0] + ll[1]) / (llb[0] + llb[1])))
        return {"cfgs": cfgs, "results": res}
    return en_cache(P, "classifieur_grille", calc)


def prev_classifieur(P, d, meilleurs):
    """Configurations retenues du classifieur, 10 graines, sélection + évaluation (logits)."""
    def calc():
        noms = list(meilleurs)
        preds = run_classifieur(d["pn"]["X"], d["pn"]["z"], [meilleurs[k] for k in noms],
                                P.debut_sel, P.fin_eval, GRAINES)
        return {k: preds[i] for i, k in enumerate(noms)}
    return en_cache(P, "classifieur", calc)


## ---- 2. règles de choix (toujours sur la période de sélection) ----
def regle_mixt(y, prev):
    """Par devise, la méthode au meilleur R² (ancien projet)."""
    return {p: max(prev, key=lambda m: regression_metrics(y[:, j], prev[m][:, j])["r2"])
            for j, p in enumerate(PAIRS)}


def regle_schema(r2_par_schema):
    """Étape 1.2 : schéma au meilleur R² moyen (3 méthodes pénalisées × 5 devises)."""
    return max(r2_par_schema, key=r2_par_schema.get)


def regle_foret(r2_par_reglage):
    """Étape 1.3 : réglage au meilleur R² moyen sur les 5 devises."""
    return max(r2_par_reglage, key=r2_par_reglage.get)


def regle_volatilite(qlike_par_modele):
    """Étape 2 : plus petite QLIKE moyenne sur les 5 devises."""
    return min(qlike_par_modele, key=qlike_par_modele.get)


def regle_reseaux(resultats):
    """Ulrich : par famille, la configuration au meilleur IC moyen (ensemble de 5 graines)."""
    best = {}
    for arch, loss in FAMILIES:
        rows = [r for r in resultats if r["arch"] == arch and r["loss"] == loss]
        r = max(rows, key=lambda r: r["ic"])
        best[f"{arch}_{loss}"] = {k: v for k, v in r.items() if k not in ("ic", "ic_t")}
    return best


def regle_reseau_principal(ic_par_famille):
    """Section 2 : la famille dont l'ensemble de 10 graines a le meilleur IC moyen."""
    return max(ic_par_famille, key=ic_par_famille.get)


def regle_classifieur(resultats):
    """Ulrich : par (architecture, k), la configuration au meilleur gain de log-loss total."""
    best = {}
    for arch in ("mlp", "gru"):
        for k in (0.5, 1.0):
            rows = [r for r in resultats if r["arch"] == arch and r["k"] == k]
            r = max(rows, key=lambda r: r["skill"])
            best[f"{arch}_k{k}"] = {key: v for key, v in r.items() if not key.startswith("skill")}
    return best


def regle_filtre(skill_dir):
    """Section 2 : parmi MLP, GRU et leur ensemble, pour k = 0,5 et 1, le meilleur gain de
    log-loss de direction (ensemble de 10 graines)."""
    return max(skill_dir, key=skill_dir.get)


def r2_moyen(y, prev, colonnes=None):
    """R² moyen sur les devises (R² contre la moyenne de la période, comme l'ancien projet)."""
    return float(np.mean([regression_metrics(y[:, j], prev[:, j])["r2"] for j in range(y.shape[1])]))


def regle_combinaison(y, membres, naif):
    """Étape 4 (règle emboîtée) : sur la 1re moitié de la période de sélection, MIXT (parmi le naïf
    et les 7 membres) et les poids du stacking ; le gagnant est le meilleur R² moyen sur la
    2e moitié, parmi MIXT, stacking et Moyenne."""
    h = len(y) // 2
    cands = {"Naive": naif, **membres}
    r2s = {"MIXT": [], "Stacking": [], "Moyenne": []}
    for j in range(len(PAIRS)):
        mixt = max(cands, key=lambda m: regression_metrics(y[:h, j], cands[m][:h, j])["r2"])
        F = np.column_stack([membres[m][:, j] for m in LEARNED])
        w = stacking_weights(F[:h], y[:h, j])
        r2s["MIXT"].append(regression_metrics(y[h:, j], cands[mixt][h:, j])["r2"])
        r2s["Stacking"].append(regression_metrics(y[h:, j], F[h:] @ w)["r2"])
        r2s["Moyenne"].append(regression_metrics(y[h:, j], F[h:].mean(axis=1))["r2"])
    moyennes = {k: float(np.mean(v)) for k, v in r2s.items()}
    return max(moyennes, key=moyennes.get), moyennes


def probas_filtre(logits, nom):
    """Probabilités de direction (semaines × devises × 3) d'un filtre : mlp_k*, gru_k* ou ens_k*."""
    arch, k = nom.split("_k")
    if arch == "ens":
        a, b = ensemble_probs(logits[f"mlp_k{k}"])[0], ensemble_probs(logits[f"gru_k{k}"])[0]
        return (a + b) / 2
    return ensemble_probs(logits[nom])[0]


def gains_direction(logits, z, P):
    """Gain de log-loss de direction de chaque filtre candidat sur la période de sélection."""
    out = {}
    for k in (0.5, 1.0):
        b_dir, b_mag = base_rates(z, P.debut_sel, P.debut_eval, k)
        zs = z[P.debut_sel:P.debut_eval]
        for arch in ("mlp", "gru", "ens"):
            nom = f"{arch}_k{k}"
            p_dir = probas_filtre(logits, nom)[P.sel]
            ll = log_losses(p_dir, np.full(p_dir.shape[:2], 0.5), zs, k)[0]
            llb = log_losses(b_dir, b_mag, zs, k)[0]
            out[nom] = 1 - ll / llb
    return out


def prevision_combinaison(R):
    """Prévision de la chaîne mise à jour : la combinaison retenue, réajustée sur toute la période
    de sélection (étape 4, updated_forecasts)."""
    P, ys = R["P"], R["y"][R["P"].sel]
    comb, M = R["choix"]["combinaison"], R["membres"]
    if comb == "Moyenne":
        return R["moyenne"]
    out = np.zeros_like(R["moyenne"])
    cands = {"Naive": R["classiques"]["Naive"], **M}
    for j in range(len(PAIRS)):
        if comb == "MIXT":
            m = max(cands, key=lambda m: regression_metrics(ys[:, j], cands[m][P.sel, j])["r2"])
            out[:, j] = cands[m][:, j]
        else:
            F = np.column_stack([M[m][:, j] for m in LEARNED])
            out[:, j] = F @ stacking_weights(F[P.sel], ys[:, j])
    return out


## ---- 3. assemblage des prévisions et des choix ----
def tout_calculer(P):
    """Calcule (ou relit) toutes les prévisions et applique toutes les règles de choix sur la
    période de sélection. Renvoie un dictionnaire complet pour l'évaluation."""
    d = donnees(P)
    y = d["y"][P.lignes]
    ys = y[P.sel]
    cl = prev_classiques(P, d)
    lt = prev_lambda_temporel(P, d)
    choix = {}

    # MIXT (ancien projet) : 8 méthodes d'origine
    choix["mixt"] = regle_mixt(ys, {m: cl[m][P.sel] for m in ORIGINE})
    mixt = np.column_stack([cl[choix["mixt"][p]][:, j] for j, p in enumerate(PAIRS)])

    # Schéma de CV de λ (étape 1.2)
    penal = {"aleatoire": {m: cl[m] for m in PENALIZED},
             **{s: {m: lt[(m, s)] for m in PENALIZED} for s in ("blocs", "forward")}}
    r2_schema = {s: float(np.mean([r2_moyen(ys, penal[s][m][P.sel]) for m in PENALIZED]))
                 for s in SCHEMAS}
    choix["schema_cv"] = regle_schema(r2_schema)

    # Réglage de la forêt (étape 1.3), puis 10 graines
    fg = prev_foret_grille(P, d)
    r2_foret = {cfg: r2_moyen(ys, fg[cfg]) for cfg in GRILLE_FORET}
    choix["foret"] = regle_foret(r2_foret)
    fo = prev_foret_reglee(P, d, choix["foret"])
    foret_graines = fo["graines"]
    foret = np.mean([foret_graines[g] for g in GRAINES], axis=0)

    # Membres mis à jour et Moyenne
    membres = {m: cl[m] for m in ["Linear", "Stepwise", "PCA"]}
    membres.update({m: penal[choix["schema_cv"]][m] for m in PENALIZED})
    membres["Random_Forest"] = foret
    moyenne = np.mean([membres[m] for m in LEARNED], axis=0)

    # Combinaison de la chaîne mise à jour (règle emboîtée de l'étape 4)
    choix["combinaison"], r2_comb = regle_combinaison(ys, {m: membres[m][P.sel] for m in LEARNED},
                                                      cl["Naive"][P.sel])

    # Volatilité
    vol = prev_volatilite(P, d)
    cv = d["cible_vol"]
    q = {m: float(np.mean([qlike(cv[P.sel, j], vol[m][P.sel, j]).mean() for j in range(len(PAIRS))]))
         for m in VOL_MODELS}
    choix["volatilite"] = regle_volatilite(q)

    # Ridge d'Ulrich
    rp = prev_ridge_panel(P, d)

    # Réseaux : grille, familles, réseau principal
    rg = prev_reseaux_grille(P, d)
    meilleurs = regle_reseaux(rg["results"])
    choix["reseaux_config"] = meilleurs
    nn = prev_reseaux(P, d, meilleurs)
    ens = {f: np.mean([nn[f][s] for s in GRAINES], axis=0) for f in nn}
    ic_sel = {f: float(np.nanmean(weekly_ic(ens[f][P.sel], ys))) for f in ens}
    choix["reseau_principal"] = regle_reseau_principal(ic_sel)          # chaîne réseau (section 2)
    choix["reseau_h1"] = regle_reseau_principal(                          # H1 (amendement A4)
        {f: v for f, v in ic_sel.items() if f.endswith("_mse")})

    # Classifieur et filtre non circulaire
    cg = prev_classifieur_grille(P, d)
    choix["classifieur_config"] = regle_classifieur(cg["results"])
    lg = prev_classifieur(P, d, choix["classifieur_config"])
    gains = gains_direction(lg, d["pn"]["z"], P)
    choix["filtre"] = regle_filtre(gains)

    scores_sel = {"r2_schema": r2_schema, "r2_foret": {f"{a}_{b}": v for (a, b), v in r2_foret.items()},
                  "r2_combinaison": r2_comb, "qlike": q, "ic_reseaux": ic_sel,
                  "gain_direction": gains,
                  "r2_mixt": {p: {m: regression_metrics(ys[:, j], cl[m][P.sel, j])["r2"]
                                  for m in ORIGINE} for j, p in enumerate(PAIRS)},
                  "grille_reseaux": rg["results"], "grille_classifieur": cg["results"]}
    return {"P": P, "d": d, "y": y, "choix": choix, "scores_sel": scores_sel,
            "classiques": cl, "penal": penal, "membres": membres, "mixt": mixt, "moyenne": moyenne,
            "foret": foret, "foret_graines": foret_graines, "vol": vol, "ridge_panel": rp,
            "reseaux": nn, "reseaux_ens": ens, "classifieur": lg}
