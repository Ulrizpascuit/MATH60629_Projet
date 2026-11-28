"""Phase 2 — Contrôles du pipeline (docs/PREENREGISTREMENT.md, section 6).

Partie A : effet minimal détectable (EMD) avec 260 semaines, à 5 % unilatéral et 80 % de puissance.
  * Sharpe : erreur type de Lo (2002), hypothèse de rendements indépendants.
  * AUC : erreur type de Hanley et McNeil (1982) ; nombre de jambes de test estimé par la proportion
    de semaines tradées sur la validation.
  * R²_OS (5 devises réunies, contre la marche aléatoire) : simulation sur les données hors test, avec
    la prévision « oracle » f = β × macd standardisé et un bruit égal aux vrais rendements mélangés dans
    le temps. L'oracle connaît le vrai β : c'est donc une borne inférieure de l'effet détectable par un
    modèle estimé (les courbes de puissance de la partie B mesurent le cas réel).
Partie B : signal planté et cible permutée (pré-enregistrement, section 6 et amendement A1).
  * Cible simulée : β × macd standardisé + vraie cible mélangée dans le temps (devises ensemble),
    pour un R² de 0 % (cible permutée), 1 %, 2 % et 5 %, 10 tirages par force.
  * Prévisions en fenêtre croissante sur la validation, comme le vrai pipeline : modèles linéaires et
    forêts réestimés chaque semaine, réseau principal (MLP-MSE, 10 graines) toutes les 13 semaines.
  * MIXT choisi et méta-classifieur entraîné sur la 1re moitié de la validation ; toutes les familles
    évaluées sur la 2e moitié.
  * Détection : statistique de H1 (5 devises réunies, contre la marche aléatoire, unilatérale, 5 %).
  * Amendement A5 : statistiques de stats_communes.py (Clark-West avec l'erreur type de Newey-West ;
    l'ancienne version à erreur type simple est gardée pour comparaison), test secondaire sur l'IC de
    rang, et prévisions de chaque tirage gardées dans le cache.

Toutes les données passent par protection.py : aucune semaine de test n'est accessible.
Usage : .venv/bin/python Code/experiments/e9_controles.py [emd] [controles] [synthese] [--essai]
Sorties : experiments/E9_controles/"""
import json
import pickle
import sys
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import optimize, stats
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import roc_auc_score

import protection as pr
import stats_communes as sc
from common import PAIRS, out_dir, write_environment

sys.path.insert(0, str(pr.ROOT))
from Code.nn_experiments import best_configs, run_walk_forward  # noqa: E402
from Function.functions_model import (  # noqa: E402
    fit_garch, fit_predict_model, garch_filter, regression_metrics)
from Function.functions_strategy import META_X, strategy_legs  # noqa: E402
from e3_meta import expanding_probs  # noqa: E402

DEST = out_dir("E9_controles")
T_TEST, ALPHA, POWER, SEED = 260, 0.05, 0.80, 123
Z = stats.norm.ppf(1 - ALPHA) + stats.norm.ppf(POWER)


## ---- partie A : effet minimal détectable ----
def emd_sharpe(T=T_TEST):
    """Plus petit Sharpe annualisé détectable : SR = Z × se(SR), se de Lo (2002) en hebdomadaire."""
    f = lambda sr: sr - Z * np.sqrt((1 + sr ** 2 / 2) / T)  # noqa: E731
    sr_w = optimize.brentq(f, 1e-6, 2.0)
    return sr_w * np.sqrt(52)


def se_auc(a, n1, n2):
    """Erreur type de l'AUC (Hanley et McNeil, 1982)."""
    q1, q2 = a / (2 - a), 2 * a ** 2 / (1 + a)
    return np.sqrt((a * (1 - a) + (n1 - 1) * (q1 - a ** 2) + (n2 - 1) * (q2 - a ** 2)) / (n1 * n2))


def emd_auc(n_legs):
    """Plus petite AUC détectable contre 0,5 : rejet si (Â − 0,5) / se0 > z_α, puissance 80 %."""
    n1 = n2 = n_legs / 2
    se0 = se_auc(0.5, n1, n2)
    f = lambda a: (a - 0.5 - stats.norm.ppf(1 - ALPHA) * se0) / se_auc(a, n1, n2) - stats.norm.ppf(POWER)  # noqa: E731
    return optimize.brentq(f, 0.5001, 0.99)


def jambes_par_cote():
    """Nombre de jambes de test attendu par côté : 260 × proportion de semaines tradées en validation
    (règle d'origine, prévisions MIXT de validation)."""
    vsm = pr.reference()["validation_sharpe_models"]["MIXT"]
    pred = pd.concat({p: pd.Series(vsm[p]["predictions"]) for p in PAIRS}, axis=1).values
    part = float(np.mean(pred.max(axis=1) > 0))
    return part, T_TEST * part


def donnees_hors_test():
    """Rendements cibles et macd standardisé, lignes hors test, 5 devises (T × 5)."""
    fr = pr.frames()
    y = np.column_stack([fr[p]["y"] for p in PAIRS])
    x = np.column_stack([fr[p]["X"][:, fr[p]["columns"].index("macd")] for p in PAIRS])
    x = (x - x.mean(0)) / x.std(0)
    return y, x


def puissance_oracle(r2, y, x, n_sim=500, rng=None):
    """Part des simulations où la prévision oracle bat la marche aléatoire (Clark-West, 5 devises
    réunies, 260 semaines consécutives tirées au hasard)."""
    detect = 0
    for _ in range(n_sim):
        noise = y[rng.permutation(len(y))]                      # semaines mélangées, devises ensemble
        beta = np.sqrt(r2 / (1 - r2)) * noise.std(0)            # x est standardisé
        start = rng.integers(0, len(y) - T_TEST)
        sl = slice(start, start + T_TEST)
        f = beta * x[sl]
        r = f + noise[sl]
        adj = (r ** 2 - ((r - f) ** 2 - f ** 2)).mean(axis=1)    # Clark-West, référence nulle
        t = adj.mean() / (adj.std(ddof=1) / np.sqrt(T_TEST))
        detect += t > stats.norm.ppf(1 - ALPHA)
    return detect / n_sim


def emd_r2os(n_sim=2000):
    """Courbe de puissance de l'oracle, une graine fixe par point de la grille ; le R² minimal est
    interpolé linéairement au seuil de 80 %."""
    y, x = donnees_hors_test()
    grille = [0.001, 0.0025, 0.005, 0.0075, 0.01, 0.0125, 0.015, 0.02, 0.03, 0.05]
    courbe = {r2: puissance_oracle(r2, y, x, n_sim=n_sim, rng=np.random.default_rng(SEED + i))
              for i, r2 in enumerate(grille)}
    r2s, puis = np.array(list(courbe)), np.array(list(courbe.values()))
    return courbe, float(np.interp(POWER, puis, r2s))


def partie_emd():
    part, n = jambes_par_cote()
    courbe, r2_min = emd_r2os()
    res = {
        "sharpe_annualise_minimal": round(emd_sharpe(), 3),
        "proportion_semaines_tradees_validation": round(part, 3),
        "jambes_de_test_par_cote": round(n, 1),
        "auc_minimale": round(emd_auc(n), 3),
        "r2_os_minimal_oracle": round(r2_min, 4),
        "courbe_puissance_oracle": {f"{k:.4f}": v for k, v in courbe.items()},
        "hypotheses": "5 % unilatéral, puissance 80 %, 260 semaines de test",
    }
    (DEST / "effet_minimal_detectable.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print(json.dumps(res, indent=2, ensure_ascii=False))


## ---- partie B : signal planté et cible permutée ----
VAL0, MID, FIN = 529, 706, 883          # 1re moitié : 529-705 ; 2e moitié : 706-882
FORCES = [0.0, 0.01, 0.02, 0.05]
N_TIRAGES = 10
ORIGINE = ["Naive", "Linear", "Stepwise", "Lasso", "Ridge", "Elastic_Net", "Random_Forest", "PCA"]
MEMBRES = ["Linear", "Stepwise", "PCA", "Lasso", "Ridge", "Elastic_Net", "RF_reglee"]
CACHE = DEST / "cache"


def cible_simulee(y, x, r2, rng):
    """β × macd standardisé + vraie cible mélangée dans le temps (devises ensemble)."""
    bruit = y[rng.permutation(len(y))]
    beta = np.sqrt(r2 / (1 - r2)) * bruit.std(0) if r2 > 0 else np.zeros(y.shape[1])
    return beta * x + bruit


def predire(X, y, cols, methode, graine, n_arbres):
    """Prévisions des lignes VAL0..FIN-1, chaque modèle réestimé chaque semaine sur les lignes < i."""
    out = np.empty(FIN - VAL0)
    for k, i in enumerate(range(VAL0, FIN)):
        if methode == "RF_reglee":   # réglage de l'étape 1.3
            m = RandomForestRegressor(n_estimators=n_arbres, min_samples_leaf=25, max_features=3,
                                      bootstrap=True, random_state=graine, n_jobs=1)
        elif methode == "Random_Forest":   # réglage de l'ancien projet
            m = RandomForestRegressor(n_estimators=n_arbres,
                                      max_features=int(np.floor(np.sqrt(X.shape[1]))),
                                      min_samples_split=6, bootstrap=True, random_state=graine, n_jobs=1)
        else:
            out[k] = fit_predict_model(X[:i], y[:i], X[i:i + 1], methode, cols)
            continue
        out[k] = m.fit(X[:i], y[:i]).predict(X[i:i + 1])[0]
    return out


def garch_sigma(r, dates):
    """Volatilité prévue par le GARCH(1,1) en fenêtre croissante, comme build_walk_forward_garch_model
    (mêmes dates d'entraînement, mêmes paramètres repris quand une réestimation échoue), avec le repli
    de l'amendement A2 : tant qu'aucune estimation n'a convergé, la prévision est l'écart-type des
    rendements passés, limite du GARCH sans regroupement de volatilité. Renvoie (σ̂, semaines de repli,
    réestimations échouées)."""
    rd, x_all = np.asarray(dates.values), np.asarray(r) * 100
    cibles = dates[VAL0:FIN]
    sigma, theta, replis, echecs = np.empty(len(cibles)), None, 0, 0
    for k, date in enumerate(cibles):
        # r(t) = rendement de t à t+1, connu seulement à t+1 : strictement avant la date prévue
        train = x_all[:int(np.sum(rd < np.datetime64(date)))]
        nouveau, ok = fit_garch(train, start=theta)
        if ok:
            theta = nouveau
        else:
            echecs += 1
        if theta is None:
            sigma[k] = train.std(ddof=1) / 100
            replis += 1
            continue
        s2 = theta[1] + theta[2] * (train[-1] - theta[0]) ** 2 + theta[3] * garch_filter(theta, train)
        sigma[k] = np.sqrt(s2) / 100
    return sigma, replis, echecs


def cw_erreur_type_simple(y, f):
    """Clark-West de la première exécution (erreur type simple), gardé pour comparaison (A5)."""
    adj = (y ** 2 - ((y - f) ** 2 - f ** 2)).mean(axis=1)
    t = adj.mean() / (adj.std(ddof=1) / np.sqrt(len(adj)))
    return float(1 - stats.norm.cdf(t))


def test_h1(y, f, cw):
    """R²_OS (5 devises réunies, contre la marche aléatoire) et valeur p unilatérale (section 5) :
    Clark-West (Newey-West) pour MIXT, Diebold-Mariano HLN sinon."""
    r2os = sc.r2_os(y, f)
    if cw:
        return r2os, sc.clark_west(y, f)[1]
    return r2os, sc.diebold_mariano(((y - f) ** 2).mean(axis=1), (y ** 2).mean(axis=1), cote="moins")[1]


def test_ic(y, f):
    """Test secondaire de H1 sur l'IC de rang (A5) : IC moyen et valeur p unilatérale (Newey-West)."""
    ic = sc.ic_hebdo(f, y)
    ic = np.where(np.isnan(ic), 0.0, ic)
    t, _ = sc.t_newey_west(ic)
    return float(ic.mean()), float(1 - stats.norm.cdf(t))


def auc_et_permutation(Xv, yv, Xt, yt, n_perm, rng):
    obs = roc_auc_score(yt, expanding_probs(Xv, yv, Xt, yt))
    tous = np.concatenate([yv, yt])
    perm = []
    for _ in range(n_perm):
        z = rng.permutation(tous)
        perm.append(roc_auc_score(z[len(yv):], expanding_probs(Xv, z[:len(yv)], Xt, z[len(yv):])))
    return float(obs), float((1 + np.sum(np.array(perm) >= obs)) / (1 + n_perm))


def un_passage(fi, j, donnees, essai=False):
    """Un tirage j à la force FORCES[fi] : prévisions, tests de H1 et, à 0 % et 5 %, le méta-classifieur."""
    fr, panel, x, cfg = donnees
    r2 = FORCES[fi]
    rng = np.random.default_rng(10_000 + 100 * fi + j)
    y_obs = np.column_stack([fr[p]["y"] for p in PAIRS])
    y = cible_simulee(y_obs, x, r2, rng)
    n_arbres = 20 if essai else 500
    methodes = sorted(set(ORIGINE) | set(MEMBRES))
    taches = [(p, m) for p in range(5) for m in methodes]
    taches.sort(key=lambda t: t[1] not in ("Random_Forest", "RF_reglee", "Stepwise"))
    res = Parallel(n_jobs=-1)(delayed(predire)(fr[PAIRS[p]]["X"], y[:, p], fr[PAIRS[p]]["columns"], m, j,
                                               n_arbres) for p, m in taches)
    pred = {m: np.zeros((FIN - VAL0, 5)) for m in methodes}
    for (p, m), r in zip(taches, res):
        pred[m][:, p] = r
    yv = y[VAL0:FIN]
    h1, h2 = slice(0, MID - VAL0), slice(MID - VAL0, FIN - VAL0)
    # MIXT : meilleur R² de la 1re moitié, par devise
    choix = [max(ORIGINE, key=lambda m: regression_metrics(yv[h1, p], pred[m][h1, p])["r2"])
             for p in range(5)]
    mixt = np.column_stack([pred[choix[p]][:, p] for p in range(5)])
    moyenne = np.mean([pred[m] for m in MEMBRES], axis=0)
    # Réseau principal : cible z = r / vol_12, réestimé toutes les 13 semaines
    vol = panel["vol"]
    graines = [0, 1] if essai else list(range(10))
    nn = run_walk_forward(panel["X"], y / vol, [cfg], VAL0, FIN, graines)[0]
    reseau = np.mean([nn[s] for s in graines], axis=0) * vol[VAL0:FIN]
    familles = {"MIXT": (mixt, True), "Moyenne": (moyenne, False),
                "Foret_reglee": (pred["RF_reglee"], False), "Reseau_MLP_MSE": (reseau, False)}
    lignes = []
    for nom, (f, cw) in familles.items():
        r2os, pval = test_h1(yv[h2], f[h2], cw)
        ic, p_ic = test_ic(yv[h2], f[h2])
        p_simple = cw_erreur_type_simple(yv[h2], f[h2]) if cw else np.nan
        lignes.append({"force": r2, "tirage": j, "famille": nom, "R2_OS": r2os, "p": pval,
                       "detecte": bool(r2os > 0 and pval < ALPHA), "IC": ic, "p_IC": p_ic,
                       "detecte_IC": bool(ic > 0 and p_ic < ALPHA),
                       "p_CW_erreur_type_simple": p_simple,
                       "detecte_CW_erreur_type_simple": bool(cw and r2os > 0 and p_simple < ALPHA)})
    series = {"y": yv[h2], **{nom: f[h2] for nom, (f, _) in familles.items()}}
    meta = []
    if r2 in (0.0, 0.05):
        dates = fr[PAIRS[0]]["dates"]
        garch = [garch_sigma(y[:, p], dates) for p in range(5)]
        sig = np.column_stack([g[0] for g in garch])
        repli = {"semaines_de_repli": int(sum(g[1] for g in garch)),
                 "reestimations_echouees": int(sum(g[2] for g in garch))}
        s = pd.DataFrame(mixt / sig, index=dates[VAL0:FIN], columns=PAIRS)
        act = pd.DataFrame(yv, index=dates[VAL0:FIN], columns=PAIRS)
        jambes = {"v": strategy_legs(s.iloc[h1], act.iloc[h1]), "t": strategy_legs(s.iloc[h2], act.iloc[h2])}
        for cote in ("Long", "Short"):
            a, b = (jambes[k][jambes[k].Side == cote] for k in ("v", "t"))
            auc, pa = auc_et_permutation(a[META_X].values, a.Win.values, b[META_X].values, b.Win.values,
                                         50 if essai else 1000, np.random.default_rng(j))
            meta.append({"force": r2, "tirage": j, "cote": cote, "AUC": auc, "p": pa, **repli,
                         "detecte": bool(auc > 0.5 and pa < ALPHA)})
    return {"h1": lignes, "meta": meta, "mixt_choix": dict(zip(PAIRS, choix)), "series": series}


def partie_controles(essai=False):
    fr, panel = pr.frames(), pr.panel()
    cfg = best_configs(pr.cache_ulrich("tune"))["mlp_mse"]
    x = np.column_stack([fr[p]["X"][:, fr[p]["columns"].index("macd")] for p in PAIRS])
    x = (x - x.mean(0)) / x.std(0)
    donnees = (fr, panel, x, cfg)
    cache = CACHE / ("essai" if essai else "complet_a5")
    cache.mkdir(parents=True, exist_ok=True)
    plan = [(3, 0)] if essai else [(fi, j) for fi in range(len(FORCES)) for j in range(N_TIRAGES)]
    for fi, j in plan:
        f = cache / f"force{fi}_tirage{j}.pkl"
        if f.exists():
            continue
        t0 = time.time()
        out = un_passage(fi, j, donnees, essai)
        with open(f, "wb") as fh:
            pickle.dump(out, fh)
        print(f"force {FORCES[fi]:.0%} tirage {j} : {time.time() - t0:.0f} s", flush=True)


def partie_synthese(essai=False):
    dossier = CACHE / ("essai" if essai else "complet_a5")
    res = [pickle.load(open(f, "rb")) for f in sorted(dossier.glob("*.pkl"))]
    h1 = pd.DataFrame([ligne for r in res for ligne in r["h1"]])
    meta = pd.DataFrame([ligne for r in res for ligne in r["meta"]])
    if not essai:
        h1.to_csv(DEST / "controles_h1.csv", index=False)
        meta.to_csv(DEST / "controles_meta.csv", index=False)
    puissance = h1.groupby(["famille", "force"]).agg(
        tirages=("detecte", "size"), puissance=("detecte", "mean"),
        R2_OS_moyen=("R2_OS", "mean"), IC_moyen=("IC", "mean"),
        puissance_IC=("detecte_IC", "mean"),
        puissance_CW_erreur_type_simple=("detecte_CW_erreur_type_simple", "mean")).reset_index()
    if not essai:
        puissance.to_csv(DEST / "courbe_puissance.csv", index=False)
    print(puissance.to_string(index=False))
    if len(meta):
        print(meta.groupby(["force", "cote"]).agg(AUC_moyenne=("AUC", "mean"),
                                                  detection=("detecte", "mean")).to_string())


if __name__ == "__main__":
    etapes = sys.argv[1:] or ["emd"]
    essai = "--essai" in etapes
    if "emd" in etapes:
        partie_emd()
    if "controles" in etapes:
        partie_controles(essai)
    if "synthese" in etapes:
        partie_synthese(essai)
    if not essai:
        write_environment(DEST, etapes=etapes)
