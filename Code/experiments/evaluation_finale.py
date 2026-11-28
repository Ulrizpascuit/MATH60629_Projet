"""Évaluation du projet final sur la période d'évaluation (pré-enregistrement, sections 3 à 5, A3).

Reçoit le résultat de pipeline_final.tout_calculer(P) : toutes les prévisions et tous les choix
faits sur la période de sélection. Rien ici ne choisit quoi que ce soit : on mesure seulement."""
import itertools

import numpy as np
import pandas as pd
from scipy import stats
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score

import stats_communes as sc
from common import LEARNED, PAIRS, PENALIZED
from e2_volatilite import qlike
from e3_meta import expanding_probs, perm_auc, strategy_from_accept, weekly_arrays
from Function.functions_strategy import (META_X, expanding_meta_cv,  # noqa: E402
                                         meta_expanding_filtered_returns,
                                         random_strategy_returns, strategy_legs,
                                         strategy_returns)
from pipeline_final import (GRAINES, prev_reseaux, prev_reseaux_par_devise, prevision_combinaison,
                            probas_filtre)

TAU = 0.5
B_PERM, B_PLACEBO, N_HASARD = 1000, 10_000, 1000
N_ESSAIS = 121
# Les 8 stratégies nouvelles du registre (section 7), calculées pour la première fois au test final
NOUVELLES = ["naif | sans | sans", "naif | GARCH | sans", "naif | sans | meta", "naif | GARCH | meta",
             "MIXT | sans | meta", "Reseau | sans filtre", "Reseau | meta",
             "Filtre non circulaire (chaine principale)"]
LINEAIRES = ["Linear", "Stepwise", "PCA", "Lasso", "Ridge", "Elastic_Net", "MIXT",
             "Ridge_panel_RidgeCV", "Ridge_panel_forward"]   # emboîtent la prévision nulle : Clark-West


## ---- outils ----
def _df(M, index):
    return pd.DataFrame(M, index=index, columns=PAIRS)


def moyenne_historique(y_complet, lignes):
    """Moyenne historique de chaque devise connue à chaque semaine prévue."""
    return np.array([y_complet[:i].mean(axis=0) for i in lignes])


def test_vs_marche_aleatoire(y, f, emboite):
    """Statistique de H1 : 5 devises réunies, unilatérale (le modèle fait-il mieux ?)."""
    if emboite:
        t, p, _ = sc.clark_west(y, f)
        return "Clark-West", t, p
    stat, p, _ = sc.diebold_mariano(((y - f) ** 2).mean(1), (y ** 2).mean(1), cote="moins")
    return "Diebold-Mariano HLN", stat, p


def r2_os_bootstrap(y, f, idx, ref=None):
    """Intervalle à 95 % du R²_OS (semaines tirées par blocs)."""
    g = np.zeros_like(y) if ref is None else ref
    num, den = ((y - f) ** 2).sum(1), ((y - g) ** 2).sum(1)
    return sc.intervalle(1 - num[idx].sum(1) / den[idx].sum(1))


def ligne_precision(nom, y, f, hm, idx, emboite, score_seul=False):
    ic = sc.ic_hebdo(f, y)
    ic = np.where(np.isnan(ic), 0.0, ic)
    t_ic, _ = sc.t_newey_west(ic)
    lo_ic, hi_ic = sc.intervalle(ic[idx].mean(1))
    row = {"Modele": nom, "IC_moyen": float(ic.mean()), "IC_t_NW": t_ic,
           "IC_IC95_bas": lo_ic, "IC_IC95_haut": hi_ic}
    if score_seul:   # perte de classement : score sans échelle, pas de R²
        return row
    test, stat, p = test_vs_marche_aleatoire(y, f, emboite)
    lo, hi = r2_os_bootstrap(y, f, idx)
    row.update({"R2_OS": sc.r2_os(y, f), "R2_OS_IC95_bas": lo, "R2_OS_IC95_haut": hi,
                "Test": test, "Stat": stat, "p_unilateral": p,
                "R2_OS_moyenne_hist": sc.r2_os(y, f, hm)})
    return row


## ---- tableau commun et H1 ----
def previsions_rendement(R):
    """Prévisions de rendement (semaines × devises) de chaque modèle sur toute la période."""
    P, vol12 = R["P"], R["d"]["pn"]["vol"][R["P"].lignes]
    cl, choix = R["classiques"], R["choix"]
    prev = {m: cl[m] for m in ["Naive", "Linear", "Stepwise", "PCA"]}
    prev.update({m: R["penal"][choix["schema_cv"]][m] for m in PENALIZED})
    prev["Random_Forest"] = cl["Random_Forest"]
    prev["Foret_reglee"] = R["foret"]
    prev["MIXT"] = R["mixt"]
    prev["Moyenne"] = R["moyenne"]
    prev["Ridge_panel_RidgeCV"] = R["ridge_panel"]["RidgeCV"] * vol12
    prev["Ridge_panel_forward"] = R["ridge_panel"]["forward"] * vol12
    for f, e in R["reseaux_ens"].items():
        prev[f"Reseau_{f}"] = e * vol12      # r̂ = ẑ × vol_12 (connue à t)
    return prev


def tableau_precision(R, idx):
    P = R["P"]
    y = R["y"][P.ev]
    hm = moyenne_historique(R["d"]["y"], P.lignes)[P.ev]
    lignes = []
    for nom, f in previsions_rendement(R).items():
        score_seul = nom.endswith("_rank")
        lignes.append(ligne_precision(nom, y, f[P.ev], hm, idx, nom in LINEAIRES, score_seul))
    tab = pd.DataFrame(lignes)
    # dispersion entre graines (forêt réglée et réseaux)
    vol12 = R["d"]["pn"]["vol"][P.lignes]
    disp = []
    for nom, graines in [("Foret_reglee", R["foret_graines"])] + \
            [(f"Reseau_{f}", {s: R["reseaux"][f][s] * vol12 for s in GRAINES}) for f in R["reseaux"]]:
        r2s = [sc.r2_os(y, graines[s][P.ev]) for s in GRAINES]
        ics = [np.nanmean(sc.ic_hebdo(graines[s][P.ev], y)) for s in GRAINES]
        disp.append({"Modele": nom, "R2_OS_graines_moy": np.mean(r2s), "R2_OS_graines_et": np.std(r2s, ddof=1),
                     "IC_graines_moy": np.mean(ics), "IC_graines_et": np.std(ics, ddof=1)})
    tab = tab.merge(pd.DataFrame(disp), on="Modele", how="left")
    tab.loc[tab.Modele.str.endswith("_rank"), ["R2_OS_graines_moy", "R2_OS_graines_et"]] = np.nan
    return tab


def h1(R, tab):
    fam = {"MIXT": "MIXT", "Moyenne": "Moyenne", "Foret_reglee": "Foret_reglee",
           "Reseau_principal": f"Reseau_{R['choix']['reseau_h1']}"}
    rows = []
    for famille, nom in fam.items():
        r = tab.set_index("Modele").loc[nom]
        rows.append({"Famille": famille, "Modele": nom, **{k: r.get(c, np.nan) for k, c in [
            ("R2_OS", "R2_OS"), ("IC95_bas", "R2_OS_IC95_bas"), ("IC95_haut", "R2_OS_IC95_haut"),
            ("Test", "Test"), ("Stat", "Stat"), ("p_unilateral", "p_unilateral")]}})
    out = pd.DataFrame(rows)
    # Un réseau à perte de classement n'a pas de R²_OS (score sans échelle) : il sort de la famille
    ok = out.p_unilateral.notna()
    out["p_Holm"] = np.nan
    out.loc[ok, "p_Holm"] = sc.holm(out.loc[ok, "p_unilateral"])
    out["H1_soutenue"] = (out.R2_OS > 0) & (out.p_Holm < 0.05)
    return out


def h1_ic(R, tab):
    """Test secondaire de H1 sur l'IC de rang (amendement A5, point 1) : t de Newey-West de l'IC
    hebdomadaire moyen de r̂, loi normale, unilatéral (IC > 0), Holm sur les 4 familles."""
    fam = {"MIXT": "MIXT", "Moyenne": "Moyenne", "Foret_reglee": "Foret_reglee",
           "Reseau_principal": f"Reseau_{R['choix']['reseau_h1']}"}
    t = tab.set_index("Modele")
    out = pd.DataFrame([{"Famille": f, "Modele": m, "IC_moyen": t.loc[m, "IC_moyen"],
                         "t_NW": t.loc[m, "IC_t_NW"],
                         "p_unilateral": float(1 - stats.norm.cdf(t.loc[m, "IC_t_NW"]))}
                        for f, m in fam.items()])
    out["p_Holm"] = sc.holm(out.p_unilateral)
    out["IC_positif"] = (out.IC_moyen > 0) & (out.p_Holm < 0.05)
    return out


def h1_secondaire(R):
    """Détail par devise des 4 familles (Clark-West ou Diebold-Mariano par devise)."""
    P = R["P"]
    y = R["y"][P.ev]
    prev = previsions_rendement(R)
    fam = {"MIXT": "MIXT", "Moyenne": "Moyenne", "Foret_reglee": "Foret_reglee",
           "Reseau_principal": f"Reseau_{R['choix']['reseau_h1']}"}
    rows = []
    for famille, nom in fam.items():
        f = prev[nom][P.ev]
        for j, p in enumerate(PAIRS):
            test, stat, pv = test_vs_marche_aleatoire(y[:, [j]], f[:, [j]], nom in LINEAIRES)
            rows.append({"Famille": famille, "Devise": p, "R2_OS": sc.r2_os(y[:, j], f[:, j]),
                         "Test": test, "p_unilateral": pv})
    return pd.DataFrame(rows)


## ---- H2 ----
def h2(R):
    P = R["P"]
    a = R["d"]["cible_vol"][P.ev]
    qh = qlike(a, R["vol"]["HAR"][P.ev])
    qg = qlike(a, R["vol"]["GARCH"][P.ev])
    stat, p, L = sc.diebold_mariano(qh.mean(1), qg.mean(1), cote="moins")
    princ = {"QLIKE_HAR": float(qh.mean()), "QLIKE_GARCH": float(qg.mean()), "Stat_DM": stat,
             "p_unilateral": p, "retards": L, "H2_soutenue": bool(p < 0.05)}
    detail = []
    for j, pair in enumerate(PAIRS):
        s, pj, _ = sc.diebold_mariano(qh[:, j], qg[:, j], cote="moins")
        detail.append({"Devise": pair, "QLIKE_HAR": qh[:, j].mean(), "QLIKE_GARCH": qg[:, j].mean(),
                       "Stat_DM": s, "p_unilateral": pj})
    return princ, pd.DataFrame(detail)


## ---- chaînes de trading ----
def chaine(signal, R, filtre):
    """Rendements hebdomadaires de la période d'évaluation d'un signal (semaines × devises),
    sans filtre ou avec le méta-classifieur entraîné sur les jambes de la période de sélection."""
    P, d = R["P"], R["d"]
    idx_dates = d["dates"][P.lignes]
    act = _df(R["y"], idx_dates)
    s = _df(signal, idx_dates)
    s_ev, a_ev = s.iloc[P.ev], act.iloc[P.ev]
    if not filtre:
        return {"returns": strategy_returns(s_ev, a_ev).values}
    legs_sel = strategy_legs(s.iloc[P.sel], act.iloc[P.sel])
    res = meta_expanding_filtered_returns(s_ev, a_ev, legs_sel, TAU, TAU, d["dff"])
    return {"returns": res["returns"].values, "decisions": res["decisions"], "legs_sel": legs_sel}


def toujours_investie(signal, y):
    """Règle « toujours investie » (scores sans signe) : achat du plus haut, vente du plus bas."""
    t = np.arange(len(y))
    return y[t, np.argmax(signal, 1)] - y[t, np.argmin(signal, 1)]


def placebo(decisions, n_semaines, index, rng):
    """10 000 filtres au hasard qui gardent autant de jambes de chaque côté."""
    L, S, traded = weekly_arrays(decisions, index)
    nL, nS = int(L.Accept.sum()), int(S.Accept.sum())
    out = np.empty(B_PLACEBO)
    for b in range(B_PLACEBO):
        aL = np.zeros(len(L)); aL[rng.choice(len(L), nL, replace=False)] = 1
        aS = np.zeros(len(S)); aS[rng.choice(len(S), nS, replace=False)] = 1
        out[b] = sc.sharpe(strategy_from_accept(aL, aS, L, S, traded, n_semaines))
    return out


def ablation(R, idx):
    """Ablation factorielle 2³ de la chaîne principale, escalier S0 → S3 et effets."""
    vol = R["vol"]["GARCH"]
    prev = {"naif": R["classiques"]["Naive"], "MIXT": R["mixt"]}
    combos, sorties = {}, {}
    for f, v, m in itertools.product(["naif", "MIXT"], ["sans", "GARCH"], ["sans", "meta"]):
        sig = prev[f] / vol if v == "GARCH" else prev[f]
        out = chaine(sig, R, m == "meta")
        combos[(f, v, m)] = out["returns"]
        sorties[(f, v, m)] = out
    noms = {k: f"{k[0]} | {k[1]} | {k[2]}" for k in combos}
    M = np.column_stack([combos[k] for k in combos])
    S = sc.sharpe_bootstrap(M, idx)
    perf = pd.DataFrame({"Combinaison": [noms[k] for k in combos],
                         "Sharpe": [sc.sharpe(combos[k]) for k in combos],
                         "IC95_bas": np.quantile(S, 0.025, 0), "IC95_haut": np.quantile(S, 0.975, 0),
                         "Semaines_tradees": [float(np.mean(combos[k] != 0)) for k in combos]})
    escalier = [("naif", "sans", "sans"), ("MIXT", "sans", "sans"), ("MIXT", "GARCH", "sans"),
                ("MIXT", "GARCH", "meta")]
    marches = []
    for a, b in zip(escalier[:-1], escalier[1:]):
        e = sc.ecart_sharpe_apparie(combos[b], combos[a], idx)
        marches.append({"Marche": f"{noms[a]} → {noms[b]}", **e})
    marches = pd.DataFrame(marches)
    marches["p_Holm"] = sc.holm(marches.p)
    # effets principaux et interactions (codage ±1, contraste / 4)
    x = np.array([[1 if f == "MIXT" else -1, 1 if v == "GARCH" else -1, 1 if m == "meta" else -1]
                  for f, v, m in combos])
    effets = []
    for nom, cols in [("Prevision", [0]), ("Volatilite", [1]), ("Filtre", [2]),
                      ("Prevision x Volatilite", [0, 1]), ("Prevision x Filtre", [0, 2]),
                      ("Volatilite x Filtre", [1, 2]), ("Triple", [0, 1, 2])]:
        c = np.prod(x[:, cols], axis=1) / 4
        obs = float(np.array([sc.sharpe(combos[k]) for k in combos]) @ c)
        tir = S @ c
        lo, hi = sc.intervalle(tir)
        effets.append({"Effet": nom, "Valeur": obs, "IC95_bas": lo, "IC95_haut": hi,
                       "p": sc.p_bilateral_bootstrap(tir)})
    return combos, sorties, perf, marches, pd.DataFrame(effets)


## ---- H3 et le filtre non circulaire ----
def proba_ulrich(legs, R):
    """Probabilité d'un grand mouvement dans le sens de chaque jambe, et l'évènement lui-même."""
    P, d = R["P"], R["d"]
    nom = R["choix"]["filtre"]
    k = float(nom.split("_k")[1])
    probs = probas_filtre(R["classifieur"], nom)
    pos = {dt: i for i, dt in enumerate(d["dates"][P.lignes])}
    z = d["pn"]["z"][P.lignes]
    q, ev = [], []
    for dt, pair, side in zip(legs.Date, legs.Pair, legs.Side):
        i, j = pos[pd.Timestamp(dt)], PAIRS.index(pair)
        q.append(probs[i, j, 2] if side == "Long" else probs[i, j, 0])
        ev.append(int(z[i, j] > k) if side == "Long" else int(z[i, j] < -k))
    return np.array(q), np.array(ev)


def h3(R, sortie_s3, idx, rng):
    """AUC du méta-classifieur (permutation des étiquettes, Holm), puis comparaison au filtre
    non circulaire à proportion de jambes égale (secondaire)."""
    P, d = R["P"], R["d"]
    dec, legs_sel = sortie_s3["decisions"], sortie_s3["legs_sel"]
    index = d["dates"][P.lignes][P.ev]
    data, obs = {}, {}
    for side in ("Long", "Short"):
        a = legs_sel[legs_sel.Side == side].sort_values("Date", kind="stable")
        b = dec[dec.Side == side].sort_values("Date", kind="stable")
        data[side] = (a[META_X].values, a.Win.values, b[META_X].values, b.Win.values)
        p_exp = expanding_probs(*data[side])
        assert np.allclose(p_exp, b.Probability.values), "probabilités incohérentes"
        obs[side] = roc_auc_score(b.Win.values, b.Probability.values)
    perms = Parallel(n_jobs=-1)(delayed(perm_auc)(s, data) for s in range(B_PERM))
    princ = []
    for side in ("Long", "Short"):
        pv = sc.p_permutation(obs[side], [x[side] for x in perms])
        princ.append({"Cote": side, "AUC": obs[side], "p_permutation": pv,
                      "Jambes": int((dec.Side == side).sum())})
    princ = pd.DataFrame(princ)
    princ["p_Holm"] = sc.holm(princ.p_permutation)
    princ["H3_soutenue"] = (princ.AUC > 0.5) & (princ.p_Holm < 0.05)

    # filtre non circulaire : seuils par côté fixés sur la période de sélection
    oof = expanding_meta_cv(legs_sel, 0.60)
    q_sel, _ = proba_ulrich(legs_sel, R)
    q_ev, ev_ev = proba_ulrich(dec, R)
    acc = np.zeros(len(dec), bool)
    seuils = {}
    for side in ("Long", "Short"):
        part = float((oof[oof.Side == side].Probability >= TAU).mean())
        qs = q_sel[(legs_sel.Side == side).values]
        seuils[side] = {"part_meta_selection": part,
                        "seuil": float(np.quantile(qs, 1 - part)) if part > 0 else np.inf}
        m = (dec.Side == side).values
        acc[m] = q_ev[m] >= seuils[side]["seuil"]
    dec_u = dec.copy()
    dec_u["Accept"] = acc
    L, S, traded = weekly_arrays(dec_u, index)
    r_u = strategy_from_accept(L.Accept.values.astype(float), S.Accept.values.astype(float),
                               L, S, traded, len(index))
    r_m = sortie_s3["returns"]
    sec = []
    for side in ("Long", "Short"):
        m = (dec.Side == side).values
        w, pm, pu = dec.Win.values[m], dec.Probability.values[m], q_ev[m]
        n = m.sum()
        ib = sc.indices_bootstrap(n)
        diffs = np.array([roc_auc_score(w[i], pm[i]) - roc_auc_score(w[i], pu[i])
                          if 0 < w[i].sum() < len(i) else np.nan for i in ib])
        lo, hi = sc.intervalle(diffs[~np.isnan(diffs)])
        sec.append({"Cote": side, "AUC_meta": roc_auc_score(w, pm), "AUC_ulrich": roc_auc_score(w, pu),
                    "Ecart_AUC": roc_auc_score(w, pm) - roc_auc_score(w, pu), "IC95_bas": lo,
                    "IC95_haut": hi, "p": sc.p_bilateral_bootstrap(diffs[~np.isnan(diffs)]),
                    "Part_gardee_meta": float(dec.Accept.values[m].mean()),
                    "Part_gardee_ulrich": float(acc[m].mean()), **seuils[side]})
    sec = pd.DataFrame(sec)
    e = sc.ecart_sharpe_apparie(r_m, r_u, idx)
    pl_m, pl_u = placebo(dec, len(index), index, rng), placebo(dec_u, len(index), index, rng)
    filtres = pd.DataFrame([
        {"Filtre": "Meta-classifieur", "Sharpe": sc.sharpe(r_m),
         "Placebo_p": sc.p_permutation(sc.sharpe(r_m), pl_m), "Placebo_moyenne": pl_m.mean()},
        {"Filtre": f"Ulrich ({R['choix']['filtre']})", "Sharpe": sc.sharpe(r_u),
         "Placebo_p": sc.p_permutation(sc.sharpe(r_u), pl_u), "Placebo_moyenne": pl_u.mean()}])
    filtres["Ecart_Sharpe_meta_moins_ulrich"] = e["ecart"]
    filtres["Ecart_IC95_bas"], filtres["Ecart_IC95_haut"], filtres["Ecart_p"] = \
        e["IC95_bas"], e["IC95_haut"], e["p"]
    # diagrammes de fiabilité
    fiab = []
    for side in ("Long", "Short"):
        m = (dec.Side == side).values
        for nom, prob, evt in [("Meta-classifieur", dec.Probability.values[m], dec.Win.values[m]),
                               ("Ulrich", q_ev[m], ev_ev[m])]:
            for g, x in enumerate(sc.fiabilite(prob, evt)):
                fiab.append({"Filtre": nom, "Cote": side, "Groupe": g + 1, **x,
                             "Brier": sc.brier(prob, evt)})
    return princ, sec, filtres, pd.DataFrame(fiab), r_u


## ---- H4 et ablation des réseaux ----
def ic_series(scores, y):
    ic = sc.ic_hebdo(scores, y)
    return np.where(np.isnan(ic), 0.0, ic)


def h4(R):
    P = R["P"]
    y = R["y"][P.ev]
    nn = R["reseaux"]
    rows = []
    for arch in ("mlp", "gru"):
        ens_r = np.mean([nn[f"{arch}_rank"][s][P.ev] for s in GRAINES], 0)
        ens_m = np.mean([nn[f"{arch}_mse"][s][P.ev] for s in GRAINES], 0)
        dt = ic_series(ens_r, y) - ic_series(ens_m, y)
        t, L = sc.t_newey_west(dt)
        p = float(2 * (1 - stats.norm.cdf(abs(t))))
        signes = [np.sign(np.mean(ic_series(nn[f"{arch}_rank"][s][P.ev], y)
                                  - ic_series(nn[f"{arch}_mse"][s][P.ev], y))) for s in GRAINES]
        rows.append({"Comparaison": f"{arch} classement - {arch} MSE", "Ecart_IC": float(dt.mean()),
                     "t_NW": t, "p_bilateral": p,
                     "Graines_meme_signe": int(np.sum(np.array(signes) == np.sign(dt.mean())))})
    out = pd.DataFrame(rows)
    out["p_Holm"] = sc.holm(out.p_bilateral)
    out["H4_soutenue"] = (out.p_Holm < 0.05) & (out.Graines_meme_signe >= 8)
    return out


def ablation_reseaux(R):
    """Plan complet de 12 cellules (A3, point 6), évalué sur la période d'évaluation."""
    P, d = R["P"], R["d"]
    y = R["y"][P.ev]
    cfg = R["choix"]["reseaux_config"]
    X = d["pn"]["X"]
    nn15 = prev_reseaux(P, d, cfg, nom="reseaux_15", X=X[:, :, :15], debut=P.debut_eval)
    cellules = {}
    for f in cfg:
        cellules[(f, 33, "commun")] = {s: R["reseaux"][f][s][P.ev] for s in GRAINES}
        cellules[(f, 15, "commun")] = nn15[f]
    for arch in ("mlp", "gru"):
        f = f"{arch}_mse"
        for nv, Xv in [(33, X), (15, X[:, :, :15])]:
            cellules[(f, nv, "par_devise")] = prev_reseaux_par_devise(
                P, d, cfg[f], f"reseaux_par_devise_{f}_{nv}", Xv)
    rows, series = [], {}
    for (f, nv, mode), g in cellules.items():
        ens = np.mean([g[s] for s in GRAINES], 0)
        ic = ic_series(ens, y)
        series[(f, nv, mode)] = ic
        t, _ = sc.t_newey_west(ic)
        par_graine = [ic_series(g[s], y).mean() for s in GRAINES]
        rows.append({"Famille": f, "Variables": nv, "Mise_en_commun": mode, "IC_moyen": ic.mean(),
                     "IC_t_NW": t, "IC_graines_et": np.std(par_graine, ddof=1)})
    effets = []
    mse = [k for k in series if k[0].endswith("_mse")]
    for nom, fn in [("GRU plutot que MLP", lambda k: k[0].startswith("gru")),
                    ("33 plutot que 15 variables", lambda k: k[1] == 33),
                    ("Reseau commun plutot que par devise", lambda k: k[2] == "commun")]:
        c = sum((1 if fn(k) else -1) * series[k] for k in mse) / 4
        t, _ = sc.t_newey_west(c)
        effets.append({"Perte": "MSE", "Effet": nom, "Ecart_IC": c.mean(), "t_NW": t})
    rank = [k for k in series if k[0].endswith("_rank")]
    for nom, fn in [("GRU plutot que MLP", lambda k: k[0].startswith("gru")),
                    ("33 plutot que 15 variables", lambda k: k[1] == 33)]:
        c = sum((1 if fn(k) else -1) * series[k] for k in rank) / 2
        t, _ = sc.t_newey_west(c)
        effets.append({"Perte": "classement", "Effet": nom, "Ecart_IC": c.mean(), "t_NW": t})
    return pd.DataFrame(rows), pd.DataFrame(effets)


## ---- tout ----
def evaluer(R, sharpes_registre=None):
    """sharpes_registre : Sharpe hebdomadaires de test des 113 essais déjà calculés (test final).
    Absent (répétition) : la dispersion des Sharpe vient des stratégies de la répétition (A3, point 10)."""
    P, d = R["P"], R["d"]
    n = P.fin_eval - P.debut_eval
    idx = sc.indices_bootstrap(n)
    rng = np.random.default_rng(sc.GRAINE)
    out = {}
    out["precision"] = tableau_precision(R, idx)
    out["h1"] = h1(R, out["precision"])
    out["h1_ic"] = h1_ic(R, out["precision"])
    out["h1_devises"] = h1_secondaire(R)
    out["h2"], out["h2_devises"] = h2(R)
    combos, sorties, out["ablation"], out["escalier"], out["effets"] = ablation(R, idx)
    s3 = sorties[("MIXT", "GARCH", "meta")]
    out["h3"], out["filtre_non_circulaire"], out["filtres"], out["fiabilite"], r_u = h3(R, s3, idx, rng)
    out["h4"] = h4(R)
    out["ablation_reseaux"], out["effets_reseaux"] = ablation_reseaux(R)

    # chaînes secondaires
    y = R["y"]
    zp = R["reseaux_ens"][R["choix"]["reseau_principal"]]
    comb = R["choix"]["combinaison"]
    vol_maj = R["vol"][R["choix"]["volatilite"]]
    f_maj = prevision_combinaison(R)
    autres = {"Reseau | sans filtre": chaine(zp, R, False)["returns"],
              "Reseau | meta": chaine(zp, R, True)["returns"],
              "Filtre non circulaire (chaine principale)": r_u}
    autres[f"Mise a jour ({comb} / {R['choix']['volatilite']}) | sans filtre"] = \
        chaine(f_maj / vol_maj, R, False)["returns"]
    autres[f"Mise a jour ({comb} / {R['choix']['volatilite']}) | meta"] = \
        chaine(f_maj / vol_maj, R, True)["returns"]
    regles = []
    prev = previsions_rendement(R)
    for nom in [k for k in prev if k.startswith("Reseau_")] + ["MIXT", "Ridge_panel_forward"]:
        f = prev[nom][P.ev]
        regles.append({"Modele": nom, "Regle": "toujours investie",
                       "Sharpe": sc.sharpe(toujours_investie(f, y[P.ev]))})
        if not nom.endswith("_rank"):
            regles.append({"Modele": nom, "Regle": "origine (rien si tout negatif)",
                           "Sharpe": sc.sharpe(strategy_returns(_df(f, range(n)),
                                                                _df(y[P.ev], range(n))).values)})
    out["regles"] = pd.DataFrame(regles)

    # S3 : placebo, Deflated Sharpe (A3, point 10), rang parmi 1 000 stratégies au hasard
    toutes = {**{f"{a} | {b} | {c}": r for (a, b, c), r in combos.items()}, **autres}
    index = d["dates"][P.lignes][P.ev]
    hasard = random_strategy_returns(_df(y[P.ev], index), n_sim=N_HASARD, seed=sc.GRAINE).sum(0).values
    sh = {k: r.mean() / r.std(ddof=1) for k, r in toutes.items() if np.std(r) > 0}
    if sharpes_registre is None:
        dispersion = list(sh.values())
        note = "DSR de répétition : dispersion des Sharpe de cette répétition (A3, point 10)"
    else:   # section 7 : les 113 essais du registre et les 8 nouvelles stratégies
        dispersion = list(sharpes_registre) + [sh[k] for k in NOUVELLES]
        assert len(dispersion) == N_ESSAIS, len(dispersion)
        note = "DSR final : dispersion des Sharpe de test des 121 essais du registre (section 7)"
    out["sharpes_hebdo_dsr"] = dispersion
    sr0 = sc.sr0_attendu(N_ESSAIS, np.var(dispersion, ddof=1))
    pl = placebo(s3["decisions"], n, index, rng)
    strat = []
    for k, r in toutes.items():
        strat.append({"Strategie": k, "Sharpe": sc.sharpe(r) if np.std(r) > 0 else np.nan,
                      "DSR_N121": sc.deflated_sharpe(r, sr0) if np.std(r) > 0 else np.nan,
                      "Rang_parmi_1000_hasard": float(np.mean(hasard < r.sum()))})
    out["strategies"] = pd.DataFrame(strat)
    r3 = combos[("MIXT", "GARCH", "meta")]
    out["s3"] = {"Sharpe": sc.sharpe(r3), "DSR": sc.deflated_sharpe(r3, sr0),
                 "SR0_annualise": sr0 * np.sqrt(52), "Placebo_p": sc.p_permutation(sc.sharpe(r3), pl),
                 "Critere_S3": bool(sc.deflated_sharpe(r3, sr0) >= 0.95
                                    and sc.p_permutation(sc.sharpe(r3), pl) < 0.05),
                 "Note": note}

    # analyses secondaires : Benjamini-Hochberg sur toutes leurs valeurs p
    sec = [("H1 par devise", f"{r.Famille} {r.Devise}", r.p_unilateral) for r in out["h1_devises"].itertuples()]
    sec += [("H2 par devise", r.Devise, r.p_unilateral) for r in out["h2_devises"].itertuples()]
    sec += [("Filtre non circulaire, AUC", r.Cote, r.p) for r in out["filtre_non_circulaire"].itertuples()]
    sec += [("Filtre non circulaire, Sharpe", "meta - Ulrich", out["filtres"].Ecart_p.iloc[0]),
            ("Filtre non circulaire, placebo", "Ulrich", out["filtres"].Placebo_p.iloc[1])]
    sec += [("Ablation, effet", r.Effet, r.p) for r in out["effets"].itertuples()]
    bh = pd.DataFrame(sec, columns=["Analyse", "Element", "p"])
    bh["p_BH"] = sc.benjamini_hochberg(bh.p)
    out["secondaires_BH"] = bh
    return out
