"""Analyses de robustesse (pré-enregistrement, section 8 ; amendement A6).

Reçoit le résultat de pipeline_final.tout_calculer(P) : les choix de la période de sélection sont
imposés à chaque variante, jamais refaits. Seuls les éléments touchés par une variante sont
recalculés (en cache, par période et par variante). Utilisé par la phase 4 (REPETITION) et par le
script final (FINALE).

Mesures de la courbe de spécification : R²_OS des 4 familles de H1, Sharpe de S3 (MIXT / GARCH +
méta-classifieur) et de la chaîne réseau sans puis avec le méta-classifieur, avec leurs intervalles à
95 % (bootstrap par blocs apparié)."""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import evaluation_finale as ef
import pipeline_final as pf
import stats_communes as sc
from common import LEARNED, PAIRS, PENALIZED
from Function.functions_strategy import (meta_expanding_filtered_returns,  # noqa: E402
                                         strategy_legs, strategy_returns)

DEBUTS_VALIDATION = {"50 %": 441, "60 %": 529, "70 %": 618}      # 50, 60, 70 % de 883 semaines
BLOCS = [4, 8, 16]
SEUILS = [0.45, 0.475, 0.5, 0.525, 0.55]
BRUIT, GRAINE_BRUIT, FIN_ENTRAINEMENT_INITIAL = 0.10, 123, 529
SUFFIXES_TAUX = ["spread2", "spread10", "spread2_diff", "spread10_diff"]      # préfixés par la devise
TAUX_COMMUNS = ["dgs2_diff", "dgs10_diff"]
TAUX_PANEL = ["spread2", "spread10", "spread2_diff", "spread10_diff", "dgs2_diff", "dgs10_diff",
              "spread2_chg4", "spread10_chg4", "slope_diff", "us2_chg4", "xs_spread2"]
MESURES = ["R2_OS MIXT", "R2_OS Moyenne", "R2_OS Foret_reglee", "R2_OS Reseau",
           "Sharpe S3", "Sharpe Reseau sans filtre", "Sharpe Reseau meta"]


## ---- données modifiées ----
def _copie(d, X_fr, X_pn):
    fr = {p: {**d["fr"][p], "X": X_fr[p]} for p in PAIRS}
    return {**d, "fr": fr, "pn": {**d["pn"], "X": X_pn}}


def donnees_bruitees(d):
    """Bruit gaussien de 10 % de l'écart-type de chaque variable (par devise, lignes 0 à 528).
    Un générateur par matrice : le bruit d'une semaine ne dépend pas du nombre de semaines chargées,
    il est donc le même à la répétition et au test final pour les semaines communes."""
    X_fr = {}
    for k, p in enumerate(PAIRS):
        X = d["fr"][p]["X"]
        sd = X[:FIN_ENTRAINEMENT_INITIAL].std(axis=0, ddof=1)
        X_fr[p] = X + np.random.default_rng([GRAINE_BRUIT, k]).normal(size=X.shape) * BRUIT * sd
    Xp = d["pn"]["X"]
    sd = Xp[:FIN_ENTRAINEMENT_INITIAL].std(axis=0, ddof=1)                    # (devises, variables)
    X_pn = Xp + np.random.default_rng([GRAINE_BRUIT, len(PAIRS)]).normal(size=Xp.shape) * BRUIT * sd
    return _copie(d, X_fr, X_pn)


def colonnes_taux(d):
    """Indices des variables de taux douteuses (docs/AUDIT_FUITES.md) : 6 par devise, 11 au panel."""
    fr = {}
    for p in PAIRS:
        cols = d["fr"][p]["columns"]
        fr[p] = [i for i, c in enumerate(cols)
                 if c in TAUX_COMMUNS or any(c == f"{p[:3].lower()}_{s}" for s in SUFFIXES_TAUX)]
        assert len(fr[p]) == 6, (p, [cols[i] for i in fr[p]])
    noms = [str(f) for f in d["pn"]["features"]]
    pn = [noms.index(c) for c in TAUX_PANEL]
    assert len(pn) == 11
    return fr, pn


def donnees_taux_decales(d):
    """Les 11 variables de taux prennent la valeur de la semaine précédente (la 1re garde la sienne)."""
    cfr, cpn = colonnes_taux(d)
    X_fr = {}
    for p in PAIRS:
        X = d["fr"][p]["X"].copy()
        X[1:, cfr[p]] = d["fr"][p]["X"][:-1, cfr[p]]
        X_fr[p] = X
    Xp = d["pn"]["X"].copy()
    Xp[1:, :, cpn] = d["pn"]["X"][:-1, :, cpn]
    return _copie(d, X_fr, Xp)


## ---- prévisions avec les choix imposés ----
def _methodes_par_devise(choix):
    """Méthodes linéaires de la Moyenne et méthode MIXT de chaque devise."""
    communes = ["Linear", "Stepwise", "PCA"] + (PENALIZED if choix["schema_cv"] == "aleatoire" else [])
    return {p: sorted(set(communes) | {choix["mixt"][p]}) for p in PAIRS}


def prev_imposees(P, d, choix, nom, complet=True):
    """Prévisions des familles de H1 et de MIXT avec les choix imposés.
    complet=False : MIXT seulement (analyse 4)."""
    meth = {p: [choix["mixt"][p]] for p in PAIRS} if not complet else _methodes_par_devise(choix)

    def calc_lin():
        taches = [(p, m) for p in PAIRS for m in meth[p]]
        taches.sort(key=lambda t: t[1] not in ("Random_Forest", "Stepwise"))
        res = Parallel(n_jobs=-1)(delayed(pf._classique)(d["fr"][p]["X"], d["fr"][p]["y"],
                                                          d["fr"][p]["columns"], m, P.lignes)
                                  for p, m in taches)
        return dict(zip(taches, res))
    lin = pf.en_cache(P, f"rob_{nom}_lineaires", calc_lin)
    n = len(P.lignes)
    mixt = np.column_stack([lin[(p, choix["mixt"][p])] for p in PAIRS])
    if not complet:
        return {"mixt": mixt}

    membres = {m: np.column_stack([lin[(p, m)] for p in PAIRS]) for m in ["Linear", "Stepwise", "PCA"]}
    if choix["schema_cv"] == "aleatoire":
        membres.update({m: np.column_stack([lin[(p, m)] for p in PAIRS]) for m in PENALIZED})
    else:
        def calc_pen():
            taches = [(p, m) for p in PAIRS for m in PENALIZED]
            res = Parallel(n_jobs=-1)(delayed(pf.walk_forward_lambda)(
                d["fr"][p]["X"], d["fr"][p]["y"], P.lignes, m, choix["schema_cv"]) for p, m in taches)
            return pf._empiler(taches, [r[0] for r in res], n)
        membres.update(pf.en_cache(P, f"rob_{nom}_penalises", calc_pen))

    f_, m_ = choix["foret"]

    def calc_foret():
        taches = [(p, g) for p in PAIRS for g in pf.GRAINES]
        res = Parallel(n_jobs=-1)(delayed(pf._foret)(d["fr"][p]["X"], d["fr"][p]["y"], P.lignes, f_, m_, g)
                                  for p, g in taches)
        return pf._empiler(taches, res, n)
    fg = pf.en_cache(P, f"rob_{nom}_foret", calc_foret)
    foret = np.mean([fg[g] for g in pf.GRAINES], axis=0)
    membres["Random_Forest"] = foret
    return {"mixt": mixt, "moyenne": np.mean([membres[m] for m in LEARNED], axis=0), "foret": foret}


def reseaux_imposes(P, d, choix, nom, garder=None):
    """Familles du réseau de H1 et de la chaîne réseau, configurations imposées, 10 graines.
    garder : indices des devises gardées (analyse 1). Renvoie {famille: ẑ moyen des graines}."""
    garder = list(range(len(PAIRS))) if garder is None else garder
    familles = sorted({choix["reseau_h1"], choix["reseau_principal"]})

    def calc():
        X, z = d["pn"]["X"][:, garder], d["pn"]["z"][:, garder]
        pr_ = pf.run_walk_forward(X, z, [choix["reseaux_config"][f] for f in familles],
                                  P.debut_sel, P.fin_eval, pf.GRAINES)
        return {f: pr_[i] for i, f in enumerate(familles)}
    nn = pf.en_cache(P, f"rob_{nom}_reseaux", calc)
    return {f: np.mean([nn[f][s] for s in pf.GRAINES], axis=0) for f in familles}


## ---- stratégies ----
def chaine(signal, y, P, d, filtre, tau=ef.TAU, colonnes=PAIRS):
    """Comme evaluation_finale.chaine, avec un univers de devises et un seuil au choix."""
    idx = d["dates"][P.lignes]
    s = pd.DataFrame(signal, index=idx, columns=colonnes)
    a = pd.DataFrame(y, index=idx, columns=colonnes)
    s_ev, a_ev = s.iloc[P.ev], a.iloc[P.ev]
    if not filtre:
        return strategy_returns(s_ev, a_ev).values
    legs_sel = strategy_legs(s.iloc[P.sel], a.iloc[P.sel])
    return meta_expanding_filtered_returns(s_ev, a_ev, legs_sel, tau, tau, d["dff"])["returns"].values


def mesures(y_ev, prev_ev, strat, idx):
    """Lignes de la courbe pour une variante : R²_OS (4 familles) et Sharpe (3 stratégies), IC à 95 %."""
    lignes = []
    for fam, f in prev_ev.items():
        lo, hi = ef.r2_os_bootstrap(y_ev, f, idx)
        lignes.append({"Mesure": f"R2_OS {fam}", "Valeur": sc.r2_os(y_ev, f), "IC95_bas": lo, "IC95_haut": hi})
    S = sc.sharpe_bootstrap(np.column_stack(list(strat.values())), idx)
    for k, (nom, r) in enumerate(strat.items()):
        lignes.append({"Mesure": f"Sharpe {nom}", "Valeur": sc.sharpe(r),
                       "IC95_bas": float(np.quantile(S[:, k], 0.025)),
                       "IC95_haut": float(np.quantile(S[:, k], 0.975))})
    return lignes


def _variante(P, d, y, prev, vol_garch, z_chaine, vol12, idx, tau=ef.TAU, colonnes=PAIRS):
    """Prévisions d'une variante -> mesures et rendements des 3 stratégies."""
    ev = P.ev
    prev_ev = {"MIXT": prev["mixt"][ev], "Moyenne": prev["moyenne"][ev], "Foret_reglee": prev["foret"][ev],
               "Reseau": prev["reseau_h1"][ev] * vol12[ev]}
    sig = prev["mixt"] / vol_garch
    strat = {"S3": chaine(sig, y, P, d, True, tau, colonnes),
             "Reseau sans filtre": chaine(z_chaine, y, P, d, False, tau, colonnes),
             "Reseau meta": chaine(z_chaine, y, P, d, True, tau, colonnes)}
    return mesures(y[ev], prev_ev, strat, idx), strat


def ecart_r2_apparie(y, f_base, f_variante, idx):
    """R²_OS(base) − R²_OS(variante), intervalle à 95 % par bootstrap apparié (A7) : mêmes semaines
    tirées, dénominateur commun dans chaque tirage."""
    den = (y ** 2).sum(1)
    d_num = ((y - f_variante) ** 2).sum(1) - ((y - f_base) ** 2).sum(1)
    lo, hi = sc.intervalle(d_num[idx].sum(1) / den[idx].sum(1))
    return {"Ecart": float(d_num.sum() / den.sum()), "IC95_bas": lo, "IC95_haut": hi}


## ---- les 7 analyses ----
def robustesse(R, sharpes_hebdo_base):
    """Courbe de spécification (section 8). sharpes_hebdo_base : Sharpe hebdomadaires des essais
    comptés dans N (sortie `sharpes_hebdo_dsr` de evaluer), pour le Deflated Sharpe avec et sans
    les variantes. Renvoie (courbe, dsr, ecart_taux) ;
    ecart_taux : écart apparié de R²_OS entre la base et les taux décalés (A7)."""
    P, d, choix = R["P"], R["d"], R["choix"]
    y = R["y"]
    n = P.fin_eval - P.debut_eval
    vol12 = d["pn"]["vol"][P.lignes]
    garch = R["vol"]["GARCH"]
    ens = R["reseaux_ens"]
    base = {"mixt": R["mixt"], "moyenne": R["moyenne"], "foret": R["foret"],
            "reseau_h1": ens[choix["reseau_h1"]]}
    z_base = ens[choix["reseau_principal"]]
    idx8 = sc.indices_bootstrap(n)
    lignes, rendements = [], {}

    def ajouter(analyse, variante, res):
        mes, strat = res
        for m in mes:
            lignes.append({"Analyse": analyse, "Variante": variante, **m})
        for k, r in strat.items():
            rendements[(analyse, variante, k)] = r

    # 0. version de base
    ajouter("Base", "base", _variante(P, d, y, base, garch, z_base, vol12, idx8))
    r_base = {k[2]: r for k, r in rendements.items()}

    # 1. une devise retirée
    for j, p in enumerate(PAIRS):
        garder = [i for i in range(len(PAIRS)) if i != j]
        nn = reseaux_imposes(P, d, choix, f"sans_{p}", garder)
        prev = {k: v[:, garder] for k, v in base.items() if k != "reseau_h1"}
        prev["reseau_h1"] = nn[choix["reseau_h1"]]
        ajouter("1. Devise retiree", f"sans {p}",
                _variante(P, d, y[:, garder], prev, garch[:, garder], nn[choix["reseau_principal"]],
                          vol12[:, garder], idx8, colonnes=[PAIRS[i] for i in garder]))

    # 2. bruit de 10 % ; 7. taux décalés d'une semaine
    for analyse, nom, dm in [("2. Bruit 10 %", "bruit", donnees_bruitees(d)),
                             ("7. Taux decales", "taux_decales", donnees_taux_decales(d))]:
        prev = prev_imposees(P, dm, choix, nom)
        nn = reseaux_imposes(P, dm, choix, nom)
        prev["reseau_h1"] = nn[choix["reseau_h1"]]
        ajouter(analyse, nom.replace("_", " "),
                _variante(P, dm, y, prev, garch, nn[choix["reseau_principal"]], vol12, idx8))
        if nom == "taux_decales":
            cles = {"MIXT": "mixt", "Moyenne": "moyenne", "Foret_reglee": "foret", "Reseau": "reseau_h1"}
            echelle = {k: (vol12 if k == "Reseau" else 1.0) for k in cles}
            ecart_taux = pd.DataFrame([{"Famille": k, **ecart_r2_apparie(
                y[P.ev], (base[v] * echelle[k])[P.ev], (prev[v] * echelle[k])[P.ev], idx8)}
                for k, v in cles.items()])

    # 3. deux moitiés de la période évaluée (sans réestimation)
    moitie = n // 2
    prev_ev = {"MIXT": base["mixt"][P.ev], "Moyenne": base["moyenne"][P.ev],
               "Foret_reglee": base["foret"][P.ev], "Reseau": base["reseau_h1"][P.ev] * vol12[P.ev]}
    for nom, tr in [("1re moitie", slice(0, moitie)), ("2e moitie", slice(moitie, n))]:
        m = tr.stop - tr.start
        res = mesures(y[P.ev][tr], {k: v[tr] for k, v in prev_ev.items()},
                      {k: r[tr] for k, r in r_base.items()}, sc.indices_bootstrap(m))
        ajouter("3. Moities", nom, (res, {}))

    # 4. début de la validation à 50, 60 ou 70 % (choix imposés)
    for nom, debut in DEBUTS_VALIDATION.items():
        if debut == P.debut_sel:
            ajouter("4. Debut validation", nom, _variante(P, d, y, base, garch, z_base, vol12, idx8))
            continue
        P4 = pf.Periodes(debut, P.debut_eval, P.fin_eval)
        y4, vol4 = d["y"][P4.lignes], d["pn"]["vol"][P4.lignes]
        nn = reseaux_imposes(P4, d, choix, "debut")
        mixt4 = prev_imposees(P4, d, choix, "debut", complet=False)["mixt"]
        garch4 = pf.prev_volatilite(P4, d)["GARCH"]
        # sur la période évaluée, les modèles par devise réestimés chaque semaine ne changent pas
        assert np.allclose(mixt4[P4.ev], base["mixt"][P.ev])
        prev = {"mixt": mixt4, "reseau_h1": nn[choix["reseau_h1"]]}
        dec = len(P4.lignes) - len(P.lignes)            # alignement de la période évaluée
        for k in ("moyenne", "foret"):
            v = np.full((len(P4.lignes), len(PAIRS)), np.nan)
            v[max(dec, 0):] = base[k][max(-dec, 0):]
            prev[k] = v
        ajouter("4. Debut validation", nom,
                _variante(P4, d, y4, prev, garch4, nn[choix["reseau_principal"]], vol4, idx8))

    # 5. longueur des blocs du bootstrap
    for b in BLOCS:
        idx = sc.indices_bootstrap(n, bloc=b)
        res = mesures(y[P.ev], prev_ev, r_base, idx)
        ajouter("5. Blocs bootstrap", f"{b} semaines", (res, {}))

    # 6. seuil du filtre
    for tau in SEUILS:
        r = {"S3": chaine(base["mixt"] / garch, y, P, d, True, tau),
             "Reseau meta": chaine(z_base, y, P, d, True, tau)}
        S = sc.sharpe_bootstrap(np.column_stack(list(r.values())), idx8)
        for k, (nom, x) in enumerate(r.items()):
            lignes.append({"Analyse": "6. Seuil tau", "Variante": f"{tau:.3f}", "Mesure": f"Sharpe {nom}",
                           "Valeur": sc.sharpe(x), "IC95_bas": float(np.quantile(S[:, k], 0.025)),
                           "IC95_haut": float(np.quantile(S[:, k], 0.975))})
            rendements[("6. Seuil tau", f"{tau:.3f}", nom)] = x

    courbe = pd.DataFrame(lignes)
    return courbe, deflated_avec_variantes(rendements, r_base["S3"], sharpes_hebdo_base), ecart_taux


def deflated_avec_variantes(rendements, r3, sharpes_hebdo_base):
    """Deflated Sharpe de S3 avec N = 121 (stratégies candidates) puis N = 121 + variantes distinctes
    (section 7, A6). Une variante identique à une stratégie déjà comptée n'est pas comptée."""
    sh_base = list(sharpes_hebdo_base)
    vus = [np.round(r, 12).tobytes() for k, r in rendements.items() if k[0] == "Base"]
    nouvelles = []
    for k, r in rendements.items():
        cle = np.round(r, 12).tobytes()
        if np.std(r) > 0 and cle not in vus:
            vus.append(cle)
            nouvelles.append(r.mean() / r.std(ddof=1))
    sans = sc.sr0_attendu(ef.N_ESSAIS, np.var(sh_base, ddof=1))
    avec = sc.sr0_attendu(ef.N_ESSAIS + len(nouvelles), np.var(sh_base + nouvelles, ddof=1))
    return {"N_sans_variantes": ef.N_ESSAIS, "DSR_sans_variantes": sc.deflated_sharpe(r3, sans),
            "SR0_annualise_sans": sans * np.sqrt(52),
            "variantes_distinctes": len(nouvelles), "N_avec_variantes": ef.N_ESSAIS + len(nouvelles),
            "DSR_avec_variantes": sc.deflated_sharpe(r3, avec), "SR0_annualise_avec": avec * np.sqrt(52)}
