"""Statistiques communes du projet final (pré-enregistrement, sections 3 et 5).

Une seule implémentation de chaque statistique, utilisée par la répétition de la phase 3 et par le
script final de la phase 5. Chaque fonction est vérifiée contre des valeurs de référence calculées à
la main dans tests/test_stats.py."""
import numpy as np
from scipy import stats

B_BOOT, BLOC, GRAINE = 2000, 8, 123
EULER = 0.5772156649015329


## ---- Sharpe ----
def sharpe(r):
    """Sharpe annualisé : moyenne / écart-type hebdomadaires × √52."""
    r = np.asarray(r, float)
    return float(r.mean() / r.std(ddof=1) * np.sqrt(52))


## ---- variance de long terme et tests de prévision ----
def retards_nw(n):
    """Nombre de retards de Newey-West : ⌊4 (T/100)^(2/9)⌋."""
    return int(np.floor(4 * (n / 100) ** (2 / 9)))


def variance_long_terme(d, retards=None):
    """Variance de long terme de Newey-West (noyau de Bartlett), normalisée par n."""
    d = np.asarray(d, float)
    n = len(d)
    L = retards_nw(n) if retards is None else retards
    u = d - d.mean()
    lrv = u @ u / n
    for k in range(1, L + 1):
        lrv += 2 * (1 - k / (L + 1)) * (u[k:] @ u[:-k]) / n
    return float(lrv), L


def t_newey_west(d):
    """Statistique t de la moyenne de d, erreur type de Newey-West."""
    lrv, L = variance_long_terme(d)
    return float(np.mean(d) / np.sqrt(lrv / len(d))), L


def diebold_mariano(perte_modele, perte_reference, cote="moins"):
    """Diebold-Mariano avec la correction HLN (h = 1) et la loi de Student à n − 1 degrés.

    cote = "moins" : H1 la perte du modèle est plus petite (unilatéral) ;
    cote = "deux" : bilatéral."""
    d = np.asarray(perte_modele, float) - np.asarray(perte_reference, float)
    n = len(d)
    t, L = t_newey_west(d)
    stat = t * np.sqrt((n - 1) / n)
    if cote == "moins":
        p = stats.t.cdf(stat, df=n - 1)
    elif cote == "deux":
        p = 2 * (1 - stats.t.cdf(abs(stat), df=n - 1))
    else:
        raise ValueError(cote)
    return float(stat), float(p), L


def clark_west(y, f_modele, f_reference=None):
    """Clark et West (2007), unilatéral (H1 : le modèle fait mieux que la référence emboîtée).

    y et les prévisions sont des matrices semaines × devises ; l'écart ajusté est moyenné chaque
    semaine sur les devises, puis testé avec l'erreur type de Newey-West (loi normale)."""
    y, f = np.atleast_2d(np.asarray(y, float)), np.atleast_2d(np.asarray(f_modele, float))
    g = np.zeros_like(y) if f_reference is None else np.atleast_2d(np.asarray(f_reference, float))
    adj = ((y - g) ** 2 - ((y - f) ** 2 - (g - f) ** 2)).mean(axis=1)
    t, L = t_newey_west(adj)
    return float(t), float(1 - stats.norm.cdf(t)), L


def r2_os(y, f, reference=None):
    """R² hors échantillon, toutes devises réunies : 1 − ΣΣ(y − f)² / ΣΣ(y − référence)²."""
    y, f = np.asarray(y, float), np.asarray(f, float)
    g = np.zeros_like(y) if reference is None else np.asarray(reference, float)
    return float(1 - np.sum((y - f) ** 2) / np.sum((y - g) ** 2))


def ic_hebdo(scores, rendements):
    """Corrélation de Spearman de chaque semaine entre scores et rendements des devises."""
    rs = np.argsort(np.argsort(scores, 1), 1).astype(float)
    rr = np.argsort(np.argsort(rendements, 1), 1).astype(float)
    rs -= rs.mean(1, keepdims=True)
    rr -= rr.mean(1, keepdims=True)
    den = np.sqrt((rs ** 2).sum(1) * (rr ** 2).sum(1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, (rs * rr).sum(1) / den, np.nan)


## ---- corrections pour tests multiples ----
def holm(p):
    """Valeurs p ajustées de Holm (1979)."""
    p = np.asarray(p, float)
    m = len(p)
    adj, courant = np.empty(m), 0.0
    for rang, i in enumerate(np.argsort(p)):
        courant = max(courant, (m - rang) * p[i])
        adj[i] = min(1.0, courant)
    return adj


def benjamini_hochberg(p):
    """Valeurs p ajustées de Benjamini et Hochberg (1995)."""
    p = np.asarray(p, float)
    m = len(p)
    ordre = np.argsort(p)
    brut = p[ordre] * m / np.arange(1, m + 1)
    cumul = np.minimum.accumulate(brut[::-1])[::-1]
    adj = np.empty(m)
    adj[ordre] = np.minimum(cumul, 1.0)
    return adj


## ---- bootstrap par blocs ----
def indices_bootstrap(n, B=B_BOOT, bloc=BLOC, graine=GRAINE):
    """B tirages de n indices par blocs mobiles de `bloc` semaines (les mêmes pour toutes les
    stratégies comparées : bootstrap apparié)."""
    rng = np.random.default_rng(graine)
    nb = int(np.ceil(n / bloc))
    debuts = rng.integers(0, n - bloc + 1, size=(B, nb))
    return (debuts[:, :, None] + np.arange(bloc)).reshape(B, -1)[:, :n]


def intervalle(tirages):
    """Intervalle à 95 % par percentiles 2,5 % et 97,5 %."""
    return float(np.quantile(tirages, 0.025)), float(np.quantile(tirages, 0.975))


def p_bilateral_bootstrap(tirages):
    """Valeur p bilatérale : 2 × min(part des tirages ≤ 0, part des tirages ≥ 0), au plus 1."""
    t = np.asarray(tirages, float)
    return float(min(1.0, 2 * min(np.mean(t <= 0), np.mean(t >= 0))))


def sharpe_bootstrap(R, idx):
    """Sharpe annualisés de chaque tirage, pour chaque colonne de R (semaines × stratégies)."""
    R = np.asarray(R, float)
    if R.ndim == 1:
        R = R[:, None]
    X = R[idx]                                   # (B, n, k)
    return X.mean(1) / X.std(1, ddof=1) * np.sqrt(52)


def ecart_sharpe_apparie(r1, r2, idx):
    """Écart de Sharpe r1 − r2, intervalle à 95 % et valeur p bilatérale, mêmes semaines tirées."""
    s = sharpe_bootstrap(np.column_stack([r1, r2]), idx)
    d = s[:, 0] - s[:, 1]
    bas, haut = intervalle(d)
    return {"ecart": sharpe(r1) - sharpe(r2), "IC95_bas": bas, "IC95_haut": haut,
            "p": p_bilateral_bootstrap(d)}


## ---- Deflated Sharpe ----
def sr0_attendu(N, variance_sr):
    """Sharpe maximal attendu parmi N essais sans compétence (Bailey et López de Prado, 2014),
    à l'échelle des Sharpe dont on donne la variance."""
    return float(np.sqrt(variance_sr) * ((1 - EULER) * stats.norm.ppf(1 - 1 / N)
                                         + EULER * stats.norm.ppf(1 - 1 / (N * np.e))))


def deflated_sharpe(r, sr0_hebdo):
    """Probabilité que le vrai Sharpe dépasse sr0 (Sharpe hebdomadaires), avec l'asymétrie et
    l'aplatissement des rendements."""
    r = np.asarray(r, float)
    sr = r.mean() / r.std(ddof=1)
    g3, g4 = stats.skew(r), stats.kurtosis(r, fisher=False)
    z = (sr - sr0_hebdo) * np.sqrt(len(r) - 1) / np.sqrt(1 - g3 * sr + (g4 - 1) / 4 * sr ** 2)
    return float(stats.norm.cdf(z))


## ---- proportions et permutations ----
def wilson(k, n, niveau=0.95):
    """Intervalle de Wilson d'une proportion k / n."""
    if n == 0:
        return np.nan, np.nan
    z = stats.norm.ppf(1 - (1 - niveau) / 2)
    p = k / n
    centre = (p + z ** 2 / (2 * n)) / (1 + z ** 2 / n)
    demi = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / (1 + z ** 2 / n)
    return float(centre - demi), float(centre + demi)


def p_permutation(observe, permutes):
    """Valeur p unilatérale d'une permutation : (1 + #{permuté ≥ observé}) / (1 + B)."""
    permutes = np.asarray(permutes, float)
    return float((1 + np.sum(permutes >= observe)) / (1 + len(permutes)))


def fiabilite(prob, evenement, groupes=5):
    """Diagramme de fiabilité : groupes de taille égale selon la probabilité prévue.

    Renvoie, par groupe : probabilité moyenne, fréquence observée, son intervalle de Wilson, effectif."""
    prob, evenement = np.asarray(prob, float), np.asarray(evenement, int)
    ordre = np.argsort(prob, kind="stable")
    lignes = []
    for g in np.array_split(ordre, groupes):
        k, n = int(evenement[g].sum()), len(g)
        bas, haut = wilson(k, n)
        lignes.append({"prob_moyenne": float(prob[g].mean()), "frequence": k / n,
                       "IC95_bas": bas, "IC95_haut": haut, "n": n})
    return lignes


def brier(prob, evenement):
    return float(np.mean((np.asarray(prob, float) - np.asarray(evenement, float)) ** 2))
