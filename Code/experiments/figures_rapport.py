"""Phase 6.2 — Figures 3 à 8 du rapport, régénérées à partir des CSV par un seul script.

Fig. 3 (H1) : R²_OS des 4 familles sur le test, IC à 95 % ; à droite, la courbe de puissance du signal
planté (E9, validation). Fig. 4 (H2) : QLIKE du HAR et du GARCH, par devise et en moyenne. Fig. 5 (H3) :
AUC des deux filtres et diagramme de fiabilité. Fig. 6 (H4) : écart d'IC classement − MSE et IC des
ensembles contre les graines seules. Fig. 7 : ablation 2³ et effets. Fig. 8 : courbe de spécification sur
le test. Figures en PDF vectoriel ; palette catégorielle fixe de common.py.

Usage : .venv/bin/python Code/experiments/figures_rapport.py"""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import EXP, INK2, ROOT, SERIES

DEST = ROOT / "rapport" / "figures"
APERCU = None  # dossier d'aperçus PNG (option --apercu DOSSIER)
E12, E9 = EXP / "E12_test_final", EXP / "E9_controles"
FAM = ["MIXT", "Moyenne", "Foret_reglee", "Reseau_principal"]
FAM_LAB = {"MIXT": "MIXT", "Moyenne": "Moyenne des 7", "Foret_reglee": "Forêt réglée",
           "Reseau_principal": "Réseau MLP-MSE", "Reseau_MLP_MSE": "Réseau MLP-MSE"}
PAIR_LAB = {"EURUSD": "EUR", "GBPUSD": "GBP", "CADUSD": "CAD", "CHFUSD": "CHF", "JPYUSD": "JPY"}
plt.rcParams.update({"pdf.fonttype": 42, "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
                     "legend.fontsize": 7, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
                     "axes.grid": False})


def virgule(ax, axe="y", d=None):
    """Virgule décimale sur un axe."""
    def f(v, _):
        s = f"{v:.{d}f}" if d is not None else f"{v:g}"
        return s.replace(".", ",").replace("-", "−")
    from matplotlib.ticker import FuncFormatter
    (ax.yaxis if axe == "y" else ax.xaxis).set_major_formatter(FuncFormatter(f))


def sauver(fig, nom):
    DEST.mkdir(parents=True, exist_ok=True)
    fig.savefig(DEST / f"{nom}.pdf", bbox_inches="tight", metadata={"CreationDate": None})
    if APERCU:
        fig.savefig(APERCU / f"{nom}.png", bbox_inches="tight", dpi=170)
    plt.close(fig)


def fig3_h1():
    h1 = pd.read_csv(E12 / "h1.csv").set_index("Famille").loc[FAM]
    pu = pd.read_csv(E9 / "courbe_puissance.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.4), gridspec_kw={"width_ratios": [1.1, 0.8]})
    y = np.arange(len(FAM))[::-1]
    for i, f in enumerate(FAM):
        r = h1.loc[f]
        a.plot([100 * r.IC95_bas, 100 * r.IC95_haut], [y[i]] * 2, color=SERIES[i], lw=2, solid_capstyle="round")
        a.plot(100 * r.R2_OS, y[i], "o", color=SERIES[i], ms=6, mec="white", mew=1)
    a.axvline(0, color=INK2, lw=0.8, ls="--")
    a.set_yticks(y, [FAM_LAB[f] for f in FAM])
    a.set_xlabel(r"$R^2_{OS}$ contre la marche aléatoire (%)")
    a.set_title("(a) Test (260 sem.) : $R^2_{OS}$, IC à 95 %", loc="left")
    virgule(a, "x")
    for i, f in enumerate(["MIXT", "Moyenne", "Foret_reglee", "Reseau_MLP_MSE"]):
        d = pu[pu.famille == f].sort_values("force")
        x = 100 * d.force
        b.plot(x, 100 * d.puissance, "-o", color=SERIES[i], ms=3.5, lw=1.5, label=FAM_LAB[f])
        b.plot(x, 100 * d.puissance_IC, ":", color=SERIES[i], lw=1.3)
    b.plot([], [], "k-", lw=1.3, label=r"test du $R^2_{OS}$ (H1)")
    b.plot([], [], "k:", lw=1.3, label="test de l'IC (secondaire)")
    b.set_xlabel("Force du signal planté (R² de la relation, %)")
    b.set_ylabel("Taux de détection (%, 10 tirages)")
    b.set_ylim(-5, 105)
    b.set_xticks([0, 1, 2, 5])
    b.set_title("(b) Contrôle : signal planté (validation, 177 sem.)", loc="left")
    b.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1.0), handlelength=1.6)
    fig.tight_layout(w_pad=2.5)
    sauver(fig, "fig3_h1")


def fig4_h2():
    d = pd.read_csv(E12 / "h2_devises.csv")
    r = json.loads((E12 / "resume.json").read_text())["h2"]
    lab = [PAIR_LAB[p] for p in d.Devise] + ["Moyenne\n5 devises"]
    har = list(d.QLIKE_HAR) + [r["QLIKE_HAR"]]
    garch = list(d.QLIKE_GARCH) + [r["QLIKE_GARCH"]]
    x = np.arange(len(lab))
    fig, ax = plt.subplots(figsize=(4.6, 2.3))
    w = 0.36
    ax.bar(x - w / 2 - 0.01, har, w, color=SERIES[0], label="HAR (log)")
    ax.bar(x + w / 2 + 0.01, garch, w, color=SERIES[1], label="GARCH(1,1)")
    ax.axvline(len(lab) - 1.5, color=INK2, lw=0.6, ls=":")
    ax.set_xticks(x, lab)
    ax.set_ylabel("QLIKE moyen sur le test\n(plus bas = meilleur)")
    ax.legend(frameon=False, ncol=2, loc="upper left")
    virgule(ax, "y", 1)
    fig.tight_layout()
    sauver(fig, "fig4_h2")


def fig5_h3():
    fnc = pd.read_csv(E12 / "filtre_non_circulaire.csv").set_index("Cote")
    fia = pd.read_csv(E12 / "fiabilite.csv")
    emd = json.loads((E9 / "effet_minimal_detectable.json").read_text())["auc_minimale"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.8, 2.5), gridspec_kw={"width_ratios": [1, 1.25]})
    x = np.arange(2)
    a.plot(x - 0.12, fnc.AUC_meta, "o", color=SERIES[0], ms=7, mec="white", label="Méta-classifieur (H3)")
    a.plot(x + 0.12, fnc.AUC_ulrich, "D", color=SERIES[2], ms=6, mec="white", label="Filtre non circulaire")
    a.set_xlim(-0.5, 1.5)
    a.axhline(0.5, color=INK2, lw=0.8, ls="--")
    a.axhline(emd, color=INK2, lw=0.8, ls=":")
    a.text(1.45, emd + 0.004, "effet min.\ndétectable", fontsize=6.5, color=INK2, ha="right", va="bottom")
    a.text(1.45, 0.503, "hasard", fontsize=6.5, color=INK2, ha="right", va="bottom")
    a.set_xticks(x, ["Achats", "Ventes"])
    a.set_ylim(0.4, 0.65)
    a.set_ylabel("AUC sur les jambes du test")
    a.set_title("(a) AUC, mêmes jambes", loc="left")
    a.legend(frameon=False, loc="upper left", fontsize=6.5)
    virgule(a, "y", 2)
    styles = {("Meta-classifieur", "Long"): (SERIES[0], "o"), ("Meta-classifieur", "Short"): (SERIES[0], "s"),
              ("Ulrich", "Long"): (SERIES[2], "o"), ("Ulrich", "Short"): (SERIES[2], "s")}
    for (f, c), (col, mk) in styles.items():
        d = fia[(fia.Filtre == f) & (fia.Cote == c)].sort_values("prob_moyenne")
        b.errorbar(d.prob_moyenne, d.frequence, yerr=[d.frequence - d.IC95_bas, d.IC95_haut - d.frequence],
                   fmt=mk + "-", color=col, ms=4, lw=1, capsize=2, alpha=0.9,
                   label=f"{'Méta' if f.startswith('Meta') else 'Non circ.'}, {'achats' if c == 'Long' else 'ventes'}")
    b.plot([0, 0.8], [0, 0.8], color=INK2, lw=0.8, ls="--")
    b.set_xlim(0, 0.75)
    b.set_ylim(0, 0.8)
    b.set_xlabel("Probabilité prévue (moyenne du groupe)")
    b.set_ylabel("Fréquence observée (IC de Wilson)")
    b.set_title("(b) Fiabilité, 5 groupes égaux", loc="left")
    b.legend(frameon=False, fontsize=6.3, loc="upper left")
    virgule(b, "y", 1)
    virgule(b, "x", 1)
    fig.tight_layout()
    sauver(fig, "fig5_h3")


def fig6_h4():
    h4 = pd.read_csv(E12 / "h4.csv")
    prec = pd.read_csv(E12 / "precision.csv").set_index("Modele")
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.8, 2.3), gridspec_kw={"width_ratios": [1, 1.3]})
    for i, row in h4.iterrows():
        se = abs(row.Ecart_IC / row.t_NW)
        a.plot([row.Ecart_IC - 1.96 * se, row.Ecart_IC + 1.96 * se], [i, i], color=SERIES[0], lw=2)
        a.plot(row.Ecart_IC, i, "o", color=SERIES[0], ms=6, mec="white")
        a.text(row.Ecart_IC, i + 0.2, f"{int(row.Graines_meme_signe)}/10 graines de même signe", fontsize=6.5,
               ha="center", color=INK2, bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.5})
    a.axvline(0, color=INK2, lw=0.8, ls="--")
    a.set_yticks([0, 1], ["MLP", "GRU"])
    a.set_ylim(-0.5, 1.6)
    a.set_xlabel("IC(classement) − IC(MSE), moyenne hebdo.")
    a.set_title("(a) Écart d'IC, IC à 95 % (Newey-West)", loc="left")
    a.set_xticks([-0.08, -0.04, 0, 0.04, 0.08])
    virgule(a, "x", 2)
    mods = ["Reseau_mlp_mse", "Reseau_mlp_rank", "Reseau_gru_mse", "Reseau_gru_rank"]
    labs = ["MLP\nMSE", "MLP\nclassement", "GRU\nMSE", "GRU\nclassement"]
    x = np.arange(4)
    p = prec.loc[mods]
    b.errorbar(x - 0.12, p.IC_graines_moy, yerr=p.IC_graines_et, fmt="o", color=SERIES[3], capsize=3, ms=4,
               label="graine seule (moyenne ± écart-type, 10 graines)")
    b.plot(x + 0.12, p.IC_moyen, "D", color=SERIES[0], ms=5, label="ensemble des 10 graines")
    b.axhline(0, color=INK2, lw=0.8, ls="--")
    b.set_xticks(x, labs)
    b.set_ylabel("IC de rang moyen (test)")
    b.set_title("(b) IC de rang des 4 familles", loc="left")
    b.set_ylim(-0.02, 0.1)
    b.set_yticks([0, 0.02, 0.04, 0.06, 0.08, 0.1])
    b.legend(frameon=False, fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=2)
    virgule(b, "y", 2)
    fig.tight_layout()
    sauver(fig, "fig6_h4")


def fig7_ablation():
    ab = pd.read_csv(E12 / "ablation.csv")
    eff = pd.read_csv(E12 / "effets.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.8, 2.6), gridspec_kw={"width_ratios": [1.2, 1]})
    noms = {"naif": "naïf", "MIXT": "MIXT", "sans": "–", "GARCH": "GARCH", "meta": "méta"}
    y = np.arange(len(ab))[::-1]
    for i, r in ab.iterrows():
        filtre = r.Combinaison.endswith("meta")
        col = SERIES[0] if filtre else SERIES[1]
        a.plot([r.IC95_bas, r.IC95_haut], [y[i]] * 2, color=col, lw=2)
        a.plot(r.Sharpe, y[i], "o", color=col, ms=5, mec="white")
    a.set_yticks(y, [" · ".join(noms[x] for x in c.split(" | ")) for c in ab.Combinaison], fontsize=6.8)
    a.axvline(0, color=INK2, lw=0.8, ls="--")
    a.plot([], [], "o-", color=SERIES[0], label="avec filtre")
    a.plot([], [], "o-", color=SERIES[1], label="sans filtre")
    a.set_xlim(-0.7, 2.9)
    a.legend(frameon=False, fontsize=6.5, loc="upper right")
    a.set_xlabel("Sharpe annualisé (IC à 95 %)")
    a.set_title("(a) Les 8 combinaisons (prévision · vol. · filtre)", loc="left")
    virgule(a, "x")
    lab = {"Prevision": "Prévision MIXT", "Volatilite": "Volatilité GARCH", "Filtre": "Filtre méta",
           "Prevision x Volatilite": "Prév. × vol.", "Prevision x Filtre": "Prév. × filtre",
           "Volatilite x Filtre": "Vol. × filtre", "Triple": "Triple"}
    y = np.arange(len(eff))[::-1]
    for i, r in eff.iterrows():
        col = SERIES[0] if i < 3 else SERIES[3]
        b.plot([r.IC95_bas, r.IC95_haut], [y[i]] * 2, color=col, lw=2)
        b.plot(r.Valeur, y[i], "o", color=col, ms=5, mec="white")
    b.set_yticks(y, [lab[e] for e in eff.Effet])
    b.axvline(0, color=INK2, lw=0.8, ls="--")
    b.set_xlabel("Effet sur le Sharpe (IC à 95 %)")
    b.set_title("(b) Effets principaux et interactions", loc="left")
    virgule(b, "x")
    fig.tight_layout()
    sauver(fig, "fig7_ablation")


def fig8_robustesse():
    c = pd.read_csv(E12 / "robustesse" / "courbe_specification.csv")
    mesures = ["R2_OS MIXT", "R2_OS Moyenne", "R2_OS Reseau", "Sharpe S3", "Sharpe Reseau sans filtre"]
    titres = ["$R^2_{OS}$ MIXT (%)", "$R^2_{OS}$ Moyenne (%)", "$R^2_{OS}$ réseau (%)", "Sharpe S3",
              "Sharpe réseau"]
    garder = c[~c.Analyse.str.startswith("5.")]
    garder = garder[~((garder.Analyse == "4. Debut validation") & (garder.Variante == "60 %"))]
    garder = garder[~((garder.Analyse == "6. Seuil tau") & (pd.to_numeric(garder.Variante, errors="coerce") == 0.5))]
    variantes = garder[["Analyse", "Variante"]].drop_duplicates().values.tolist()
    variantes.sort(key=lambda v: (v[0] != "Base", v[0]))
    noms = {"Base": "Base", "1. Devise retiree": "sans", "2. Bruit 10 %": "bruit 10 %",
            "3. Moities": "", "4. Debut validation": "validation à", "6. Seuil tau": "τ =",
            "7. Taux decales": "taux décalés d'une semaine"}
    def etiquette(a, v):
        if a == "Base":
            return "Base"
        if a == "1. Devise retiree":
            return "sans " + PAIR_LAB.get(v.replace("sans ", ""), v)
        if a == "7. Taux decales":
            return "taux décalés d'1 sem."
        if a == "2. Bruit 10 %":
            return "bruit de 10 %"
        if a == "3. Moities":
            return v.replace("moitie", "moitié")
        if a == "6. Seuil tau":
            return "τ = " + f"{float(v):g}".replace(".", ",")
        return f"{noms[a]} {v}"
    pos = {tuple(v): i for i, v in enumerate(variantes)}
    fig, axes = plt.subplots(1, len(mesures), figsize=(7.0, 0.155 * len(variantes) + 0.9), sharey=True)
    for ax, mes, t in zip(axes, mesures, titres):
        d = garder[garder.Mesure == mes].dropna(subset=["Valeur"])
        k = 100 if mes.startswith("R2") else 1
        base = d[d.Analyse == "Base"].Valeur.iloc[0] * k
        ax.axvline(base, color="#1b1b1b", lw=0.7, ls="--")
        ax.axvline(0, color="0.75", lw=0.6)
        for r in d.itertuples():
            yv = pos[(r.Analyse, r.Variante)]
            taux = r.Analyse.startswith("7.")
            col = "#1b1b1b" if r.Analyse == "Base" else (SERIES[1] if taux else SERIES[0])
            ax.plot([k * r.IC95_bas, k * r.IC95_haut], [yv, yv], color=col, lw=1.1, alpha=0.55)
            ax.plot(k * r.Valeur, yv, "o", color=col, ms=3.2)
        ax.set_title(t, fontsize=7.5)
        ax.tick_params(labelsize=6.5)
        virgule(ax, "x")
    axes[0].set_yticks(range(len(variantes)), [etiquette(a, v) for a, v in variantes], fontsize=6.5)
    axes[0].invert_yaxis()
    fig.tight_layout(w_pad=0.6)
    sauver(fig, "fig8_robustesse")


# Figures de l'annexe : produites par les scripts des expériences (régénérées par run_all.py),
# rassemblées ici sous un nom stable.
ANNEXE = {
    "annexe_escalier": E12 / "fig_escalier.pdf",
    "annexe_robustesse_validation": EXP / "E11_robustesse" / "fig_courbe_specification.pdf",
    "annexe_stabilite_mixt": EXP / "E1_5_stabilite_mixt" / "fig_stabilite_mixt.pdf",
    "annexe_importance": EXP / "E1_6_importance" / "fig_importance_permutation.pdf",
    "annexe_vol_eurusd": EXP / "E2_volatilite" / "fig_vol_eurusd.pdf",
    "annexe_risque_couverture": EXP / "E3_meta" / "fig_risque_couverture.pdf",
    "annexe_valeur_cumulee": EXP / "E4_ablation" / "fig_valeur_cumulee.pdf",
    "annexe_lstm": EXP / "E5_lstm" / "fig_lstm_contre_ridge.pdf",
}


def annexe_grilles():
    """Équité du réglage : performance de validation sur toute la grille de chaque modèle."""
    g = pd.read_csv(E12 / "grille_reseaux.csv")
    c = pd.read_csv(E12 / "grille_classifieur.csv")
    sel = json.loads((E12 / "scores_selection.json").read_text())
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.4), gridspec_kw={"width_ratios": [1.3, 1.3, 0.8]})
    style = dict(patch_artist=True, widths=0.55, medianprops={"color": INK2},
                 boxprops={"facecolor": "#cfe0f5", "edgecolor": INK2}, whiskerprops={"color": INK2},
                 capprops={"color": INK2}, flierprops={"markersize": 3})
    fams = [("mlp", "mse"), ("mlp", "rank"), ("gru", "mse"), ("gru", "rank")]
    d = [g[(g.arch == a) & (g.loss == l)].ic for a, l in fams]
    axes[0].boxplot(d, tick_labels=[f"{a.upper()}\n{'MSE' if l == 'mse' else 'class.'}\n({len(x)})"
                                    for (a, l), x in zip(fams, d)], **style)
    axes[0].axhline(0, color=INK2, lw=0.6, ls="--")
    axes[0].set_ylabel("IC de rang moyen")
    axes[0].set_title("(a) Réseaux", loc="left")
    virgule(axes[0], "y", 2)
    keys = [(a, k) for a in ("mlp", "gru") for k in (0.5, 1.0)]
    d = [100 * c[(c.arch == a) & (c.k == k)].skill for a, k in keys]
    axes[1].boxplot(d, tick_labels=[f"{a.upper()}\nk = {str(k).replace('.', ',')}\n({len(x)})"
                                    for (a, k), x in zip(keys, d)], **style)
    axes[1].set_ylabel("Gain de log-loss (%)")
    axes[1].set_title("(b) Classifieur des grands mouvements", loc="left")
    virgule(axes[1], "y", 1)
    d = [100 * np.array(list(sel["r2_foret"].values())), 100 * np.array(list(sel["r2_schema"].values()))]
    axes[2].boxplot(d, tick_labels=["Forêt\n(12)", "CV de λ\n(3)"], **style)
    axes[2].axhline(0, color=INK2, lw=0.6, ls="--")
    axes[2].set_ylabel("$R^2$ de validation (%)")
    axes[2].set_title("(c) Forêt, λ", loc="left")
    virgule(axes[2], "y", 1)
    fig.tight_layout()
    sauver(fig, "annexe_grilles")


def figures_annexe():
    import shutil
    for nom, source in ANNEXE.items():
        shutil.copyfile(source, DEST / f"{nom}.pdf")


def main():
    for f in (fig3_h1, fig4_h2, fig5_h3, fig6_h4, fig7_ablation, fig8_robustesse, annexe_grilles, figures_annexe):
        f()
    print("Figures 3 à 8 écrites dans", DEST)


if __name__ == "__main__":
    import sys
    from pathlib import Path
    if "--apercu" in sys.argv:
        APERCU = Path(sys.argv[sys.argv.index("--apercu") + 1])
        APERCU.mkdir(parents=True, exist_ok=True)
    main()
