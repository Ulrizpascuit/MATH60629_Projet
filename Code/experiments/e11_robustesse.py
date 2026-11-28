"""Phase 4 — Analyses de robustesse sur la validation (pré-enregistrement, section 8 ; A6).

Choix de la 1re moitié de la validation (répétition E10) imposés ; évaluation sur la 2e moitié.
Vérifie d'abord que la version de base redonne les chiffres de E10.
Usage : .venv/bin/python Code/experiments/e11_robustesse.py [--essai]
Sorties : experiments/E11_robustesse/"""
import json
import sys
import time

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import evaluation_finale as ev  # noqa: E402
import pipeline_final as pf  # noqa: E402
import robustesse as rb  # noqa: E402
from common import EXP, out_dir, write_environment  # noqa: E402

E10 = EXP / "E10_repetition"
COULEUR, COULEUR_BASE = "#2a78d6", "#1b1b1b"


def verifier_base(courbe, h1, strategies):
    """La version de base doit redonner les R²_OS de H1 et les Sharpe de l'évaluation principale."""
    b = courbe[courbe.Analyse == "Base"].set_index("Mesure").Valeur
    h1 = h1.set_index("Famille").R2_OS
    st = strategies.set_index("Strategie").Sharpe
    attendu = {"R2_OS MIXT": h1["MIXT"], "R2_OS Moyenne": h1["Moyenne"],
               "R2_OS Foret_reglee": h1["Foret_reglee"], "R2_OS Reseau": h1["Reseau_principal"],
               "Sharpe S3": st["MIXT | GARCH | meta"], "Sharpe Reseau sans filtre": st["Reseau | sans filtre"],
               "Sharpe Reseau meta": st["Reseau | meta"]}
    ecarts = {k: float(abs(b[k] - v)) for k, v in attendu.items()}
    assert max(ecarts.values()) < 1e-10, ecarts
    return ecarts


def figure(courbe, dest):
    """Courbe de spécification : une colonne par mesure, une ligne par variante, IC à 95 %."""
    variantes = courbe[["Analyse", "Variante"]].drop_duplicates().values.tolist()
    variantes.sort(key=lambda v: (v[0] != "Base", v[0]))       # tri stable : base, puis 1 à 7
    fig, axes = plt.subplots(1, len(rb.MESURES), figsize=(17, 0.32 * len(variantes) + 1.6), sharey=True)
    pos = {tuple(v): i for i, v in enumerate(variantes)}
    for ax, m in zip(axes, rb.MESURES):
        c = courbe[courbe.Mesure == m]
        base = c[c.Analyse == "Base"].Valeur.iloc[0]
        ax.axvline(base, color=COULEUR_BASE, lw=0.8, ls="--")
        ax.axvline(0, color="0.7", lw=0.6)
        for r in c.itertuples():
            yv = pos[(r.Analyse, r.Variante)]
            col = COULEUR_BASE if r.Analyse == "Base" else COULEUR
            ax.plot([r.IC95_bas, r.IC95_haut], [yv, yv], color=col, lw=1.2, alpha=0.6)
            ax.plot(r.Valeur, yv, "o", color=col, ms=4)
        ax.set_title(m.replace("R2_OS", "R²_OS").replace("Foret_reglee", "forêt"), fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=7)
    axes[0].set_yticks(range(len(variantes)))
    axes[0].set_yticklabels([f"{a} — {v}" if a != "Base" else "Base" for a, v in variantes], fontsize=7)
    axes[0].invert_yaxis()
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(dest / f"fig_courbe_specification.{ext}", dpi=200)
    plt.close(fig)


def controle_reseau(R):
    """Réentraîné sur les 5 devises par le chemin des variantes, le réseau doit redonner celui de base."""
    nn = rb.reseaux_imposes(R["P"], R["d"], R["choix"], "controle_5_devises")
    ecarts = {f: float(np.abs(v - R["reseaux_ens"][f]).max()) for f, v in nn.items()}
    assert max(ecarts.values()) == 0.0, ecarts
    return ecarts


def lancer(R, h1, strategies_base, dest, sharpes_hebdo=None):
    """sharpes_hebdo : dispersion du Deflated Sharpe (test final : les 121 essais du registre) ;
    absent, celle des stratégies de la répétition."""
    t0 = time.time()
    controle = controle_reseau(R)
    if sharpes_hebdo is None:
        sharpes_hebdo = list(strategies_base["Sharpe"].dropna() / np.sqrt(52))
    courbe, dsr, ecart_taux = rb.robustesse(R, sharpes_hebdo)
    res = {"secondes": round(time.time() - t0), "deflated_sharpe": dsr,
           "ecarts_base_vs_evaluation": verifier_base(courbe, h1, strategies_base),
           "ecart_reseau_reentraine_5_devises": controle}
    courbe.to_csv(dest / "courbe_specification.csv", index=False)
    ecart_taux.to_csv(dest / "ecart_taux_decales.csv", index=False)
    (dest / "resume.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=float),
                                      encoding="utf-8")
    figure(courbe, dest)
    return courbe, res


if __name__ == "__main__":
    if "--essai" in sys.argv:
        from e10_repetition import mode_essai
        P = mode_essai()
        rb.DEBUTS_VALIDATION = {"50 %": 500, "60 %": 529, "70 %": 560}
        R = pf.tout_calculer(P)
        out = ev.evaluer(R)
        dest = out_dir("E11_robustesse/essai")
        courbe, res = lancer(R, out["h1"], out["strategies"], dest)
        print(courbe.round(4).to_string())
        print(json.dumps(res, indent=1, default=float))
    else:
        DEST = out_dir("E11_robustesse")
        R = pf.tout_calculer(pf.REPETITION)
        courbe, res = lancer(R, pd.read_csv(E10 / "h1.csv"), pd.read_csv(E10 / "strategies.csv"), DEST)
        print(json.dumps(res, indent=1, default=float))
        write_environment(DEST, etapes=["robustesse"])
