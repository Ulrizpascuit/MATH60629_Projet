"""Phase 6.2 — Vérifie que chaque chiffre du rapport correspond aux CSV.

Trois contrôles :
  1. rapport/chiffres.tex, rapport/chiffres_reproduction.tex et rapport/tables/ sont à jour : les
     régénérer à partir des CSV redonne exactement les mêmes fichiers ;
  2. le texte du rapport (rapport/*.tex, sauf les fichiers de chiffres générés) ne tape aucun nombre
     décimal à la main : tout nombre décimal y vient d'une macro, sauf les constantes de conception
     fixées d'avance par le pré-enregistrement (liste CONSTANTES ci-dessous) ;
  3. chaque macro de chiffres utilisée dans le texte existe.
Le vérificateur échoue (code de sortie 1) au moindre écart.

Usage : .venv/bin/python Code/experiments/verifier_chiffres.py"""
import re
import sys
import tempfile
from pathlib import Path

import chiffres_rapport as cr

# Constantes de conception, fixées avant tout résultat (pré-enregistrement, sections 2 à 8, et
# hyperparamètres d'Ulrich) : ce ne sont pas des résultats.
CONSTANTES = {"0{,}5", "0{,}45", "0{,}475", "0{,}525", "0{,}55", "0{,}95", "0{,}05", "0{,}1", "0{,}2",
              "0{,}3", "2{,}5", "97{,}5", "1{,}96"}
# Nombres décimaux du texte : virgule française protégée (0{,}88) ou virgule nue suivie d'au moins deux
# chiffres (0,88). Les points décimaux sont des longueurs ou des coordonnées LaTeX, et « (1,1) » un ordre.
DECIMAL = re.compile(r"(?<![\w{])\d+(?:\{,\}\d+|,\d{2,})")
GENERES = {"chiffres.tex", "chiffres_reproduction.tex"}


def sans_commentaires(texte):
    return "\n".join(re.sub(r"(?<!\\)%.*", "", ligne) for ligne in texte.splitlines())


def a_jour():
    """Régénère chiffres.tex et les tableaux dans un dossier temporaire et compare."""
    ecarts = []
    original = cr.RAPPORT
    with tempfile.TemporaryDirectory() as tmp:
        cr.RAPPORT = Path(tmp)
        cr.M.clear()
        cr.main()
        for f in sorted(Path(tmp).rglob("*.tex")):
            ref = original / f.relative_to(tmp)
            if not ref.exists() or ref.read_text(encoding="utf-8") != f.read_text(encoding="utf-8"):
                ecarts.append(str(ref.relative_to(original)))
    cr.RAPPORT = original
    return ecarts


def nombres_tapes(dossier):
    """Nombres décimaux tapés à la main dans le texte, hors constantes de conception."""
    trouves = []
    for f in sorted(dossier.glob("*.tex")):
        if f.name in GENERES:
            continue
        for i, ligne in enumerate(sans_commentaires(f.read_text(encoding="utf-8")).splitlines(), 1):
            for n in DECIMAL.findall(ligne):
                if n.replace(",", "{,}") not in CONSTANTES and n not in CONSTANTES:
                    trouves.append(f"{f.name}:{i} : {n}")
    return trouves


def macros_inconnues(dossier):
    definies = set()
    for nom in GENERES:
        if (dossier / nom).exists():
            definies |= set(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}", (dossier / nom).read_text(encoding="utf-8")))
    prefixes = ("Rdeux", "Hun", "ICmoyen", "ICp", "ICHolm", "Qlike", "Hdeux", "AUC", "Ecart", "Part", "Brier",
                "Sharpe", "Placebo", "Graines", "IC", "DSR", "SRzero", "Semaines", "Effet", "Marche", "NVariantes",
                "Garch", "EMD", "Puissance", "Faux", "Nb", "BH", "Reprod")
    inconnues = []
    for f in sorted(dossier.glob("*.tex")):
        if f.name in GENERES:
            continue
        for nom in re.findall(r"\\([A-Z][A-Za-z]+)", sans_commentaires(f.read_text(encoding="utf-8"))):
            if nom.startswith(prefixes) and nom not in definies:
                inconnues.append(f"{f.name} : \\{nom}")
    return inconnues


def main():
    pas_a_jour = a_jour()
    tapes = nombres_tapes(cr.RAPPORT)
    inconnues = macros_inconnues(cr.RAPPORT)
    for titre, liste in (("Fichiers générés pas à jour", pas_a_jour), ("Nombres tapés à la main", tapes),
                         ("Macros de chiffres inconnues", inconnues)):
        print(f"{titre} : {len(liste)}")
        for x in liste:
            print("   ", x)
    if pas_a_jour or tapes or inconnues:
        sys.exit(1)
    print("Chaque chiffre du rapport vient des CSV.")


if __name__ == "__main__":
    main()
