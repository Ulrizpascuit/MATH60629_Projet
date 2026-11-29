"""Tests de la comparaison de run_all.py (phase 6.1)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run_all as ra  # noqa: E402


def test_identique_et_absent(tmp_path):
    a = tmp_path / "a.csv"
    pd.DataFrame({"x": [1.0, 2.0], "nom": ["u", "v"]}).to_csv(a, index=False)
    assert ra.comparer(a, a) == ("identique", 0.0)
    statut, e = ra.comparer(a, tmp_path / "absent.csv")
    assert statut == "non régénéré" and np.isnan(e)


def test_csv_ecart_et_structure(tmp_path):
    a, b, c = tmp_path / "a.csv", tmp_path / "b.csv", tmp_path / "c.csv"
    pd.DataFrame({"x": [1.0, 2.0], "nom": ["u", "v"]}).to_csv(a, index=False)
    pd.DataFrame({"x": [1.0, 2.0 + 1e-9], "nom": ["u", "v"]}).to_csv(b, index=False)
    pd.DataFrame({"x": [1.0, 2.0], "nom": ["u", "w"]}).to_csv(c, index=False)
    statut, e = ra.comparer(a, b)
    assert statut == "écart numérique" and abs(e - 1e-9) < 1e-12
    assert ra.comparer(a, c)[0] == "différent (structure)"


def test_json_sans_durees(tmp_path):
    a, b, c = tmp_path / "a.json", tmp_path / "b.json", tmp_path / "c.json"
    a.write_text(json.dumps({"s3": 0.5, "secondes": 10, "steps": {"x": {"seconds": 3, "returncode": 0}}}))
    b.write_text(json.dumps({"s3": 0.5, "secondes": 99, "steps": {"x": {"seconds": 7, "returncode": 0}}}))
    c.write_text(json.dumps({"s3": 0.6, "secondes": 10, "steps": {"x": {"seconds": 3, "returncode": 0}}}))
    assert ra.comparer(a, b) == ("identique hors durées", 0.0)
    statut, e = ra.comparer(a, c)
    assert statut == "écart numérique" and abs(e - 0.1) < 1e-12


def test_pdf_hors_dates(tmp_path):
    a, b = tmp_path / "a.pdf", tmp_path / "b.pdf"
    a.write_bytes(b"%PDF /CreationDate (D:20261128) /Producer (x)")
    b.write_bytes(b"%PDF /CreationDate (D:20261129) /Producer (x)")
    assert ra.comparer(a, b) == ("identique hors dates", 0.0)


def test_npz(tmp_path):
    a, b = tmp_path / "a.npz", tmp_path / "b.npz"
    np.savez(a, x=np.array([1.0, 2.0]))
    np.savez(b, x=np.array([1.0, 2.5]))
    statut, e = ra.comparer(a, b)
    assert statut == "écart numérique" and e == 0.5


def test_fichiers_resultats_excluent_le_test_final_et_le_code():
    f = ra.fichiers_resultats(ra.ROOT)
    assert f and not any(x.startswith(("experiments/E12_test_final/", "experiments/logs/")) for x in f)
    assert not any(x.endswith(".py") for x in f)
    assert "experiments/E10_repetition/verification.json" in f


def test_ordre_des_etapes():
    """Les figures du journal avant E7 (qui copie fig01) ; E5 avant E4 (qui lit E5_lstm/resume.csv)."""
    noms = [n for n, _ in ra.ETAPES]
    assert noms.index("Figures du journal") < noms.index("E7")
    assert noms.index("E5") < noms.index("E4")

