"""Regression tests for #2420: GAFF2 FFXML NH3+ and indole-NH parameterization.

Follows OD2 (see tests/test_gaff2.py:20-25): ATOMTYPE_GFF2.DEF is never fetched or
stubbed locally. Tests requiring ATOMTYPE_GFF2.DEF skip cleanly when absent so
local suites stay green while CI (which fetches the pinned DEF) runs and passes them.
"""

from __future__ import annotations

import logging
import os
import warnings
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from tests._optional import require_optional

Chem = require_optional("rdkit.Chem", extra="molecules")
from rdkit.Chem import AllChem  # noqa: E402

from proxide.chem import gaff2 as gaff2_mod  # noqa: E402
from proxide.chem.gaff2 import (  # noqa: E402
    Gaff2ParameterMissingError,
    build_gaff2_ffxml,
)


def _has_gaff2_def() -> bool:
    """Return True if ATOMTYPE_GFF2.DEF exists locally without fetching or stubbing."""
    override = os.environ.get("PROXIDE_GAFF2_DEF")
    if override:
        return Path(override).is_file()
    return gaff2_mod._default_def_path().is_file()


_SKIP_NO_DEF = pytest.mark.skipif(
    not _has_gaff2_def(),
    reason="ATOMTYPE_GFF2.DEF absent locally (OD2 policy)",
)


def _prepare_mol(smiles: str) -> Chem.Mol:
    mol = Chem.MolFromSmiles(smiles)
    assert mol is not None, f"Failed to parse SMILES: {smiles}"
    mol = Chem.AddHs(mol)
    AllChem.SanitizeMol(mol)
    return mol


def _assert_ffxml_bonds_valid(mol: Chem.Mol, ffxml: str, resname: str) -> dict[str, str]:
    """Parse FFXML and assert every bond has k > 0 and every X-H bond < 0.12 nm."""
    root = ET.fromstring(ffxml)
    type_classes: dict[str, str] = {
        el.attrib["name"]: el.attrib["class"] for el in root.findall("./AtomTypes/Type")
    }
    h_types = {
        f"{resname}_{atom.GetIdx()}"
        for atom in mol.GetAtoms()
        if atom.GetAtomicNum() == 1
    }
    n_types = {
        f"{resname}_{atom.GetIdx()}"
        for atom in mol.GetAtoms()
        if atom.GetAtomicNum() == 7
    }

    bonds = root.findall("./HarmonicBondForce/Bond")
    assert len(bonds) == mol.GetNumBonds()

    xh_seen = 0
    nh_seen = 0
    for bond_el in bonds:
        t1 = bond_el.attrib["type1"]
        t2 = bond_el.attrib["type2"]
        length = float(bond_el.attrib["length"])
        k = float(bond_el.attrib["k"])
        assert k > 0.0, f"Bond {t1}-{t2} has non-positive force constant k={k}"
        if t1 in h_types or t2 in h_types:
            xh_seen += 1
            assert length < 0.12, (
                f"X-H bond {t1}-{t2} ({type_classes[t1]}-{type_classes[t2]}) "
                f"length {length} nm >= 0.12 nm"
            )
            if t1 in n_types or t2 in n_types:
                nh_seen += 1

    assert xh_seen == len(h_types)
    assert nh_seen > 0
    return type_classes


def test_build_gaff2_ffxml_raises_on_missing_bond_without_dead_warning(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """#2420: missing bond parameters raise Gaff2ParameterMissingError directly."""
    mol = _prepare_mol("CC")
    # Force an atom-type pair with valid masses in gaff-2.2.20.dat but no bond row.
    fake_types = ["cz", "op"] + ["hc"] * (mol.GetNumAtoms() - 2)
    monkeypatch.setattr(gaff2_mod, "assign_gaff2_atom_types", lambda _mol: fake_types)
    charges = [0.0] * mol.GetNumAtoms()

    with caplog.at_level(logging.WARNING, logger="proxide.chem.gaff2"):
        with pytest.raises(Gaff2ParameterMissingError, match="no GAFF2 bond parameters"):
            build_gaff2_ffxml(mol, "LIG", charges)

    assert "missing GAFF2 parameters (kb=0)" not in caplog.text


@_SKIP_NO_DEF
def test_nh3_plus_and_indole_nh_ffxml_bonds() -> None:
    """#2420: NH3+ (n4/nz) and indole-NH (na) emit valid X-H < 0.12 nm and k > 0."""
    # 1. Ethylammonium (NH3+ probe)
    nh3_mol = _prepare_mol("CC[NH3+]")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        nh3_xml = build_gaff2_ffxml(
            nh3_mol, "ENH", [0.0] * nh3_mol.GetNumAtoms(), missing_torsions="omit"
        )
    nh3_classes = _assert_ffxml_bonds_valid(nh3_mol, nh3_xml, "ENH")
    nh3_n = next(a for a in nh3_mol.GetAtoms() if a.GetAtomicNum() == 7)
    assert nh3_classes[f"ENH_{nh3_n.GetIdx()}"] in {"n4", "nz"}
    for nbr in nh3_n.GetNeighbors():
        if nbr.GetAtomicNum() == 1:
            assert nh3_classes[f"ENH_{nbr.GetIdx()}"] == "hn"

    # 2. Indole-NH
    ind_mol = _prepare_mol("c1ccc2[nH]ccc2c1")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        ind_xml = build_gaff2_ffxml(
            ind_mol, "IND", [0.0] * ind_mol.GetNumAtoms(), missing_torsions="omit"
        )
    ind_classes = _assert_ffxml_bonds_valid(ind_mol, ind_xml, "IND")
    ind_n = next(a for a in ind_mol.GetAtoms() if a.GetAtomicNum() == 7)
    assert ind_classes[f"IND_{ind_n.GetIdx()}"] == "na"
    for nbr in ind_n.GetNeighbors():
        if nbr.GetAtomicNum() == 1:
            assert ind_classes[f"IND_{nbr.GetIdx()}"] == "hn"

    # 3. Protonated zwitterionic Trp (contains both NH3+ and indole-NH)
    trp_mol = _prepare_mol("[NH3+][C@@H](Cc1c[nH]c2ccccc12)C(=O)[O-]")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        trp_xml = build_gaff2_ffxml(
            trp_mol, "TRP", [0.0] * trp_mol.GetNumAtoms(), missing_torsions="omit"
        )
    trp_classes = _assert_ffxml_bonds_valid(trp_mol, trp_xml, "TRP")
    trp_n_classes = {
        trp_classes[f"TRP_{a.GetIdx()}"]
        for a in trp_mol.GetAtoms()
        if a.GetAtomicNum() == 7
    }
    assert trp_n_classes <= {"n4", "nz", "na"}
    assert "na" in trp_n_classes
    assert trp_n_classes & {"n4", "nz"}
