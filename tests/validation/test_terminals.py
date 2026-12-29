"""Validation tests for terminal hydrogen placement against hydride."""

import numpy as np
import pytest

from proxide import CoordFormat, OutputSpec, parse_structure
from tests._optional import require_optional

struc = require_optional("biotite.structure", extra="trajectories")
pdb = require_optional("biotite.structure.io.pdb", extra="trajectories")
hydride = require_optional("hydride")


@pytest.fixture
def peptide_pdb(tmp_path):
    """Create a valid ALA-GLY dipeptide PDB file."""
    pdb_content = """
ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00  0.00           N
ATOM      2  CA  ALA A   1       1.458   0.000   0.000  1.00  0.00           C
ATOM      3  C   ALA A   1       2.000   1.500   0.000  1.00  0.00           C
ATOM      4  O   ALA A   1       1.500   2.500   0.000  1.00  0.00           O
ATOM      5  CB  ALA A   1       2.000  -0.800   1.200  1.00  0.00           C
ATOM      6  N   GLY A   2       3.300   1.500   0.000  1.00  0.00           N
ATOM      7  CA  GLY A   2       4.000   2.800   0.000  1.00  0.00           C
ATOM      8  C   GLY A   2       5.500   2.800   0.000  1.00  0.00           C
ATOM      9  O   GLY A   2       6.200   3.800   0.000  1.00  0.00           O
"""
    p = tmp_path / "peptide.pdb"
    p.write_text(pdb_content.strip())
    return str(p)


@pytest.mark.xfail(strict=True, raises=ValueError, reason="track 2: Rust hydrogen placement is switched off (add_hydrogens=True raises); the placer returns in 0.3.3")
def test_terminal_hydrogens_counts(peptide_pdb):
    """Verify N-terminal and C-terminal hydrogen counts match hydride."""
    # 1. Run Hydride (Reference)
    pdb_file = pdb.PDBFile.read(peptide_pdb)
    biotite_struc = pdb_file.get_structure()[0]
    biotite_struc = biotite_struc[biotite_struc.element != "H"]

    # Infer bonds via templates (not distance)
    biotite_struc.bonds = struc.connect_via_residue_names(biotite_struc)

    if "charge" not in biotite_struc.get_annotation_categories():
        biotite_struc.set_annotation("charge", np.zeros(biotite_struc.array_length(), dtype=int))

    hydride_struc, _ = hydride.add_hydrogen(biotite_struc)

    mask_res1_h = (hydride_struc.res_id == 1) & (hydride_struc.element == "H")
    mask_res2_h = (hydride_struc.res_id == 2) & (hydride_struc.element == "H")

    ref_count_1 = int(np.sum(mask_res1_h))
    ref_count_2 = int(np.sum(mask_res2_h))

    # 2. Run Rust via proxide.parse_structure (Full returns flat per-atom arrays)
    spec = OutputSpec(
        add_hydrogens=True,
        coord_format=CoordFormat.Full,
        remove_solvent=True,
    )
    result = parse_structure(peptide_pdb, spec)

    atom_res_ids = np.asarray(result.atom_residue_ids)
    atom_mask = np.asarray(result.atom_mask)
    atom_names = np.asarray(result.atom_names)

    # Res 1 (ALA N-term)
    names_1 = atom_names[(atom_res_ids == 1) & (atom_mask > 0.5)]
    rust_count_1 = sum(1 for n in names_1 if n.strip().startswith("H"))

    # Res 2 (GLY C-term)
    names_2 = atom_names[(atom_res_ids == 2) & (atom_mask > 0.5)]
    rust_count_2 = sum(1 for n in names_2 if n.strip().startswith("H"))

    assert rust_count_1 == ref_count_1, (
        f"N-term mismatch: Rust={rust_count_1} "
        f"({[n for n in names_1 if n.strip().startswith('H')]}), Ref={ref_count_1}"
    )
    assert rust_count_2 == ref_count_2, (
        f"C-term mismatch: Rust={rust_count_2} "
        f"({[n for n in names_2 if n.strip().startswith('H')]}), Ref={ref_count_2}"
    )
