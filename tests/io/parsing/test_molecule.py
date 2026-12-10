"""Tests for molecule parsing (MOL2, SDF formats)."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import numpy as np
import pytest

from proxide.chem import gaff2 as gaff2_mod
from proxide.io.parsing.molecule import Molecule
from tests._optional import require_optional, requires_optional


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

# Test MOL2 content (simplified benzene-like structure)
BENZENE_MOL2 = """\
@<TRIPOS>MOLECULE
benzene
 6 6 0 0 0
SMALL
bcc


@<TRIPOS>ATOM
      1 C1          1.2124    0.7000    0.0000 ca        1 LIG     -0.115000
      2 C2          1.2124   -0.7000    0.0000 ca        1 LIG     -0.115000
      3 C3          0.0000   -1.4000    0.0000 ca        1 LIG     -0.115000
      4 C4         -1.2124   -0.7000    0.0000 ca        1 LIG     -0.115000
      5 C5         -1.2124    0.7000    0.0000 ca        1 LIG     -0.115000
      6 C6          0.0000    1.4000    0.0000 ca        1 LIG     -0.115000
@<TRIPOS>BOND
     1     1     2 ar
     2     2     3 ar
     3     3     4 ar
     4     4     5 ar
     5     5     6 ar
     6     6     1 ar
@<TRIPOS>SUBSTRUCTURE
     1 LIG         1 TEMP              0 ****  ****    0 ROOT
"""


# Real-convention (explicit-hydrogen) benzene, for tests that exercise
# `_to_rdkit()` -- unlike BENZENE_MOL2 above, whose heavy-atom-only shape is
# a deliberate simplification for the plain-parsing tests around it, and
# would need `_to_rdkit()` to fall back to RDKit's implicit-valence H
# filling (a fallback that only ever existed for hand-simplified test
# fixtures like this one -- see molecule.py's `_to_rdkit()` docstring).
BENZENE_MOL2_EXPLICIT_H = """\
@<TRIPOS>MOLECULE
benzene
 12 12 0 0 0
SMALL
bcc


@<TRIPOS>ATOM
      1 C1          1.2124    0.7000    0.0000 ca        1 LIG     -0.115000
      2 C2          1.2124   -0.7000    0.0000 ca        1 LIG     -0.115000
      3 C3          0.0000   -1.4000    0.0000 ca        1 LIG     -0.115000
      4 C4         -1.2124   -0.7000    0.0000 ca        1 LIG     -0.115000
      5 C5         -1.2124    0.7000    0.0000 ca        1 LIG     -0.115000
      6 C6          0.0000    1.4000    0.0000 ca        1 LIG     -0.115000
      7 H1          2.1552    1.2445    0.0000 ha        1 LIG      0.115000
      8 H2          2.1552   -1.2445    0.0000 ha        1 LIG      0.115000
      9 H3          0.0000   -2.4890    0.0000 ha        1 LIG      0.115000
     10 H4         -2.1552   -1.2445    0.0000 ha        1 LIG      0.115000
     11 H5         -2.1552    1.2445    0.0000 ha        1 LIG      0.115000
     12 H6          0.0000    2.4890    0.0000 ha        1 LIG      0.115000
@<TRIPOS>BOND
     1     1     2 ar
     2     2     3 ar
     3     3     4 ar
     4     4     5 ar
     5     5     6 ar
     6     6     1 ar
     7     1     7 1
     8     2     8 1
     9     3     9 1
    10     4    10 1
    11     5    11 1
    12     6    12 1
@<TRIPOS>SUBSTRUCTURE
     1 LIG         1 TEMP              0 ****  ****    0 ROOT
"""


# Test SDF content (simplified methane)
METHANE_SDF = """\
methane
  RDKit          3D

  5  4  0  0  0  0  0  0  0  0999 V2000
    0.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    0.0000    0.0000    1.0900 H   0  0  0  0  0  0  0  0  0  0  0  0
    1.0267    0.0000   -0.3633 H   0  0  0  0  0  0  0  0  0  0  0  0
   -0.5133   -0.8892   -0.3633 H   0  0  0  0  0  0  0  0  0  0  0  0
   -0.5133    0.8892   -0.3633 H   0  0  0  0  0  0  0  0  0  0  0  0
  1  2  1  0
  1  3  1  0
  1  4  1  0
  1  5  1  0
M  END
$$$$
"""


class TestMoleculeFromMol2:
    """Tests for Molecule.from_mol2()."""
    
    def test_parse_benzene_mol2(self):
        """Test parsing a simple benzene MOL2 file."""
        with tempfile.NamedTemporaryFile(suffix=".mol2", mode="w", delete=False) as f:
            f.write(BENZENE_MOL2)
            mol2_path = f.name
        
        try:
            mol = Molecule.from_mol2(mol2_path)
            
            assert mol.name == "benzene"
            assert mol.n_atoms == 6
            assert mol.n_bonds == 6
            
            # Check atom types (should be GAFF 'ca' for aromatic carbon)
            assert all(t == "ca" for t in mol.atom_types)
            
            # Check elements
            assert all(e == "C" for e in mol.elements)
            
            # Check charges
            assert mol.charges.shape == (6,)
            np.testing.assert_allclose(mol.charges, -0.115, rtol=1e-3)
            
            # Check positions shape
            assert mol.positions.shape == (6, 3)
            
            # Check bonds (0-indexed)
            expected_bonds = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0)]
            assert set(mol.bonds) == set(expected_bonds)
            
            # Check bond orders (aromatic -> 1)
            assert all(o == 1 for o in mol.bond_orders)

            # Check aromaticity is tracked separately from bond_orders --
            # this is what lets _to_rdkit() distinguish a real aromatic
            # ring from a plain single-bonded (e.g. cyclohexane) ring.
            assert all(mol.bond_aromatic)
        finally:
            Path(mol2_path).unlink()

    @_SKIP_NO_DEF
    def test_to_rdkit_perceives_aromaticity(self):
        """`_to_rdkit()` must round-trip TRIPOS "ar" bonds as real RDKit
        aromaticity, not silently flatten them to a uniform-single-bonded
        (non-aromatic) ring -- confirmed post-260820 audit as a real,
        already-shipped bug affecting every existing `_to_rdkit()` caller
        (e.g. `proxide.chem.partial_charges`), not just new code. Without
        the fix, RDKit has no Kekule alternation to perceive aromaticity
        from, and `assign_gaff2_atom_types` mistypes every ring carbon.
        """
        require_optional("rdkit", extra="molecules")
        from proxide.chem.gaff2 import assign_gaff2_atom_types

        with tempfile.NamedTemporaryFile(suffix=".mol2", mode="w", delete=False) as f:
            f.write(BENZENE_MOL2_EXPLICIT_H)
            mol2_path = f.name

        try:
            mol = Molecule.from_mol2(mol2_path)
            rdmol = mol._to_rdkit()

            ring_atoms = [a for a in rdmol.GetAtoms() if a.GetSymbol() == "C"]
            assert all(atom.GetIsAromatic() for atom in ring_atoms)

            types = assign_gaff2_atom_types(rdmol)
            assert types == ["ca"] * 6 + ["ha"] * 6
        finally:
            Path(mol2_path).unlink()

    def test_to_rdkit_does_not_fabricate_implicit_hydrogens_when_file_has_explicit_h(self):
        """A real (explicit-hydrogen) mol2 lists every atom -- a terminal
        heteroatom with fewer bonds than RDKit's default neutral valence
        (e.g. a deprotonated carboxylate oxygen, single-bonded to its
        carbon with no H record anywhere in the file) is charged, not
        missing a real hydrogen. `_to_rdkit()` must not let RDKit's default
        implicit-valence model silently invent one -- confirmed 260821 as
        the actual cause of the geostd bulk-sample's two largest mismatch
        buckets ("o"->"oh", "c"->"c3" on carboxylate-type groups): the
        fabricated implicit H inflated the oxygen's degree from 1 to 2,
        which fails GAFF2's `ATD o * 8 1 &` rule (connum must be exactly 1)
        and falls through to the generic 2-connection "oh" rule instead.
        Real antechamber never does this since it treats an ac/mol2 file's
        atom list as complete.
        """
        require_optional("rdkit", extra="molecules")

        acetate_mol2 = """\
@<TRIPOS>MOLECULE
acetate
 7 6 0 0 0
SMALL
bcc


@<TRIPOS>ATOM
      1 C1          0.0000    0.0000    0.0000 c3        1 LIG      0.000000
      2 H1          1.0000    0.0000    0.0000 hc        1 LIG      0.000000
      3 H2         -0.5000    0.8660    0.0000 hc        1 LIG      0.000000
      4 H3         -0.5000   -0.8660    0.0000 hc        1 LIG      0.000000
      5 C2         -0.5000    0.0000    1.4000 c         1 LIG      0.700000
      6 O1          0.2000    0.0000    2.3000 o         1 LIG     -0.700000
      7 O2         -1.8000    0.0000    1.5000 o         1 LIG     -0.700000
@<TRIPOS>BOND
     1     1     2 1
     2     1     3 1
     3     1     4 1
     4     1     5 1
     5     5     6 1
     6     5     7 1
@<TRIPOS>SUBSTRUCTURE
     1 LIG         1 TEMP              0 ****  ****    0 ROOT
"""
        with tempfile.NamedTemporaryFile(suffix=".mol2", mode="w", delete=False) as f:
            f.write(acetate_mol2)
            mol2_path = f.name

        try:
            mol = Molecule.from_mol2(mol2_path)
            rdmol = mol._to_rdkit()
            o1 = rdmol.GetAtomWithIdx(5)
            o2 = rdmol.GetAtomWithIdx(6)
            assert o1.GetSymbol() == "O" and o2.GetSymbol() == "O"
            assert o1.GetDegree() == 1 and o1.GetTotalNumHs() == 0
            assert o2.GetDegree() == 1 and o2.GetTotalNumHs() == 0
        finally:
            Path(mol2_path).unlink()

    def test_real_mol2_file(self):
        """Parse the tracked benzene.mol2 fixture (replaces an external imatinib path).

        Imatinib's counts and nitrogen types do not apply to benzene, so the
        assertions are benzene's: 6 aromatic carbons, 6 aromatic bonds.
        """
        mol = Molecule.from_mol2(Path(__file__).parent / "benzene.mol2")

        assert mol.n_atoms == 6
        assert mol.n_bonds == 6
        assert set(mol.atom_types) == {"ca"}  # Aromatic carbons only


class TestMoleculeFromSdf:
    """Tests for Molecule.from_sdf()."""
    
    def test_parse_methane_sdf(self):
        """Test parsing a simple methane SDF file."""
        with tempfile.NamedTemporaryFile(suffix=".sdf", mode="w", delete=False) as f:
            f.write(METHANE_SDF)
            sdf_path = f.name
        
        try:
            mol = Molecule.from_sdf(sdf_path)
            
            assert mol.name == "methane"
            assert mol.n_atoms == 5
            assert mol.n_bonds == 4
            
            # SDF doesn't have GAFF types
            assert all(t == "" for t in mol.atom_types)
            
            # Check elements
            assert mol.elements[0] == "C"
            assert mol.elements[1:] == ["H"] * 4
            
            # Check positions shape
            assert mol.positions.shape == (5, 3)
            
            # Carbon at origin
            np.testing.assert_allclose(mol.positions[0], [0, 0, 0], atol=1e-4)
        finally:
            Path(sdf_path).unlink()


class TestMoleculeProperties:
    """Tests for Molecule properties and methods."""
    
    def test_n_atoms_n_bonds(self):
        """Test n_atoms and n_bonds properties."""
        with tempfile.NamedTemporaryFile(suffix=".mol2", mode="w", delete=False) as f:
            f.write(BENZENE_MOL2)
            mol2_path = f.name
        
        try:
            mol = Molecule.from_mol2(mol2_path)
            assert mol.n_atoms == 6
            assert mol.n_bonds == 6
        finally:
            Path(mol2_path).unlink()


class TestMoleculeFromSmiles:
    """Tests for Molecule.from_smiles() (requires RDKit)."""
    
    def test_smiles_requires_rdkit(self):
        """Test that SMILES parsing gives helpful error without RDKit."""
        try:
            from rdkit import Chem  # noqa: F401
            rdkit_available = True
        except ImportError:
            rdkit_available = False
        
        if not rdkit_available:
            with pytest.raises(ImportError, match="RDKit"):
                Molecule.from_smiles("C")
    
    @requires_optional("rdkit", extra="molecules")
    def test_smiles_to_molecule(self):
        """Test SMILES -> Molecule conversion with RDKit."""
        mol = Molecule.from_smiles("C")  # Methane

        assert mol.n_atoms == 5  # C + 4 H
        assert mol.n_bonds == 4
        assert "C" in mol.elements
        assert "H" in mol.elements
        # SMILES carries no partial charges: unknown, not zero (debt #1929).
        assert mol.charges is None


class TestMoleculeChargesUnknownIsNotZero:
    """Debt #1929: absent partial charges are ``None`` (unknown), never 0.0.

    Every assertion here failed before the fix: the MOL2 reader filled a
    missing charge column with 0.0, ignored a ``NO_CHARGES`` header, SDF and
    SMILES filled 0.0 unconditionally, and ``parameterize()`` overwrote real
    parsed charges with the Rust backend's all-zero placeholder.
    """

    @staticmethod
    def _write(tmp_path: Path, text: str) -> Path:
        path = tmp_path / "mol.mol2"
        path.write_text(text)
        return path

    def test_charged_mol2_keeps_real_charges(self, tmp_path):
        mol = Molecule.from_mol2(self._write(tmp_path, BENZENE_MOL2))
        assert mol.charges is not None
        np.testing.assert_allclose(mol.charges, -0.115, rtol=1e-3)

    def test_no_charges_header_yields_none_despite_zero_column(self, tmp_path):
        text = BENZENE_MOL2.replace("SMALL\nbcc\n", "SMALL\nNO_CHARGES\n").replace(
            "-0.115000", " 0.000000"
        )
        assert "NO_CHARGES" in text
        mol = Molecule.from_mol2(self._write(tmp_path, text))
        assert mol.charges is None

    def test_blank_name_line_does_not_shift_charge_type(self, tmp_path):
        # The name line may be blank; positional MOLECULE lines must be
        # counted raw, or NO_CHARGES is missed and its 0.0 column is trusted.
        text = BENZENE_MOL2.replace("benzene\n", "\n", 1).replace(
            "SMALL\nbcc\n", "SMALL\nNO_CHARGES\n"
        ).replace("-0.115000", " 0.000000")
        mol = Molecule.from_mol2(self._write(tmp_path, text))
        assert mol.charges is None
        assert mol.name == "mol"  # file stem; the blank name is not replaced by the counts line

    def test_comment_in_molecule_section_does_not_shift_charge_type(self, tmp_path):
        text = BENZENE_MOL2.replace(
            "@<TRIPOS>MOLECULE\n", "@<TRIPOS>MOLECULE\n# generated by a tool\n", 1
        ).replace("SMALL\nbcc\n", "SMALL\nNO_CHARGES\n").replace("-0.115000", " 0.000000")
        mol = Molecule.from_mol2(self._write(tmp_path, text))
        assert mol.charges is None
        assert mol.name == "benzene"

    def test_missing_charge_column_yields_none(self, tmp_path):
        text = BENZENE_MOL2.replace("        1 LIG     -0.115000", "")
        assert "-0.115" not in text
        mol = Molecule.from_mol2(self._write(tmp_path, text))
        assert mol.charges is None
        assert mol.n_atoms == 6

    def test_partially_missing_charge_column_raises(self, tmp_path):
        text = BENZENE_MOL2.replace(
            "0.0000    1.4000    0.0000 ca        1 LIG     -0.115000",
            "0.0000    1.4000    0.0000 ca",
        )
        with pytest.raises(ValueError, match="5 of 6"):
            Molecule.from_mol2(self._write(tmp_path, text))

    def test_sdf_charges_are_none(self, tmp_path):
        path = tmp_path / "methane.sdf"
        path.write_text(METHANE_SDF)
        assert Molecule.from_sdf(path).charges is None

    def test_backend_reports_missing_terms_instead_of_zeros(self):
        # Debt #2352, through the real compiled binding: no all-zero charges
        # and no generic bonded parameters -- the keys are absent and named.
        import proxide

        coords = np.array(
            [[0, 0, 0], [1.52, 0, 0], [2.03, 1.43, 0], [3.45, 1.43, 0.3]], np.float32
        )
        out = proxide.parameterize_molecule(coords, ["C", "C", "C", "O"])
        for key in ("charges", "bond_params", "angle_params", "dihedral_params"):
            assert key not in out, key
            assert key in out["unparameterized_terms"], key
        assert len(out["bonds"]) > 0  # topology is still real and returned

    def test_parameterize_does_not_clobber_parsed_charges(self, tmp_path, monkeypatch):
        import proxide

        mol = Molecule.from_mol2(self._write(tmp_path, BENZENE_MOL2))

        def fake_parameterize_molecule(positions, elements, bond_tolerance=1.3):
            # Mirrors the backend as it was before debt #2352: an all-zero
            # charges placeholder. parameterize() must never copy such an
            # array into parsed charges, whatever the backend returns.
            n = len(elements)
            return {
                "atom_types": ["ca"] * n,
                "charges": np.zeros(n, np.float32),
                "bonds": [],
            }

        fake = type(
            "FakeProxider",
            (),
            {"parameterize_molecule": staticmethod(fake_parameterize_molecule)},
        )
        monkeypatch.setattr(proxide, "_proxider", fake, raising=False)
        mol.parameterize()
        np.testing.assert_allclose(mol.charges, -0.115, rtol=1e-3)

