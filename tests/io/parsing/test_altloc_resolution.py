"""Tests for altloc (alternate-location) resolution in proxide parsers.

Covers:
- _resolve_altlocs deduplication logic (unit tests)
- parse_pdb_raw_rust: zero dup keys by default, max-occ selection, back-compat
- parse_mmcif_rust: zero dup keys by default, max-occ selection, back-compat
- parse_structure: zero dup keys by default, max-occ selection, back-compat
  ** including mmCIF input (regression guard for #2648) **

Fixtures (committed under tests/io/parsing/):
  altloc_two_conf.pdb — ALA residue 1 chain A (PDB format)
  altloc_two_conf.cif — same residue in mmCIF format (mirrors the PDB fixture)
  Both: backbone atoms N/CA/C/O occ=1.00; CB has altloc A (occ 0.70, [1,1,0])
  and altloc B (occ 0.30, [1,2,0]).  Max-occ winner is conformer A.

Network-free: all tests use the committed fixtures.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
import pytest

FIXTURE_DIR = Path(__file__).parent
ALTLOC_PDB = FIXTURE_DIR / "altloc_two_conf.pdb"
ALTLOC_CIF = FIXTURE_DIR / "altloc_two_conf.cif"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _dup_key_count(raw) -> int:
    """Count distinct (chain_id, res_id, atom_name) keys that appear >1 time."""
    keys = list(zip(raw.chain_ids, raw.res_ids, raw.atom_names))
    return sum(1 for v in Counter(keys).values() if v > 1)


# ---------------------------------------------------------------------------
# Unit tests for _resolve_altlocs
# ---------------------------------------------------------------------------


class TestResolveAltlocs:
    """Direct tests of the _resolve_altlocs helper (no file I/O)."""

    def _make_raw(self, chain_ids, res_ids, atom_names, occupancies, b_factors, coords=None):
        """Build a minimal RawAtomData for testing."""
        from proxide.io.parsing.backend import RawAtomData

        n = len(atom_names)
        if coords is None:
            coords = np.zeros((n, 3), dtype=np.float32)
        return RawAtomData(
            num_atoms=n,
            atom_names=list(atom_names),
            res_names=["ALA"] * n,
            res_ids=list(res_ids),
            chain_ids=list(chain_ids),
            coords=np.asarray(coords, dtype=np.float32),
            elements=["C"] * n,
            occupancies=list(occupancies),
            b_factors=list(b_factors),
        )

    def test_no_duplicates_is_noop(self):
        """_resolve_altlocs returns the same object when there are no duplicates."""
        from proxide.io.parsing.backend import _resolve_altlocs

        raw = self._make_raw(
            chain_ids=["A", "A"],
            res_ids=[1, 1],
            atom_names=["N", "CA"],
            occupancies=[1.0, 1.0],
            b_factors=[10.0, 10.0],
        )
        result = _resolve_altlocs(raw)
        assert result is raw

    def test_mode_all_returns_same_object(self):
        """mode='all' returns the input unchanged, even with duplicates."""
        from proxide.io.parsing.backend import _resolve_altlocs

        raw = self._make_raw(
            chain_ids=["A", "A"],
            res_ids=[1, 1],
            atom_names=["CB", "CB"],
            occupancies=[0.70, 0.30],
            b_factors=[8.0, 12.0],
        )
        result = _resolve_altlocs(raw, mode="all")
        assert result is raw

    def test_max_occupancy_selected(self):
        """Atom with higher occupancy is kept."""
        from proxide.io.parsing.backend import _resolve_altlocs

        coords = np.array([[1.0, 1.0, 0.0], [1.0, 2.0, 0.0]], dtype=np.float32)
        raw = self._make_raw(
            chain_ids=["A", "A"],
            res_ids=[1, 1],
            atom_names=["CB", "CB"],
            occupancies=[0.70, 0.30],
            b_factors=[8.0, 12.0],
            coords=coords,
        )
        result = _resolve_altlocs(raw)
        assert result.num_atoms == 1
        assert _dup_key_count(result) == 0
        np.testing.assert_allclose(result.coords[0], [1.0, 1.0, 0.0])
        assert abs(result.occupancies[0] - 0.70) < 1e-6

    def test_tiebreak_lower_bfactor(self):
        """When occupancies are equal, lower B-factor wins."""
        from proxide.io.parsing.backend import _resolve_altlocs

        coords = np.array([[0.0, 0.0, 0.0], [9.9, 9.9, 9.9]], dtype=np.float32)
        raw = self._make_raw(
            chain_ids=["A", "A"],
            res_ids=[1, 1],
            atom_names=["CB", "CB"],
            occupancies=[0.50, 0.50],
            b_factors=[5.0, 20.0],
            coords=coords,
        )
        result = _resolve_altlocs(raw)
        assert result.num_atoms == 1
        np.testing.assert_allclose(result.coords[0], [0.0, 0.0, 0.0])

    def test_non_duplicate_atoms_preserved(self):
        """Atoms without altlocs (unique key) are always kept."""
        from proxide.io.parsing.backend import _resolve_altlocs

        raw = self._make_raw(
            chain_ids=["A", "A", "A"],
            res_ids=[1, 1, 1],
            atom_names=["N", "CB", "CB"],
            occupancies=[1.0, 0.70, 0.30],
            b_factors=[10.0, 8.0, 12.0],
        )
        result = _resolve_altlocs(raw)
        assert result.num_atoms == 2
        assert "N" in result.atom_names
        assert result.atom_names.count("CB") == 1


# ---------------------------------------------------------------------------
# parse_pdb_raw_rust tests
# ---------------------------------------------------------------------------


class TestParsePdbRawRust:
    """Tests for altloc resolution in parse_pdb_raw_rust."""

    def test_default_mode_zero_dup_keys(self):
        """Default altloc='occupancy' produces no duplicate (chain,res_id,atom_name) keys."""
        from proxide.io.parsing.backend import parse_pdb_raw_rust

        raw = parse_pdb_raw_rust(ALTLOC_PDB)
        assert _dup_key_count(raw) == 0, "Expected 0 duplicate keys after altloc resolution"

    def test_default_mode_max_occ_selected(self):
        """CB atom present is the one with higher occupancy (0.70, coord [1,1,0])."""
        from proxide.io.parsing.backend import parse_pdb_raw_rust

        raw = parse_pdb_raw_rust(ALTLOC_PDB)
        cb_indices = [i for i, a in enumerate(raw.atom_names) if a == "CB"]
        assert len(cb_indices) == 1, "Exactly one CB atom expected after dedup"
        i = cb_indices[0]
        assert abs(raw.occupancies[i] - 0.70) < 1e-5, (
            f"Expected occupancy 0.70, got {raw.occupancies[i]}"
        )
        np.testing.assert_allclose(
            np.asarray(raw.coords)[i],
            [1.0, 1.0, 0.0],
            atol=1e-3,
            err_msg="CB coord should match the max-occ conformer A",
        )

    def test_all_mode_preserves_duplicates(self):
        """altloc='all' preserves both CB altloc conformers (back-compat)."""
        from proxide.io.parsing.backend import parse_pdb_raw_rust

        raw_all = parse_pdb_raw_rust(ALTLOC_PDB, altloc="all")
        cb_count = raw_all.atom_names.count("CB")
        assert cb_count == 2, f"Expected 2 CB atoms with altloc='all', got {cb_count}"
        assert _dup_key_count(raw_all) == 1, "Expected 1 duplicate key with altloc='all'"

    def test_backbone_atoms_all_present(self):
        """Backbone atoms (N, CA, C, O) with occ=1.0 are never dropped."""
        from proxide.io.parsing.backend import parse_pdb_raw_rust

        raw = parse_pdb_raw_rust(ALTLOC_PDB)
        for backbone in ("N", "CA", "C", "O"):
            assert backbone in raw.atom_names, f"Backbone atom {backbone} missing after dedup"

    def test_total_atom_count_after_dedup(self):
        """After dedup: 4 backbone + 1 CB = 5 atoms total."""
        from proxide.io.parsing.backend import parse_pdb_raw_rust

        raw = parse_pdb_raw_rust(ALTLOC_PDB)
        assert raw.num_atoms == 5, f"Expected 5 atoms, got {raw.num_atoms}"


# ---------------------------------------------------------------------------
# parse_structure tests
# ---------------------------------------------------------------------------


class TestParseStructureAltloc:
    """Tests for altloc resolution in the high-level parse_structure API."""

    def test_default_mode_no_dup_keys_via_raw(self):
        """parse_structure default produces a Protein; underlying RawAtomData has 0 dup keys."""
        from proxide.io.parsing.backend import parse_pdb_raw_rust, parse_structure

        # Confirm the high-level parse doesn't regress raw dedup
        raw = parse_pdb_raw_rust(ALTLOC_PDB)
        assert _dup_key_count(raw) == 0

        # parse_structure should succeed and return 1 residue
        prot = parse_structure(ALTLOC_PDB)
        assert prot.coordinates.shape[0] == 1, "Expected 1 ALA residue"

    def test_altloc_all_returns_protein(self):
        """altloc='all' path still returns a valid Protein (back-compat)."""
        from proxide.io.parsing.backend import parse_structure

        prot = parse_structure(ALTLOC_PDB, altloc="all")
        assert prot.coordinates.shape[0] >= 1


# ---------------------------------------------------------------------------
# parse_mmcif_rust tests  (mirrors TestParsePdbRawRust)
# ---------------------------------------------------------------------------


class TestParseMmcifRust:
    """Tests for altloc resolution in parse_mmcif_rust (mmCIF format)."""

    def test_default_mode_zero_dup_keys(self):
        """Default altloc='occupancy' produces no duplicate (chain,res_id,atom_name) keys."""
        from proxide.io.parsing.backend import parse_mmcif_rust

        raw = parse_mmcif_rust(ALTLOC_CIF)
        assert _dup_key_count(raw) == 0, "Expected 0 duplicate keys after altloc resolution"

    def test_default_mode_max_occ_selected(self):
        """CB atom kept is the one with higher occupancy (0.70, coord [1,1,0])."""
        from proxide.io.parsing.backend import parse_mmcif_rust

        raw = parse_mmcif_rust(ALTLOC_CIF)
        cb_indices = [i for i, a in enumerate(raw.atom_names) if a == "CB"]
        assert len(cb_indices) == 1, "Exactly one CB atom expected after dedup"
        i = cb_indices[0]
        assert abs(raw.occupancies[i] - 0.70) < 1e-5, (
            f"Expected occupancy 0.70, got {raw.occupancies[i]}"
        )
        np.testing.assert_allclose(
            np.asarray(raw.coords)[i],
            [1.0, 1.0, 0.0],
            atol=1e-3,
            err_msg="CB coord should match the max-occ conformer A",
        )

    def test_all_mode_preserves_duplicates(self):
        """altloc='all' preserves both CB altloc conformers (back-compat)."""
        from proxide.io.parsing.backend import parse_mmcif_rust

        raw_all = parse_mmcif_rust(ALTLOC_CIF, altloc="all")
        cb_count = raw_all.atom_names.count("CB")
        assert cb_count == 2, f"Expected 2 CB atoms with altloc='all', got {cb_count}"

    def test_backbone_atoms_all_present(self):
        """Backbone atoms (N, CA, C, O) with occ=1.0 are never dropped."""
        from proxide.io.parsing.backend import parse_mmcif_rust

        raw = parse_mmcif_rust(ALTLOC_CIF)
        for backbone in ("N", "CA", "C", "O"):
            assert backbone in raw.atom_names, f"Backbone atom {backbone} missing after dedup"

    def test_total_atom_count_after_dedup(self):
        """After dedup: 4 backbone + 1 CB = 5 atoms total."""
        from proxide.io.parsing.backend import parse_mmcif_rust

        raw = parse_mmcif_rust(ALTLOC_CIF)
        assert raw.num_atoms == 5, f"Expected 5 atoms, got {raw.num_atoms}"


# ---------------------------------------------------------------------------
# parse_structure on mmCIF  (#2648 regression guard)
# ---------------------------------------------------------------------------


class TestParseStructureMmcif:
    """Regression tests: parse_structure must work on mmCIF input.

    Bug #2648: commit 79e2c7a replaced _proxider.parse_structure with
    _proxider.parse_pdb (PDB-only), causing parse_structure('.cif') to fail
    with "No atoms found in PDB file".  These tests guard against that
    regression.
    """

    def test_parse_structure_cif_succeeds(self):
        """parse_structure on a .cif file returns a valid Protein (regression guard)."""
        from proxide.io.parsing.backend import parse_structure

        prot = parse_structure(ALTLOC_CIF)
        assert prot is not None
        assert prot.coordinates.shape[0] == 1, "Expected 1 ALA residue from the mmCIF fixture"

    def test_parse_structure_cif_altloc_resolved(self):
        """parse_structure on .cif keeps the max-occupancy CB conformer (no duplicates)."""
        from proxide.io.parsing.backend import parse_mmcif_rust, parse_structure

        prot = parse_structure(ALTLOC_CIF)
        assert prot.coordinates.shape[0] == 1

        # Cross-check via the raw layer: no duplicate keys
        raw = parse_mmcif_rust(ALTLOC_CIF)
        assert _dup_key_count(raw) == 0, "Raw mmCIF should have 0 dup keys after dedup"

    def test_parse_structure_cif_altloc_all(self):
        """altloc='all' on a .cif file still returns a valid Protein (back-compat)."""
        from proxide.io.parsing.backend import parse_structure

        prot = parse_structure(ALTLOC_CIF, altloc="all")
        assert prot is not None
        assert prot.coordinates.shape[0] >= 1

    def test_parse_structure_pdb_still_works(self):
        """parse_structure on a .pdb file is unaffected by the mmCIF fix."""
        from proxide.io.parsing.backend import parse_structure

        prot = parse_structure(ALTLOC_PDB)
        assert prot is not None
        assert prot.coordinates.shape[0] == 1, "Expected 1 ALA residue from the PDB fixture"


# ---------------------------------------------------------------------------
# Track C (#2234): Rust-level altloc modes, zero temp files, TER, cache keys
# ---------------------------------------------------------------------------


class TestRustAltlocResolution:
    """Comprehensive tests for Rust-level resolve_altlocs (#2234)."""

    def test_zero_temp_files_created_for_pdb_and_cif(self, monkeypatch):
        """No temporary files are created when parsing PDB or mmCIF with altlocs."""
        import tempfile

        from proxide import CoordFormat, OutputSpec
        from proxide.io.parsing.backend import (
            parse_mmcif_rust,
            parse_pdb_raw_rust,
            parse_structure,
        )

        def forbid_tempfile(*_args, **_kwargs):
            raise AssertionError("NamedTemporaryFile must not be called for file parsing")

        monkeypatch.setattr(tempfile, "NamedTemporaryFile", forbid_tempfile)

        for mode in ("occupancy", "first", "A", "B", "all"):
            raw_pdb = parse_pdb_raw_rust(ALTLOC_PDB, altloc=mode)
            raw_cif = parse_mmcif_rust(ALTLOC_CIF, altloc=mode)
            prot_pdb = parse_structure(
                ALTLOC_PDB, OutputSpec(coord_format=CoordFormat.Full, altloc=mode)
            )
            prot_cif = parse_structure(
                ALTLOC_CIF, OutputSpec(coord_format=CoordFormat.Full, altloc=mode)
            )
            expected_atoms = 6 if mode == "all" else 5
            assert raw_pdb.num_atoms == expected_atoms
            assert raw_cif.num_atoms == expected_atoms
            assert prot_pdb.coordinates.shape[0] == expected_atoms
            assert prot_cif.coordinates.shape[0] == expected_atoms

    @pytest.mark.parametrize("bad_mode", ["", " ", ".", "?", "AB", "invalid", "Occupancy"])
    def test_invalid_altloc_modes_raise_value_error(self, bad_mode):
        """Invalid altloc modes fail loudly with ValueError across all entry points."""
        from proxide import OutputSpec
        from proxide.io.parsing.backend import (
            parse_mmcif_rust,
            parse_pdb_raw_rust,
            parse_structure,
        )

        with pytest.raises(ValueError, match="Invalid altloc mode"):
            OutputSpec(altloc=bad_mode)
        with pytest.raises(ValueError, match="Invalid altloc mode"):
            parse_structure(ALTLOC_PDB, altloc=bad_mode)
        with pytest.raises(ValueError, match="Invalid altloc mode"):
            parse_pdb_raw_rust(ALTLOC_PDB, altloc=bad_mode)
        with pytest.raises(ValueError, match="Invalid altloc mode"):
            parse_mmcif_rust(ALTLOC_CIF, altloc=bad_mode)

    def test_all_altloc_modes_and_cross_format_parity(self, tmp_path):
        """Verify occupancy (with alphabetical tiebreak), first, explicit A/B, and all."""
        from proxide import CoordFormat, OutputSpec
        from proxide.io.parsing.backend import (
            parse_mmcif_rust,
            parse_pdb_raw_rust,
            parse_structure,
        )

        pdb_text = (
            "ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00 10.00           N\n"
            "ATOM      2  CA BALA A   1       2.000   0.000   0.000  0.50  5.00           C\n"
            "ATOM      3  CA AALA A   1       1.000   0.000   0.000  0.50 20.00           C\n"
            "ATOM      4  C   ALA A   1       3.000   0.000   0.000  1.00 10.00           C\n"
            "ATOM      5  O   ALA A   1       3.500   1.000   0.000  1.00 10.00           O\n"
            "ATOM      6  CB AALA A   1       4.000   0.000   0.000  0.30  5.00           C\n"
            "ATOM      7  CB BALA A   1       5.000   0.000   0.000  0.70 30.00           C\n"
        )
        cif_text = (
            "data_PARITY\nloop_\n"
            "_atom_site.group_PDB\n_atom_site.id\n_atom_site.type_symbol\n"
            "_atom_site.label_atom_id\n_atom_site.label_alt_id\n_atom_site.label_comp_id\n"
            "_atom_site.auth_asym_id\n_atom_site.auth_seq_id\n"
            "_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n"
            "_atom_site.occupancy\n_atom_site.B_iso_or_equiv\n"
            "ATOM 1 N N . ALA A 1 0.0 0.0 0.0 1.00 10.0\n"
            "ATOM 2 C CA B ALA A 1 2.0 0.0 0.0 0.50 5.0\n"
            "ATOM 3 C CA A ALA A 1 1.0 0.0 0.0 0.50 20.0\n"
            "ATOM 4 C C . ALA A 1 3.0 0.0 0.0 1.00 10.0\n"
            "ATOM 5 O O . ALA A 1 3.5 1.0 0.0 1.00 10.0\n"
            "ATOM 6 C CB A ALA A 1 4.0 0.0 0.0 0.30 5.0\n"
            "ATOM 7 C CB B ALA A 1 5.0 0.0 0.0 0.70 30.0\n"
        )
        pdb_path = tmp_path / "parity.pdb"
        cif_path = tmp_path / "parity.cif"
        pdb_path.write_text(pdb_text)
        cif_path.write_text(cif_text)

        expected_serials = {
            "occupancy": [1, 3, 4, 5, 7],  # CA tiebreak -> A (3); CB occ -> B (7)
            "first": [1, 2, 4, 5, 6],      # first seen per key: CA B (2), CB A (6)
            "A": [1, 3, 4, 5, 6],          # explicit A
            "B": [1, 2, 4, 5, 7],          # explicit B
            "all": [1, 2, 3, 4, 5, 6, 7],
        }
        for mode, want_serials in expected_serials.items():
            raw_pdb = parse_pdb_raw_rust(pdb_path, altloc=mode)
            raw_cif = parse_mmcif_rust(cif_path, altloc=mode)
            assert list(raw_pdb.serial_numbers) == want_serials
            assert list(raw_cif.serial_numbers) == want_serials

            prot_pdb = parse_structure(
                pdb_path, OutputSpec(coord_format=CoordFormat.Full, altloc=mode), use_jax=False
            )
            prot_cif = parse_structure(
                cif_path, OutputSpec(coord_format=CoordFormat.Full, altloc=mode), use_jax=False
            )
            np.testing.assert_allclose(prot_pdb.coordinates, raw_pdb.coords, atol=1e-5)
            np.testing.assert_allclose(prot_cif.coordinates, raw_cif.coords, atol=1e-5)

    def test_microheterogeneity_modes(self, tmp_path):
        """Microheterogeneous SER/CYS at same residue position resolves cleanly across modes."""
        from proxide.io.parsing.backend import parse_pdb_raw_rust

        pdb_text = (
            "ATOM      1  N   SER A  10       0.000   0.000   0.000  1.00 10.00           N\n"
            "ATOM      2  CA  SER A  10       1.458   0.000   0.000  1.00 10.00           C\n"
            "ATOM      3  CB ASER A  10       2.000   1.000   0.000  0.40 10.00           C\n"
            "ATOM      4  OG ASER A  10       2.500   2.000   0.000  0.40 10.00           O\n"
            "ATOM      5  CB BCYS A  10       2.100   1.100   0.000  0.60 10.00           C\n"
            "ATOM      6  SG BCYS A  10       2.700   2.200   0.000  0.60 10.00           S\n"
        )
        pdb_path = tmp_path / "microhet.pdb"
        pdb_path.write_text(pdb_text)

        # Excluding res_name from key collapses CB (keeps occ 0.60 -> serial 5).
        raw_occ = parse_pdb_raw_rust(pdb_path, altloc="occupancy")
        assert list(raw_occ.serial_numbers) == [1, 2, 4, 5, 6]

        raw_first = parse_pdb_raw_rust(pdb_path, altloc="first")
        assert list(raw_first.serial_numbers) == [1, 2, 3, 4, 6]

        raw_a = parse_pdb_raw_rust(pdb_path, altloc="A")
        assert list(raw_a.serial_numbers) == [1, 2, 3, 4]
        assert all(r == "SER" for r in raw_a.res_names)

        raw_b = parse_pdb_raw_rust(pdb_path, altloc="B")
        assert list(raw_b.serial_numbers) == [1, 2, 5, 6]

    def test_multichar_chain_large_serial_and_ter_before_preserved(self, tmp_path):
        """Multi-char chains + >99999 serials in mmCIF and TER propagation across dropped altlocs."""
        from proxide import CoordFormat, OutputSpec
        from proxide.io.parsing.backend import (
            parse_mmcif_rust,
            parse_pdb_raw_rust,
            parse_structure,
        )

        cif_text = (
            "data_MULTICHAR\nloop_\n"
            "_atom_site.group_PDB\n_atom_site.id\n_atom_site.type_symbol\n"
            "_atom_site.label_atom_id\n_atom_site.label_alt_id\n_atom_site.label_comp_id\n"
            "_atom_site.auth_asym_id\n_atom_site.auth_seq_id\n"
            "_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n"
            "_atom_site.occupancy\n_atom_site.B_iso_or_equiv\n"
            "ATOM 100001 N N . ALA CHAIN_AB 1 0.0 0.0 0.0 1.00 10.0\n"
            "ATOM 100002 C CA A ALA CHAIN_AB 1 1.0 0.0 0.0 0.25 10.0\n"
            "ATOM 100003 C CA B ALA CHAIN_AB 1 1.5 0.0 0.0 0.75 10.0\n"
            "ATOM 100004 C C . ALA CHAIN_AB 1 2.0 0.0 0.0 1.00 10.0\n"
        )
        cif_path = tmp_path / "multichar.cif"
        cif_path.write_text(cif_text)

        raw_cif = parse_mmcif_rust(cif_path, altloc="occupancy")
        assert list(raw_cif.serial_numbers) == [100001, 100003, 100004]
        assert raw_cif.chain_ids == ["CHAIN_AB", "CHAIN_AB", "CHAIN_AB"]

        prot_cif = parse_structure(
            cif_path, OutputSpec(coord_format=CoordFormat.Full, altloc="occupancy"), use_jax=False
        )
        assert prot_cif.chain_ids == ["CHAIN_AB"]

        # TER placed right before an altloc atom that gets dropped must propagate onto the kept atom.
        pdb_text = (
            "ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00 10.00           N\n"
            "ATOM      2  CA  ALA A   1       1.458   0.000   0.000  1.00 10.00           C\n"
            "ATOM      3  C   ALA A   1       2.009   1.420   0.000  1.00 10.00           C\n"
            "TER\n"
            "ATOM      4  N  AALA A   2       2.100   1.500   0.000  0.20 10.00           N\n"
            "ATOM      5  N  BALA A   2       2.150   1.550   0.000  0.80 10.00           N\n"
            "ATOM      6  CA  ALA A   2       3.600   1.550   0.000  1.00 10.00           C\n"
        )
        pdb_path = tmp_path / "ter_altloc.pdb"
        pdb_path.write_text(pdb_text)

        raw_pdb = parse_pdb_raw_rust(pdb_path, altloc="occupancy")
        assert list(raw_pdb.serial_numbers) == [1, 2, 3, 5, 6]
        assert raw_pdb.ter_before == [False, False, False, True, False]

    def test_format_cache_entries_distinct_per_altloc_mode(self, tmp_path):
        """Cache entries for occupancy, first, A, B, and all never collide."""
        from proxide import CoordFormat, OutputSpec
        from proxide._proxider import _format_cache_stats
        from proxide.io.parsing.backend import parse_structure

        cif_path = tmp_path / "cache_altloc.cif"
        cif_path.write_text(
            "data_CACHE\nloop_\n"
            "_atom_site.group_PDB\n_atom_site.id\n_atom_site.type_symbol\n"
            "_atom_site.label_atom_id\n_atom_site.label_alt_id\n_atom_site.label_comp_id\n"
            "_atom_site.auth_asym_id\n_atom_site.auth_seq_id\n"
            "_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n"
            "_atom_site.occupancy\n_atom_site.B_iso_or_equiv\n"
            "ATOM 1 N N . ALA A 1 0.0 0.0 0.0 1.00 10.0\n"
            "ATOM 2 C CA . ALA A 1 1.0 0.0 0.0 1.00 10.0\n"
            "ATOM 3 C CB B ALA A 1 2.0 0.0 0.0 0.30 10.0\n"
            "ATOM 4 C CB A ALA A 1 9.0 0.0 0.0 0.70 10.0\n"
        )

        # Warm and verify distinct cache misses for each mode
        modes = ["occupancy", "first", "A", "B", "all"]
        first_results = {}
        for mode in modes:
            spec = OutputSpec(coord_format=CoordFormat.Full, enable_caching=True, altloc=mode)
            hits0, misses0, _ = _format_cache_stats()
            prot = parse_structure(cif_path, spec, use_jax=False)
            hits1, misses1, _ = _format_cache_stats()
            assert (hits1 - hits0, misses1 - misses0) == (0, 1), f"expected miss for {mode}"
            first_results[mode] = np.asarray(prot.coordinates).copy()

        assert first_results["all"].shape[0] == 4
        assert not np.allclose(first_results["occupancy"], first_results["first"])
        assert not np.allclose(first_results["A"], first_results["B"])

        # Subsequent reads hit each mode's own cache slot and return matching coordinates
        for mode in modes:
            spec = OutputSpec(coord_format=CoordFormat.Full, enable_caching=True, altloc=mode)
            hits0, misses0, _ = _format_cache_stats()
            prot = parse_structure(cif_path, spec, use_jax=False)
            hits1, misses1, _ = _format_cache_stats()
            assert (hits1 - hits0, misses1 - misses0) == (1, 0), f"expected hit for {mode}"
            np.testing.assert_allclose(np.asarray(prot.coordinates), first_results[mode])

    def test_resolve_altlocs_nan_and_optional_length_validation(self):
        """NaN occupancy/B-factor never wins and mismatched optional lengths raise ValueError."""
        import pytest
        from proxide import _proxider

        assert _proxider._resolve_altlocs(
            ["CA", "CA"],
            [1, 1],
            ["A", "A"],
            [float("nan"), 0.5],
            [10.0, 10.0],
            alt_locs=["A", "B"],
            mode="occupancy",
        ) == [False, True]

        assert _proxider._resolve_altlocs(
            ["CA", "CA"],
            [1, 1],
            ["A", "A"],
            [0.5, 0.5],
            [-float("nan"), 20.0],
            alt_locs=["A", "A"],
            mode="occupancy",
        ) == [False, True]

        for bad_kwargs in [
            {"alt_locs": ["A"]},
            {"insertion_codes": [" "]},
            {"model_ids": [1]},
        ]:
            with pytest.raises(ValueError, match="same length"):
                _proxider._resolve_altlocs(
                    ["CA", "CA"],
                    [1, 1],
                    ["A", "A"],
                    [0.5, 0.5],
                    [10.0, 10.0],
                    **bad_kwargs,
                )
