"""FR-13: the gap lists that Rust `MDParameters` holds reach Python as `Protein` fields.

Helpers and the edited force field live in `tests/gap_list_fixtures.py`. The expected values
come from the PDB text and from the XML copy the test edits, never from proxide's output,
except that the bond and angle indices name entries of `Protein.bonds` and `Protein.angles`.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from proxide import CoordFormat
from proxide.io.parsing.backend import load_rust
from tests.gap_list_fixtures import (
  UBQ_PDB,
  _edited_forcefield,
  _fully_known,
  _expected_bonds_and_angles,
  _expected_lists,
  _load,
  _pdb_atoms,
  _template_classes,
  _two_chain_pdb,
)


def test_missing_parameter_lists_match_rust(tmp_path):
  """Whole structure: the four lists equal the gaps the XML edit implies, per chain."""
  forcefield = _edited_forcefield(tmp_path)
  pdb = _two_chain_pdb(tmp_path)
  atoms_a = [a for a in _pdb_atoms(pdb) if a[0] == "A"]
  atoms_all = _pdb_atoms(pdb)
  protein = _load(pdb, forcefield)

  assert [a[2] for a in atoms_all] == [str(n) for n in protein.atom_names], "atom order differs"

  classes = _template_classes(forcefield)
  charge_a, nonbonded_a, atom_class_a = _expected_lists(atoms_a, forcefield, classes)
  n_a = len(atoms_a)
  atom_class_all = atom_class_a + atom_class_a
  charge = charge_a + [n_a + i for i in charge_a]
  nonbonded = nonbonded_a + [n_a + i for i in nonbonded_a]

  bonds = np.asarray(protein.bonds).tolist()
  angles = np.asarray(protein.angles).tolist()
  bond, angle = _expected_bonds_and_angles(forcefield, atom_class_all, bonds, angles)

  assert charge and nonbonded and bond and angle, "each list must be non-empty to mean anything"
  assert list(protein.missing_charge_atoms) == charge
  assert list(protein.missing_nonbonded_atoms) == nonbonded
  assert list(protein.missing_gbsa_atoms) == [], "the edited force field has no GBSA entries"
  # Bonds and angles touching a residue whose template variant the test cannot read (HIS is
  # HID, HIE or HIP in the parser's choice) are left out of the comparison on both sides.
  known_bonds = _fully_known(bonds, atom_class_all)
  known_angles = _fully_known(angles, atom_class_all)
  assert len(known_bonds) > 1000 and len(known_angles) > 1000, "the comparison must not be vacuous"
  assert [k for k in protein.missing_bond_params if k in known_bonds] == [
    k for k in bond if k in known_bonds
  ]
  assert [k for k in protein.missing_angle_params if k in known_angles] == [
    k for k in angle if k in known_angles
  ]
  assert [k for k in bond if k in known_bonds], "some known bond must be missing"
  assert [k for k in angle if k in known_angles], "some known angle must be missing"


def test_missing_parameter_lists_match_rust_after_chain_filter(tmp_path):
  """Chain B is the second chain. Atom lists are remapped to chain B's own indices; bond and
  angle lists are None, because the filter drops the bonds and angles they index."""
  forcefield = _edited_forcefield(tmp_path)
  pdb = _two_chain_pdb(tmp_path)
  atoms_a = [a for a in _pdb_atoms(pdb) if a[0] == "A"]
  classes = _template_classes(forcefield)
  charge, nonbonded, _ = _expected_lists(atoms_a, forcefield, classes)

  protein = _load(pdb, forcefield, chain_id="B")

  assert list(protein.missing_charge_atoms) == charge, "indices must start at chain B's first atom"
  assert list(protein.missing_nonbonded_atoms) == nonbonded
  assert list(protein.missing_gbsa_atoms) == [], "the edited force field has no GBSA entries"
  assert protein.missing_bond_params is None
  assert protein.missing_angle_params is None


def test_missing_parameter_lists_none_without_force_field(tmp_path):
  """No force field was applied, so nothing is known about the gaps: every list is None."""
  pdb = _two_chain_pdb(tmp_path)
  protein = _load(pdb, None)

  assert protein.missing_charge_atoms is None
  assert protein.missing_nonbonded_atoms is None
  assert protein.missing_gbsa_atoms is None
  assert protein.missing_bond_params is None
  assert protein.missing_angle_params is None


@pytest.mark.parametrize(
  "field", ["missing_charge_atoms", "missing_nonbonded_atoms", "missing_gbsa_atoms"]
)
def test_missing_atom_lists_in_atom37_index_the_flat_atoms(tmp_path, field):
  """Atom37 keeps the flat per-atom charges, so its atom lists index the same atoms as Full."""
  forcefield = _edited_forcefield(tmp_path)
  pdb = _two_chain_pdb(tmp_path)
  atoms_a = [a for a in _pdb_atoms(pdb) if a[0] == "A"]
  charge_a, nonbonded_a, _ = _expected_lists(atoms_a, forcefield, _template_classes(forcefield))
  n_a = len(atoms_a)
  expected = {
    "missing_charge_atoms": charge_a + [n_a + i for i in charge_a],
    "missing_nonbonded_atoms": nonbonded_a + [n_a + i for i in nonbonded_a],
    "missing_gbsa_atoms": [],
  }[field]
  protein = next(
    iter(
      load_rust(
        pdb,
        coord_format=CoordFormat.Atom37,
        add_hydrogens=False,
        populate_physics=True,
        force_field_name=str(forcefield),
        return_type="Protein",
      )
    )
  )
  assert list(getattr(protein, field)) == expected


def test_missing_parameter_lists_are_empty_when_an_unmatched_atom_is_unparameterized(tmp_path):
  """An atom that matches no template atom is not in the atom gap lists. Those lists are empty
  for an unedited ff14SB, yet the atom is in `unparameterized_atoms`: that is why an empty atom
  list does not mean that every atom has parameters."""
  from proxide.physics.force_fields.loader import resolve_force_field_path

  atom_lines = [line for line in UBQ_PDB.read_text().splitlines() if line.startswith("ATOM  ")]
  ion = "HETATM 9999 ZN    ZN A 999      10.000  10.000  10.000  1.00  0.00          ZN"
  pdb = tmp_path / "ubq_with_zn.pdb"
  pdb.write_text("\n".join([*atom_lines, "TER", ion, "END", ""]))
  unedited = str(resolve_force_field_path("protein.ff14SB.xml"))
  n_protein = len(atom_lines)

  protein = _load(pdb, Path(unedited))

  assert list(protein.missing_charge_atoms) == []
  assert list(protein.missing_nonbonded_atoms) == []
  assert protein.unparameterized_atoms is not None
  assert list(np.asarray(protein.unparameterized_atoms)) == [n_protein]


def test_missing_atom_lists_after_an_atom37_chain_filter_are_unknown(tmp_path):
  """The Atom37 chain filter works on residues, which the atom lists do not index: None, not ()."""
  forcefield = _edited_forcefield(tmp_path)
  pdb = _two_chain_pdb(tmp_path)
  protein = next(
    iter(
      load_rust(
        pdb,
        coord_format=CoordFormat.Atom37,
        add_hydrogens=False,
        populate_physics=True,
        force_field_name=str(forcefield),
        return_type="Protein",
        chain_id="B",
      )
    )
  )

  assert protein.missing_charge_atoms is None
  assert protein.missing_nonbonded_atoms is None
  assert protein.missing_gbsa_atoms is None


def test_remap_of_an_unknown_atom_list_stays_unknown():
  """The chain filter's remap keeps an unknown list unknown, not an empty tuple."""
  from proxide.io.parsing.backend import _remap_atom_indices

  assert _remap_atom_indices(None, np.array([True, False, True])) is None
