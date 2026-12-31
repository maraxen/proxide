"""FR-13: truncate, concatenate and stack treat the four parameter gap lists by one rule.

Atom lists move with the atoms they name: a per-atom crop shifts them, a concatenation offsets
each input by the atoms before it. Bond and angle lists are unknown after any of these. Stacking
keeps every list unknown, because one batch row cannot carry a per-row list. An empty list
means that no kept atom is listed; it is never used for "unknown".
"""

from __future__ import annotations

import numpy as np
import pytest

from proxide.ops.transforms import (
  _concat_atom_gap_list,
  _crop_atom_gap_list,
  concatenate_proteins_for_inter_mode,
  pad_and_collate_proteins,
  truncate_protein,
)
from tests.gap_list_fixtures import (
  _edited_forcefield,
  _expected_lists,
  _load,
  _pdb_atoms,
  _template_classes,
  _two_chain_pdb,
)


@pytest.fixture(scope="module")
def chains(tmp_path_factory):
  """Chain A and chain B of the two-chain ubiquitin, each parsed with the edited force field.

  Returns the two Proteins, the expected chain-local charge and nonbonded lists, and the atom
  count of one chain.
  """
  tmp = tmp_path_factory.mktemp("gap_lists_transforms")
  forcefield = _edited_forcefield(tmp)
  pdb = _two_chain_pdb(tmp)
  atoms_a = [a for a in _pdb_atoms(pdb) if a[0] == "A"]
  charge, nonbonded, _ = _expected_lists(atoms_a, forcefield, _template_classes(forcefield))
  protein_a = _load(pdb, forcefield, chain_id="A")
  protein_b = _load(pdb, forcefield, chain_id="B")
  assert protein_a.atom_names is not None, "the Full layout keeps atom names"
  assert charge and nonbonded, "the edit must leave gaps in each chain"
  return {
    "a": protein_a,
    "b": protein_b,
    "charge": charge,
    "nonbonded": nonbonded,
    "n_atoms": len(atoms_a),
  }


def test_missing_parameter_lists_truncate_shifts_atom_lists(chains):
  """A centre crop keeps the gaps inside the window, shifted to the window's first atom."""
  protein = chains["a"]
  n_atoms = chains["n_atoms"]
  max_length = n_atoms // 2
  start = (n_atoms - max_length) // 2
  end = start + max_length

  cropped = truncate_protein(protein, max_length, strategy="center_crop")

  assert list(cropped.missing_charge_atoms) == [i - start for i in chains["charge"] if start <= i < end]
  assert list(cropped.missing_nonbonded_atoms) == [
    i - start for i in chains["nonbonded"] if start <= i < end
  ]
  assert cropped.missing_bond_params is None
  assert cropped.missing_angle_params is None


def test_missing_parameter_lists_crop_with_no_gap_keeps_an_empty_list():
  """A window that holds no listed atom is known to hold none: () and not None."""
  assert _crop_atom_gap_list(_per_atom_stub(), (2, 30), 5, 15) == (), "known, nothing listed"


def test_missing_parameter_lists_crop_of_unknown_stays_unknown():
  assert _crop_atom_gap_list(_per_atom_stub(), None, 5, 15) is None


def test_missing_parameter_lists_concatenate_offsets_each_input(chains):
  """Chain B's gap indices are offset by the atoms of chain A, which comes before it."""
  n_atoms = chains["n_atoms"]

  joined = concatenate_proteins_for_inter_mode([chains["a"], chains["b"]])

  expected_charge = chains["charge"] + [n_atoms + i for i in chains["charge"]]
  expected_nonbonded = chains["nonbonded"] + [n_atoms + i for i in chains["nonbonded"]]
  assert list(np.asarray(joined.missing_charge_atoms).ravel()) == expected_charge
  assert list(np.asarray(joined.missing_nonbonded_atoms).ravel()) == expected_nonbonded
  assert joined.missing_bond_params is None
  assert joined.missing_angle_params is None


def test_missing_parameter_lists_concatenate_with_an_unknown_input_is_unknown(chains):
  """If one input does not know its gaps, the joined list is unknown, not the known part."""
  unknown = chains["b"].replace(missing_charge_atoms=None)

  joined = concatenate_proteins_for_inter_mode([chains["a"], unknown])

  assert joined.missing_charge_atoms is None
  assert joined.missing_nonbonded_atoms is not None


def test_missing_parameter_lists_concatenate_three_unequal_inputs_accumulates_offsets(chains):
  """The third input is offset by the atoms of both inputs before it, not by the second alone."""
  n_atoms = chains["n_atoms"]
  max_length = n_atoms // 2
  start = (n_atoms - max_length) // 2
  end = start + max_length
  small = truncate_protein(chains["a"], max_length, strategy="center_crop")

  joined = concatenate_proteins_for_inter_mode([chains["a"], chains["b"], small])

  third = [2 * n_atoms + i - start for i in chains["charge"] if start <= i < end]
  assert third, "the window must hold a gap, or the third offset is not checked"
  expected = chains["charge"] + [n_atoms + i for i in chains["charge"]] + third
  assert list(np.asarray(joined.missing_charge_atoms).ravel()) == expected


def test_missing_parameter_lists_crop_window_is_half_open():
  """An atom at the window's end is outside it, and one at its start is inside."""
  assert _crop_atom_gap_list(_per_atom_stub(), (2, 5, 14, 15), 5, 15) == (0, 9)


def test_missing_parameter_lists_crop_of_a_non_per_atom_layout_is_unknown():
  """Atom indices in a residue or Atom37 layout do not move with a crop: the list is unknown."""
  assert _crop_atom_gap_list(_gap_stub((2,), atom_names=None), (2,), 0, 40) is None


def test_missing_parameter_lists_concatenate_of_a_non_per_atom_input_is_unknown():
  """A residue-layout input has no atom offsets, so the joined atom list is unknown."""
  per_atom = _gap_stub((1,))
  residue_layout = _gap_stub((1,), atom_names=None)

  assert _concat_atom_gap_list([per_atom, residue_layout], "missing_charge_atoms") is None


def test_missing_parameter_lists_concatenate_of_a_model_stack_is_unknown():
  """A stack of models has no single atom numbering to offset, so the list is unknown."""
  per_atom = _gap_stub((1,))
  stacked = _gap_stub((1,), n_models=2)

  assert _concat_atom_gap_list([per_atom, stacked], "missing_charge_atoms") is None


def test_missing_parameter_lists_concatenate_of_an_unknown_input_is_unknown_helper():
  """The helper, without the Protein fields around it: one unknown input makes the join unknown."""
  known = _gap_stub((1,))
  unknown = _gap_stub(None)

  assert _concat_atom_gap_list([known, unknown], "missing_charge_atoms") is None


def test_missing_parameter_lists_stack_is_unknown(chains):
  """A batch row cannot carry its own gap list, so the stacked batch does not claim one."""
  batch = pad_and_collate_proteins([chains["a"], chains["b"]])

  assert batch.missing_charge_atoms is None
  assert batch.missing_nonbonded_atoms is None
  assert batch.missing_gbsa_atoms is None
  assert batch.missing_bond_params is None
  assert batch.missing_angle_params is None


def _gap_stub(indices, *, atom_names=("N",), n_models=1):
  """A per-atom (or residue-layout) stand-in with the gap list and fields the helpers read."""

  class _Stub:
    missing_charge_atoms = None if indices is None else tuple(indices)
    coordinates = np.zeros((40, 3))

  _Stub.atom_names = atom_names
  _Stub.n_models = n_models
  return _Stub()


def _per_atom_stub():
  """A minimal per-atom Protein: only the atom-name field and the coordinates the crop reads."""

  class _Stub:
    atom_names = ("N",)
    coordinates = np.zeros((40, 3))

  return _Stub()


def test_unmatched_template_residues_concatenate_offsets_by_residue_count(chains):
  """Chain B's unmatched residues are shifted by the residues of chain A, which comes first."""
  first = chains["a"].replace(unmatched_template_residues=((3, "ARG", "no graph match: test"),))
  second = chains["b"].replace(unmatched_template_residues=((5, "ASP", "no graph match: test"),))

  joined = concatenate_proteins_for_inter_mode([first, second])

  assert joined.unmatched_template_residues == (
    (3, "ARG", "no graph match: test"),
    (len(first.aatype) + 5, "ASP", "no graph match: test"),
  )


def test_unmatched_template_residues_of_a_per_atom_crop_is_unknown(chains):
  """Crop works in atom units on the Full layout, so the residue-indexed pairs become unknown."""
  protein = chains["a"].replace(unmatched_template_residues=((3, "ARG", "no graph match: test"),))
  cropped = truncate_protein(protein, chains["n_atoms"] // 2, strategy="center_crop")

  assert cropped.unmatched_template_residues is None


def test_missing_gbsa_atoms_crop_shifts_to_the_window(chains):
  """The GBSA gap list moves with its atoms, as the nonbonded list does (FR-12)."""
  protein = chains["a"].replace(missing_gbsa_atoms=(0, chains["n_atoms"] // 2))
  n_atoms = chains["n_atoms"]
  max_length = n_atoms // 2
  start = (n_atoms - max_length) // 2
  end = start + max_length

  cropped = truncate_protein(protein, max_length, strategy="center_crop")

  assert list(cropped.missing_gbsa_atoms) == [
    i - start for i in (0, n_atoms // 2) if start <= i < end
  ]


def test_missing_gbsa_atoms_concatenate_offsets_each_input(chains):
  """Chain B's GBSA gap indices are offset by the atoms of chain A, which comes before it."""
  n_atoms = chains["n_atoms"]
  a = chains["a"].replace(missing_gbsa_atoms=(0, 3))
  b = chains["b"].replace(missing_gbsa_atoms=(1,))

  joined = concatenate_proteins_for_inter_mode([a, b])

  assert list(np.asarray(joined.missing_gbsa_atoms).ravel()) == [0, 3, n_atoms + 1]


def test_missing_gbsa_atoms_unknown_input_makes_the_join_unknown(chains):
  """An input whose GBSA status is unknown makes the joined list unknown, not the known part."""
  known = chains["a"].replace(missing_gbsa_atoms=())
  unknown = chains["b"].replace(missing_gbsa_atoms=None)

  joined = concatenate_proteins_for_inter_mode([known, unknown])

  assert joined.missing_gbsa_atoms is None


def test_radii_joined_with_an_input_that_has_none_is_none_not_zero(chains):
  """Radii present in one input and None in the other join to None; no 0.0 stands for the gap."""
  with_radii = chains["a"].replace(radii=np.full(chains["n_atoms"], 0.15, dtype=np.float32))
  without = chains["b"].replace(radii=None)

  joined = concatenate_proteins_for_inter_mode([with_radii, without])

  assert joined.radii is None
