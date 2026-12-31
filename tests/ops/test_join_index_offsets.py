"""Index-valued Protein fields survive concatenation and truncation (debt 4511).

``concatenate_proteins_for_inter_mode`` joins inputs along the residue axis. A field whose values
are atom, residue, or row indices must be shifted by what precedes each input, or it points into
the first input's atoms. ``INDEX_FIELD_CLASS`` classifies every ``Protein`` field by what its
values index; the first test checks that it names exactly the real fields.

The behavioural checks are per row: every index row of every input must name the same atom (by
its per-atom parameters, and coordinates in Full) in the joined result, at the offset the layout
implies. Three inputs of different sizes keep a wrong offset from cancelling out: 1UBQ (660 atoms,
76 residues), 1CRN (327 atoms, 46 residues) and a dipeptide (10 atoms).

Layout facts, read from the parser output for 1UBQ (see the report of debt 4511):
- Full: coordinates, atom_mask, charges and bonds are per atom (660). aatype, residue_index and
  chain_index are per residue (76).
- Atom37/Atom14: coordinates are per residue (76 x 37 or 76 x 14), but bonds, charges and
  unparameterized_atoms index the parameterizer's flat atom list of 660 atoms, the same list as
  Full. That list includes the 58 waters that the Atom37 coordinates do not carry. So the atom
  index space of an Atom37/Atom14 input is ``len(charges)``.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pytest

from proxide import CoordFormat
from proxide.core.containers import Protein
from proxide.io.parsing.backend import load_rust
from proxide.ops.transforms import concatenate_proteins_for_inter_mode, truncate_protein
from proxide.physics.force_fields.loader import resolve_force_field_path

REPO = Path(__file__).resolve().parents[2]
CIF_DATA = REPO / "crates" / "proxide-io" / "tests" / "data"
PDB_DATA = REPO / "tests" / "data"
FORCEFIELD = str(resolve_force_field_path("protein.ff14SB.xml"))

# Every Protein field, by what its values index. ``atom_index``: atom indices into the atom
# index space of the input. ``row:<name>``: row indices of another array. ``residue_index``:
# residue rows. ``per_atom``/``per_residue``: arrays aligned with those spaces, joined along
# axis 0. ``pairwise_atom``: an N x N matrix over the atom space. ``unknown``: an index field with
# no producer here, so its meaning is not verified, and it is unknown (None) after a join or a
# crop. ``meta``: a scalar or string. ``residue_pairs``: (residue, name) pairs.
INDEX_FIELD_CLASS: dict[str, str] = {
  "coordinates": "per_atom_or_residue",
  "aatype": "per_residue",
  "residue_index": "per_residue",
  "chain_index": "per_residue_vocab_index",
  "one_hot_sequence": "per_residue",
  "mask": "per_residue",
  "atom_mask": "per_atom_or_residue",
  "dihedrals": "per_residue",
  "mapping": "per_residue_overwritten",
  "full_coordinates": "per_atom_flat",
  "full_atom_mask": "per_atom_flat",
  "source": "meta",
  "numbering": "meta",
  "physics_features": "per_residue",
  "backbone_indices": "unknown",
  "vdw_features": "per_residue",
  "rbf_features": "per_residue_with_neighbors",
  "neighbor_indices": "residue_index",
  "electrostatic_features": "per_residue",
  "format": "meta",
  "elements": "per_atom_strings",
  "atom_names": "per_atom_strings",
  "chain_ids": "meta",
  "res_names": "per_atom_strings",
  "residue_names": "per_residue_strings",
  "atom_chain_ids": "per_atom_strings",
  "b_factors": "per_atom_or_residue",
  "occupancies": "per_atom_or_residue",
  "insertion_codes": "per_atom_or_residue_strings",
  "residue_file_rank": "per_residue_rank",
  "hetero": "per_atom_bool",
  "molecule_type": "per_atom_param",
  "atom_types": "per_atom_strings",
  "charges": "per_atom_param",
  "sigmas": "per_atom_param",
  "epsilons": "per_atom_param",
  "radii": "per_atom_param",
  "masses": "per_atom_param",
  "gbsa_scales": "per_atom_param",
  "scaled_radii": "per_atom_param",
  "atom_res_index": "per_atom_residue_number",
  "atom_residue_rows": "per_atom_residue_row",
  "bonds": "atom_index",
  "bond_params": "row:bonds",
  "angles": "atom_index",
  "angle_params": "row:angles",
  "proper_dihedrals": "atom_index",
  "dihedral_params": "row:proper_dihedrals",
  "impropers": "atom_index",
  "improper_params": "row:impropers",
  "exclusion_mask": "pairwise_atom",
  "unparameterized_atoms": "atom_index",
  "constrained_bonds": "unknown",
  "constrained_bond_lengths": "row:constrained_bonds",
  "urey_bradley_bonds": "unknown",
  "urey_bradley_params": "row:urey_bradley_bonds",
  "cmap_torsions": "atom_index",
  "cmap_energy_grids": "per_grid",
  "cmap_indices": "row:cmap_energy_grids",
  "virtual_site_def": "unknown",
  "virtual_site_params": "row:virtual_site_def",
  "pairs_14": "atom_index",
  "exception_14_params": "row:pairs_14",
  "coulomb14scale": "meta",
  "lj14scale": "meta",
  "unread_force_field_elements": "meta",
  "unk_residues": "residue_pairs",
  "unplaced_residues": "residue_pairs",
  "missing_template_atoms": "residue_pairs",
  "unmatched_template_residues": "residue_pairs",
  "missing_charge_atoms": "atom_index",
  "missing_nonbonded_atoms": "atom_index",
  "missing_gbsa_atoms": "atom_index",
  "missing_bond_params": "row:bonds",
  "missing_angle_params": "row:angles",
  "scale_matrix_vdw": "pairwise_atom",
  "scale_matrix_elec": "pairwise_atom",
}


def _load(name: str, fmt: CoordFormat) -> Protein:
  path = CIF_DATA / name if name.endswith(".cif") else PDB_DATA / name
  return next(
    iter(
      load_rust(
        path,
        coord_format=fmt,
        add_hydrogens=False,
        populate_physics=True,
        force_field_name=FORCEFIELD,
        return_type="Protein",
      )
    )
  )


def _inputs(fmt: CoordFormat) -> list[Protein]:
  return [_load("1UBQ.cif", fmt), _load("1CRN.cif", fmt), _load("2ala.pdb", fmt)]


@pytest.fixture(scope="module")
def full_inputs() -> list[Protein]:
  return _inputs(CoordFormat.Full)


@pytest.fixture(scope="module")
def atom37_inputs() -> list[Protein]:
  return _inputs(CoordFormat.Atom37)


def _atom_space(p: Protein) -> int:
  """Length of the atom index space of an input: its parameter list (Full: one row per atom)."""
  return int(np.shape(p.charges)[0])


def _signature(p: Protein, index: int) -> tuple:
  """Identity of one atom of an unbatched protein: its parameters, plus coordinates for Full."""
  out = [
    float(np.asarray(p.charges)[index]),
    float(np.asarray(p.sigmas)[index]),
    float(np.asarray(p.epsilons)[index]),
  ]
  if np.ndim(p.coordinates) == 2:
    out += [float(x) for x in np.asarray(p.coordinates)[index]]
  return tuple(out)


def _unbatch(joined: Protein) -> Protein:
  """Drop the leading batch axis (length 1) that a joined result carries on every array."""
  updates = {}
  for f in dataclasses.fields(Protein):
    value = getattr(joined, f.name)
    if isinstance(value, np.ndarray) or (hasattr(value, "shape") and np.ndim(value) >= 1):
      arr = np.asarray(value)
      assert arr.shape[0] == 1, f"{f.name} has no batch axis: shape {arr.shape}"
      updates[f.name] = arr[0]
  return dataclasses.replace(joined, **updates)


def _offsets(values: list[int]) -> list[int]:
  out, total = [], 0
  for v in values:
    out.append(total)
    total += v
  return out


# ---------------------------------------------------------------- classification


def test_index_field_table_names_exactly_the_protein_fields():
  """A Protein field added or removed must be classified here and in transforms.py."""
  names = {f.name for f in dataclasses.fields(Protein)}
  assert set(INDEX_FIELD_CLASS) - names == set(), "table names fields Protein does not have"
  assert names - set(INDEX_FIELD_CLASS) == set(), "Protein fields missing from the table"


# ---------------------------------------------------------------- Full layout (per atom)

ATOM_GROUP_FIELDS = [
  ("bonds", "bond_params"),
  ("angles", "angle_params"),
  ("proper_dihedrals", "dihedral_params"),
  ("impropers", "improper_params"),
  ("pairs_14", "exception_14_params"),
]
_TOPOLOGY_PARAMS = {
  "bonds": "bond_params",
  "angles": "angle_params",
  "proper_dihedrals": "dihedral_params",
  "impropers": "improper_params",
  "pairs_14": "exception_14_params",
}


@pytest.mark.parametrize("field", list(_TOPOLOGY_PARAMS))
def test_full_topology_rows_name_the_same_atoms_after_join(full_inputs, field):
  # 2ala has no proper dihedrals (None), so the join of that group is unknown: see
  # test_a_none_topology_field_in_one_input_makes_the_join_unknown. Check the rows where all exist.
  inputs = [p for p in full_inputs if getattr(p, field) is not None]
  assert len(inputs) >= 2, "the rows of at least two inputs must be checked"
  joined = _unbatch(concatenate_proteins_for_inter_mode(inputs))
  params = _TOPOLOGY_PARAMS[field]
  atom_offsets = _offsets([_atom_space(p) for p in inputs])
  row_offsets = _offsets([len(getattr(p, field)) for p in inputs])
  result_rows = np.asarray(getattr(joined, field))
  result_params = np.asarray(getattr(joined, params))

  for p, a_off, r_off in zip(inputs, atom_offsets, row_offsets, strict=True):
    rows = np.asarray(getattr(p, field))
    for k, row in enumerate(rows):
      for col, atom in enumerate(row):
        got = int(result_rows[r_off + k][col])
        assert got == a_off + int(atom), f"{field} row {k} col {col}: {got} != {a_off + int(atom)}"
        assert _signature(joined, got) == _signature(p, int(atom))
    expected_params = np.asarray(getattr(p, params))
    # Rust gives an empty parameter array its own trailing shape; compare the rows, not that.
    expected_params = expected_params.reshape((len(rows), *result_params.shape[1:]))
    np.testing.assert_array_equal(result_params[r_off : r_off + len(rows)], expected_params)


@pytest.mark.parametrize("field", [f for f, _ in ATOM_GROUP_FIELDS])
def test_a_none_topology_field_in_one_input_makes_the_join_unknown(full_inputs, field):
  """None is unknown: a join with one unknown input is unknown, and it warns, not crashes.

  The first input has the field set to None explicitly, so the case applies to every field.
  """
  inputs = [full_inputs[0].replace(**{field: None}), *full_inputs[1:]]
  with pytest.warns(UserWarning, match=field):
    joined = concatenate_proteins_for_inter_mode(inputs)
  assert getattr(joined, field) is None


def test_full_unparameterized_atoms_name_the_same_atoms_after_join(full_inputs):
  joined = _unbatch(concatenate_proteins_for_inter_mode(full_inputs))
  atom_offsets = _offsets([_atom_space(p) for p in full_inputs])
  expected = []
  for p, a_off in zip(full_inputs, atom_offsets, strict=True):
    expected += [a_off + int(v) for v in np.asarray(p.unparameterized_atoms)]
  np.testing.assert_array_equal(np.asarray(joined.unparameterized_atoms).ravel(), expected)


def test_missing_charge_atoms_offset_by_atom_space(full_inputs):
  """Gap atoms of each input shift by the atom space of the inputs before it."""
  marked = [p.replace(missing_charge_atoms=(0, _atom_space(p) - 1)) for p in full_inputs]
  joined = concatenate_proteins_for_inter_mode(marked)
  atom_offsets = _offsets([_atom_space(p) for p in marked])
  expected = []
  for p, a_off in zip(marked, atom_offsets, strict=True):
    expected += [a_off, a_off + _atom_space(p) - 1]
  assert list(joined.missing_charge_atoms) == expected


def test_missing_bond_params_rows_offset_by_bond_rows(full_inputs):
  marked = [p.replace(missing_bond_params=(0, len(p.bonds) - 1)) for p in full_inputs]
  joined = concatenate_proteins_for_inter_mode(marked)
  row_offsets = _offsets([len(p.bonds) for p in marked])
  expected = []
  for p, r_off in zip(marked, row_offsets, strict=True):
    expected += [r_off, r_off + len(p.bonds) - 1]
  assert list(joined.missing_bond_params) == expected


def test_missing_angle_params_rows_offset_by_angle_rows(full_inputs):
  marked = [p.replace(missing_angle_params=(1,)) for p in full_inputs]
  joined = concatenate_proteins_for_inter_mode(marked)
  row_offsets = _offsets([len(p.angles) for p in marked])
  assert list(joined.missing_angle_params) == [r + 1 for r in row_offsets]


def test_cmap_atoms_and_map_indices_offset(full_inputs):
  """Synthetic CMAP: torsion atoms shift by the atom space; map indices shift by the grid count."""
  inputs = []
  for k, p in enumerate(full_inputs):
    n = _atom_space(p)
    torsions = np.array([[0, 1, 2, 3, 4], [n - 5, n - 4, n - 3, n - 2, n - 1]], dtype=np.int64)
    grids = np.arange(2 * 4 * 4, dtype=np.float64).reshape(2, 4, 4) + 1000.0 * k
    inputs.append(
      p.replace(
        cmap_torsions=torsions,
        cmap_indices=np.array([0, 1], dtype=np.int64),
        cmap_energy_grids=grids,
      )
    )
  joined = _unbatch(concatenate_proteins_for_inter_mode(inputs))
  atom_offsets = _offsets([_atom_space(p) for p in inputs])
  grid_offsets = _offsets([2, 2, 2])
  result_torsions = np.asarray(joined.cmap_torsions)
  result_map = np.asarray(joined.cmap_indices).ravel()
  for k, (p, a_off, g_off) in enumerate(zip(inputs, atom_offsets, grid_offsets, strict=True)):
    for r, row in enumerate(np.asarray(p.cmap_torsions)):
      got_row = result_torsions[2 * k + r]
      np.testing.assert_array_equal(got_row, np.asarray(row) + a_off)
      assert int(result_map[2 * k + r]) == g_off + int(p.cmap_indices[r])
    np.testing.assert_array_equal(
      np.asarray(joined.cmap_energy_grids)[g_off : g_off + 2], np.asarray(p.cmap_energy_grids)
    )


def test_neighbor_indices_offset_by_residue_count(full_inputs):
  """Neighbour values are residue indices: they shift by residues, not atoms."""
  inputs = []
  for p in full_inputs:
    n_res = int(np.shape(p.aatype)[0])
    neigh = np.stack([np.arange(n_res), (np.arange(n_res) + 1) % n_res, np.zeros(n_res, int)], 1)
    inputs.append(p.replace(neighbor_indices=neigh.astype(np.int32), rbf_features=np.ones((n_res, 3, 5))))
  joined = _unbatch(concatenate_proteins_for_inter_mode(inputs))
  res_offsets = _offsets([int(np.shape(p.aatype)[0]) for p in inputs])
  result = np.asarray(joined.neighbor_indices)
  pos = 0
  for p, r_off in zip(inputs, res_offsets, strict=True):
    n_res = len(p.aatype)
    np.testing.assert_array_equal(result[pos : pos + n_res], np.asarray(p.neighbor_indices) + r_off)
    pos += n_res


# ---------------------------------------------------------------- Atom37 layout (per residue)


@pytest.mark.parametrize("field", ["bonds", "angles", "proper_dihedrals", "impropers"])
def test_atom37_topology_rows_name_the_same_atoms_after_join(atom37_inputs, field):
  """Atom37 indices name the parameter atom list (len(charges)), not residue slots."""
  inputs = [p for p in atom37_inputs if getattr(p, field) is not None]
  assert len(inputs) >= 2, "the rows of at least two inputs must be checked"
  joined = _unbatch(concatenate_proteins_for_inter_mode(inputs))
  atom_offsets = _offsets([_atom_space(p) for p in inputs])
  row_offsets = _offsets([len(getattr(p, field)) for p in inputs])
  result_rows = np.asarray(getattr(joined, field))
  for p, a_off, r_off in zip(inputs, atom_offsets, row_offsets, strict=True):
    rows = np.asarray(getattr(p, field))
    np.testing.assert_array_equal(result_rows[r_off : r_off + len(rows)], rows + a_off)


def test_atom37_missing_charge_atoms_offset_by_atom_space(atom37_inputs):
  marked = [p.replace(missing_charge_atoms=(0,)) for p in atom37_inputs]
  joined = concatenate_proteins_for_inter_mode(marked)
  assert list(joined.missing_charge_atoms) == _offsets([_atom_space(p) for p in marked])


# ---------------------------------------------------------------- unknown, pairwise, mixed


def test_exclusion_mask_and_scale_matrices_become_none_with_warning(full_inputs):
  """No producer fixes their index meaning, and a plain join is wrong: unknown, with a warning."""
  n0 = _atom_space(full_inputs[0])
  inputs = [full_inputs[0].replace(exclusion_mask=np.ones((n0, n0), bool)), *full_inputs[1:]]
  with pytest.warns(UserWarning, match="exclusion_mask"):
    joined = concatenate_proteins_for_inter_mode(inputs)
  assert joined.exclusion_mask is None


def test_mixed_none_topology_is_none_with_warning(full_inputs):
  """One input without bonds: the joined bonds are unknown, and the join does not crash."""
  inputs = [full_inputs[0], full_inputs[1].replace(bonds=None, bond_params=None)]
  with pytest.warns(UserWarning, match="bonds"):
    joined = concatenate_proteins_for_inter_mode(inputs)
  assert joined.bonds is None
  assert joined.bond_params is None


def test_empty_float_unparameterized_list_first_keeps_integer_indices(full_inputs):
  """An empty float64 list in first position must not turn the joined indices into floats."""
  first = full_inputs[2].replace(unparameterized_atoms=np.zeros((0,), dtype=np.float64))
  second = full_inputs[0]
  joined = concatenate_proteins_for_inter_mode([first, second])
  result = np.asarray(joined.unparameterized_atoms)
  assert np.issubdtype(result.dtype, np.integer)
  assert result.ravel().tolist() == [
    _atom_space(first) + int(v) for v in np.asarray(second.unparameterized_atoms)
  ]


def test_coulomb14scale_agreement_is_kept(full_inputs):
  joined = concatenate_proteins_for_inter_mode(
    [full_inputs[0].replace(coulomb14scale=0.5), full_inputs[1].replace(coulomb14scale=0.5)]
  )
  assert joined.coulomb14scale == 0.5


def test_coulomb14scale_one_unknown_is_unknown(full_inputs):
  joined = concatenate_proteins_for_inter_mode(
    [full_inputs[0].replace(coulomb14scale=0.5), full_inputs[1].replace(coulomb14scale=None)]
  )
  assert joined.coulomb14scale is None


def test_coulomb14scale_disagreement_raises(full_inputs):
  with pytest.raises(ValueError, match="coulomb14scale"):
    concatenate_proteins_for_inter_mode(
      [full_inputs[0].replace(coulomb14scale=0.5), full_inputs[1].replace(coulomb14scale=0.8333)]
    )


# ---------------------------------------------------------------- truncation


def test_truncate_full_keeps_bonds_inside_the_window_and_remaps_them(full_inputs):
  p = full_inputs[0].replace(missing_bond_params=(0, len(full_inputs[0].bonds) - 1))
  n = _atom_space(p)
  max_length = n // 2
  start = (n - max_length) // 2
  end = start + max_length

  cropped = truncate_protein(p, max_length, strategy="center_crop")

  bonds = np.asarray(cropped.bonds)
  old_bonds = np.asarray(p.bonds)
  inside = [k for k, row in enumerate(old_bonds) if all(start <= int(a) < end for a in row)]
  assert len(bonds) == len(inside) > 0
  for new_k, old_k in enumerate(inside):
    for col in range(2):
      new_atom, old_atom = int(bonds[new_k][col]), int(old_bonds[old_k][col])
      assert new_atom == old_atom - start
      assert _signature(cropped, new_atom) == _signature(p, old_atom)
  np.testing.assert_array_equal(
    np.asarray(cropped.bond_params), np.asarray(p.bond_params)[inside]
  )
  expected_gap = [inside.index(k) for k in (0, len(old_bonds) - 1) if k in inside]
  assert list(cropped.missing_bond_params) == expected_gap


def test_truncate_atom37_topology_is_unknown_with_warning(atom37_inputs):
  """Atom37 has no residue-to-atom map here, so atom indices cannot follow a residue crop."""
  p = atom37_inputs[0]
  with pytest.warns(UserWarning, match="bonds"):
    cropped = truncate_protein(p, len(p.aatype) // 2, strategy="center_crop")
  assert cropped.bonds is None
  assert cropped.bond_params is None
  assert cropped.unparameterized_atoms is None


def test_truncate_full_crops_exclusion_mask_on_both_axes(full_inputs):
  n = _atom_space(full_inputs[0])
  p = full_inputs[0].replace(exclusion_mask=np.ones((n, n), bool))
  max_length = n // 2
  cropped = truncate_protein(p, max_length, strategy="center_crop")
  assert np.asarray(cropped.exclusion_mask).shape == (max_length, max_length)


def test_truncate_full_partial_groups_are_unknown_not_a_crash(full_inputs):
  """A topology whose parameters are None (or CMAP torsions without grids) cannot be cropped."""
  p = full_inputs[0].replace(bond_params=None)
  n = _atom_space(p)
  with pytest.warns(UserWarning, match="bonds"):
    cropped = truncate_protein(p, n // 2, strategy="center_crop")
  assert cropped.bonds is None
  assert cropped.bond_params is None

  q = full_inputs[0].replace(
    cmap_torsions=np.array([[0, 1, 2, 3, 4]], dtype=np.int64),
    cmap_indices=np.array([0], dtype=np.int64),
    cmap_energy_grids=None,
  )
  with pytest.warns(UserWarning, match="cmap_torsions"):
    cropped = truncate_protein(q, n // 2, strategy="center_crop")
  assert cropped.cmap_torsions is None


# ---------------------------------------------------------------- crop: per-atom identity (review of 5208a46)


def _centre_window(p: Protein) -> tuple[int, int]:
  """Window of atoms [start, end) that ``truncate_protein(center_crop)`` keeps for half the atoms."""
  n = int(p.coordinates.shape[0])
  max_length = n // 2
  start = (n - max_length) // 2
  return start, start + max_length


@pytest.mark.parametrize("field", ["bonds", "angles", "proper_dihedrals", "impropers"])
def test_full_crop_topology_keeps_the_same_atoms_by_name_element_and_position(full_inputs, field):
  p = full_inputs[0]
  start, end = _centre_window(p)
  cropped = truncate_protein(p, end - start, strategy="center_crop")
  rows = np.asarray(getattr(p, field))
  kept = [k for k, row in enumerate(rows) if all(start <= int(a) < end for a in row)]
  new_rows = np.asarray(getattr(cropped, field))
  assert len(kept) > 0
  assert len(new_rows) == len(kept)
  names_old, names_new = np.asarray(p.atom_names), np.asarray(cropped.atom_names)
  for new_k, old_k in enumerate(kept):
    for col in range(rows.shape[1]):
      new_atom, old_atom = int(new_rows[new_k][col]), int(rows[old_k][col])
      assert new_atom == old_atom - start
      assert names_new[new_atom] == names_old[old_atom], f"{field} row {new_k} col {col}"
      assert cropped.elements[new_atom] == p.elements[old_atom]
      np.testing.assert_array_equal(
        np.asarray(cropped.coordinates)[new_atom], np.asarray(p.coordinates)[old_atom]
      )


def test_full_crop_per_atom_and_residue_fields_have_the_cropped_length(full_inputs):
  p = full_inputs[0]
  start, end = _centre_window(p)
  n_atoms = end - start
  cropped = truncate_protein(p, n_atoms, strategy="center_crop")
  assert cropped.coordinates.shape[0] == n_atoms
  for name in (
    "atom_mask",
    "atom_names",
    "elements",
    "res_names",
    "atom_chain_ids",
    "atom_types",
    "charges",
    "sigmas",
    "epsilons",
    "radii",
    "atom_res_index",
  ):
    value = getattr(cropped, name)
    if value is not None:
      assert len(value) == n_atoms, f"{name} has {len(value)} rows; the crop has {n_atoms} atoms"
  kept_residues = len(cropped.aatype)
  assert 0 < kept_residues < len(p.aatype)
  for name in ("residue_index", "mask", "residue_names"):
    value = getattr(cropped, name)
    if value is not None:
      assert len(value) == kept_residues, name
  first = int(np.asarray(p.residue_index).tolist().index(int(cropped.residue_index[0])))
  np.testing.assert_array_equal(
    np.asarray(cropped.residue_index), np.asarray(p.residue_index)[first : first + kept_residues]
  )
  np.testing.assert_array_equal(
    np.asarray(cropped.aatype), np.asarray(p.aatype)[first : first + kept_residues]
  )


def test_join_with_a_charge_less_input_is_unknown_not_a_crash(atom37_inputs):
  # Without charges the atom index space of that input is unknown, so the bonds cannot be offset.
  p = atom37_inputs[0].replace(charges=None)
  with pytest.warns(UserWarning, match="charges"):
    joined = concatenate_proteins_for_inter_mode([p, atom37_inputs[1]])
  assert joined.bonds is None
  assert joined.missing_bond_params is None


def test_join_with_two_dimensional_charges_drops_the_index_fields(atom37_inputs):
  # A (N_res, slots) charge array is not the flat parameter list, so it is no atom index space.
  p = atom37_inputs[0].replace(charges=np.zeros((atom37_inputs[0].coordinates.shape[0], 37)))
  q = atom37_inputs[1].replace(charges=np.zeros((atom37_inputs[1].coordinates.shape[0], 37)))
  with pytest.warns(UserWarning, match="bonds"):
    joined = concatenate_proteins_for_inter_mode([p, q])
  assert joined.bonds is None
  assert joined.unparameterized_atoms is None


def test_gap_list_present_on_one_input_is_named_when_the_join_drops_it(full_inputs):
  a = full_inputs[0].replace(missing_charge_atoms=(0,))
  b = full_inputs[1].replace(missing_charge_atoms=None)
  with pytest.warns(UserWarning, match="missing_charge_atoms"):
    joined = concatenate_proteins_for_inter_mode([a, b])
  assert joined.missing_charge_atoms is None


def test_stack_with_a_field_on_some_rows_only_is_none_with_warning(atom37_inputs):
  from proxide.ops.transforms import _stack_padded_proteins

  base = atom37_inputs[1]
  a = base.replace(coulomb14scale=0.8333)
  b = base.replace(coulomb14scale=None)
  with pytest.warns(UserWarning, match="coulomb14scale"):
    batched = _stack_padded_proteins([a, b])
  assert batched.coulomb14scale is None


def test_atom37_crop_sets_flat_per_atom_arrays_to_none_with_warning(atom37_inputs):
  p = atom37_inputs[0]
  with pytest.warns(UserWarning, match="charges"):
    cropped = truncate_protein(p, 40, strategy="center_crop")
  assert cropped.charges is None
  assert cropped.sigmas is None
  assert cropped.bonds is None


# ---------------------------------------------------------------- per-atom residue rows (round 2)

_ONE_LETTER = {
  "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E", "GLY": "G",
  "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P", "SER": "S",
  "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
  # Protonation and disulfide variants, and selenomethionine, type as their parent residue.
  "HIE": "H", "HID": "H", "HIP": "H", "CYX": "C", "MSE": "M",
}
# aatype index order of the residue table (checked against 1CRN: its first residue THR is 16).
_AATYPE_ORDER = "ARNDCQEGHILKMFPSTWYV"


def _write_pdb(path: Path, residues) -> Path:
  """A synthetic PDB. ``residues``: (chain, resseq, icode, resname, [(atom_name, x, y, z), ...])."""
  lines, serial = [], 1
  for chain, resseq, icode, resname, atoms in residues:
    for name, x, y, z in atoms:
      element = name.strip()[0]
      lines.append(
        f"ATOM  {serial:5d} {name:<4s} {resname:>3s} {chain}{resseq:4d}{icode}   "
        f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00 20.00          {element:>2s}"
      )
      serial += 1
  lines.append("END")
  path.write_text("\n".join(lines) + "\n")
  return path


def _residues(spec):
  """Two backbone-like atoms per residue, offset so that every residue has its own coordinates."""
  out = []
  for k, (chain, resseq, icode, resname) in enumerate(spec):
    base = 3.8 * k
    out.append((chain, resseq, icode, resname, [("N", base, 0.0, 0.0), ("CA", base, 1.5, 0.0)]))
  return out


def _parse(path: Path, chain: str | None = None) -> Protein:
  kwargs = {"chain_id": chain} if chain is not None else {}
  return next(
    iter(
      load_rust(
        path,
        coord_format=CoordFormat.Full,
        add_hydrogens=False,
        populate_physics=False,
        return_type="Protein",
        **kwargs,
      )
    )
  )


def _assert_rows_name_their_residues(p: Protein) -> None:
  """Every atom with a residue row is in the residue of that row; every other atom is in no row.

  The row's residue type and number must be the atom's own. Waters and ligands (no standard
  residue name) must have row -1.
  """
  rows = np.asarray(p.atom_residue_rows)
  assert rows.shape == (p.coordinates.shape[0],)
  aatype = np.asarray(p.aatype)
  residue_index = np.asarray(p.residue_index)
  atom_res_index = np.asarray(p.atom_res_index)
  for a, r in enumerate(rows.tolist()):
    name = str(p.res_names[a])
    if name not in _ONE_LETTER:
      # Not a residue of the table: a water or a ligand. It must be in no row.
      assert r == -1, f"atom {a} of {name} (not a residue row) has row {r}"
      continue
    assert r >= 0, f"atom {a} of {name} {atom_res_index[a]} has no residue row"
    assert aatype[r] == _AATYPE_ORDER.index(_ONE_LETTER[name]), f"atom {a}: type of row {r}"
    assert residue_index[r] == atom_res_index[a], f"atom {a}: number of row {r}"


_ORDERED_SPEC = [
  ("A", 1, "", "ALA"), ("A", 2, "", "GLY"), ("A", 3, "", "SER"), ("A", 4, "", "THR"),
]


def test_ca_only_full_crop_keeps_coordinates_and_residues(tmp_path):
  full = _load("1CRN.cif", CoordFormat.Full)
  lines = []
  for i in range(full.coordinates.shape[0]):
    if str(full.atom_names[i]).strip() != "CA":
      continue
    x, y, z = np.asarray(full.coordinates)[i]
    lines.append(
      f"ATOM  {len(lines) + 1:5d}  CA  {full.res_names[i]:>3s} A{int(full.atom_res_index[i]):4d}    "
      f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00 20.00           C"
    )
  path = tmp_path / "ca_only.pdb"
  path.write_text("\n".join([*lines, "END"]) + "\n")
  p = _parse(path)
  n = p.coordinates.shape[0]
  assert n == len(p.aatype) == 46
  cropped = truncate_protein(p, n // 2, strategy="center_crop")
  start = (n - n // 2) // 2
  assert cropped.coordinates is not None and cropped.aatype is not None
  np.testing.assert_array_equal(
    np.asarray(cropped.coordinates), np.asarray(p.coordinates)[start : start + n // 2]
  )
  assert len(cropped.aatype) == n // 2
  _assert_rows_name_their_residues(cropped)


def test_residue_6B_before_6A_is_matched_by_its_own_atoms(tmp_path):
  spec = [("A", 5, "", "ALA"), ("A", 6, "B", "SER"), ("A", 6, "A", "ILE"), ("A", 7, "", "GLY")]
  p = _parse(_write_pdb(tmp_path / "icode_order.pdb", _residues(spec)))
  _assert_rows_name_their_residues(p)
  rows = np.asarray(p.atom_residue_rows)
  six_b = [a for a in range(len(p.res_names)) if str(p.res_names[a]) == "SER"]
  six_a = [a for a in range(len(p.res_names)) if str(p.res_names[a]) == "ILE"]
  assert {rows[a] for a in six_b} != {rows[a] for a in six_a}
  cropped = truncate_protein(p, 6, strategy="center_crop")
  _assert_rows_name_their_residues(cropped)


def test_chain_B_before_chain_A_is_not_refused(tmp_path):
  spec = [("B", 1, "", "ALA"), ("B", 2, "", "GLY"), ("A", 1, "", "SER"), ("A", 2, "", "THR")]
  p = _parse(_write_pdb(tmp_path / "chain_order.pdb", _residues(spec)))
  _assert_rows_name_their_residues(p)
  cropped = truncate_protein(p, 4, strategy="center_crop")
  _assert_rows_name_their_residues(cropped)


def test_numbering_51_to_53_then_1_to_3_in_one_chain_is_not_refused(tmp_path):
  spec = [("A", 51, "", "ALA"), ("A", 52, "", "GLY"), ("A", 53, "", "SER"),
          ("A", 1, "", "THR"), ("A", 2, "", "ILE"), ("A", 3, "", "VAL")]
  p = _parse(_write_pdb(tmp_path / "numbering.pdb", _residues(spec)))
  _assert_rows_name_their_residues(p)
  cropped = truncate_protein(p, 6, strategy="center_crop")
  _assert_rows_name_their_residues(cropped)


def test_two_crops_in_a_row_with_insertion_codes(tmp_path):
  spec = [
    ("A", 1, "", "ALA"), ("A", 2, "", "GLY"), ("A", 3, "", "SER"), ("A", 4, "", "THR"),
    ("A", 5, "", "ILE"), ("A", 5, "A", "VAL"), ("A", 5, "B", "LEU"), ("A", 6, "", "LYS"),
    ("A", 7, "", "PHE"), ("A", 8, "", "TYR"),
  ]
  p = _parse(_write_pdb(tmp_path / "icodes.pdb", _residues(spec)))
  first = truncate_protein(p, 12, strategy="center_crop")
  _assert_rows_name_their_residues(first)
  second = truncate_protein(first, 6, strategy="center_crop")
  _assert_rows_name_their_residues(second)
  assert second.coordinates.shape[0] == 6


def test_waters_and_protein_rows_on_1ubq_and_chain_filter_then_crop(tmp_path):
  full = _load("1UBQ.cif", CoordFormat.Full)
  rows = np.asarray(full.atom_residue_rows)
  water = np.array([str(n) == "HOH" for n in full.res_names])
  assert water.any()
  assert (rows[water] == -1).all()
  assert (rows[~water] >= 0).all()
  _assert_rows_name_their_residues(full)
  cropped = truncate_protein(full, 300, strategy="center_crop")
  _assert_rows_name_their_residues(cropped)

  spec = [("A", 1, "", "ALA"), ("A", 2, "", "GLY"), ("B", 1, "", "SER"), ("B", 2, "", "THR")]
  residues = _residues(spec)
  water_atoms = [("O", 50.0, 0.0, 0.0)]
  residues.append(("A", 900, "", "HOH", water_atoms))
  two_chain = _write_pdb(tmp_path / "two_chain.pdb", residues)
  chain_b = _parse(two_chain, chain="B")
  _assert_rows_name_their_residues(chain_b)
  cropped_b = truncate_protein(chain_b, 2, strategy="center_crop")
  _assert_rows_name_their_residues(cropped_b)


def test_full_without_atom_residue_rows_raises_and_says_to_parse_again():
  full = _load("1CRN.cif", CoordFormat.Full)
  with pytest.raises(ValueError, match="parse the file again"):
    truncate_protein(full.replace(atom_residue_rows=None), 20, strategy="center_crop")


def test_atom37_crop_keeps_electrostatic_environment_like_main(atom37_inputs):
  # Numbers from the transforms.py of main at fca9658 (which names disulfides) on the same
  # input: crop to 23 residues, then
  # pad_and_collate_proteins(use_electrostatics=True). The electrostatic outputs and the
  # charges, sigmas, epsilons and full_coordinates must agree with main.
  full = _load("1CRN.cif", CoordFormat.Full)
  p = atom37_inputs[1].replace(full_coordinates=full.coordinates)
  cropped = truncate_protein(p, 23, strategy="center_crop")
  np.testing.assert_array_equal(np.asarray(cropped.charges), np.asarray(p.charges))
  np.testing.assert_array_equal(np.asarray(cropped.full_coordinates), np.asarray(p.full_coordinates))
  from proxide.ops.transforms import pad_and_collate_proteins

  batch = pad_and_collate_proteins([cropped], use_electrostatics=True)
  assert float(np.sum(np.asarray(batch.physics_features))) == pytest.approx(4870.35205078125, rel=1e-5)
  assert float(np.sum(np.asarray(batch.full_coordinates))) == pytest.approx(8509.5869140625, rel=1e-5)
  assert float(np.sum(np.asarray(batch.charges))) == pytest.approx(-37.48590087890625, rel=1e-5)


def test_atom37_crop_without_charges_windows_the_per_slot_coordinates():
  # Plain 1CRN, Atom37, no physics: charges are None, so the electrostatic group is not kept.
  # full_coordinates and full_atom_mask have one row per atom slot (46 x 37), and they are
  # windowed to the kept residues' slots, not dropped.
  import warnings as _warnings

  raw = next(
    iter(
      load_rust(
        CIF_DATA / "1CRN.cif",
        coord_format=CoordFormat.Atom37,
        add_hydrogens=False,
        populate_physics=False,
        return_type="Protein",
      )
    )
  )
  assert raw.charges is None
  slots = int(np.shape(raw.coordinates)[1])
  full_coords = np.asarray(raw.full_coordinates)
  full_mask = np.asarray(raw.full_atom_mask)
  assert full_coords.shape[0] == raw.coordinates.shape[0] * slots
  assert full_mask.shape[0] == full_coords.shape[0]

  with _warnings.catch_warnings(record=True) as rec:
    _warnings.simplefilter("always")
    cropped = truncate_protein(raw, 23, strategy="center_crop")
  assert not [w for w in rec if "full_coordinates" in str(w.message)]

  n = 23 * slots
  assert cropped.coordinates.shape[0] == 23
  got = np.asarray(cropped.full_coordinates)
  got_mask = np.asarray(cropped.full_atom_mask)
  assert got.shape[0] == n and got_mask.shape[0] == n
  starts = [
    k
    for k in range(full_coords.shape[0] - n + 1)
    if np.array_equal(full_coords[k : k + n], got) and np.array_equal(full_mask[k : k + n], got_mask)
  ]
  assert starts, "the cropped per-slot rows must be a contiguous window of the original"
  assert starts[0] % slots == 0, "the window must start at a residue boundary"


def test_join_of_differing_source_and_format_does_not_warn_about_them(atom37_inputs):
  # source, format and numbering differ between inputs: the join sets them to None, as main does,
  # and does not name them in the warning (main never warned about them).
  import warnings as _warnings

  a = atom37_inputs[0].replace(source="a.pdb", format="pdb")
  b = atom37_inputs[1].replace(source="b.pdb", format="cif")
  with _warnings.catch_warnings(record=True) as rec:
    _warnings.simplefilter("always")
    joined = concatenate_proteins_for_inter_mode([a, b])
  assert joined.source is None and joined.format is None
  for w in rec:
    text = str(w.message)
    for name in ("source", "format", "numbering"):
      assert name not in text.split("cannot be concatenated")[0].split(":")[-1], text


def test_crop_message_says_padding_and_joining_drop_the_map(atom37_inputs):
  # A Full structure without atom_residue_rows: the message names the parser and the two
  # operations that drop the field, so the caller knows where to crop.
  full = _load("1CRN.cif", CoordFormat.Full)
  no_rows = full.replace(atom_residue_rows=None)
  with pytest.raises(ValueError, match="parse the file again") as exc:
    truncate_protein(no_rows, 10, strategy="center_crop")
  assert "crop before padding" in str(exc.value)
  assert "before joining" in str(exc.value)


def test_one_join_warning_names_each_lost_field_once(atom37_inputs):
  import warnings as _warnings

  a = atom37_inputs[0]
  b = atom37_inputs[1].replace(missing_charge_atoms=None, unk_residues=((0, "XXX"),))
  with _warnings.catch_warnings(record=True) as rec:
    _warnings.simplefilter("always")
    joined = concatenate_proteins_for_inter_mode([a, b])
  messages = [str(w.message) for w in rec if "concatenate_proteins_for_inter_mode:" in str(w.message)]
  assert len(messages) == 1, messages
  text = messages[0].split("concatenate_proteins_for_inter_mode: ", 1)[1]
  names = text.split(" cannot be concatenated", 1)[0].split(", ")
  assert len(names) == len(set(names)), names
  for name in names:
    assert getattr(joined, name) is None, f"{name} is named but filled in the result"
  assert "missing_charge_atoms" in names
  assert joined.mapping is None or "mapping" not in names


def test_unmatched_residue_pairs_offset_by_residue_count_on_join(full_inputs):
  a = full_inputs[0].replace(unmatched_template_residues=((1, "ARG", "no graph match: test"),))
  b = full_inputs[1].replace(unmatched_template_residues=((0, "LEU", "no graph match: test"),))
  joined = concatenate_proteins_for_inter_mode([a, b])
  assert joined.unmatched_template_residues == (
    (1, "ARG", "no graph match: test"),
    (len(a.aatype), "LEU", "no graph match: test"),
  )


def test_full_crop_sets_unmatched_residue_pairs_to_none_with_warning(full_inputs):
  p = full_inputs[0].replace(unmatched_template_residues=((0, "ARG", "no graph match: test"),))
  max_length = len(p.aatype) // 2
  with pytest.warns(UserWarning, match="unmatched_template_residues"):
    cropped = truncate_protein(p, max_length, strategy="center_crop")
  assert cropped.unmatched_template_residues is None


def test_atom37_crop_shifts_unmatched_residue_pairs_to_the_window(atom37_inputs):
  n = len(atom37_inputs[0].aatype)
  max_length = n // 2
  start = (n - max_length) // 2
  p = atom37_inputs[0].replace(
    unmatched_template_residues=(
      (0, "ARG", "no graph match: test"),
      (start + 1, "LEU", "no graph match: test"),
      (start + max_length, "GLU", "no graph match: test"),
    )
  )
  cropped = truncate_protein(p, max_length, strategy="center_crop")
  assert cropped.unmatched_template_residues == ((1, "LEU", "no graph match: test"),)
