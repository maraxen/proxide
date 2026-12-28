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
  "unk_residues": "residue_pairs",
  "unplaced_residues": "residue_pairs",
  "missing_template_atoms": "residue_pairs",
  "missing_charge_atoms": "atom_index",
  "missing_nonbonded_atoms": "atom_index",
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
  """None is unknown: a join with one unknown input is unknown, and it warns, not crashes."""
  if all(getattr(p, field) is not None for p in full_inputs):
    pytest.skip(f"every input has {field}; the mixed case is covered by test_mixed_none_topology")
  with pytest.warns(UserWarning, match=field):
    joined = concatenate_proteins_for_inter_mode(full_inputs)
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
