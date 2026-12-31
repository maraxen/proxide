"""Data operations for processing protein structures within a Grain pipeline.

This module implements `grain.transforms.Map` and `grain.IterOperation` classes
for parsing, transforming, and batching protein data.

Includes a padding registry pattern for extensible output format support.
"""

import dataclasses
import warnings
from collections.abc import Callable, Sequence
from typing import Any, TypeVar

import jax
import numpy as np
from jaxtyping import ArrayLike

# from proxide import md  # Removed legacy md module
from proxide.core.containers import Protein
from proxide.core.projector import MPNNBatch
from proxide.physics.features import compute_electrostatic_node_features

_MAX_TRIES = 5


def _is_per_atom_layout(protein: Protein) -> bool:
  """True for the Full (per-atom) layout. Mirrors the writer's dispatch on ``atom_names``."""
  return protein.atom_names is not None


def _full_icode_fields_to_drop(protein: Protein) -> list[str]:
  """Names of the per-atom icode/hetero fields a Full protein carries, that a transform drops."""
  return [name for name in ("insertion_codes", "hetero") if getattr(protein, name) is not None]


def _string_valued_field_names(protein: Protein) -> list[str]:
  """Names of the Protein fields that hold a string or a list of strings (non-numeric)."""
  names = []
  for field in dataclasses.fields(protein):
    value = getattr(protein, field.name)
    if isinstance(value, str) or (
      isinstance(value, (list, tuple)) and len(value) > 0 and isinstance(value[0], str)
    ):
      names.append(field.name)
  return names


def _warn_dropped_icode_fields(names: list[str], site: str) -> None:
  """Warn that a propagation site cannot carry the per-atom icode/hetero fields."""
  if names:
    msg = (
      f"{site}: {', '.join(names)} cannot be carried through this operation on a Full "
      f"(per-atom) structure; those fields are set to None"
    )
    warnings.warn(msg, UserWarning, stacklevel=3)


# Type variable for batch output
T = TypeVar("T", Protein, MPNNBatch)

# Padding function registry
_PADDING_REGISTRY: dict[str, Callable[[Protein, int, int | None, dict | None], Any]] = {}


def register_padding(format_key: str) -> Callable:
  """Decorator to register a padding function for an output format.

  Example:
    @register_padding("mpnn")
    def _pad_to_mpnn(protein: Protein, max_len: int, ...) -> MPNNBatch:
      ...
  """

  def decorator(fn: Callable) -> Callable:
    _PADDING_REGISTRY[format_key] = fn
    return fn

  return decorator


def get_padding_fn(format_key: str) -> Callable | None:
  """Get a registered padding function by format key."""
  return _PADDING_REGISTRY.get(format_key)


def compute_rbf_features_rust(
  protein: Protein,
  num_neighbors: int = 30,
  noise_std: float | None = None,
  noise_seed: int | None = None,
  compute_physics: bool = False,
  numbering: str | None = None,
) -> Protein:
  """Compute RBF features using Rust backend and attach to Protein.

  This function uses the high-performance Rust implementation to compute
  RBF features and neighbor indices, optionally with Gaussian backbone noise.

  Args:
    protein: Input protein structure.
    num_neighbors: Number of K-nearest neighbors (default: 30).
    noise_std: Standard deviation for Gaussian backbone noise. None = no noise.
    noise_seed: Random seed for reproducible noising. None = default seed (0).
    compute_physics: Whether to compute physics features (charges, sigmas, epsilons).
    numbering: mmCIF numbering convention (``"auth"`` or ``"label"``). Defaults to
      ``protein.numbering`` if set, otherwise ``"auth"``.

  Returns:
    Protein with rbf_features and neighbor_indices populated.
  """
  try:
    from proxide import _proxider
  except ImportError:
    # Fall back gracefully if Rust extension not available
    warnings.warn(
      "Rust _proxider extension not available, skipping RBF precomputation",
      stacklevel=2,
    )
    return protein

  # Get source path if available
  source_path = getattr(protein, "source", None)
  if source_path is None:
    # Cannot use Rust projection without a file path
    warnings.warn(
      "Protein has no source path, skipping Rust RBF computation",
      stacklevel=2,
    )
    return protein

  effective_numbering = (
    numbering if numbering is not None else getattr(protein, "numbering", None) or "auth"
  )
  seed = 0 if noise_seed is None else int(noise_seed)

  try:
    # Call Rust projection
    result = _proxider.project_to_mpnn_batch(
      source_path,
      num_neighbors,
      noise_std,
      seed,
      compute_physics,
      numbering=effective_numbering,
    )

    # Update protein with RBF features
    return protein.replace(
      rbf_features=result.get("rbf_features"),
      neighbor_indices=result.get("neighbor_indices"),
      physics_features=result.get("physics_features")
      if compute_physics
      else protein.physics_features,
    )
  except Exception as e:  # noqa: BLE001
    warnings.warn(
      f"Rust RBF computation failed for {source_path}: {e}",
      stacklevel=2,
    )
    return protein


GAP_ATOM_LISTS = ("missing_charge_atoms", "missing_nonbonded_atoms")
GAP_BOND_ANGLE_LISTS = ("missing_bond_params", "missing_angle_params")

# Index fields, joined and cropped by the helpers below. Every Protein field is classified by
# what its values index in INDEX_FIELD_CLASS (tests/ops/test_join_index_offsets.py); keep in step.

# Atom-index groups: a topology field whose rows are aligned with a parameter array. The group is
# kept only when every input has all of its fields.
ATOM_INDEX_GROUPS: tuple[tuple[str, str], ...] = (
  ("bonds", "bond_params"),
  ("angles", "angle_params"),
  ("proper_dihedrals", "dihedral_params"),
  ("impropers", "improper_params"),
  ("pairs_14", "exception_14_params"),
)
# No producer in this codebase fixes what these index, so a join or a crop cannot state their
# meaning: they are unknown (None) and the join warns.
UNVERIFIED_INDEX_FIELDS: tuple[str, ...] = (
  "constrained_bonds",
  "constrained_bond_lengths",
  "urey_bradley_bonds",
  "urey_bradley_params",
  "virtual_site_def",
  "virtual_site_params",
  "backbone_indices",
)
# N x N arrays over the atom index space. A plain join is wrong (the off-diagonal blocks have no
# verified meaning), so a join makes them unknown. A crop of a per-atom layout keeps both axes.
PAIRWISE_ATOM_FIELDS: tuple[str, ...] = ("exclusion_mask", "scale_matrix_vdw", "scale_matrix_elec")
# The 1-4 scale factors change the physics: inputs that disagree cannot be joined.
PHYSICS_SCALARS: tuple[str, ...] = ("coulomb14scale", "lj14scale")


def _atom_space_size(protein: Protein) -> int | None:
  """Length of the atom index space that the atom-index fields of ``protein`` name.

  Full has one row per atom, so its coordinates give the size. Atom37 and Atom14 index the
  parameterizer's flat atom list, one row per entry of ``charges``. That list also holds atoms
  the coordinates do not carry (the waters of 1UBQ), so the residue slots are not its size.
  Without a parameter array the size is unknown (None).
  """
  if _is_per_atom_layout(protein):
    return int(protein.coordinates.shape[0])
  charges = getattr(protein, "charges", None)
  if charges is None or np.ndim(charges) != 1:
    return None
  return int(np.shape(charges)[0])


def _residue_count(protein: Protein) -> int | None:
  aatype = getattr(protein, "aatype", None)
  return None if aatype is None else int(np.shape(aatype)[0])


def _prefix_sums(sizes: Sequence[int]) -> list[int]:
  """Offset of each input: the sum of the sizes of the inputs before it."""
  out: list[int] = []
  total = 0
  for size in sizes:
    out.append(total)
    total += int(size)
  return out


def _shift_indices(values: Any, offset: int) -> np.ndarray:
  """Index values plus ``offset`` as int64, keeping the shape. Empty arrays stay empty."""
  return np.asarray(values).astype(np.int64) + np.int64(offset)


def _align_empty_rows(arrays: list[np.ndarray]) -> list[np.ndarray]:
  """Give each empty array the trailing shape of a non-empty one, so that the rows concatenate.

  Rust returns an empty list with whatever trailing shape it likes (a (0, 0, 3) improper
  parameter array beside (107, 3)). When every array is empty, the first one's trailing shape is
  used.
  """
  ref = next((a for a in arrays if a.size), arrays[0])
  return [a if a.size else np.zeros((0, *ref.shape[1:]), dtype=a.dtype) for a in arrays]


def _group_state(proteins: Sequence[Protein], fields: Sequence[str]) -> str:
  """'absent' when no input has any of ``fields``, 'known' when every input has all of them."""
  present = [tuple(getattr(p, f, None) is not None for f in fields) for p in proteins]
  if not any(any(row) for row in present):
    return "absent"
  if all(all(row) for row in present):
    return "known"
  return "unknown"


def _window_rows(topology: Any, start: int, end: int) -> np.ndarray:
  """Rows of an index array whose atoms are all inside the atom window [start, end)."""
  arr = np.asarray(topology)
  flat = arr.reshape(arr.shape[0], int(np.prod(arr.shape[1:])))
  return np.all((flat >= start) & (flat < end), axis=1)


def _crop_atom_gap_list(
  protein: Protein, indices: tuple[int, ...] | None, start: int, end: int
) -> tuple[int, ...] | None:
  """Gap list of atom indices after a per-atom crop to atoms ``[start, end)``.

  Only a per-atom (Full) layout has atom indices that the crop moves. Elsewhere the list is
  unknown (None), never an empty tuple.
  """
  if indices is None or not _is_per_atom_layout(protein):
    return None
  return tuple(idx - start for idx in indices if start <= idx < end)


def _concat_atom_gap_list(proteins: Sequence[Protein], attr: str) -> tuple[int, ...] | None:
  """Gap list of atom indices for a concatenation, offset by the atom space before each input.

  The result is unknown (None) when any input is unknown, has no atom index space, or is a model
  stack, because then the atom offsets cannot be stated.
  """
  values = [getattr(p, attr) for p in proteins]
  if any(v is None for v in values):
    return None
  sizes = [_atom_space_size(p) for p in proteins]
  if any(s is None for s in sizes) or any(getattr(p, "n_models", 1) > 1 for p in proteins):
    return None
  out: list[int] = []
  known_sizes = [int(s) for s in sizes if s is not None]
  for indices, offset in zip(values, _prefix_sums(known_sizes), strict=True):
    out.extend(int(i) + offset for i in indices)
  return tuple(out)


def _join_row_list(
  proteins: Sequence[Protein], attr: str, row_field: str, rows_known: bool
) -> tuple[int, ...] | None:
  """A list of row indices of ``row_field``, offset by the rows of the inputs before each one.

  Unknown (None) unless every input has the list and the rows it indexes were joined.
  """
  values = [getattr(p, attr) for p in proteins]
  if not rows_known or any(v is None for v in values):
    return None
  out: list[int] = []
  for indices, offset in zip(
    values, _prefix_sums([len(getattr(p, row_field)) for p in proteins]), strict=True
  ):
    out.extend(int(i) + offset for i in indices)
  return tuple(out)


def _drop_message(site: str, names: Sequence[str], reason: str) -> str:
  return f"{site}: {', '.join(sorted(set(names)))} {reason}; those fields are None in the result"


def _leading_len(value: Any) -> int | None:
  """Length of the leading axis of an array or list; None for anything else."""
  if isinstance(value, (list, tuple)):
    return len(value)
  shape = getattr(value, "shape", None)
  if shape is None or len(shape) == 0:
    return None
  return int(shape[0])


def _slice_window(value: Any, start: int, end: int) -> Any:
  """``value[start:end]`` along the leading axis. Lists stay lists."""
  if isinstance(value, (list, tuple)):
    return list(value)[start:end]
  return value[start:end]


def _take_rows(value: Any, rows: np.ndarray) -> Any:
  """The leading-axis rows ``rows`` (integer positions) of ``value``. Lists stay lists."""
  if isinstance(value, (list, tuple)):
    return [value[int(i)] for i in rows]
  return value[rows]


def _check_rows(name: str, value: Any, expected: int, kind: str) -> None:
  """Raise, naming the field, when a field's leading axis is not the length its class demands.

  The class is fixed per field name (see the tuples below); the length is never used to decide it.
  """
  if value is None:
    return
  n = _leading_len(value)
  if n != expected:
    msg = (
      f"truncate_protein: field '{name}' has {n} rows; as a {kind} field it must have {expected}"
    )
    raise ValueError(msg)


# Full (per-atom) layout: each field of these tuples has one row per atom, or one row per residue.
# The class is static: a CA-only structure has as many atoms as residues, so the length alone
# cannot say which is which.
_FULL_PER_ATOM_FIELDS: tuple[str, ...] = (
  "coordinates",
  "atom_mask",
  "full_coordinates",
  "full_atom_mask",
  "charges",
  "sigmas",
  "epsilons",
  "radii",
  "masses",
  "gbsa_scales",
  "scaled_radii",
  "molecule_type",
  "atom_types",
  "atom_names",
  "elements",
  "res_names",
  "atom_chain_ids",
  "atom_res_index",
  "b_factors",
  "occupancies",
)
_FULL_PER_RESIDUE_FIELDS: tuple[str, ...] = (
  "aatype",
  "residue_index",
  "residue_file_rank",
  "chain_index",
  "mask",
  "one_hot_sequence",
  "dihedrals",
  "mapping",
  "physics_features",
  "residue_names",
  "vdw_features",
  "electrostatic_features",
)
# Atom37/Atom14: one row per residue.
_ATOM37_PER_RESIDUE_FIELDS: tuple[str, ...] = (
  "coordinates",
  "aatype",
  "mask",
  "one_hot_sequence",
  "atom_mask",
  "residue_index",
  "residue_file_rank",
  "chain_index",
  "dihedrals",
  "mapping",
  "physics_features",
  "b_factors",
  "occupancies",
  "residue_names",
  "insertion_codes",
  "vdw_features",
  "electrostatic_features",
)
# Atom37/Atom14 electrostatic environment: charges, sigmas, epsilons and radii of the
# parameterizer's flat atom list, with the per-atom full_coordinates and full_atom_mask they
# belong to. When full_coordinates has one row per atom and the same length as charges, the group
# describes the whole structure and is kept uncropped (as before the crop code), so
# use_electrostatics works after a crop. Otherwise the group is None, with a warning.
# Electrostatic-group fields that are one row per atom slot (n_res * slots) when there are no
# charges; a crop without charges windows them, rather than dropping them.
_PER_SLOT_ELECTROSTATIC_FIELDS: tuple[str, ...] = ("full_coordinates", "full_atom_mask")
_ELECTROSTATIC_GROUP: tuple[str, ...] = (
  "charges",
  "sigmas",
  "epsilons",
  "radii",
  "full_coordinates",
  "full_atom_mask",
)
# Residue-indexed pairs, remapped to the kept residue rows (Full) or shifted to the window (Atom37).
_RESIDUE_PAIR_FIELDS: tuple[str, ...] = (
  "unk_residues",
  "unplaced_residues",
  "missing_template_atoms",
  "unmatched_template_residues",
)
# Atom37/Atom14 per-atom arrays that index the flat parameter list and have no window to follow.
_ATOM37_FLAT_FIELDS: tuple[str, ...] = (
  "masses",
  "gbsa_scales",
  "scaled_radii",
  "molecule_type",
  "atom_types",
  "atom_names",
  "elements",
  "res_names",
  "atom_chain_ids",
  "atom_res_index",
  "atom_residue_rows",
)


def _atom37_electrostatics_kept(protein: Protein) -> bool:
  """True when the electrostatic group is one row per atom and can stay uncropped."""
  charges = protein.charges
  if charges is None or protein.full_coordinates is None:
    return False
  n = _leading_len(charges)
  if _leading_len(protein.full_coordinates) != n:
    return False
  return all(
    getattr(protein, name) is None or _leading_len(getattr(protein, name)) == n
    for name in ("sigmas", "epsilons", "radii")
  )


def _crop_full(protein: Protein, start: int, end: int) -> Protein:
  """Crop a Full (per-atom) structure to the atoms [start, end) and the residues they belong to.

  The atom-to-residue map is the parser's ``atom_residue_rows``. It is renumbered to the kept
  residue rows, so a second crop works. Without it the structure cannot be cropped.
  """
  rows_all = protein.atom_residue_rows
  if rows_all is None:
    msg = (
      "truncate_protein: this Full structure has no atom_residue_rows, so its residues cannot be "
      "matched to the kept atoms; parse the file again (the parser sets this field). Padding drops "
      "the field, so crop before padding; joining drops it when only some inputs have it, so crop "
      "those before joining"
    )
    raise ValueError(msg)
  n_atoms = int(protein.coordinates.shape[0])
  n_res = int(np.shape(protein.aatype)[0])
  rows_all = np.asarray(rows_all).astype(np.int64)
  if rows_all.shape != (n_atoms,):
    msg = f"truncate_protein: atom_residue_rows has shape {rows_all.shape}; expected ({n_atoms},)"
    raise ValueError(msg)
  window = rows_all[start:end]
  kept = np.unique(window[window >= 0])
  new_row = np.full(n_res, -1, dtype=np.int64)
  new_row[kept] = np.arange(len(kept))
  new_atom_rows = np.where(window >= 0, new_row[np.maximum(window, 0)], -1).astype(np.int32)

  out: dict[str, Any] = {}
  for name in _FULL_PER_ATOM_FIELDS:
    value = getattr(protein, name)
    _check_rows(name, value, n_atoms, "per-atom")
    out[name] = None if value is None else _slice_window(value, start, end)
  for name in _FULL_PER_RESIDUE_FIELDS:
    value = getattr(protein, name)
    _check_rows(name, value, n_res, "per-residue")
    out[name] = None if value is None else _take_rows(value, kept)
  for name in _RESIDUE_PAIR_FIELDS:
    pairs = getattr(protein, name)
    out[name] = (
      None
      if pairs is None
      else tuple(
        (int(new_row[pair[0]]), *pair[1:])
        for pair in pairs
        if 0 <= pair[0] < n_res and new_row[pair[0]] >= 0
      )
    )
  out["atom_residue_rows"] = new_atom_rows
  # The window can cut through a residue, whose lost atoms the parser's list does not name. The list
  # is therefore unknown after a Full crop, and the OpenMM export refuses the fragment.
  gap_dropped = [] if protein.missing_template_atoms is None else ["missing_template_atoms"]
  out["missing_template_atoms"] = None
  # Same reason: the residues a window cuts through are not named, so the unmatched list is unknown.
  if protein.unmatched_template_residues is not None:
    gap_dropped.append("unmatched_template_residues")
  out["unmatched_template_residues"] = None
  # Per-atom icodes and hetero flags are not carried through a Full crop: None, with a warning.
  icode_names = _full_icode_fields_to_drop(protein)
  if icode_names:
    _warn_dropped_icode_fields(icode_names, "truncate_protein")
  out["insertion_codes"] = None
  out["hetero"] = None

  index_fields, index_dropped = _crop_index_fields(protein, start, end)
  _warn_cropped(gap_dropped + index_dropped)
  return protein.replace(**out, **index_fields)


def _crop_residues(protein: Protein, start: int, end: int) -> Protein:
  """Crop an Atom37/Atom14 structure to the residues [start, end).

  The electrostatic group (charges, sigmas, epsilons, radii, full_coordinates, full_atom_mask) is
  kept uncropped when full_coordinates has one row per atom, the same length as charges: that is
  the whole structure's electrostatic environment, which use_electrostatics reads as a whole. In
  the other cases full_coordinates and full_atom_mask are windowed when they have one row per atom
  slot (n_res * slots), and every other member of the group is None, with a warning.
  """
  n_res = int(protein.coordinates.shape[0])
  dropped: list[str] = []
  out: dict[str, Any] = {}
  for name in _ATOM37_PER_RESIDUE_FIELDS:
    value = getattr(protein, name)
    _check_rows(name, value, n_res, "per-residue")
    out[name] = None if value is None else _slice_window(value, start, end)
  if not _atom37_electrostatics_kept(protein):
    slots = int(np.shape(protein.coordinates)[1])
    for name in _ELECTROSTATIC_GROUP:
      value = getattr(protein, name)
      if value is None:
        continue
      if name in _PER_SLOT_ELECTROSTATIC_FIELDS and _leading_len(value) == n_res * slots:
        # One row per atom slot (residue-major): the window is the same residues' slots.
        out[name] = _slice_window(value, start * slots, end * slots)
        continue
      out[name] = None
      dropped.append(name)
  for name in _ATOM37_FLAT_FIELDS:
    if getattr(protein, name) is not None:
      out[name] = None
      dropped.append(name)
  for name in _RESIDUE_PAIR_FIELDS:
    pairs = getattr(protein, name)
    out[name] = (
      None
      if pairs is None
      else tuple((pair[0] - start, *pair[1:]) for pair in pairs if start <= pair[0] < end)
    )
  if protein.hetero is not None:
    dropped.append("hetero")
  out["hetero"] = None

  index_fields, index_dropped = _crop_index_fields(protein, start, end)
  _warn_cropped(dropped + index_dropped)
  return protein.replace(**out, **index_fields)


def _warn_cropped(names: Sequence[str]) -> None:
  """One warning naming every field a crop could not carry, in place of a silent None."""
  if names:
    msg = _drop_message(
      "truncate_protein",
      names,
      "cannot follow this crop (no atom map for this layout, a flat per-atom array, a length "
      "matching neither the atom nor the residue count, or an unverified index meaning)",
    )
    warnings.warn(msg, UserWarning, stacklevel=3)


def truncate_protein(
  protein: Protein,
  max_length: int | None,
  strategy: str = "none",
) -> Protein:
  """Truncate a protein to a maximum length.

  A Full (per-atom) structure is cropped to a window of atoms, keeping the residues that have an
  atom in it. Atom37/Atom14 is cropped to a window of residues. Every per-atom and per-residue
  array or list is cropped with the window, and index fields follow the kept rows. A field that
  cannot follow the crop is None, with a warning. A Full structure without atom_res_index raises.

  Args:
    protein: The protein to truncate.
    max_length: The maximum length. If None, no truncation is performed.
    strategy: The truncation strategy ("random_crop", "center_crop", "none").

  Returns:
    The truncated protein.

  """
  if max_length is None or strategy == "none":
    return protein
  # On a model stack coordinates.shape[0] is the model count: cropping it
  # would leave aatype/residue_index untouched (an inconsistent Protein).
  if getattr(protein, "n_models", 1) > 1:
    msg = f"truncate_protein: Protein stacks {protein.n_models} models; select one first"
    raise ValueError(msg)

  length = protein.coordinates.shape[0]
  if length <= max_length:
    return protein

  if strategy == "center_crop":
    start = (length - max_length) // 2
  elif strategy == "random_crop":
    start = np.random.default_rng().integers(0, length - max_length + 1)
  else:
    msg = f"Unknown truncation strategy: {strategy}"
    raise ValueError(msg)

  end = start + max_length
  if _is_per_atom_layout(protein):
    return _crop_full(protein, start, end)
  return _crop_residues(protein, start, end)


def _crop_index_fields(protein: Protein, start: int, end: int) -> tuple[dict[str, Any], list[str]]:
  """Index-valued fields of ``protein`` after a crop, and the names that could not be kept.

  A per-atom (Full) crop keeps an atom-index row when every atom in it is inside the window, and
  the atom indices move by ``start``. A row list keeps the rows that survive. Any other layout has
  no map from its residues to its atoms, so every atom index becomes unknown (None), and so do the
  fields whose meaning no producer verifies. Neighbour lists are unknown after any crop: a
  neighbour outside the window cannot be represented.
  """
  per_atom = _is_per_atom_layout(protein)
  out: dict[str, Any] = {}
  dropped: list[str] = []

  def drop(fields: Sequence[str]) -> None:
    for name in fields:
      if getattr(protein, name) is not None:
        dropped.append(name)
      out[name] = None

  # The atom rows of each topology group that survive, for the row lists that index them.
  kept_rows: dict[str, np.ndarray | None] = {}
  for topo_field, param_field in ATOM_INDEX_GROUPS:
    if not per_atom or _group_state([protein], (topo_field, param_field)) != "known":
      drop((topo_field, param_field))
      kept_rows[topo_field] = None
      continue
    topo = getattr(protein, topo_field)
    mask = _window_rows(topo, start, end)
    out[topo_field] = _shift_indices(np.asarray(topo)[mask], -start)
    out[param_field] = np.asarray(getattr(protein, param_field))[mask]
    kept_rows[topo_field] = mask

  if per_atom and protein.unparameterized_atoms is not None:
    unparam = np.asarray(protein.unparameterized_atoms)
    keep = (unparam >= start) & (unparam < end)
    out["unparameterized_atoms"] = _shift_indices(unparam[keep], -start)
  else:
    drop(("unparameterized_atoms",))

  for name in GAP_ATOM_LISTS:
    gap = getattr(protein, name)
    if gap is None:
      out[name] = None
    elif per_atom:
      out[name] = _crop_atom_gap_list(protein, gap, start, end)
    else:
      drop((name,))

  cmap_fields = ("cmap_torsions", "cmap_indices", "cmap_energy_grids")
  if per_atom and _group_state([protein], cmap_fields) == "known":
    mask = _window_rows(protein.cmap_torsions, start, end)
    out["cmap_torsions"] = _shift_indices(np.asarray(protein.cmap_torsions)[mask], -start)
    out["cmap_indices"] = np.asarray(protein.cmap_indices)[mask]
  else:
    drop(cmap_fields)

  drop(("neighbor_indices", "rbf_features"))

  n_atoms = int(protein.coordinates.shape[0]) if per_atom else None
  for name in PAIRWISE_ATOM_FIELDS:
    value = getattr(protein, name)
    if value is not None and n_atoms is not None and np.shape(value) == (n_atoms, n_atoms):
      out[name] = np.asarray(value)[start:end, start:end]
    else:
      drop((name,))

  drop(UNVERIFIED_INDEX_FIELDS)

  # A row list survives when its topology survives, and its row numbers move with the kept rows.
  for list_field, topo_field in (
    ("missing_bond_params", "bonds"),
    ("missing_angle_params", "angles"),
  ):
    gap = getattr(protein, list_field)
    mask = kept_rows.get(topo_field)
    if gap is None or mask is None:
      drop((list_field,))
      continue
    new_row = np.full(len(mask), -1, dtype=np.int64)
    new_row[mask] = np.arange(int(mask.sum()))
    out[list_field] = tuple(int(new_row[i]) for i in gap if new_row[i] >= 0)
  return out, dropped


def _join_index_fields(proteins: list[Protein]) -> tuple[list[Protein], list[str]]:
  """Each input with its index fields shifted for the inputs before it.

  A field that cannot be joined is None in every input, so the join sees one structure. Returns
  the inputs and the names of the fields that were dropped while some input had them.
  """
  atom_sizes = [_atom_space_size(p) for p in proteins]
  atoms_known = all(s is not None for s in atom_sizes)
  atom_offsets = _prefix_sums([int(s) for s in atom_sizes if s is not None]) if atoms_known else []
  res_sizes = [_residue_count(p) for p in proteins]
  res_offsets = (
    _prefix_sums([int(s) for s in res_sizes if s is not None])
    if all(s is not None for s in res_sizes)
    else None
  )
  updates: list[dict[str, Any]] = [{} for _ in proteins]
  dropped: list[str] = []

  def set_all(field: str, values: list[Any]) -> None:
    for update, value in zip(updates, values, strict=True):
      update[field] = value

  def drop(fields: Sequence[str]) -> None:
    for name in fields:
      if any(getattr(p, name) is not None for p in proteins):
        dropped.append(name)
      set_all(name, [None] * len(proteins))

  for topo_field, param_field in ATOM_INDEX_GROUPS:
    state = _group_state(proteins, (topo_field, param_field))
    if state == "absent":
      continue
    if state != "known" or not atoms_known:
      drop((topo_field, param_field))
      continue
    set_all(
      topo_field,
      _align_empty_rows(
        [
          _shift_indices(getattr(p, topo_field), off)
          for p, off in zip(proteins, atom_offsets, strict=True)
        ]
      ),
    )
    set_all(param_field, _align_empty_rows([np.asarray(getattr(p, param_field)) for p in proteins]))

  if _group_state(proteins, ("unparameterized_atoms",)) == "known" and atoms_known:
    set_all(
      "unparameterized_atoms",
      _align_empty_rows(
        [
          _shift_indices(p.unparameterized_atoms, off)
          for p, off in zip(proteins, atom_offsets, strict=True)
        ]
      ),
    )
  else:
    drop(("unparameterized_atoms",))

  cmap_fields = ("cmap_torsions", "cmap_indices", "cmap_energy_grids")
  grid_shapes = {
    np.shape(p.cmap_energy_grids)[1:] for p in proteins if p.cmap_energy_grids is not None
  }
  if _group_state(proteins, cmap_fields) == "known" and atoms_known and len(grid_shapes) == 1:
    grid_offsets = _prefix_sums([int(np.asarray(p.cmap_energy_grids).shape[0]) for p in proteins])
    set_all(
      "cmap_torsions",
      _align_empty_rows(
        [
          _shift_indices(p.cmap_torsions, off)
          for p, off in zip(proteins, atom_offsets, strict=True)
        ]
      ),
    )
    set_all(
      "cmap_indices",
      [_shift_indices(p.cmap_indices, off) for p, off in zip(proteins, grid_offsets, strict=True)],
    )
  elif _group_state(proteins, cmap_fields) != "absent":
    drop(cmap_fields)

  nb_fields = ("neighbor_indices", "rbf_features")
  nb_shapes = {
    (np.shape(p.neighbor_indices)[1:], np.shape(p.rbf_features)[1:])
    for p in proteins
    if p.neighbor_indices is not None and p.rbf_features is not None
  }
  if (
    _group_state(proteins, nb_fields) == "known" and res_offsets is not None and len(nb_shapes) == 1
  ):
    set_all(
      "neighbor_indices",
      [
        _shift_indices(p.neighbor_indices, off)
        for p, off in zip(proteins, res_offsets, strict=True)
      ],
    )
  elif _group_state(proteins, nb_fields) != "absent":
    drop(nb_fields)

  rows_state = _group_state(proteins, ("atom_residue_rows",))
  if rows_state == "known" and res_offsets is not None:
    set_all(
      "atom_residue_rows",
      [
        np.where(
          np.asarray(p.atom_residue_rows).astype(np.int64) >= 0,
          np.asarray(p.atom_residue_rows).astype(np.int64) + off,
          -1,
        ).astype(np.int32)
        for p, off in zip(proteins, res_offsets, strict=True)
      ],
    )
  elif rows_state != "absent":
    drop(("atom_residue_rows",))

  drop(UNVERIFIED_INDEX_FIELDS)
  drop(PAIRWISE_ATOM_FIELDS)

  shifted = [p.replace(**update) for p, update in zip(proteins, updates, strict=True)]
  return shifted, dropped


def _warn_lost_joined_fields(proteins: Sequence[Protein], joined: Protein) -> None:
  """One warning naming each field that some input had and the join left None.

  A field the join fills is never named, and a field is named once however many reasons dropped it.
  """
  # format, source and numbering are None when the inputs differ: that is the join's documented
  # result for them (main does not warn about them), so they are not named here.
  # format, source, numbering and residue_file_rank are None when the inputs differ: that is the
  # join's documented result for them (main does not warn about them), so they are not named here.
  lost = [
    f.name
    for f in dataclasses.fields(Protein)
    if f.name not in ("format", "source", "numbering", "residue_file_rank")
    and any(getattr(p, f.name) is not None for p in proteins)
    and getattr(joined, f.name) is None
  ]
  # The per-atom icode pair is named first, in that order, as the Full-layout message says.
  lead = ("insertion_codes", "hetero")
  lost.sort(key=lambda name: (0, lead.index(name)) if name in lead else (1, name))
  if lost:
    warnings.warn(
      "concatenate_proteins_for_inter_mode: "
      f"{', '.join(lost)} cannot be concatenated; those fields are None in the result",
      UserWarning,
      stacklevel=3,
    )


def _agreed_unread_force_field_elements(proteins: Sequence[Protein]) -> tuple[str, ...] | None:
  """The skipped force-field elements of a batch. Kept when every protein agrees; otherwise None,
  because no single list describes the batch."""
  values = {p.unread_force_field_elements for p in proteins}
  if len(values) <= 1:
    return next(iter(values), None)
  warnings.warn(
    "proteins were parsed with different skipped force-field elements; "
    "unread_force_field_elements is set to None for the batch",
    UserWarning,
    stacklevel=3,
  )
  return None


def concatenate_proteins_for_inter_mode(elements: Sequence[Protein]) -> Protein:
  """Concatenate proteins for inter-chain mode (pass_mode='inter').

  Instead of padding and stacking, concatenate all structures along the residue dimension
  and remap chain IDs to ensure global uniqueness across all structures.

  Each structure's chain IDs are offset by the maximum chain ID from all previous structures,
  preserving the original chain relationships within each structure while ensuring no
  collisions across structures.

  Index-valued fields follow their inputs: atom indices are offset by the atom index space of
  the inputs before (Full: one row per atom; Atom37/Atom14: the parameter list), residue
  indices by the residue count, row indices and grid indices by the rows and grids before.
  A field that cannot be joined is None, with a warning.

  The structure boundaries are stored in the `mapping` field as [0,0,0..., 1,1,1..., 2,2,2...]
  to enable "direct" tied_positions mode.

  Args:
    elements: List of protein tuples to concatenate.

  Returns:
    Protein: Single concatenated protein with globally unique chain IDs and structure mapping.

  Raises:
    ValueError: If the input list is empty, or if the inputs disagree on a 1-4 scale factor.

  Example:
    >>> # Structure 1: chains [0,0,1,1], Structure 2: chains [0,0,2,2]
    >>> combined = concatenate_proteins_for_inter_mode([protein1, protein2])
    >>> # Result chains: [0,0,1,1,2,2,4,4] - each structure's chains are offset
    >>> # Result mapping: [0,0,0,0,1,1,1,1] - tracks which structure each residue came from

  """
  if not elements:
    msg = "Cannot concatenate an empty list of proteins."
    warnings.warn(msg, stacklevel=2)
    raise ValueError(msg)

  tries = 0
  while not all(isinstance(p, Protein) for p in elements):
    if any(isinstance(p, Sequence) for p in elements):
      elements = [p[0] if isinstance(p, Sequence) else p for p in elements]  # ty: ignore[invalid-assignment]
      tries += 1
    if tries > _MAX_TRIES:
      msg = "Too many nested sequences in elements; cannot collate."
      warnings.warn(msg, stacklevel=2)
      raise ValueError(msg)

  proteins = list(elements)
  for p in proteins:
    if getattr(p, "n_models", 1) > 1:
      msg = (
        f"concatenate_proteins_for_inter_mode: Protein stacks {p.n_models} models; select one first"
      )
      raise ValueError(msg)

  physics_meta: dict[str, Any] = {}
  for name in PHYSICS_SCALARS:
    values = [getattr(p, name) for p in proteins]
    distinct = {float(v) for v in values if v is not None}
    if len(distinct) > 1:
      msg = (
        f"concatenate_proteins_for_inter_mode: the inputs disagree on {name} "
        f"({sorted(distinct)}); the 1-4 scaling would differ between them"
      )
      raise ValueError(msg)
    physics_meta[name] = (
      next(iter(distinct)) if len(distinct) == 1 and all(v is not None for v in values) else None
    )

  shifted, _ = _join_index_fields(proteins)

  structure_indices = []
  for i, protein in enumerate(proteins):
    length = protein.coordinates.shape[0]
    structure_indices.append(np.full(length, i, dtype=np.int32))

  structure_mapping = np.concatenate(structure_indices, axis=0)
  remapped_chain_ids = []
  chain_offset = 0

  for protein in proteins:
    original_chains = protein.chain_index
    remapped_chains = original_chains + chain_offset
    remapped_chain_ids.append(remapped_chains)
    if np.asarray(remapped_chains).size > 0:
      chain_offset = int(np.max(remapped_chains)) + 1

  chain_ids = np.concatenate(remapped_chain_ids, axis=0)
  # residue_names are per-residue strings: concatenate them directly, since tree_map would
  # keep only the first name at each position. Missing on any input means missing overall.
  present_names = [p.residue_names for p in proteins if p.residue_names is not None]
  all_names = (
    None
    if len(present_names) != len(proteins)
    else [str(r) for names in present_names for r in names]
  )
  # insertion_codes follow residue_names: per-residue strings, concatenated directly. Full
  # (per-atom) inputs cannot keep them or hetero; the one join warning names them.
  present_codes = [p.insertion_codes for p in proteins if p.insertion_codes is not None]
  icode_dropped = any(
    _is_per_atom_layout(p) and bool(_full_icode_fields_to_drop(p)) for p in proteins
  )
  all_codes = (
    None
    if icode_dropped or len(present_codes) != len(proteins)
    else [str(c) for codes in present_codes for c in codes]
  )
  # Every string-valued field (residue_names, insertion_codes, atom_names, chain_ids, format,
  # source, ...) must stay out of the numeric tree_map: np.concatenate cannot join strings,
  # and the batch-axis tree_map below cannot index a str. residue_names and insertion_codes
  # and chain_ids are rebuilt here; format and source are kept when all inputs agree; any
  # other string field (per-atom names, elements) has no concatenation rule here, so it is
  # None in the result, with a warning.
  # chain_ids is the vocabulary chain_index indexes. Each input's chain_index was shifted by
  # the previous inputs' max(chain_index) + 1, so each input contributes exactly that many
  # names (padded with "" for unused indices); the result then indexes correctly. Missing on
  # any input means missing overall.
  all_chain_ids: list[str] | None = []
  for p in proteins:
    if p.chain_ids is None:
      all_chain_ids = None
      break
    span = int(np.max(p.chain_index)) + 1 if np.asarray(p.chain_index).size > 0 else 0
    names = [str(c) for c in list(p.chain_ids)[:span]]
    all_chain_ids.extend(names + [""] * (span - len(names)))
  string_fields = sorted(
    {name for p in proteins for name in _string_valued_field_names(p)}
    - {
      "residue_names",
      "insertion_codes",
      "chain_ids",
      "format",
      "source",
      "numbering",
      "unread_force_field_elements",
    }
  )
  # unread_force_field_elements is kept when all inputs agree; else the join names it as lost.
  meta_fields = ("format", "source", "numbering", "unread_force_field_elements")
  meta: dict[str, Any] = {
    name: getattr(proteins[0], name)
    if all(getattr(p, name) == getattr(proteins[0], name) for p in proteins)
    else None
    for name in meta_fields
  }
  meta.update(physics_meta)
  handled = (
    set(meta_fields)
    | set(PHYSICS_SCALARS)
    | set(string_fields)
    | {
      "residue_names",
      "insertion_codes",
      "chain_ids",
      "hetero",
      "chain_index",
      "mapping",
      "unk_residues",
      "unplaced_residues",
      "missing_template_atoms",
      "unmatched_template_residues",
      *GAP_ATOM_LISTS,
      *GAP_BOND_ANGLE_LISTS,
    }
  )
  # Strip 0-d arrays, Python scalars, and empty sequences before tree_map(np.concatenate)
  # and the batching tree_map(lambda x: x[None, ...]), since np.concatenate raises on 0-d
  # arrays and Python scalars are not subscriptable.
  for field in dataclasses.fields(Protein):
    if field.name in handled:
      continue
    vals = [getattr(p, field.name) for p in shifted]
    has_non_concat = any(
      isinstance(v, (bool, int, float, np.generic))
      or (hasattr(v, "ndim") and v.ndim == 0)
      or (isinstance(v, (list, tuple)) and len(v) == 0)
      for v in vals
      if v is not None
    )
    if not has_non_concat:
      continue
    all_scalar = all(
      v is not None
      and (isinstance(v, (bool, int, float, np.generic)) or (hasattr(v, "ndim") and v.ndim == 0))
      for v in vals
    )
    if all_scalar and all(np.array_equal(np.asarray(v), np.asarray(vals[0])) for v in vals):
      meta[field.name] = vals[0]
    else:
      meta[field.name] = None
  # A field that only some inputs carry cannot be concatenated (tree_map sees a None leaf beside an
  # array). It is None in the result, with a warning.
  mixed_join = [
    f.name
    for f in dataclasses.fields(Protein)
    if any(getattr(p, f.name) is None for p in shifted)
    and any(getattr(p, f.name) is not None for p in shifted)
  ]
  # hetero is per-atom and has no concatenation rule here: it is None in the result.
  stripped = [
    p.replace(
      **dict.fromkeys(
        set(_string_valued_field_names(p))
        | set(string_fields)
        | set(meta)
        | {
          "hetero",
          "residue_file_rank",
          "unk_residues",
          "unplaced_residues",
          "missing_template_atoms",
          "unmatched_template_residues",
        }
        | set(mixed_join)
        | set(GAP_ATOM_LISTS)
        | set(GAP_BOND_ANGLE_LISTS),
      )
    )
    for p in shifted
  ]
  concatenated = jax.tree_util.tree_map(lambda *x: np.concatenate(x, axis=0), *stripped)
  concatenated = concatenated.replace(
    chain_index=chain_ids, mapping=structure_mapping, **dict.fromkeys(string_fields)
  )
  batched = jax.tree_util.tree_map(lambda x: x[None, ...], concatenated)

  def _concat_res_pairs(attr: str) -> tuple[tuple[int, str], ...] | None:
    vals = [getattr(p, attr) for p in proteins]
    if any(v is None for v in vals):
      return None
    out: list[tuple[int, str]] = []
    offset = 0
    for p, pairs in zip(proteins, vals, strict=True):
      out.extend((pair[0] + offset, *pair[1:]) for pair in pairs)
      offset += len(p.aatype)
    return tuple(out)

  bond_rows_known = _group_state(shifted, ATOM_INDEX_GROUPS[0]) == "known"
  angle_rows_known = _group_state(shifted, ATOM_INDEX_GROUPS[1]) == "known"
  joined = batched.replace(
    residue_names=all_names,
    insertion_codes=all_codes,
    # Residues from different inputs have no common file order: the rank is unknown.
    residue_file_rank=None,
    chain_ids=all_chain_ids,
    hetero=None,
    unk_residues=_concat_res_pairs("unk_residues"),
    unplaced_residues=_concat_res_pairs("unplaced_residues"),
    missing_template_atoms=_concat_res_pairs("missing_template_atoms"),
    unmatched_template_residues=_concat_res_pairs("unmatched_template_residues"),
    missing_charge_atoms=_concat_atom_gap_list(proteins, "missing_charge_atoms"),
    missing_nonbonded_atoms=_concat_atom_gap_list(proteins, "missing_nonbonded_atoms"),
    missing_bond_params=_join_row_list(proteins, "missing_bond_params", "bonds", bond_rows_known),
    missing_angle_params=_join_row_list(
      proteins, "missing_angle_params", "angles", angle_rows_known
    ),
    **meta,
  )
  _warn_lost_joined_fields(proteins, joined)
  return joined


def _validate_and_flatten_elements(
  elements: Sequence[Protein],
) -> list[Protein]:
  """Ensure all elements are Protein and flatten nested sequences.

  Args:
    elements (Sequence[Protein]): List of proteins to validate.

  Returns:
    list[Protein]: Validated and flattened list of Protein.

  Raises:
    ValueError: If the input list is empty or too deeply nested.

  """
  if not elements:
    msg = "Cannot collate an empty list of proteins."
    warnings.warn(msg, stacklevel=2)
    raise ValueError(msg)

  tries = 0
  while not all(isinstance(p, Protein) for p in elements):
    if any(isinstance(p, Sequence) for p in elements):
      elements = [p[0] if isinstance(p, Sequence) else p for p in elements]  # ty: ignore[invalid-assignment]
      tries += 1
    if tries > _MAX_TRIES:
      msg = "Too many nested sequences in elements; cannot collate."
      warnings.warn(msg, stacklevel=2)
      raise ValueError(msg)
  return list(elements)


def _apply_electrostatics_if_needed(
  elements: list[Protein],
  *,
  use_electrostatics: bool,
  estat_noise: Sequence[float] | float | None = None,
  estat_noise_mode: str = "direct",
) -> list[Protein]:
  """Apply electrostatic features if requested.

  Args:
    elements (list[Protein]): List of proteins.
    use_electrostatics (bool): Whether to compute and add electrostatic features.
    estat_noise: Noise level(s) for electrostatics.
    estat_noise_mode: Mode for electrostatic noise ("direct" or "thermal").

  Returns:
    list[Protein]: Updated list with electrostatic features if requested.

  """
  if not use_electrostatics:
    return elements

  # Handle noise broadcasting if needed, or just pass single value if uniform
  # For now, assuming uniform noise for the batch or handling inside feature computation
  # compute_electrostatic_features_batch doesn't take noise yet, we need to update
  # it or call node features directly.
  # Actually compute_electrostatic_features_batch calls compute_electrostatic_node_features
  # per protein. We can pass the noise value there.

  noise_val = estat_noise
  if isinstance(noise_val, Sequence):
    noise_val = noise_val[0]  # Simple handling for now

  phys_feats = []
  for p in elements:
    feat = compute_electrostatic_node_features(
      p,
      noise_scale=noise_val,  # ty: ignore[invalid-argument-type]
      noise_mode=estat_noise_mode,
    )
    phys_feats.append(np.array(feat))

  return [p.replace(physics_features=feat) for p, feat in zip(elements, phys_feats, strict=False)]


def _apply_md_parameterization(
  elements: list[Protein],
  *,
  use_md: bool,
) -> list[Protein]:
  """Parameterize proteins for MD simulation.

  Args:
      elements: List of protein tuples.
      use_md: Whether to apply MD parameterization.

  Returns:
      List of protein tuples with MD fields populated.

  """
  if not use_md:
    return elements

  if not use_md:
    return elements

  # Legacy MD parameterization via Python is removed.
  # Use Rust-based parsing (proxide.io.parsing.backend) to get parameterized input.
  msg = (
    "In-memory MD parameterization via 'use_md=True' is no longer supported. "
    "Parse with parameterize_md=True instead."
  )
  raise NotImplementedError(msg)


def _pad_protein(  # noqa: C901
  protein: Protein,
  max_len: int,
  full_coords_max_len: int | None = None,
  md_dims: dict[str, int] | None = None,
) -> Protein:
  """Pad a single Protein to max_len using explicit field-based padding.

  Args:
    protein (Protein): Protein to pad.
    max_len (int): Maximum length to pad to.
    full_coords_max_len: Maximum length for full_coordinates field.
    md_dims: Dictionary of max dimensions for MD fields.

  Returns:
    Protein: Padded protein.

  Raises:
    ValueError: If the protein length exceeds max_len (negative padding).

  """
  protein_len = protein.coordinates.shape[0]
  pad_len = max_len - protein_len

  # Validate: protein must not exceed max_len
  if pad_len < 0:
    msg = (
      f"Protein length ({protein_len}) exceeds max_len ({max_len}). "
      f"Truncate the protein before padding, or increase max_len."
    )
    raise ValueError(msg)

  # Helper for residue-level padding (dim 0 = n_residues)
  def pad_residue_array(arr: ArrayLike | None) -> np.ndarray | None:
    if arr is None:
      return None
    arr = np.asarray(arr)
    if arr.ndim == 0:
      return arr
    return np.pad(arr, ((0, pad_len),) + ((0, 0),) * (arr.ndim - 1))

  # Helper for atomic-level padding (dim 0 = n_atoms, e.g., full_coordinates)
  full_coords_len = (
    protein.full_coordinates.shape[0] if protein.full_coordinates is not None else None
  )
  if full_coords_len is not None and full_coords_max_len is not None:
    full_coords_pad_len = full_coords_max_len - full_coords_len
    if full_coords_pad_len < 0:
      msg = (
        f"full_coordinates length ({full_coords_len}) exceeds "
        f"full_coords_max_len ({full_coords_max_len})."
      )
      raise ValueError(msg)
  else:
    full_coords_pad_len = 0

  def pad_atomic_array(arr: np.ndarray | None) -> np.ndarray | None:
    if arr is None:
      return None
    arr = np.asarray(arr)
    if arr.ndim == 0 or full_coords_pad_len == 0:
      return arr
    return np.pad(arr, ((0, full_coords_pad_len),) + ((0, 0),) * (arr.ndim - 1))

  # Explicitly pad each field based on its semantic type
  # Residue-level fields (shape[0] == n_residues)
  padded_coordinates = pad_residue_array(protein.coordinates)
  padded_aatype = pad_residue_array(protein.aatype)
  padded_mask = pad_residue_array(protein.mask)
  padded_one_hot = pad_residue_array(protein.one_hot_sequence)
  padded_atom_mask = pad_residue_array(protein.atom_mask)
  padded_residue_index = pad_residue_array(protein.residue_index)
  # A padded slot has no file rank: -1 marks it, and the mask already marks it as padding.
  padded_residue_file_rank = (
    None
    if protein.residue_file_rank is None
    else np.pad(np.asarray(protein.residue_file_rank), (0, pad_len), constant_values=-1)
  )
  padded_chain_index = pad_residue_array(protein.chain_index)
  padded_dihedrals = pad_residue_array(protein.dihedrals)
  padded_mapping = pad_residue_array(protein.mapping)
  padded_physics_features = pad_residue_array(protein.physics_features)
  padded_rbf_features = pad_residue_array(protein.rbf_features)
  padded_vdw_features = pad_residue_array(protein.vdw_features)
  padded_electrostatic_features = pad_residue_array(protein.electrostatic_features)
  padded_neighbor_indices = pad_residue_array(protein.neighbor_indices)
  padded_backbone_indices = pad_residue_array(protein.backbone_indices)
  # B-factor and occupancy follow the coordinates' layout (residue-leading for
  # Atom37/Atom14, atom-leading for Full), so they take the same padding helper.
  padded_b_factors = pad_residue_array(protein.b_factors)
  padded_occupancies = pad_residue_array(protein.occupancies)
  # Per-residue names pad with empty names, one per padded residue.
  padded_residue_names = (
    None
    if protein.residue_names is None
    else [str(r) for r in protein.residue_names] + [""] * pad_len
  )
  # Per-residue icodes pad with blanks. Per-atom (Full) icodes and hetero are not padded
  # here, so they drop to None with a warning (hetero is per-atom in any layout).
  padded_insertion_codes = None
  if _is_per_atom_layout(protein):
    _warn_dropped_icode_fields(_full_icode_fields_to_drop(protein), "pad_and_collate_proteins")
  else:
    if protein.insertion_codes is not None:
      padded_insertion_codes = [str(c) for c in protein.insertion_codes] + [" "] * pad_len
    if protein.hetero is not None:
      _warn_dropped_icode_fields(["hetero"], "pad_and_collate_proteins")

  # Atomic-level fields (shape[0] == n_atoms, for full atomic representation)
  padded_full_coordinates = pad_atomic_array(protein.full_coordinates)
  padded_full_atom_mask = pad_atomic_array(protein.full_atom_mask)
  padded_charges = pad_atomic_array(protein.charges)
  padded_radii = pad_atomic_array(protein.radii)
  padded_sigmas = pad_atomic_array(protein.sigmas)
  padded_epsilons = pad_atomic_array(protein.epsilons)

  # Create the base padded protein
  padded_protein = protein.replace(
    # Padding changes the atom count, so the per-atom residue rows are not carried: None.
    atom_residue_rows=None,
    coordinates=padded_coordinates,
    b_factors=padded_b_factors,
    occupancies=padded_occupancies,
    residue_names=padded_residue_names,
    insertion_codes=padded_insertion_codes,
    hetero=None,
    aatype=padded_aatype,
    mask=padded_mask,
    one_hot_sequence=padded_one_hot,
    atom_mask=padded_atom_mask,
    residue_index=padded_residue_index,
    residue_file_rank=padded_residue_file_rank,
    chain_index=padded_chain_index,
    dihedrals=padded_dihedrals,
    mapping=padded_mapping,
    physics_features=padded_physics_features,
    rbf_features=padded_rbf_features,
    vdw_features=padded_vdw_features,
    electrostatic_features=padded_electrostatic_features,
    neighbor_indices=padded_neighbor_indices,
    backbone_indices=padded_backbone_indices,
    full_coordinates=padded_full_coordinates,
    full_atom_mask=padded_full_atom_mask,
    charges=padded_charges,
    radii=padded_radii,
    sigmas=padded_sigmas,
    epsilons=padded_epsilons,
  )

  # MD-specific fields with their own dimensions
  if md_dims:

    def pad_md_array(arr: np.ndarray | None, pad_amt: int) -> np.ndarray | None:
      if arr is None or pad_amt <= 0:
        return arr
      arr = np.asarray(arr)
      pads = [(0, pad_amt)] + [(0, 0)] * (arr.ndim - 1)
      return np.pad(arr, pads)

    # Bonds
    if padded_protein.bonds is not None:
      bonds_pad = md_dims.get("max_bonds", 0) - padded_protein.bonds.shape[0]
      if bonds_pad > 0:
        p_bonds = pad_md_array(padded_protein.bonds, bonds_pad)
        p_params = pad_md_array(padded_protein.bond_params, bonds_pad)
        padded_protein = padded_protein.replace(bonds=p_bonds, bond_params=p_params)

    # Angles
    if padded_protein.angles is not None:
      angles_pad = md_dims.get("max_angles", 0) - padded_protein.angles.shape[0]
      if angles_pad > 0:
        p_angles = pad_md_array(padded_protein.angles, angles_pad)
        p_params = pad_md_array(padded_protein.angle_params, angles_pad)
        padded_protein = padded_protein.replace(angles=p_angles, angle_params=p_params)

    # Exclusion mask (N_atoms, N_atoms) - special 2D padding
    if padded_protein.exclusion_mask is not None:
      curr = padded_protein.exclusion_mask.shape[0]
      target = md_dims.get("max_atoms", curr)
      amt = target - curr
      if amt > 0:
        mask = np.pad(
          padded_protein.exclusion_mask,
          ((0, amt), (0, amt)),
          constant_values=False,
        )
        padded_protein = padded_protein.replace(exclusion_mask=mask)

  return padded_protein


def _stack_padded_proteins(
  padded_proteins: list[Protein],
) -> Protein:
  """Stack a list of padded Proteins into a batch.

  Args:
    padded_proteins (list[Protein]): List of padded proteins.

  Returns:
    Protein: Batched protein. ``chain_ids`` becomes ``list[list[str] | None]``, one entry
    per batch row, in the same order as ``padded_proteins`` -- see the note below for why
    this is assembled separately rather than through the generic ``stack_fn`` below.

  """

  def stack_fn(*arrays: np.ndarray | None) -> np.ndarray | None:
    """Stack arrays, handling None values and scalars."""
    non_none = [a for a in arrays if a is not None]
    if not non_none:
      return None
    first = non_none[0]
    if not hasattr(first, "shape") or first.ndim == 0:
      return first
    if not all(hasattr(a, "shape") and a.shape == first.shape for a in non_none):
      return None
    return np.stack(non_none, axis=0)

  # chain_ids is a variable-length, per-structure list[str] -- genuinely ragged data with no
  # natural "stack" operation, not a fixed-shape array. `list` is a JAX pytree CONTAINER by
  # default, so `jax.tree_util.tree_map(stack_fn, *padded_proteins)` does not call `stack_fn`
  # once per protein with each one's whole `chain_ids` list -- it recurses INTO each list and
  # calls `stack_fn` once per matched POSITION, on the individual chain-letter STRINGS at that
  # position across every protein being combined. Strings have no `.shape`, so `stack_fn`'s
  # fallback (`return first`) fires and silently keeps only the FIRST protein's letter at every
  # position -- e.g. batching a 2-chain {A,B} structure with a 2-chain {C,D} structure yields
  # chain_ids == ['A', 'B'] for BOTH rows, discarding the second structure's real chain
  # identity with no error. When chain COUNTS differ across proteins, `tree_map` instead raises
  # a pytree-structure-mismatch `ValueError` before any stacking happens -- a crash, not a
  # silent wrong answer, but still blocks batching structures with different chain counts.
  # Assemble chain_ids separately, outside `tree_map`, so each row keeps its own true value.
  # Copy (not alias) each row's list: Protein is frozen=True, but that only blocks attribute
  # rebinding, not mutation of a contained mutable list -- aliasing the original objects here
  # would let an in-place mutation of one protein's chain_ids silently corrupt the batched
  # result (or vice versa) through a class that otherwise presents itself as immutable.
  chain_ids_per_row = [
    list(p.chain_ids) if p.chain_ids is not None else None for p in padded_proteins
  ]
  # residue_names (per-residue strings) is ragged-by-row like chain_ids and must not reach
  # tree_map either, which would keep only the first row's name at every position.
  residue_names_per_row = [
    [str(r) for r in p.residue_names] if p.residue_names is not None else None
    for p in padded_proteins
  ]
  # insertion_codes: one list per row, like residue_names. A batch where only some rows have
  # them drops them with a warning, as b_factors does below. hetero is per-atom and cannot be
  # kept per row, so it drops to None with a warning.
  codes_present = [p.insertion_codes is not None for p in padded_proteins]
  codes_mixed = any(codes_present) and not all(codes_present)
  if codes_mixed:
    warnings.warn(
      "_stack_padded_proteins: insertion_codes is missing on "
      f"{codes_present.count(False)} of {len(padded_proteins)} proteins; "
      "insertion_codes is None in the batch",
      UserWarning,
      stacklevel=2,
    )
    insertion_codes_per_row = None
  elif all(codes_present) and padded_proteins:
    insertion_codes_per_row = [list(p.insertion_codes or ()) for p in padded_proteins]
  else:
    insertion_codes_per_row = None
  if any(p.hetero is not None for p in padded_proteins):
    _warn_dropped_icode_fields(["hetero"], "_stack_padded_proteins")
  proteins_without_chain_ids = [
    p.replace(
      chain_ids=None,
      residue_names=None,
      insertion_codes=None,
      hetero=None,
      unk_residues=None,
      unplaced_residues=None,
      missing_template_atoms=None,
      unmatched_template_residues=None,
      missing_charge_atoms=None,
      missing_nonbonded_atoms=None,
      missing_bond_params=None,
      missing_angle_params=None,
      unread_force_field_elements=None,
    )
    for p in padded_proteins
  ]
  # B-factor and occupancy need a source in every row. A batch where only some rows
  # carry a field (e.g. FoldComp or array_record rows beside parsed ones) warns once
  # and stacks with that field None, rather than refusing the batch (debt #2367).
  dropped = [
    name
    for name in ("b_factors", "occupancies")
    if any(getattr(p, name) is not None for p in padded_proteins)
    and not all(getattr(p, name) is not None for p in padded_proteins)
  ]
  if dropped:
    details = "; ".join(
      f"{name} is missing on "
      f"{sum(getattr(p, name) is None for p in padded_proteins)} of "
      f"{len(padded_proteins)} proteins"
      for name in dropped
    )
    warnings.warn(
      f"_stack_padded_proteins: {details}; those fields are None in the batch",
      UserWarning,
      stacklevel=2,
    )
    proteins_without_chain_ids = [
      p.replace(**{name: None for name in dropped}) for p in proteins_without_chain_ids
    ]
  mixed_fields = [
    f.name
    for f in dataclasses.fields(Protein)
    if f.name not in dropped
    and any(getattr(p, f.name) is not None for p in proteins_without_chain_ids)
    and not all(getattr(p, f.name) is not None for p in proteins_without_chain_ids)
  ]
  if mixed_fields:
    warnings.warn(
      "_stack_padded_proteins: "
      + "; ".join(
        f"{name} is missing on "
        f"{sum(getattr(p, name) is None for p in proteins_without_chain_ids)} of "
        f"{len(padded_proteins)} proteins"
        for name in mixed_fields
      )
      + "; those fields are None in the batch",
      UserWarning,
      stacklevel=2,
    )
    proteins_without_chain_ids = [
      p.replace(**{name: None for name in mixed_fields}) for p in proteins_without_chain_ids
    ]
  batched = jax.tree_util.tree_map(stack_fn, *proteins_without_chain_ids)
  # A genuine shape mismatch (every row carries the field, the stack cannot form) is an error.
  for name in ("b_factors", "occupancies"):
    if name in dropped or not padded_proteins:
      continue
    if getattr(padded_proteins[0], name) is not None and getattr(batched, name) is None:
      msg = f"_stack_padded_proteins: {name} could not be stacked (per-row shapes differ)"
      raise ValueError(msg)
  return batched.replace(
    chain_ids=chain_ids_per_row,
    residue_names=residue_names_per_row,
    insertion_codes=insertion_codes_per_row,
    unread_force_field_elements=_agreed_unread_force_field_elements(padded_proteins),
  )


def pad_and_collate_proteins(
  elements: Sequence[Protein],
  *,
  use_electrostatics: bool = False,
  use_vdw: bool = False,  # noqa: ARG001
  estat_noise: Sequence[float] | float | None = None,
  estat_noise_mode: str = "direct",
  vdw_noise: Sequence[float] | float | None = None,  # noqa: ARG001
  vdw_noise_mode: str = "direct",  # noqa: ARG001
  backbone_noise_mode: str = "direct",
  max_length: int | None = None,
  output_format: str = "protein",
) -> Protein | MPNNBatch:
  """Batch and pad a list of Proteins.

  Take a list of individual `Protein`s and batch them together,
  padding them to a fixed length. Output format is configurable.

  Args:
    elements: List of proteins to collate.
    use_electrostatics: Whether to compute and add electrostatic features.
    use_vdw: Placeholder for van der Waals features (not implemented).
    estat_noise: Noise level(s) for electrostatics.
    estat_noise_mode: Mode for electrostatic noise.
    vdw_noise: Noise level(s) for vdW.
    vdw_noise_mode: Mode for vdW noise.
    backbone_noise_mode: Mode for backbone noise (e.g. "direct", "md").
    max_length: Fixed length to pad all proteins to. If None, pads to
      the maximum length in the batch.
    output_format: Output format key (e.g., "protein", "mpnn").
      Use "protein" for Protein batch (default).
      Use "mpnn" for MPNNBatch with precomputed RBF features.

  Returns:
    Batched and padded data in the specified format.

  Raises:
    ValueError: If the input list is empty.

  Example:
    >>> ensemble = pad_and_collate_proteins([protein1, protein2],
    use_electrostatics=True, max_length=512)

  """
  elements = _validate_and_flatten_elements(elements)
  elements = _apply_electrostatics_if_needed(
    elements,
    use_electrostatics=use_electrostatics,
    estat_noise=estat_noise,
    estat_noise_mode=estat_noise_mode,
  )

  # Apply MD parameterization if needed
  # We infer use_md from backbone_noise_mode?
  # Or we should add use_md arg?
  # The user didn't ask to add use_md arg to RunSpecification, but backbone_noise_mode.
  # But pad_and_collate doesn't take RunSpecification.
  # It takes args.
  # Let's assume if backbone_noise_mode (which is not passed here?)
  # Wait, pad_and_collate signature doesn't have backbone_noise_mode.
  # I should add it or use kwargs?
  # The signature in the file is:
  # def pad_and_collate_proteins(..., vdw_noise_mode: str = "direct", ...)
  # It doesn't have backbone_noise_mode.
  # I should add it.

  # But I can't change signature easily if it's used elsewhere.
  # However, I can add it as optional kwarg.
  # Or use `vdw_noise_mode`? No.

  # Let's add `backbone_noise_mode` to arguments.

  elements = _apply_md_parameterization(
    elements,
    use_md=(backbone_noise_mode == "md"),
  )

  proteins = list(elements)
  for p in proteins:
    if getattr(p, "n_models", 1) > 1:
      msg = f"pad_and_collate_proteins: Protein stacks {p.n_models} models; select one first"
      raise ValueError(msg)

  # Use fixed max_length if provided, otherwise use max in batch
  pad_len = max_length if max_length is not None else max(p.coordinates.shape[0] for p in proteins)

  # Calculate MD dims
  md_dims = {}
  if backbone_noise_mode == "md":
    max_bonds = 0
    max_angles = 0
    max_atoms = 0
    for p in proteins:
      if p.bonds is not None:
        max_bonds = max(max_bonds, p.bonds.shape[0])
      if p.angles is not None:
        max_angles = max(max_angles, p.angles.shape[0])
      if p.charges is not None:
        max_atoms = max(max_atoms, p.charges.shape[0])
    md_dims = {"max_bonds": max_bonds, "max_angles": max_angles, "max_atoms": max_atoms}

  # Calculate max full_coords length
  full_coords_max_len = 0
  atoms_per_res_ratios = set()

  # First pass to gather stats
  for p in proteins:
    if p.full_coordinates is not None:
      f_len = p.full_coordinates.shape[0]
      p_len = p.coordinates.shape[0]
      full_coords_max_len = max(full_coords_max_len, f_len)
      if p_len > 0 and f_len % p_len == 0:
        atoms_per_res_ratios.add(f_len // p_len)
      else:
        atoms_per_res_ratios.add(-1)  # Indicator for non-uniform/non-divisible

  # Determine target length
  # If we have a single consistent ratio (e.g. 37 for all proteins), we use it to extrapolate
  # based on pad_len (which is the target residue count).
  # This ensures JAX static shapes consistency (e.g. 512 * 37).
  if len(atoms_per_res_ratios) == 1:
    ratio = list(atoms_per_res_ratios)[0]
    if ratio > 0:
      full_coords_max_len = max(full_coords_max_len, pad_len * ratio)

  # For purely heterogeneous batches or fixed MD, full_coords_max_len is just the max seen in batch.

  # Dispatch based on output_format
  if output_format == "mpnn":
    # Use registered MPNN padding if available
    mpnn_pad_fn = get_padding_fn("mpnn")
    if mpnn_pad_fn is not None:
      return mpnn_pad_fn(proteins, pad_len, full_coords_max_len, md_dims)
    # Fallback: convert to MPNNBatch from padded Proteins
    padded_proteins = [_pad_protein(p, pad_len, full_coords_max_len, md_dims) for p in proteins]
    stacked = _stack_padded_proteins(padded_proteins)
    return _protein_batch_to_mpnn_batch(stacked)

  # Default: return Protein batch
  padded_proteins = [_pad_protein(p, pad_len, full_coords_max_len, md_dims) for p in proteins]
  return _stack_padded_proteins(padded_proteins)


def _protein_batch_to_mpnn_batch(batch: Protein) -> MPNNBatch:
  """Convert a batched Protein to MPNNBatch.

  Takes the relevant fields from the Protein batch and creates an MPNNBatch.
  RBF features must already be present in the Protein.
  """
  import jax.numpy as jnp

  mask = jnp.asarray(batch.mask)
  batch_size, n_res = mask.shape

  rbf = batch.rbf_features
  if rbf is not None:
    rbf = jnp.asarray(rbf)
  else:
    rbf = jnp.zeros((batch_size, n_res, 30, 400))

  neighbor_indices = batch.neighbor_indices
  if neighbor_indices is not None:
    neighbor_indices = jnp.asarray(neighbor_indices)
  else:
    neighbor_indices = jnp.zeros((batch_size, n_res, 30), dtype=jnp.int32)

  phys = batch.physics_features
  if phys is not None:
    phys = jnp.asarray(phys)

  return MPNNBatch(
    aatype=jnp.asarray(batch.aatype),
    residue_index=jnp.asarray(batch.residue_index),
    chain_index=jnp.asarray(batch.chain_index),
    mask=mask,
    rbf_features=rbf,
    neighbor_indices=neighbor_indices,
    physics_features=phys,
  )


@register_padding("protein")
def _pad_to_protein(
  proteins: list[Protein],
  pad_len: int,
  full_coords_max_len: int | None,
  md_dims: dict[str, int] | None,
) -> Protein:
  """Default Protein padding - registered for consistency."""
  padded = [_pad_protein(p, pad_len, full_coords_max_len, md_dims) for p in proteins]
  return _stack_padded_proteins(padded)
