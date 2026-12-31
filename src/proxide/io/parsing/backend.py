"""Python wrapper for Rust parsing extension.

This module provides a high-level interface to the _proxider Rust extension,
handling data conversion and maintaining API compatibility with existing parsers.
"""

import os
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any, cast

import jax.numpy as jnp
import numpy as np
from jaxtyping import ArrayLike

from proxide import _proxider
from proxide._proxider import OutputSpec  # ty: ignore[unresolved-import]
from proxide.core.atomic_system import (
  AtomicConstants,
  AtomicState,
  AtomicSystem,
  MolecularTopology,
)
from proxide.core.containers import Protein
from proxide.io.parsing._add_hydrogens import refuse_add_hydrogens, refuses_add_hydrogens
from proxide.io.parsing.registry import ParsingError, register_parser

FLAT_COORD_NDIM = 2
ATOM37_DIM = 3


def _convert_rust_dict_to_system(data: dict) -> AtomicSystem:
  """Convert rust dict to AtomicSystem (flat)."""
  # Similar to Protein.from_rust_dict but creating flat AtomicSystem

  coords = data["coordinates"]
  if coords.ndim == ATOM37_DIM:
    coords = coords.reshape(-1, 3)

  mask = data["atom_mask"]
  if mask.ndim > 1:
    mask = mask.flatten()

  atom_names = data.get("atom_names")

  return AtomicSystem(
    topology=MolecularTopology(
      elements=data.get("elements"),
      atom_names=atom_names,
      molecule_type=jnp.array(data["molecule_type"])
      if data.get("molecule_type") is not None
      else None,
      residue_index=jnp.array(data["residue_index"])
      if data.get("residue_index") is not None
      else None,
      chain_index=jnp.array(data["chain_index"]) if data.get("chain_index") is not None else None,
      bonds=jnp.array(data["bonds"]) if data.get("bonds") is not None else None,
    ),
    state=AtomicState(
      coordinates=jnp.array(coords),
      box_vectors=jnp.array(data["box_vectors"]) if data.get("box_vectors") is not None else None,
    ),
    constants=AtomicConstants(
      charges=jnp.array(data["charges"]) if data.get("charges") is not None else None,
      radii=jnp.array(data["radii"]) if data.get("radii") is not None else None,
      sigmas=jnp.array(data["sigmas"]) if data.get("sigmas") is not None else None,
      epsilons=jnp.array(data["epsilons"]) if data.get("epsilons") is not None else None,
      masses=jnp.array(data["masses"]) if data.get("masses") is not None else None,
    )
    if any(k in data for k in ["charges", "radii", "sigmas", "epsilons", "masses"])
    else None,
    atom_mask=jnp.array(mask),
  )


def _slice_seq(seq: Sequence[Any] | None, mask: np.ndarray) -> list[Any] | None:
  """Filter a sequence by a boolean mask, passing None through."""
  if seq is None:
    return None
  return [item for item, keep in zip(seq, mask, strict=True) if keep]


def _slice_if_len(arr: Any | None, mask: np.ndarray, expected_len: int) -> Any | None:
  """Slice an array along axis 0 when its leading length matches ``expected_len``."""
  if arr is None:
    return None
  if hasattr(arr, "shape") and arr.shape[0] == expected_len:
    return arr[mask]
  return arr


def _remap_atom_indices(
  indices: Sequence[int] | None,
  atom_mask: np.ndarray,
) -> tuple[int, ...] | None:
  """Re-index a list of atom indices under an atom mask; indices of dropped atoms are removed.

  None stays None (unknown). An empty result means that none of the kept atoms is listed.
  """
  if indices is None:
    return None
  old_to_new = {int(old): new for new, old in enumerate(np.flatnonzero(atom_mask))}
  return tuple(old_to_new[int(i)] for i in indices if int(i) in old_to_new)


def _remap_residue_pairs(
  pairs: tuple[tuple, ...] | None, res_mask: np.ndarray | None
) -> tuple[tuple, ...] | None:
  """Filter and re-index residue diagnostic tuples under ``res_mask``.

  The first element of each tuple is the residue index; the rest (a residue name, and for
  ``unmatched_template_residues`` a reason) are carried unchanged.
  """
  if pairs is None or res_mask is None:
    return pairs
  old_to_new = {int(old): new for new, old in enumerate(np.flatnonzero(res_mask))}
  return tuple((old_to_new[pair[0]], *pair[1:]) for pair in pairs if pair[0] in old_to_new)


def _filter_protein_by_chains(obj: Protein, chain_id: str | list[str]) -> Protein:  # noqa: C901, PLR0912, PLR0915
  """Filter a Protein (Atom37/Atom14 or Full) to the requested chain ID(s)."""
  target_chains = {chain_id} if isinstance(chain_id, str) else set(chain_id)
  is_full = (
    obj.format == "Full"
    or obj.atom_names is not None
    or getattr(obj.coordinates, "ndim", 0) == FLAT_COORD_NDIM
  )

  # A chain filter that cannot be applied used to fall through and
  # return the WHOLE structure, indistinguishable from a successful
  # filter (ledger B3). Every way it can fail is now an error.
  chain_ids_vocab = getattr(obj, "chain_ids", None)
  atom_chain_ids = getattr(obj, "atom_chain_ids", None)
  if chain_ids_vocab is not None:
    unique_ids = list(cast(Sequence[str], chain_ids_vocab))
    has_chain_vocab = True
  elif is_full and atom_chain_ids is not None:
    unique_ids = sorted({str(c) for c in atom_chain_ids})
    has_chain_vocab = False
  else:
    msg = f"chain_id={chain_id!r} requested, but the parsed structure has no chain ids"
    raise ValueError(msg)

  missing = sorted(target_chains - set(unique_ids))
  if missing:
    msg = f"chain(s) {missing} not in structure (chains: {unique_ids})"
    raise ValueError(msg)

  if obj.n_models > 1:
    # The per-residue mask below cannot index a model stack's
    # leading model axis (it raised an opaque IndexError).
    msg = (
      f"chain_id={chain_id!r} with a {obj.n_models}-model structure is not "
      "supported; select a model with OutputSpec(models=[k]) first"
    )
    raise ValueError(msg)

  c_idx = np.asarray(obj.chain_index)
  allowed_indices = {i for i, cid in enumerate(unique_ids) if cid in target_chains}
  kept_old = sorted(allowed_indices)
  new_chain_ids = [unique_ids[i] for i in kept_old]
  old_to_new = {old: new for new, old in enumerate(kept_old)}

  if has_chain_vocab or (c_idx.size > 0 and len(c_idx) == len(obj.aatype)):
    res_mask = np.isin(c_idx, list(allowed_indices))
    if has_chain_vocab and not is_full and res_mask.sum() == 0:
      msg = f"chain(s) {sorted(target_chains)} have no residues in this structure"
      raise ValueError(msg)
    new_aatype = obj.aatype[res_mask]
    new_res_idx = obj.residue_index[res_mask] if obj.residue_index is not None else None
    new_chain_idx = np.array(
      [old_to_new[int(i)] for i in c_idx[res_mask]],
      dtype=c_idx.dtype,
    )
    new_mask = obj.mask[res_mask] if obj.mask is not None else None
    new_seq = obj.one_hot_sequence[res_mask] if obj.one_hot_sequence is not None else None
    new_residue_names = _slice_seq(obj.residue_names, res_mask)
    new_dihedrals = _slice_if_len(obj.dihedrals, res_mask, len(res_mask))
    new_residue_file_rank = _slice_if_len(obj.residue_file_rank, res_mask, len(res_mask))
  else:
    # Fallback when a synthetic Full Protein provides atom_chain_ids
    # with empty or unaligned chain_index.
    res_mask = None
    new_aatype = obj.aatype
    new_res_idx = obj.residue_index
    new_chain_idx = obj.chain_index
    new_mask = obj.mask
    new_seq = obj.one_hot_sequence
    new_residue_names = obj.residue_names
    new_dihedrals = obj.dihedrals
    new_residue_file_rank = obj.residue_file_rank

  if is_full:
    n_atoms = obj.coordinates.shape[0]
    if obj.atom_chain_ids is not None:
      atom_chain_mask = np.array([cid in target_chains for cid in obj.atom_chain_ids], dtype=bool)
    elif res_mask is not None and len(res_mask) == n_atoms:
      atom_chain_mask = res_mask
    else:
      msg = "CoordFormat.Full chain filtering requires per-atom chain IDs (atom_chain_ids)"
      raise ValueError(msg)

    if atom_chain_mask.sum() == 0:
      msg = f"chain(s) {sorted(target_chains)} have no atoms in this structure"
      raise ValueError(msg)

    new_coords = obj.coordinates[atom_chain_mask]
    raw_full = obj.full_coordinates if obj.full_coordinates is not None else obj.coordinates
    new_full_coords = raw_full[atom_chain_mask]
    new_atom_mask = obj.atom_mask[atom_chain_mask] if obj.atom_mask is not None else None
    new_b_factors = obj.b_factors[atom_chain_mask] if obj.b_factors is not None else None
    new_occupancies = obj.occupancies[atom_chain_mask] if obj.occupancies is not None else None
    new_atom_names = _slice_seq(obj.atom_names, atom_chain_mask)
    new_elements = _slice_seq(obj.elements, atom_chain_mask)
    new_res_names = _slice_seq(obj.res_names, atom_chain_mask)
    new_atom_chain_ids = _slice_seq(obj.atom_chain_ids, atom_chain_mask)
    new_atom_res_index = _slice_if_len(obj.atom_res_index, atom_chain_mask, n_atoms)
    # Residue rows name rows of the residue arrays, which were just filtered by res_mask. Renumber
    # them to the kept rows; -1 (no residue row) stays -1. Without res_mask the rows are unknown.
    new_atom_residue_rows = None
    if obj.atom_residue_rows is not None and res_mask is not None:
      old_rows = np.asarray(obj.atom_residue_rows)[atom_chain_mask].astype(np.int64)
      old_to_new_res = np.full(len(res_mask), -1, dtype=np.int64)
      old_to_new_res[res_mask] = np.arange(int(res_mask.sum()))
      if len(res_mask) == 0:
        new_atom_residue_rows = np.full(len(old_rows), -1, dtype=np.int32)
      else:
        new_atom_residue_rows = np.where(
          old_rows >= 0, old_to_new_res[np.maximum(old_rows, 0)], -1
        ).astype(np.int32)
    new_insertion_codes = _slice_seq(obj.insertion_codes, atom_chain_mask)
    new_hetero = np.asarray(obj.hetero)[atom_chain_mask] if obj.hetero is not None else None
    new_charges = _slice_if_len(obj.charges, atom_chain_mask, n_atoms)
    new_radii = _slice_if_len(obj.radii, atom_chain_mask, n_atoms)
    new_sigmas = _slice_if_len(obj.sigmas, atom_chain_mask, n_atoms)
    new_epsilons = _slice_if_len(obj.epsilons, atom_chain_mask, n_atoms)
    new_masses = _slice_if_len(obj.masses, atom_chain_mask, n_atoms)
    new_gbsa_scales = _slice_if_len(obj.gbsa_scales, atom_chain_mask, n_atoms)
    new_scaled_radii = _slice_if_len(obj.scaled_radii, atom_chain_mask, n_atoms)
    new_atom_types = (
      _slice_seq(obj.atom_types, atom_chain_mask)
      if obj.atom_types is not None and len(obj.atom_types) == n_atoms
      else obj.atom_types
    )
    if obj.molecule_type is not None and getattr(obj.molecule_type, "shape", (0,))[0] == n_atoms:
      new_molecule_type = obj.molecule_type[atom_chain_mask]
    elif res_mask is not None:
      new_molecule_type = _slice_if_len(obj.molecule_type, res_mask, len(res_mask))
    else:
      new_molecule_type = obj.molecule_type
    if obj.unparameterized_atoms is not None:
      old_to_new_atom = {int(old): new for new, old in enumerate(np.flatnonzero(atom_chain_mask))}
      remapped = [
        old_to_new_atom[int(i)]
        for i in np.asarray(obj.unparameterized_atoms)
        if int(i) in old_to_new_atom
      ]
      new_unparameterized_atoms = np.asarray(
        remapped, dtype=np.asarray(obj.unparameterized_atoms).dtype
      )
    else:
      new_unparameterized_atoms = None
    new_missing_charge_atoms = _remap_atom_indices(
      getattr(obj, "missing_charge_atoms", None), atom_chain_mask
    )
    new_missing_nonbonded_atoms = _remap_atom_indices(
      getattr(obj, "missing_nonbonded_atoms", None), atom_chain_mask
    )
    new_missing_gbsa_atoms = _remap_atom_indices(
      getattr(obj, "missing_gbsa_atoms", None), atom_chain_mask
    )
  else:
    assert res_mask is not None
    new_coords = obj.coordinates[res_mask]
    if new_coords.ndim == ATOM37_DIM:
      new_full_coords = new_coords.reshape(-1, 3)
      if obj.atom_mask is not None and obj.atom_mask.ndim == 2:
        new_atom_mask = obj.atom_mask[res_mask]
      elif obj.atom_mask is not None and obj.atom_mask.shape[0] == obj.coordinates.shape[0] * 37:
        expanded_mask = np.repeat(res_mask, 37)
        new_atom_mask = obj.atom_mask[expanded_mask]
      else:
        new_atom_mask = None
    else:
      raw_full = obj.full_coordinates if obj.full_coordinates is not None else obj.coordinates
      new_full_coords = raw_full[res_mask]
      new_atom_mask = obj.atom_mask[res_mask] if obj.atom_mask is not None else None

    new_b_factors = obj.b_factors[res_mask] if obj.b_factors is not None else None
    new_occupancies = obj.occupancies[res_mask] if obj.occupancies is not None else None
    new_insertion_codes = _slice_seq(obj.insertion_codes, res_mask)
    new_hetero = None
    new_atom_names = None
    new_elements = None
    new_res_names = None
    new_atom_chain_ids = None
    new_atom_res_index = None
    new_atom_residue_rows = None
    new_charges = None
    new_radii = None
    new_sigmas = None
    new_epsilons = None
    new_masses = None
    new_gbsa_scales = None
    new_scaled_radii = None
    new_atom_types = None
    new_molecule_type = _slice_if_len(obj.molecule_type, res_mask, len(res_mask))
    new_unparameterized_atoms = None
    new_missing_charge_atoms = None
    new_missing_nonbonded_atoms = None
    new_missing_gbsa_atoms = None

  return Protein(
    coordinates=new_coords,
    atom_residue_rows=new_atom_residue_rows,
    aatype=new_aatype,
    one_hot_sequence=new_seq,
    mask=new_mask,
    residue_index=new_res_idx,
    residue_file_rank=new_residue_file_rank,
    chain_index=new_chain_idx,
    atom_mask=new_atom_mask,
    full_coordinates=new_full_coords,
    b_factors=new_b_factors,
    occupancies=new_occupancies,
    insertion_codes=new_insertion_codes,
    hetero=new_hetero,
    atom_names=new_atom_names,
    elements=new_elements,
    res_names=new_res_names,
    residue_names=new_residue_names,
    atom_chain_ids=new_atom_chain_ids,
    atom_res_index=new_atom_res_index,
    dihedrals=new_dihedrals,
    charges=new_charges,
    radii=new_radii,
    sigmas=new_sigmas,
    epsilons=new_epsilons,
    masses=new_masses,
    gbsa_scales=new_gbsa_scales,
    scaled_radii=new_scaled_radii,
    atom_types=new_atom_types,
    molecule_type=new_molecule_type,
    unparameterized_atoms=new_unparameterized_atoms,
    full_atom_mask=(
      new_atom_mask.flatten()
      if (new_atom_mask is not None and new_atom_mask.ndim > 1)
      else new_atom_mask
    ),
    chain_ids=new_chain_ids,
    format=obj.format,
    source=obj.source,
    numbering=obj.numbering,
    unread_force_field_elements=obj.unread_force_field_elements,
    coulomb14scale=getattr(obj, "coulomb14scale", None),
    lj14scale=getattr(obj, "lj14scale", None),
    unk_residues=_remap_residue_pairs(getattr(obj, "unk_residues", None), res_mask),
    unplaced_residues=_remap_residue_pairs(getattr(obj, "unplaced_residues", None), res_mask),
    missing_template_atoms=_remap_residue_pairs(
      getattr(obj, "missing_template_atoms", None), res_mask
    ),
    unmatched_template_residues=_remap_residue_pairs(
      getattr(obj, "unmatched_template_residues", None), res_mask
    ),
    missing_charge_atoms=new_missing_charge_atoms,
    missing_nonbonded_atoms=new_missing_nonbonded_atoms,
    missing_gbsa_atoms=new_missing_gbsa_atoms,
    # The bond and angle lists index `bonds` and `angles`, which this filter does not keep.
    # None means unknown, so an empty list is never written here.
    missing_bond_params=None,
    missing_angle_params=None,
  )


@register_parser(["pdb", "cif", "mmcif", "rust"])
@refuses_add_hydrogens
def load_rust(
  file_path: str | Path | IO[str],
  chain_id: str | list[str] | None = None,
  *,
  extract_dihedrals: bool = False,
  populate_physics: bool = False,
  force_field_name: str | None = None,
  add_hydrogens: bool = False,
  infer_bonds: bool = False,
  return_type: str = "Protein",
  output_format_target: str | None = None,
  numbering: str = "auth",
  modified_residue_typing: str = "parent_residue",
  coord_format: Any = None,
  **kwargs: Any,
) -> Any:
  """Load a protein structure using the Rust extension.

  ``add_hydrogens=True`` is refused with ``ValueError``: the Rust hydrogen placement is
  wrong and switched off. Add hydrogens with OpenMM's ``Modeller.addHydrogens`` first.

  This function serves as the primary entry point for the global `load_structure` dispatch,
  routing file loading to the appropriate Rust parser.

  Process:
      1.  **Preparation**: Resolve file path (handling file-like objects if needed).
      2.  **Configuration**: Build `OutputSpec` from arguments (hydrogens, MD params).
      3.  **Parsing**: call `_proxider.parse_structure` (Rust).
      4.  **Conversion**: Convert Rust output dict to `Protein` dataclass.
      5.  **Filtering**: Apply chain filtering if `chain_id` is specified.

  Args:
      file_path: Path to the structure file or file-like object.
      chain_id: Filter results to specific chain ID(s).
      extract_dihedrals: Whether to compute backbone dihedrals (default: False).
      populate_physics: Whether to parameterize for MD (requires `force_field_name`).
      force_field_name: Path to a force field XML file, e.g.
        ``str(resolve_force_field_path("protein.ff14SB.xml"))``. A bare file name is not
        looked up in the shipped assets.
      add_hydrogens: Must be False. ``True`` raises ``ValueError`` (the Rust placement is
        wrong and switched off); default False.
      infer_bonds: Whether to infer bond connectivity (default: False).
      return_type: target class ("Protein" or "AtomicSystem").
      output_format_target: Target format hint ("mpnn" or "general").
      numbering: mmCIF chain/residue numbering, ``"auth"`` (default) or ``"label"``.
          Ignored for PDB input.
      modified_residue_typing: ``"parent_residue"`` (default; MSE typed MET) or ``"unknown"``
          (MSE typed with the unknown residue index, as the reference LigandMPNN parser does).
          Passed to `OutputSpec`; an unrecognised value raises ``ValueError``. Reaches this
          function from ``create_protein_dataset(parse_kwargs=...)`` too.
      coord_format: Optional coordinate format (e.g. ``CoordFormat.Full``).
      **kwargs: Optional ``remove_solvent`` (default False), ``include_hetatm`` (default True),
          and ``remove_hetatm`` (default False) are forwarded to ``OutputSpec``; any other keyword
          is not forwarded.

  Yields:
      Protein or AtomicSystem instances (as a generator for compatibility).

  """
  refuse_add_hydrogens(add_hydrogens)
  spec_kwargs: dict[str, Any] = {
    "add_hydrogens": add_hydrogens,
    "infer_bonds": infer_bonds,
    "parameterize_md": populate_physics and bool(force_field_name),
    "force_field": force_field_name if populate_physics else None,
    "output_format_target": output_format_target or "general",
    "remove_solvent": kwargs.get("remove_solvent", False),
    "include_hetatm": kwargs.get("include_hetatm", True),
    "remove_hetatm": kwargs.get("remove_hetatm", False),
    "modified_residue_typing": modified_residue_typing,
    "altloc": kwargs.get("altloc", "occupancy"),
  }
  if coord_format is not None:
    spec_kwargs["coord_format"] = coord_format
  spec = OutputSpec(**spec_kwargs)

  try:
    # Create a usage context for the file path
    # If it's a file-like object, we write to temp file
    # If it's a path, we use it directly

    tmp_path: str | None = None

    try:
      if hasattr(file_path, "read"):
        content = cast(Any, file_path).read()
        if hasattr(content, "encode"):
          suffix = ".pdb"
          mode = "w"
        else:
          suffix = ".pdb"
          mode = "wb"

        with tempfile.NamedTemporaryFile(mode=mode, suffix=suffix, delete=False) as tmp:
          tmp.write(content)
          tmp_path = tmp.name

        path_str = tmp_path
      else:
        path_str = str(file_path)

      result_dict = _proxider.parse_structure(path_str, spec, numbering)
      obj = Protein.from_rust_dict(
        result_dict,
        source=path_str if tmp_path is None else "<stream>",
        numbering=numbering,
      )

      if chain_id:
        obj = _filter_protein_by_chains(obj, chain_id)

      # Return proper type
      # Since Protein inherits AtomicSystem, it satisfies the type.
      # If specific AtomicSystem conversion is desired (e.g. flat only), we could do it here.
      yield obj

    finally:
      if tmp_path and os.path.exists(tmp_path):
        os.unlink(tmp_path)

  except Exception as e:
    raise ParsingError(f"Rust parsing failed for {file_path}: {e}") from e


# =============================================================================
# Data Classes for Rust Results
# =============================================================================


@dataclass
class RawAtomData:
  """Raw atom data from low-level parsers (PDB/mmCIF).

  This matches the dictionary returned by parse_pdb and parse_mmcif.
  """

  num_atoms: int
  atom_names: list[str]
  res_names: list[str]
  res_ids: np.ndarray
  chain_ids: list[str]
  coords: np.ndarray  # (N, 3)
  elements: list[str]
  occupancies: np.ndarray
  b_factors: np.ndarray
  # Optional per-atom identity fields. Altloc resolution needs them to tell apart
  # residues that share (chain, res_id) (e.g. 17 and 17A, or two models).
  # ``None`` when the producing parser does not supply them.
  insertion_codes: list[str] | None = None
  model_ids: list[int] | None = None
  serial_numbers: list[int] | None = None
  is_hetatm: list[bool] | None = None
  alt_locs: list[str] | None = None
  ter_before: list[bool] | None = None


def _raw_atom_data_from_dict(d: dict) -> "RawAtomData":
  """Build RawAtomData from a low-level ``_proxider.parse_pdb``/``parse_mmcif`` dict."""
  return RawAtomData(
    num_atoms=d["num_atoms"],
    atom_names=d["atom_names"],
    res_names=d["res_names"],
    res_ids=d["res_ids"],
    chain_ids=d["chain_ids"],
    coords=np.asarray(d["coords"]).reshape(-1, 3),
    elements=d["elements"],
    occupancies=d["occupancy"],
    b_factors=d["b_factors"],
    insertion_codes=d.get("insertion_codes"),
    model_ids=d.get("model_ids"),
    serial_numbers=d.get("serial_numbers"),
    is_hetatm=d.get("is_hetatm"),
    alt_locs=d.get("alt_locs"),
    ter_before=d.get("ter_before"),
  )


def _pick(seq, mask: np.ndarray):
  """Subset a per-atom list or array by boolean mask (``None`` passes through)."""
  if seq is None:
    return None
  if isinstance(seq, np.ndarray):
    return seq[mask]
  return [item for item, keep in zip(seq, mask, strict=True) if keep]


def _filter_ter_before(ter_before: list[bool] | None, mask: np.ndarray) -> list[bool] | None:
  """Propagate ``ter_before`` across dropped atoms to match Rust ``RawAtomData::filter_atoms``."""
  if ter_before is None:
    return None
  filtered: list[bool] = []
  pending_ter = False
  for ter, keep in zip(ter_before, mask, strict=True):
    if ter:
      pending_ter = True
    if not keep:
      continue
    filtered.append(pending_ter and len(filtered) > 0)
    pending_ter = False
  return filtered


def _resolve_altlocs(raw: "RawAtomData", mode: str = "occupancy") -> "RawAtomData":
  """Resolve alternate-location (altloc) atoms via the Rust ``resolve_altlocs`` core.

  Delegates selection to ``_proxider._resolve_altlocs`` so Python and Rust
  share identical grouping, tie-breaking, mode validation, and ``ter_before``
  propagation semantics.
  """
  occ = np.asarray(raw.occupancies, dtype=np.float32)
  bfac = np.asarray(raw.b_factors, dtype=np.float32)
  res_ids = [int(r) for r in raw.res_ids]
  icodes = [str(c) for c in raw.insertion_codes] if raw.insertion_codes is not None else None
  alt_locs = [str(c) for c in raw.alt_locs] if raw.alt_locs is not None else None
  models = [int(m) for m in raw.model_ids] if raw.model_ids is not None else None

  keep_mask = _proxider._resolve_altlocs(
    list(raw.atom_names),
    res_ids,
    list(raw.chain_ids),
    occ.tolist(),
    bfac.tolist(),
    alt_locs=alt_locs,
    insertion_codes=icodes,
    model_ids=models,
    mode=mode,
  )
  if keep_mask is None:
    return raw

  mask = np.asarray(keep_mask, dtype=bool)
  return RawAtomData(
    num_atoms=int(mask.sum()),
    atom_names=_pick(raw.atom_names, mask),
    res_names=_pick(raw.res_names, mask),
    res_ids=_pick(raw.res_ids, mask),
    chain_ids=_pick(raw.chain_ids, mask),
    coords=np.asarray(raw.coords)[mask],
    elements=_pick(raw.elements, mask),
    occupancies=occ[mask],
    b_factors=bfac[mask],
    insertion_codes=_pick(raw.insertion_codes, mask),
    model_ids=_pick(raw.model_ids, mask),
    serial_numbers=_pick(raw.serial_numbers, mask),
    is_hetatm=_pick(raw.is_hetatm, mask),
    alt_locs=_pick(raw.alt_locs, mask),
    ter_before=_filter_ter_before(raw.ter_before, mask),
  )


@dataclass
class ForceFieldData:
  """Force field data loaded from OpenMM-style XML files.

  Contains atom types, residue templates, bond/angle/dihedral parameters,
  and optional CMAP and GBSA data.
  """

  name: str
  num_atom_types: int
  num_residue_templates: int
  num_harmonic_bonds: int
  num_harmonic_angles: int
  num_proper_torsions: int
  num_improper_torsions: int
  num_nonbonded_params: int
  num_gbsa_obc_params: int
  has_cmap: bool
  atom_types: list[dict]
  residue_templates: list[dict]
  harmonic_bonds: list[dict]
  harmonic_angles: list[dict]
  proper_torsions: list[dict]
  improper_torsions: list[dict]
  nonbonded_params: list[dict]
  gbsa_obc_params: list[dict]
  cmap_maps: list[dict] | None = None
  cmap_torsions: list[dict] | None = None
  # Elements of the file that proxide skipped on purpose (allow_unread_elements); None when unknown
  unread_force_field_elements: tuple[str, ...] | None = None

  def get_residue(self, name: str) -> dict | None:
    """Get residue template by name."""
    for template in self.residue_templates:
      if template.get("name") == name:
        return template
    return None

  def get_atom_type(self, name: str) -> dict | None:
    """Get atom type by name."""
    for at in self.atom_types:
      if at.get("name") == name:
        return at
    return None


@dataclass
class MdtrajH5Data:
  """MDTraj HDF5 file metadata.

  Contains trajectory metadata from MDTraj-format HDF5 files.
  """

  num_frames: int
  num_atoms: int
  atom_names: list[str]
  res_names: list[str]
  res_ids: np.ndarray
  chain_ids: list[str]
  elements: list[str]


@dataclass
class MdcathData:
  """MDCATH HDF5 file metadata.

  Contains domain metadata from mdCATH-format HDF5 files.
  """

  domain_id: str
  num_residues: int
  resnames: list[str]
  chain_ids: list[str]
  temperatures: list[str]


# =============================================================================
# Parser Functions
# =============================================================================


def parse_pdb_to_protein(
  file_path: str | Path,
  spec=None,
  use_jax: bool = True,
  output_format_target: str | None = None,
  altloc: str | None = None,
  numbering: str = "auth",
) -> Protein:
  """Parse a PDB or mmCIF file and return a Protein directly.

  Supports both PDB and mmCIF formats. Altloc resolution is performed in Rust
  according to ``OutputSpec.altloc`` (default ``"occupancy"``) without any
  temporary-file round-trip.

  Args:
      file_path: Path to PDB or mmCIF file.
      spec: Optional ``OutputSpec`` configuration.
      use_jax: If True, return JAX arrays.
      output_format_target: "mpnn" or "general".
      altloc: Alternate-location resolution mode (overrides ``spec.altloc`` when
          provided; defaults to ``spec.altloc`` / ``"occupancy"``):

          - ``"occupancy"``: keep highest-occupancy conformer per atom key
            (tie-breaking alphabetically by altloc ID, then lower B-factor).
          - ``"first"``: keep first encountered conformer per atom key.
          - ``"all"``: preserve all altloc conformers.
          - explicit altloc ID (e.g. ``"A"``, ``"B"``): keep blank altloc or
            matching conformer ID.
      numbering: mmCIF chain/residue numbering, ``"auth"`` (default) or ``"label"``.
          Ignored for PDB input; any other value raises ``ValueError``.

  Returns:
      A ``Protein`` dataclass containing the parsed structure.

  """
  if spec is None:
    spec = OutputSpec(altloc=altloc if altloc is not None else "occupancy")
  elif altloc is not None and altloc != spec.altloc:
    spec = spec.copy()
    spec.altloc = altloc

  result = _proxider.parse_structure(str(file_path), spec, numbering)
  return Protein.from_rust_dict(
    result, source=str(file_path), use_jax=use_jax, numbering=numbering
  )


def parse_structure(
  file_path: str | Path,
  spec=None,
  use_jax: bool = True,
  output_format_target: str | None = None,
  altloc: str | None = None,
  numbering: str = "auth",
) -> Protein:
  """Parse a protein structure using the Rust extension.

  Coordinates where ``atom_mask == 0`` are 0.0 and meaningless; use ``atom_mask``
  to find missing atoms, never NaN tests.

  This is the main high-level API for loading structures in Proxide. It automatically
  detects the file format (PDB/mmCIF) and uses the `_proxider` backend.

  Process:
      1.  **Format Detection**: Rust parser detects PDB/mmCIF/PQR/binary magic bytes.
      2.  **Altloc Resolution**: Duplicate atom rows are resolved in Rust according to
          ``altloc`` / ``spec.altloc`` (default ``"occupancy"``) before formatting.
      3.  **Parsing**: Reads structure into Rust logic representation.
      4.  **Correction**: Infers bonds or parameterizes MD if requested in ``spec``.
          ``add_hydrogens=True`` raises ``ValueError``: the Rust placement is switched off.
      5.  **Conversion**: Returns a Python ``Protein`` object with JAX arrays.

  Args:
      file_path: Path to the structure file.
      spec: Optional ``OutputSpec`` configuration. Controls force fields, hydrogen addition, etc.
      use_jax: If True, return arrays as ``jax.numpy.Array``. If False, use ``numpy.ndarray``.
      output_format_target: Formatting hint ("mpnn", "general").
      altloc: Alternate-location resolution mode (``"occupancy"``, ``"first"``,
          ``"all"``, or an explicit ID like ``"A"``). Defaults to ``spec.altloc``
          (``"occupancy"``).
      numbering: mmCIF chain and residue numbering. ``"auth"`` (default) reads
          ``auth_asym_id`` / ``auth_seq_id``, matching the PDB file of the same
          deposition. ``"label"`` reads ``label_asym_id`` / ``label_seq_id`` (the
          pre-change default). Either falls back to the other when its column is
          absent. Ignored for PDB input; any other value raises ``ValueError``.

  Returns:
      A ``Protein`` dataclass.

  Examples:
      **Basic Loading:**
      >>> protein = parse_structure("1crn.pdb")

      **MD Parameterization:**
      >>> from proxide import OutputSpec
      >>> from proxide.physics.force_fields import resolve_force_field_path
      >>> # force_field opens a literal path, so pass the resolved file as a string
      >>> ff = str(resolve_force_field_path("protein.ff14SB.xml"))
      >>> spec = OutputSpec(parameterize_md=True, force_field=ff)
      >>> protein = parse_structure("1crn.pdb", spec)
      >>> protein.charges.shape
      (327,)

      **Keep all altloc conformers (legacy):**
      >>> protein = parse_structure("1ejg.pdb", altloc="all")

  """
  if spec is not None:
    refuse_add_hydrogens(spec.add_hydrogens)
  return parse_pdb_to_protein(
    file_path, spec, use_jax, output_format_target, altloc=altloc, numbering=numbering
  )


def parse_parm7(file_path: str | Path) -> dict:
  """Parse an AMBER parm7/prmtop topology into per-atom and per-residue arrays.

  Low level: no coordinates. See ``_proxider.parse_parm7`` for the returned keys.
  """
  return _proxider.parse_parm7(str(file_path))


def parse_amber_trajectory(
  topology: str | Path,
  trajectory: str | Path,
  frames: int | Sequence[int] | None = None,
  spec=None,
  use_jax: bool = True,
) -> Protein | list[Protein]:
  """Load an AMBER topology (parm7/prmtop) plus trajectory frame(s) as Protein(s).

  A trajectory alone carries only coordinates; the topology supplies atom and residue
  identities.

  Args:
      topology: Path to the ``.parm7``/``.prmtop`` file.
      trajectory: Path to the trajectory. ``.xtc`` is supported.
      frames: ``None`` (frame 0) or an ``int`` returns one ``Protein``; a sequence of
          ints returns one ``Protein`` per frame, in the order given. Negative indices
          count from the end. Reading a whole trajectory must be requested explicitly.
      spec: Optional ``OutputSpec``.
      use_jax: Return JAX arrays if True, NumPy otherwise.

  Returns:
      ``Protein`` or ``list[Protein]``. Each frame is parsed on its own, so derived
      features (RBF, neighbours, electrostatics) belong to that frame. Water and ions
      are never protein residues; AMBER variants (``HIE``, ``CYX``, ``ASH``, ...) map
      to their parent amino acids. Chains come from ``RESIDUE_CHAINID`` if present,
      otherwise from the bond graph (disulfides excluded), labelled A, B, ... in file
      order.

  Note:
      ``_proxider.parse_amber_trajectory`` with several frames returns ONE dict with
      coordinates stacked ``(n_frames, n_res, 37, 3)`` (multi-model PDB layout); its
      derived features are computed from the first frame only.

  """
  refuse_add_hydrogens(spec.add_hydrogens if spec is not None else False)
  if spec is None:
    spec = OutputSpec()

  def one(frame: int) -> Protein:
    result = _proxider.parse_amber_trajectory(str(topology), str(trajectory), [int(frame)], spec)
    return Protein.from_rust_dict(result, source=f"{trajectory}#frame={frame}", use_jax=use_jax)

  if frames is None:
    return one(0)
  if isinstance(frames, int | np.integer):
    return one(int(frames))
  return [one(f) for f in frames]


parse_xtc = getattr(_proxider, "parse_xtc", None)
parse_mdc = getattr(_proxider, "parse_mdc", None)


class TrajectoryStream:
  """Stream a trajectory file in chunks.

  This class acts as a high-performance wrapper around the native Rust `PyTrajectoryIterator`.
  It reads coordinate frames efficiently without bringing the entire array into memory at once.

  Attributes:
      file_path (str | Path): Path to the trajectory file.
      chunk_size (int): Number of frames loaded per chunk.
  """

  def __init__(self, file_path: str | Path, chunk_size: int = 100):
    """Initialize a streaming reader for trajectory files.

    Args:
        file_path: Path to the trajectory file (.xtc, .dcd).
        chunk_size: Number of frames per chunk.
    """
    from proxide._proxider import PyTrajectoryIterator  # ty: ignore[unresolved-import]

    self.file_path = file_path
    self.chunk_size = chunk_size
    self._iterator = PyTrajectoryIterator(str(file_path), chunk_size)

  def __iter__(self):
    """Yield chunks containing 'coordinates' and tracking metadata."""
    yield from self._iterator


def iterload(file_path: str | Path, chunk_size: int = 100):
  """Stream a trajectory file in chunks (Legacy alias).

  Experimental: not covered by proxide's stability guarantee; may change in a minor release.

  .. warning::
      This function is an alias for :class:`TrajectoryStream`. Use the class
      for type hinting and a cleaner API.

  Args:
      file_path: Path to the trajectory file (.xtc, .dcd)
      chunk_size: Number of frames per chunk

  Yields:
      Dictionaries containing 'coordinates' (chunk_size, N, 3) and metadata.
  """
  yield from TrajectoryStream(file_path, chunk_size)


def write_dcd(file_path: str | Path, n_atoms: int, delta: float = 1.0, has_unit_cell: bool = False):
  """Establish a streaming DCD writer.

  Args:
      file_path: Path to output DCD file
      n_atoms: Number of atoms
      delta: Time step
      has_unit_cell: Whether to include unit cell data
  """
  from proxide._proxider import PyDcdWriter  # ty: ignore[unresolved-import]

  return PyDcdWriter(str(file_path), n_atoms, delta, has_unit_cell)


def parse_pdb_raw_rust(file_path: str | Path, altloc: str = "occupancy") -> RawAtomData:
  """Parse a PDB file and return raw atom data (low-level).

  This is useful for custom processing pipelines that need access
  to the raw atom data before formatting.

  Args:
      file_path: Path to PDB file
      altloc: Alternate-location resolution mode (``"occupancy"``, ``"first"``,
          ``"all"``, or an explicit ID such as ``"A"``).

  Returns:
      RawAtomData with parsed atom information

  Raises:
      ValueError: If parsing fails or ``altloc`` is invalid

  """
  result = _proxider.parse_pdb(str(file_path), altloc=altloc)
  return _raw_atom_data_from_dict(result)


def parse_mmcif_rust(
  file_path: str | Path, altloc: str = "occupancy", numbering: str = "auth"
) -> RawAtomData:
  """Parse an mmCIF file and return raw atom data.

  Args:
      file_path: Path to mmCIF (.cif) file
      altloc: Alternate-location resolution mode (``"occupancy"``, ``"first"``,
          ``"all"``, or an explicit ID such as ``"A"``).
      numbering: ``"auth"`` (default) reads ``auth_asym_id`` / ``auth_seq_id``;
          ``"label"`` reads ``label_asym_id`` / ``label_seq_id``. Any other value
          raises ``ValueError``.

  Returns:
      RawAtomData with parsed atom information

  Raises:
      ValueError: If parsing fails or ``altloc`` is invalid

  """
  result = _proxider.parse_mmcif(str(file_path), numbering=numbering, altloc=altloc)
  return _raw_atom_data_from_dict(result)


def load_forcefield_rust(
  file_path: str | Path, *, allow_unread_elements: bool = False
) -> ForceFieldData:
  """Load a force field from an OpenMM-style XML file.

  Args:
      file_path: Path to force field XML file
      allow_unread_elements: Load the direct children of the root that proxide does not
          read (for example ``<Patches>`` or ``<Script>``) and list them in
          ``unread_force_field_elements``. Off by default, so such a file is refused.
          It does not lift the refusal of ``<LennardJonesForce>``, ``<Include>``, AMOEBA
          forces, a missing 1-4 scale factor, or an unparsable number.

  Returns:
      ForceFieldData with parsed force field parameters

  Raises:
      ValueError: If parsing fails

  Example:
      >>> from proxide.physics.force_fields import resolve_force_field_path
      >>> ff = load_forcefield_rust(str(resolve_force_field_path("protein.ff14SB.xml")))
      >>> print(f"Loaded {ff.num_atom_types} atom types")
      >>> ala = ff.get_residue("ALA")
      >>> print(f"ALA has {len(ala['atoms'])} atoms")

  """
  result = _proxider.load_forcefield(str(file_path), allow_unread_elements)

  return ForceFieldData(
    name=result.get("name", ""),
    num_atom_types=result["num_atom_types"],
    num_residue_templates=result["num_residue_templates"],
    num_harmonic_bonds=result["num_harmonic_bonds"],
    num_harmonic_angles=result["num_harmonic_angles"],
    num_proper_torsions=result["num_proper_torsions"],
    num_improper_torsions=result["num_improper_torsions"],
    num_nonbonded_params=result["num_nonbonded_params"],
    num_gbsa_obc_params=result["num_gbsa_obc_params"],
    has_cmap=result["has_cmap"],
    atom_types=result["atom_types"],
    residue_templates=result["residue_templates"],
    harmonic_bonds=result["harmonic_bonds"],
    harmonic_angles=result["harmonic_angles"],
    proper_torsions=result["proper_torsions"],
    improper_torsions=result["improper_torsions"],
    nonbonded_params=result["nonbonded_params"],
    gbsa_obc_params=result.get("gbsa_obc_params", []),
    cmap_maps=result.get("cmap_maps"),
    cmap_torsions=result.get("cmap_torsions"),
    unread_force_field_elements=result.get("unread_force_field_elements"),
  )


def parse_xtc_rust(file_path: str | Path) -> dict[str, ArrayLike]:
  """Parse an XTC trajectory file using the Rust extension.

  Args:
      file_path: Path to XTC file

  Returns:
      Dictionary with 'coordinates', 'times', 'num_frames', 'num_atoms'

  Raises:
      ImportError: If trajectory feature not available
      ValueError: If parsing fails

  """
  if parse_xtc is None:
    raise ImportError("parse_xtc not found in _proxider. Ensure 'trajectories' feature is enabled.")

  return parse_xtc(str(file_path))


# NOTE: this parser's signature/return type do not conform to ParserFunc
# (Callable[..., ProteinStream]) — dispatch.py's generic call site invokes
# every registered parser as parser(file_path, chain_id=..., return_type=...,
# **kwargs), which this function does not accept, and returns a raw dict
# rather than a ProteinStream. Untested and has no other call sites — real,
# pre-existing gap surfaced by ty, not something this fix should paper over
# by guessing at the intended contract.
@register_parser(["mdc"])  # ty: ignore[invalid-argument-type]
def parse_mdc_rust(file_path: str | Path) -> dict[str, ArrayLike]:
  """Parse an MDC trajectory file using the Rust extension.

  Args:
      file_path: Path to MDC file

  Returns:
      Dictionary with 'coordinates', 'times', 'num_frames', 'num_atoms'

  Raises:
      ImportError: If trajectory feature not available
      ValueError: If parsing fails

  """
  if parse_mdc is None:
    raise ImportError("parse_mdc not found in _proxider. Ensure 'mdc' feature is enabled.")

  return parse_mdc(str(file_path))


# =============================================================================
# HDF5 Parser Functions
# =============================================================================


def parse_mdtraj_h5_metadata(file_path: str | Path) -> MdtrajH5Data:
  """Parse MDTraj HDF5 file and return metadata.

  Args:
      file_path: Path to MDTraj HDF5 file

  Returns:
      MdtrajH5Data with trajectory metadata

  Raises:
      ImportError: If the hdf5 feature was not compiled in
      ValueError: If parsing fails

  """
  if not hasattr(_proxider, "parse_mdtraj_h5_metadata"):
    raise ImportError(
      "HDF5/MDTRAJ support not available in this build of Proxide. "
      "This often happens on Windows/macOS where HDF5 dependencies are complex. "
      "Please use the Linux 'full' build or convert your trajectory to XTC/DCD format."
    )

  result = _proxider.parse_mdtraj_h5_metadata(str(file_path))

  return MdtrajH5Data(
    num_frames=result["num_frames"],
    num_atoms=result["num_atoms"],
    atom_names=result["atom_names"],
    res_names=result["res_names"],
    res_ids=np.array(result["res_ids"]),
    chain_ids=result["chain_ids"],
    elements=result["elements"],
  )


def parse_mdtraj_h5_frame(file_path: str | Path, frame_idx: int = 0) -> RawAtomData:
  """Parse a single frame from MDTraj HDF5 file.

  Args:
      file_path: Path to MDTraj HDF5 file
      frame_idx: Frame index to parse (default: 0)

  Returns:
      RawAtomData with frame coordinates and metadata

  Raises:
      ImportError: If the hdf5 feature was not compiled in
      ValueError: If parsing fails

  """
  # Get metadata for atom info
  metadata = parse_mdtraj_h5_metadata(file_path)

  # Get frame coordinates
  frame_result = _proxider.parse_mdtraj_h5_frame(str(file_path), frame_idx)

  return RawAtomData(
    num_atoms=metadata.num_atoms,
    atom_names=metadata.atom_names,
    res_names=metadata.res_names,
    res_ids=metadata.res_ids,
    chain_ids=metadata.chain_ids,
    coords=frame_result["coords"],
    elements=metadata.elements,
    occupancies=np.ones(metadata.num_atoms, dtype=np.float32),
    b_factors=np.zeros(metadata.num_atoms, dtype=np.float32),
  )


def parse_mdcath_metadata(file_path: str | Path) -> MdcathData:
  """Parse MDCATH HDF5 file and return domain metadata.

  Args:
      file_path: Path to MDCATH HDF5 file

  Returns:
      MdcathData with domain metadata

  Raises:
      ImportError: If the hdf5 feature was not compiled in
      ValueError: If parsing fails

  """
  if not hasattr(_proxider, "parse_mdcath_metadata"):
    raise ImportError(
      "MDCATH support not available in this build of Proxide. "
      "This is currently a Linux-only feature (requires HDF5). "
      "Please use the Linux 'full' build or contact support for help with your platform."
    )

  result = _proxider.parse_mdcath_metadata(str(file_path))

  return MdcathData(
    domain_id=result["domain_id"],
    num_residues=result["num_residues"],
    resnames=result["resnames"],
    chain_ids=result["chain_ids"],
    temperatures=result["temperatures"],
  )


def get_mdcath_replicas(file_path: str | Path, domain_id: str, temperature: str) -> list[str]:
  """Get list of replicas for a temperature in MDCATH file.

  Args:
      file_path: Path to MDCATH HDF5 file
      domain_id: Domain identifier
      temperature: Temperature key (e.g., "320")

  Returns:
      List of replica identifiers

  """
  return _proxider.get_mdcath_replicas(str(file_path), domain_id, temperature)


def parse_mdcath_frame(
  file_path: str | Path,
  domain_id: str,
  temperature: str,
  replica: str,
  frame_idx: int = 0,
) -> dict[str, ArrayLike]:
  """Parse a single frame from MDCATH HDF5 file.

  Args:
      file_path: Path to MDCATH HDF5 file
      domain_id: Domain identifier
      temperature: Temperature key (e.g., "320")
      replica: Replica identifier
      frame_idx: Frame index to parse (default: 0)

  Returns:
      Dictionary with 'temperature', 'replica', 'frame_idx', 'coords'

  Raises:
      ImportError: If the hdf5 feature was not compiled in
      ValueError: If parsing fails

  """
  return _proxider.parse_mdcath_frame(str(file_path), domain_id, temperature, replica, frame_idx)


def is_hdf5_support_available() -> bool:
  """Check if HDF5 parsing support is available.

  Returns:
      True if the hdf5 feature was compiled, False otherwise.

  """
  # Check if the function exists
  if not hasattr(_proxider, "parse_mdtraj_h5_metadata"):
    return False

  # Try to call the function - it raises ImportError if feature not enabled
  try:
    _proxider.parse_mdtraj_h5_metadata("/nonexistent")
  except ImportError:
    return False
  except ValueError:
    # ValueError means the function is available but file doesn't exist
    return True
  return True


# =============================================================================
# Utility Functions
# =============================================================================


def is_rust_parser_available() -> bool:
  """Check if Rust parser is available.

  Always returns True since _proxider is now a hard dependency.
  """
  return True


def get_rust_capabilities() -> dict[str, bool]:
  """Get dictionary of available Rust capabilities.

  Returns:
      Dictionary mapping capability names to availability status.

  """
  return {
    "parse_pdb": hasattr(_proxider, "parse_pdb"),
    "parse_mmcif": hasattr(_proxider, "parse_mmcif"),
    "parse_structure": hasattr(_proxider, "parse_structure"),
    "load_forcefield": hasattr(_proxider, "load_forcefield"),
    "parse_xtc": hasattr(_proxider, "parse_xtc"),
    "parse_mdc": hasattr(_proxider, "parse_mdc"),
    "parse_mdtraj_h5": hasattr(_proxider, "parse_mdtraj_h5_metadata"),
    "parse_mdcath": hasattr(_proxider, "parse_mdcath_metadata"),
    "atomic_system_types": hasattr(_proxider, "AtomicSystem"),
  }
