"""Dataclasses for protein structures.

This module defines:
- Protein: Residue-level protein representation (Atom37 format)
- ProteinStream, ProteinBatch: Type aliases for sequences
"""

from __future__ import annotations

import dataclasses
from collections.abc import Generator, Sequence
from typing import TYPE_CHECKING, Any, Literal

import jax.numpy as jnp
import numpy as np
from flax import struct
from flax.struct import dataclass

from proxide.chem.residues import atom_order

if TYPE_CHECKING:
  from proxide.core.types import (
    AlphaCarbonMask,
    BackboneDihedrals,
    ChainIndex,
    OneHotProteinSequence,
    ProteinSequence,
    ResidueIndex,
    StructureAtomicCoordinates,
  )


def include_feature(feature_name: str, include_features: Sequence[str] | None) -> bool:
  """Determine if a feature should be included.

  Args:
      feature_name (str): The name of the feature to check.
      include_features (Sequence[str] | None): The list of features to include.
          If None, no features are included.

  Returns:
      bool: True if the feature should be included, False otherwise.

  """
  if include_features is None:
    return False
  return feature_name in include_features or "all" in include_features


def _missing_template_pairs(value: Any) -> tuple[tuple[int, str], ...] | None:
  """Parser output to Protein.missing_template_atoms: absent key stays None (unknown)."""
  if value is None:
    return None
  return tuple((int(i), str(n)) for i, n in value)


def _unmatched_template_triples(value: Any) -> tuple[tuple[int, str, str], ...] | None:
  """Parser output to Protein.unmatched_template_residues: (index, name, reason) per residue."""
  if value is None:
    return None
  return tuple((int(i), str(n), str(reason)) for i, n, reason in value)


def _int_tuple_or_none(value: Any) -> tuple[int, ...] | None:
  """Parser output to a gap list of indices: an absent key stays None (unknown), not ()."""
  if value is None:
    return None
  return tuple(int(i) for i in value)


def _describe_missing_residue(protein: Any, res_idx: int) -> str:
  """Name a residue for the missing-atom message, from the fields the Protein holds.

  Residue name and number are used where the layout keeps them. The Full layout keeps no
  residue names, so there the position is given as a 0-based index. The chain is named
  whenever the Protein records it.
  """
  chain_of = protein.chain_index
  chain_ids = protein.chain_ids
  chain = ""
  if chain_of is not None and chain_ids is not None and res_idx < len(chain_of):
    chain = f" chain {chain_ids[int(chain_of[res_idx])]}"
  names = protein.residue_names
  numbers = protein.residue_index
  if names is None or res_idx >= len(names):
    return f"residue at 0-based index {res_idx}{chain} (residue names are not kept in Full)"
  number = f" {int(numbers[res_idx])}" if numbers is not None and res_idx < len(numbers) else ""
  return f"{names[res_idx]}{number}{chain} (0-based index {res_idx})"


def _raise_missing_charge_atoms(protein: Any, missing: Any) -> None:
  """Raise, naming the first few atoms that have no partial charge, and the total."""
  indices = [int(i) for i in np.asarray(missing).ravel()]
  names = protein.atom_names
  res_of = protein.atom_res_index
  res_names = protein.residue_names
  shown = []
  for i in indices[:5]:
    name = str(names[i]).strip() if names is not None and i < len(names) else f"#{i}"
    res = ""
    if res_of is not None and res_names is not None and i < len(res_of):
      r = int(res_of[i])
      if r < len(res_names):
        res = f" in {res_names[r]} (residue {r})"
    shown.append(f"atom {name}{res}")
  raise ValueError(
    f"Protein.to_openmm_system: {len(indices)} atoms have no partial charge in the force field "
    f"(missing_charge_atoms), e.g. {'; '.join(shown)}. The force field gives no charge for "
    "their type or class in <NonbondedForce>, and the residue template gives none either; "
    "refusing to export them with a zero charge."
  )


def _raise_missing_nonbonded_atoms(protein: Any, missing: Any) -> None:
  """Raise, naming the first few atoms with no Lennard-Jones entry, and the total."""
  indices = [int(i) for i in np.asarray(missing).ravel()]
  names = protein.atom_names
  res_of = protein.atom_res_index
  res_names = protein.residue_names
  shown = []
  for i in indices[:5]:
    name = str(names[i]).strip() if names is not None and i < len(names) else f"#{i}"
    res = ""
    if res_of is not None and res_names is not None and i < len(res_of):
      r = int(res_of[i])
      if r < len(res_names):
        res = f" in {res_names[r]} (residue {r})"
    shown.append(f"atom {name}{res}")
  raise ValueError(
    f"Protein.to_openmm_system: {len(indices)} atoms have no Lennard-Jones entry in the force "
    f"field (missing_nonbonded_atoms), e.g. {'; '.join(shown)}. The force field gives no sigma "
    "and epsilon for their type or class in <NonbondedForce>; refusing to export them with zero "
    "sigma and epsilon."
  )


def _raise_missing_gbsa_atoms(protein: Any, missing: Any) -> None:
  """Raise, naming the first few atoms with no GBSA entry for their type, and the total."""
  indices = [int(i) for i in np.asarray(missing).ravel()]
  names = protein.atom_names
  res_of = protein.atom_res_index
  res_names = protein.residue_names
  shown = []
  for i in indices[:5]:
    name = str(names[i]).strip() if names is not None and i < len(names) else f"#{i}"
    res = ""
    if res_of is not None and res_names is not None and i < len(res_of):
      r = int(res_of[i])
      if r < len(res_names):
        res = f" in {res_names[r]} (residue {r})"
    shown.append(f"atom {name}{res}")
  raise ValueError(
    f"Protein.to_openmm_system: {len(indices)} atoms have no GBSA entry for their atom type in a "
    f"force field that has GBSA entries (missing_gbsa_atoms), e.g. {'; '.join(shown)}. The "
    "file gives GBSA entries for other atom types, so these atoms have no radius or scale; "
    "refusing to export them as if they had one."
  )


def _raise_missing_template_atoms(protein: Any, missing: tuple[tuple[int, str], ...]) -> None:
  """Raise, naming the first few template atoms that the structure lacks, and the total."""
  shown = [
    f"{_describe_missing_residue(protein, res_idx)} atom {atom_name}"
    for res_idx, atom_name in missing[:5]
  ]
  by_residue: dict[int, list[str]] = {}
  for res_idx, atom_name in missing:
    by_residue.setdefault(res_idx, []).append(atom_name)
  cys_hint = ""
  names = protein.residue_names
  if names is not None and any(
    names[r] == "CYS" and atoms == ["HG"] for r, atoms in by_residue.items() if r < len(names)
  ):
    cys_hint = (
      " A cysteine here lacks only HG. Parsing names a pair of cysteines CYX when their SG atoms"
      " are within 2.5 angstrom, and this one has no such partner. If it is in a longer disulfide,"
      " name both cysteines CYX; otherwise add the hydrogen."
    )
  total = len(missing)
  raise ValueError(
    f"Protein.to_openmm_system: {total} template atoms are missing from the structure, "
    f"e.g. {'; '.join(shown)}. Hydrogens are missing if the file had none: add them with "
    "the force field (OpenMM's Modeller.addHydrogens) and parse with add_hydrogens=False."
    + cys_hint
  )


def none_or_jnp(array: np.ndarray | None) -> jnp.ndarray | None:
  """Convert a numpy array to jnp array, or return None if input is None."""
  if array is None:
    return None
  return jnp.asarray(array)


def none_or_numpy(array: np.ndarray | None) -> np.ndarray | None:
  """Convert to numpy array, or return None if input is None."""
  if array is None:
    return None
  return np.asarray(array)


def _unread_force_field_elements(rust_dict: dict) -> tuple[str, ...] | None:
  """The force-field elements the parser skipped, from a parse dict: None when none was read."""
  names = rust_dict.get("unread_force_field_elements")
  return None if names is None else tuple(names)


def validate_insertion_codes(
  codes: Any, expected_len: int, what: str = "insertion_codes"
) -> list[str]:
  """Check and normalise insertion codes: one printable ASCII character per entry.

  Blank is ``" "``. Each entry must be a ``str`` of exactly one character in the printable
  ASCII range (0x20-0x7E), and there must be ``expected_len`` of them (N_res for Atom37/Atom14,
  N_atoms for Full). Raises ``ValueError`` otherwise.
  """
  if isinstance(codes, str) or codes is None:
    msg = f"{what} must be a sequence of one-character strings, not {type(codes).__name__}"
    raise ValueError(msg)
  out = list(codes)
  if len(out) != expected_len:
    msg = f"{what} has {len(out)} entries; expected {expected_len}"
    raise ValueError(msg)
  for i, code in enumerate(out):
    if not (isinstance(code, str) and len(code) == 1 and 0x20 <= ord(code) <= 0x7E):
      msg = f"{what}[{i}] = {code!r} is not exactly one printable ASCII character"
      raise ValueError(msg)
  return out


def validate_hetero(hetero: Any, n_atoms: int) -> np.ndarray:
  """Check the per-atom HETATM flag: a bool array of length ``n_atoms``.

  Raises ``ValueError`` on a non-bool dtype or a wrong length. Only the Full layout has it.
  """
  arr = np.asarray(hetero)
  if arr.dtype != np.bool_:
    msg = f"hetero must be a bool array, got dtype {arr.dtype}"
    raise ValueError(msg)
  if arr.shape != (n_atoms,):
    msg = f"hetero has shape {arr.shape}; expected ({n_atoms},)"
    raise ValueError(msg)
  return arr


def _file_rank(value: Any, convert: Any) -> Any:
  """The residue file rank from a Rust dict: one int32 per residue, or None when there is none."""
  if value is None:
    return None
  return convert(value, dtype=np.int32)


@dataclass(frozen=True, kw_only=True)
class Protein:
  """Residue-level protein structure representation.

  This class represents a protein structure in the 'Atom37' format (N_res, 37, 3),
  commonly used in AlphaFold and protein design models. It also serves as a container
  for derived features like physics parameters and geometric graphs.

  Attributes:
    coordinates: Atom positions in Atom37 format. Shape (N_res, 37, 3). Where
      atom_mask == 0 the value is 0.0 and carries no meaning. Use atom_mask, never
      NaN tests, to find missing atoms.
    aatype: Amino acid type per residue (0-20). Shape (N_res,).
    residue_index: PDB residue numbering. Shape (N_res,).
    residue_file_rank: Position of each residue in the file, from 0, among all residues of the first
      selected model; None without a file order or after a join. Shape (N_res,).
      write_npz and array_record do not store it: a file written from them reads back with None.
    chain_index: Chain identifier per residue (integer encoded). Shape (N_res,).
    one_hot_sequence: One-hot encoded sequence. Shape (N_res, 21).
    mask: Alpha carbon presence mask (1.0 for valid, 0.0 for padding). Shape (N_res,).
    atom_mask: Per-atom validity mask. Shape (N_res, 37). The source of truth for
      which atoms are placed; coordinates in unplaced slots are zero-fill.
    dihedrals: Backbone dihedral angles (phi, psi, omega). Shape (N_res, 3).
    rbf_features: Pre-computed Radial Basis Function features. Shape (N_res, K, F).
    physics_features: Pre-computed physics/chemistry features. Shape (N_res, F).
    neighbor_indices: Indices of K-nearest neighbors. Shape (N_res, K).
    charges: Partial charges for MD (if parameterized). Shape (N_atoms,) or (N_res, 37).
    sigmas: Lennard-Jones sigma parameters. Shape (N_atoms,) or (N_res, 37).
    epsilons: Lennard-Jones epsilon parameters. Shape (N_atoms,) or (N_res, 37).

  """

  coordinates: StructureAtomicCoordinates
  aatype: ProteinSequence
  residue_index: ResidueIndex
  chain_index: ChainIndex
  one_hot_sequence: OneHotProteinSequence | None = None
  mask: AlphaCarbonMask | None = None
  atom_mask: Any | None = None
  dihedrals: BackboneDihedrals | None = None
  mapping: Any | None = None
  full_coordinates: Any | None = None
  full_atom_mask: Any | None = None
  source: str | None = None
  numbering: str | None = None
  # Force-field elements proxide skipped on purpose (allow_unread_elements): None when no force
  # field was read, () when nothing was skipped. Metadata, not a pytree leaf.
  unread_force_field_elements: tuple[str, ...] | None = struct.field(
    default=None, pytree_node=False
  )

  # Derived features
  physics_features: Any | None = None
  backbone_indices: Any | None = None
  vdw_features: Any | None = None
  rbf_features: Any | None = None
  neighbor_indices: Any | None = None
  electrostatic_features: Any | None = None
  format: Literal["Atom37", "Atom14", "Full", "BackboneOnly"] | None = None

  # Legacy AtomicSystem fields for backward compat during transition
  elements: Any | None = None
  atom_names: Any | None = None
  chain_ids: Any | None = None
  res_names: Any | None = None
  # As-read residue name per residue (Atom14/Atom37); writers use it to keep MSE as MSE.
  residue_names: Any | None = None
  # Per-atom chain ids as read (Full format; backlog #5684). Distinct from
  # `chain_ids`, which is the per-chain vocabulary that `chain_index` indexes.
  atom_chain_ids: Any | None = None
  # Per-atom B-factor and occupancy as the source file gave them (debt #2367).
  # Layout follows the coordinates: Atom37 (..., N_res, 37), Atom14 (..., N_res, 14),
  # Full (N_atoms,). None when the source had none. Slots the source did not place
  # hold 0.0, the same zero-fill as unplaced coordinates; atom_mask says which are placed.
  b_factors: Any | None = None
  occupancies: Any | None = None
  # PDB insertion codes as read (spec 261123): one printable ASCII character per
  # residue for Atom37/Atom14 and per atom for Full. A Python list[str], like
  # residue_names; it must never reach jnp, vmap or tree_map. Blank is " ". None when the
  # source gave none.
  insertion_codes: list[str] | None = None
  # File rank of each residue (FR-13): its position in the file among all residues of the first
  # selected model, counted from 0; waters, ligands and ions count. Ranks are never renumbered
  # after a selection, so they can have gaps. None for the whole field when the source has no
  # file order, and for a join of proteins (residues from different sources). Shape (N_res,).
  # Padded slots hold -1, and only where the mask marks padding.
  residue_file_rank: Any | None = None
  # Per-atom HETATM flag from the source's record types, Full layout only: a bool array of
  # length N_atoms. None when the parser had no record types (parm7, mdtraj) or for Atom37/14.
  hetero: np.ndarray | None = None
  molecule_type: Any | None = None
  atom_types: Any | None = None
  bonds: Any | None = None
  bond_params: Any | None = None
  angles: Any | None = None
  angle_params: Any | None = None
  proper_dihedrals: Any | None = None
  dihedral_params: Any | None = None
  impropers: Any | None = None
  improper_params: Any | None = None
  exclusion_mask: Any | None = None
  charges: Any | None = None
  sigmas: Any | None = None
  epsilons: Any | None = None
  radii: Any | None = None
  masses: Any | None = None
  # Indices (into the flat/full atom ordering, same as `charges`/`sigmas`)
  # of atoms `parameterize_md` could NOT confidently parameterize -- e.g.
  # solvent that didn't match a known water model, or ligand/ion atoms
  # outside the residue-template path. Empty/None means every atom got a
  # real force-field- or water-model-sourced value; a non-empty array means
  # some atoms silently kept charge=sigma=epsilon=0.0 (or a crude
  # element-based LJ fallback) -- see `OutputSpec.strict_parameterization`
  # to turn this into a hard error instead of a value to check.
  unparameterized_atoms: Any | None = None

  # MD parameters
  constrained_bonds: Any | None = None
  constrained_bond_lengths: Any | None = None
  gbsa_scales: Any | None = None
  scaled_radii: Any | None = None
  urey_bradley_bonds: Any | None = None
  urey_bradley_params: Any | None = None
  cmap_torsions: Any | None = None
  cmap_energy_grids: Any | None = None
  cmap_indices: Any | None = None
  virtual_site_def: Any | None = None
  virtual_site_params: Any | None = None
  pairs_14: Any | None = None
  exception_14_params: Any | None = None
  coulomb14scale: Any | None = struct.field(default=None, pytree_node=False)
  lj14scale: Any | None = struct.field(default=None, pytree_node=False)
  # (res_idx, res_name) pairs for UNK-typed residues in Atom37 (atoms still placed by name).
  unk_residues: tuple[tuple[int, str], ...] | None = struct.field(default=None, pytree_node=False)
  # (res_idx, res_name) pairs for residues with atoms but no Atom14 layout.
  unplaced_residues: tuple[tuple[int, str], ...] | None = struct.field(
    default=None, pytree_node=False
  )
  # (res_idx, template atom name) for every template atom the structure lacks, from the
  # parameterizer. None means unknown (not parameterized here, or an older file), which is
  # not the same as () (parameterized, nothing missing). The OpenMM export refuses both
  # a non-empty list and None; see Protein.to_openmm_system.
  missing_template_atoms: tuple[tuple[int, str], ...] | None = struct.field(
    default=None, pytree_node=False
  )
  # (residue index, residue name, reason) for every residue whose template index is not a full
  # bond-graph match (OpenMM's residue match). Where the match failed, its atoms keep the
  # name-based index, a weaker ordering. Where it succeeded with external bonds ignored (a chain
  # gap or open end), the graph index is kept and the reason says so. Two more
  # cases are listed. "bonds taken from the template by atom name": the distances do not fit the
  # template, so check the atom names and positions. "is not bonded to it": a heavy atom is within
  # bonding distance of another residue, by a clash or a crosslink that no rule bonds.
  # None means unknown; () means every residue with a template matched fully.
  unmatched_template_residues: tuple[tuple[int, str, str], ...] | None = struct.field(
    default=None, pytree_node=False
  )
  # Gap lists from the parameterizer (Rust `MDParameters`), with equal contents. None means
  # unknown (no parameterization here, or an older file). The two atom lists cover only the
  # atoms matched to a template atom: an atom with no template match is in
  # `unparameterized_atoms`, not here, so () does not mean that every atom has parameters.
  # Bond and angle lists index `bonds` and `angles`; () there means no listed bond or angle.
  missing_charge_atoms: tuple[int, ...] | None = struct.field(default=None, pytree_node=False)
  missing_nonbonded_atoms: tuple[int, ...] | None = struct.field(default=None, pytree_node=False)
  # Atoms with no GBSA entry for their atom type (FR-12). Empty for a file without GBSA
  # entries; then radii and gbsa_scales are None.
  missing_gbsa_atoms: tuple[int, ...] | None = struct.field(default=None, pytree_node=False)
  missing_bond_params: tuple[int, ...] | None = struct.field(default=None, pytree_node=False)
  missing_angle_params: tuple[int, ...] | None = struct.field(default=None, pytree_node=False)

  scale_matrix_vdw: Any | None = None
  scale_matrix_elec: Any | None = None
  atom_res_index: Any | None = None
  # Per atom: row of the atom in the residue arrays (aatype, residue_index, ...), -1 for an atom
  # in no residue row (waters, ligands). None when unknown: a Full structure that was not parsed
  # with this field (e.g. built by hand) cannot be cropped by truncate_protein.
  atom_residue_rows: Any | None = None

  @property
  def n_models(self) -> int:
    """Models stacked on a leading axis, or 1.

    A multi-model Atom37/Atom14 parse is a model stack: coordinates
    (n_models, n_res, slots, 3), atom_mask (n_models, n_res, slots), with
    per-residue fields shared (debt #2355). Code that assumes one structure
    must check this.
    """
    c = self.coordinates
    return int(c.shape[0]) if c is not None and getattr(c, "ndim", 0) == 4 else 1

  def _require_single_model(self, what: str) -> None:
    if self.n_models > 1:
      msg = (
        f"{what}: this Protein stacks {self.n_models} models; select one first "
        "(OutputSpec(models=[k]), or index the leading axis)"
      )
      raise ValueError(msg)

  @property
  def num_atoms(self) -> int:
    """Number of atoms in ONE structure (all models of a stack share it)."""
    if self.atom_mask is not None:
      mask = self.atom_mask[0] if self.n_models > 1 else self.atom_mask
      return int(jnp.sum(mask))
    return int(self.coordinates.size / 3 / self.n_models)

  @property
  def num_protein_atoms(self) -> int:
    """Number of protein atoms."""
    if self.molecule_type is None:
      return self.num_atoms
    # Protein is 0
    return int(jnp.sum(self.molecule_type == 0))

  @property
  def atom_residue_ids(self) -> jnp.ndarray | np.ndarray:
    """Get the residue index for each atom."""
    if self.atom_res_index is not None:
      return self.atom_res_index
    # A model stack's flattened atoms are n_models x this; refuse to guess.
    self._require_single_model("atom_residue_ids")
    if self.format == "Atom37":
      return jnp.repeat(self.residue_index, 37)
    if self.format == "Atom14":
      return jnp.repeat(self.residue_index, 14)
    # For Flat/Full format, residue_index should already be per-atom
    return self.residue_index

  @property
  def coord_shape(self) -> tuple[int, ...]:
    """Get the shape of the coordinates."""
    return self.coordinates.shape

  def replace(self, **kwargs: Any) -> Protein:
    """Return a new Protein instance with the specified fields replaced."""
    return dataclasses.replace(self, **kwargs)

  def to_openmm_system(
    self,
    coulomb14scale: float | None = None,
    lj14scale: float | None = None,
    nonbonded_cutoff: float | None = None,
  ) -> Any:
    """Export the parameterized Protein as an OpenMM System (sprint 236 FR-23).

    Written: bonds, angles, torsions and impropers, nonbonded (charges, LJ,
    exclusions and the 1-4 rows in ``pairs_14``/``exception_14_params``), and
    CMAP when present (ff19SB). The 1-4 rows are already scaled, so the scale
    arguments are refused. ``constrained_bonds`` stay in ``bonds``: the system
    is unconstrained. Not exported: implicit solvent.

    Impropers match OpenMM's createSystem for the same file, energy and forces (FR-25, debt
    4378). The atom-order difference in docs/source/improper_torsions.rst applies here too: for
    files that list interchangeable atoms out of template order (ARG NH1/NH2 hydrogens, PHE and
    TYR ring atoms, LEU and VAL methyls, methylene hydrogens), some impropers are written in
    another order and their energies and forces can differ slightly.

    Args:
      coulomb14scale: Must be None; refused otherwise.
      lj14scale: Must be None; refused otherwise.
      nonbonded_cutoff: Cutoff in nm (CutoffNonPeriodic), or None for NoCutoff. Protein
        has no box field, so this export is never periodic.

    Returns:
      openmm.System.

    Raises:
      ValueError: no force-field parameters, unparameterized atoms, atoms with no partial
        charge (missing_charge_atoms), atoms with no Lennard-Jones entry
        (missing_nonbonded_atoms), atoms with no GBSA entry (missing_gbsa_atoms), an unknown
        status of any of these lists (None, as when the Protein was not parameterized by
        proxide), Urey-Bradley
        terms or virtual sites present, a scale argument given, or a partial or
        missing array the export needs.

    """
    from proxide.core.atomic_system import (
      AtomicConstants,
      AtomicState,
      AtomicSystem,
      MolecularTopology,
    )
    from proxide.core.projector import _build_openmm_system

    for name, value in (("coulomb14scale", coulomb14scale), ("lj14scale", lj14scale)):
      if value is not None:
        raise ValueError(
          f"Protein.to_openmm_system: {name} is refused; the 1-4 pairs of a Protein are "
          "already scaled (pairs_14, exception_14_params)"
        )

    parameter_fields = (
      self.charges,
      self.sigmas,
      self.epsilons,
      self.bond_params,
      self.angle_params,
      self.dihedral_params,
    )
    if all(p is None for p in parameter_fields):
      raise ValueError(
        "Protein.to_openmm_system: the Protein has no force-field parameters; parse it with "
        "parameterize_md=True and a force field"
      )
    if any(p is None for p in (self.charges, self.sigmas, self.epsilons)):
      raise ValueError(
        "Protein.to_openmm_system: charges, sigmas or epsilons are missing; the export would "
        "drop the nonbonded force"
      )
    for label, topology_field, param_field in (
      ("bonds", self.bonds, self.bond_params),
      ("angles", self.angles, self.angle_params),
      ("proper_dihedrals", self.proper_dihedrals, self.dihedral_params),
      ("impropers", self.impropers, self.improper_params),
    ):
      if (topology_field is None) != (param_field is None):
        raise ValueError(
          f"Protein.to_openmm_system: {label} and their parameters must both be present or both "
          "absent; the export would drop the term"
        )
    if self.unparameterized_atoms is not None and np.size(self.unparameterized_atoms):
      n_bad = np.size(self.unparameterized_atoms)
      raise ValueError(
        f"Protein.to_openmm_system: unparameterized_atoms is not empty ({n_bad} atoms); "
        "refusing to export atoms without parameters"
      )
    # Missing charges. Unknown (None) is refused, as for the template list below: a Protein
    # that did not come from the parameterizer, or lost its list in an operation, cannot show
    # that every charge is present. No charge in the force field (neither the winning
    # <NonbondedForce> entry nor the template) holds 0.0 in the charge array, a stand-in.
    if self.missing_charge_atoms is None:
      raise ValueError(
        "Protein.to_openmm_system: missing-charge status is unknown (the Protein was not "
        "parameterized by proxide, or lost its missing_charge_atoms list); re-parse with "
        "parameterize_md=True to check for missing charges"
      )
    if len(self.missing_charge_atoms):
      _raise_missing_charge_atoms(self, self.missing_charge_atoms)
    # Missing Lennard-Jones entries. Unknown (None) is refused, as the charge list is. A non-empty
    # list is refused too: sigma and epsilon hold 0.0 for those atoms, a stand-in, not a value.
    if self.missing_nonbonded_atoms is None:
      raise ValueError(
        "Protein.to_openmm_system: missing-nonbonded status is unknown (the Protein was not "
        "parameterized by proxide, or lost its missing_nonbonded_atoms list); re-parse with "
        "parameterize_md=True to check for missing Lennard-Jones entries"
      )
    if len(self.missing_nonbonded_atoms):
      _raise_missing_nonbonded_atoms(self, self.missing_nonbonded_atoms)
    # Missing GBSA entries. Unknown (None) is refused, as the lists above are. A non-empty list is
    # refused only for a file that has GBSA entries, which is the only way the list is non-empty.
    if self.missing_gbsa_atoms is None:
      raise ValueError(
        "Protein.to_openmm_system: missing-GBSA status is unknown (the Protein was not "
        "parameterized by proxide, or lost its missing_gbsa_atoms list); re-parse with "
        "parameterize_md=True to check for missing GBSA entries"
      )
    if len(self.missing_gbsa_atoms):
      _raise_missing_gbsa_atoms(self, self.missing_gbsa_atoms)
    # Missing template atoms. Unknown (None) is refused, not read as "none missing": a
    # Protein that did not come from the parameterizer, or from an older file, cannot show
    # that its residues are complete. The export does not fill absent atoms; it refuses.
    if self.missing_template_atoms is None:
      raise ValueError(
        "Protein.to_openmm_system: missing-atom status is unknown (the Protein was not "
        "parameterized by proxide, was cropped, or was read from an older file); re-parse with "
        "parameterize_md=True to check for missing atoms"
      )
    if len(self.missing_template_atoms):
      _raise_missing_template_atoms(self, self.missing_template_atoms)
    if self.urey_bradley_bonds is not None and np.size(self.urey_bradley_bonds):
      raise ValueError(
        "Protein.to_openmm_system: urey_bradley_bonds present; "
        "Urey-Bradley terms cannot be exported"
      )
    if self.virtual_site_def is not None and np.size(self.virtual_site_def):
      raise ValueError(
        "Protein.to_openmm_system: virtual_site_def present; "
        "virtual sites cannot be exported"
      )
    if (self.pairs_14 is None) != (self.exception_14_params is None):
      raise ValueError(
        "Protein.to_openmm_system: pairs_14 and exception_14_params "
        "must both be present or both absent"
      )
    if self.pairs_14 is None:
      # A Protein never derives 1-4 pairs: its scaled rows come from the force field.
      raise ValueError(
        "Protein.to_openmm_system: pairs_14 is missing; the 1-4 pairs cannot be written"
      )
    cmap_parts = (self.cmap_torsions, self.cmap_indices, self.cmap_energy_grids)
    n_cmap = sum(p is not None for p in cmap_parts)
    if 0 < n_cmap < len(cmap_parts):
      raise ValueError("Protein.to_openmm_system: CMAP arrays are partial")
    cmap = cmap_parts if n_cmap else None

    n_atoms = len(self.elements) if self.elements is not None else 0
    # Coordinates do not enter an OpenMM System; the shape placeholder is only for AtomicState.
    coords = (
      self.full_coordinates if self.full_coordinates is not None else np.zeros((n_atoms, 3))
    )
    system = AtomicSystem(
      topology=MolecularTopology(
        elements=self.elements,
        atom_names=self.atom_names,
        bonds=self.bonds,
        angles=self.angles,
        proper_dihedrals=self.proper_dihedrals,
        impropers=self.impropers,
      ),
      state=AtomicState(coordinates=coords),
      constants=AtomicConstants(
        charges=self.charges,
        sigmas=self.sigmas,
        epsilons=self.epsilons,
        bond_params=self.bond_params,
        angle_params=self.angle_params,
        dihedral_params=self.dihedral_params,
        improper_params=self.improper_params,
      ),
      atom_mask=self.full_atom_mask,
    )
    return _build_openmm_system(
      system,
      coulomb14scale=None,
      lj14scale=None,
      nonbonded_cutoff=nonbonded_cutoff,
      pairs_14=self.pairs_14,
      exception_14_params=self.exception_14_params,
      cmap=cmap,
    )

  def to_openmm_topology(self) -> Any:
    """Convert to OpenMM topology."""
    from types import SimpleNamespace

    from proxide.core.atomic_system import AtomicState, AtomicSystem, MolecularTopology
    from proxide.core.projector import project_to_openmm_topology

    # Ensure coordinates are not None
    coords = self.full_coordinates if self.full_coordinates is not None else jnp.zeros((0, 3))

    system = AtomicSystem(
      # The Protein's own per-atom elements and names: this was an empty
      # MolecularTopology(), so the projector treated every atom -- hydrogens
      # included -- as carbon (review #8). Formats with no per-atom
      # elements (Atom37/Atom14) now raise there instead.
      topology=MolecularTopology(elements=self.elements, atom_names=self.atom_names),
      state=AtomicState(coordinates=coords),
      atom_mask=self.full_atom_mask,
    )

    spec = SimpleNamespace(output_format_target="openmm_topology")
    return project_to_openmm_topology(system, spec)

  @classmethod
  def from_rust_dict(
    cls,
    rust_dict: dict,
    source: str | None = None,
    use_jax: bool = True,
    numbering: str | None = None,
  ) -> Protein:
    """Create a Protein instance directly from Rust parser output dictionary.

    This method converts the dictionary output from `_proxider.parse_structure` into
    a `Protein` dataclass, handling type conversion (JAX/NumPy) and reshaping for Atom37.

    Process:
        1.  **Detection**: Determine format (Atom37 vs Flat) based on coordinate shape.
        2.  **Conversion**: Convert all arrays to JAX or NumPy based on `use_jax`.
        3.  **Units**: Data arrives pre-converted from Rust based on ``OutputSpec.unit_system``.
            Default is Amber (Å + kcal/mol). No unit conversion is performed in Python.
        4.  **Reshaping**: If Atom37, reshape coordinates (N, 37, 3) and masks.
        5.  **Construction**: Populate the dataclass fields.

    Args:
        rust_dict: Dictionary returned by `_proxider.parse_structure()`.
        source: Optional source identifier (e.g., filename) for metadata.
        use_jax: If True, convert arrays to `jax.numpy` arrays.
                 If False, use `numpy` arrays.

    Returns:
        A formatted `Protein` dataclass instance.

    """
    num_residues = len(rust_dict["aatype"])

    raw_coords = rust_dict["coordinates"]
    raw_mask = rust_dict["atom_mask"]

    # A multi-model Atom37 parse stacks models: (n_models, n_res, 37, 3), with
    # an (n_models, n_res, 37) mask. Per-residue fields (aatype, residue_index,
    # chain_index) are shared -- Rust checks every model formats to the same
    # size. This used to be misread as "Full" (debt #2355).
    n_models = (
      int(raw_coords.shape[0])
      if raw_coords.ndim == 4 and raw_coords.shape[1] == num_residues
      else 1
    )
    if n_models > 1 and np.asarray(raw_mask).size * 3 != raw_coords.size:
      msg = (
        f"multi-model coordinates {raw_coords.shape} came with an atom_mask of "
        f"{np.asarray(raw_mask).size} entries; refusing to pair them"
      )
      raise ValueError(msg)

    # Only the Full formatter emits per-atom names. Its flat (n_atoms, 3) buffer must never be
    # read as Atom37/Atom14 just because n_atoms happens to equal num_residues * 37 or * 14
    # (e.g. one ALA plus a 9-atom ligand is 14 atoms over 1 residue). The shape checks below
    # stay the fallback for dicts without atom_names.
    is_full = rust_dict.get("atom_names") is not None
    is_atom37 = not is_full and (
      (raw_coords.ndim == 3 and raw_coords.shape[1] == 37)
      or (raw_coords.ndim == 4 and n_models > 1 and raw_coords.shape[2] == 37)
      or (raw_coords.ndim == 2 and raw_coords.size == num_residues * 37 * 3)
      or (raw_coords.ndim == 1 and raw_coords.size == num_residues * 37 * 3)
    )

    is_atom14 = not is_full and (
      (raw_coords.ndim == 3 and raw_coords.shape[1] == 14)
      or (raw_coords.ndim == 4 and n_models > 1 and raw_coords.shape[2] == 14)
      or (raw_coords.ndim == 2 and raw_coords.size == num_residues * 14 * 3)
      or (raw_coords.ndim == 1 and raw_coords.size == num_residues * 14 * 3)
    )

    def convert(x: Any, dtype: Any = None) -> Any:
      if use_jax:
        return jnp.asarray(x, dtype=dtype)
      return np.asarray(x, dtype=dtype)

    if is_atom37 or is_atom14:
      n_slots = 37 if is_atom37 else 14
      lead = (n_models,) if n_models > 1 else ()
      coordinates = raw_coords.reshape(*lead, num_residues, n_slots, 3)
      atom_mask_2d = np.asarray(raw_mask).reshape(*lead, num_residues, n_slots)

      def _per_slot(values: Any) -> Any:
        # Same layout as atom_mask_2d; a size mismatch raises here.
        if values is None:
          return None
        return convert(values, dtype=np.float32).reshape(*lead, num_residues, n_slots)

      if is_atom37:
        mask_ca = atom_mask_2d[..., atom_order["CA"]]
      else:
        # For Atom14, CA is also usually at index 1
        mask_ca = atom_mask_2d[..., 1]

      # Per residue, shared across models (Rust refuses models that disagree). Kept as a
      # plain list[str]: it is never passed through convert().
      insertion_codes = (
        None
        if rust_dict.get("insertion_codes") is None
        else validate_insertion_codes(rust_dict["insertion_codes"], num_residues)
      )

      return cls(
        coordinates=convert(coordinates, dtype=np.float32),
        aatype=convert(rust_dict["aatype"], dtype=np.int8),
        one_hot_sequence=convert(np.eye(21)[rust_dict["aatype"]]),
        residue_names=rust_dict.get("residue_names"),
        insertion_codes=insertion_codes,
        residue_file_rank=_file_rank(rust_dict.get("residue_file_rank"), convert),
        mask=convert(mask_ca, dtype=np.float32),
        residue_index=convert(rust_dict["residue_index"], dtype=np.int32),
        chain_index=convert(rust_dict["chain_index"], dtype=np.int32),
        atom_mask=convert(atom_mask_2d, dtype=np.float32),
        b_factors=_per_slot(rust_dict.get("b_factors")),
        occupancies=_per_slot(rust_dict.get("occupancies")),
        # Optional fields
        charges=convert(rust_dict["charges"]) if rust_dict.get("charges") is not None else None,
        radii=convert(rust_dict.get("radii") or rust_dict.get("gbsa_radii"), dtype=np.float32)
        if (rust_dict.get("radii") or rust_dict.get("gbsa_radii")) is not None
        else None,
        sigmas=convert(rust_dict.get("sigmas"), dtype=np.float32)
        if rust_dict.get("sigmas") is not None
        else None,
        epsilons=convert(rust_dict.get("epsilons"), dtype=np.float32)
        if rust_dict.get("epsilons") is not None
        else None,
        molecule_type=convert(rust_dict["molecule_type"])
        if rust_dict.get("molecule_type") is not None
        else None,
        atom_types=rust_dict.get("atom_types"),
        unparameterized_atoms=convert(rust_dict.get("unparameterized_atoms"))
        if rust_dict.get("unparameterized_atoms") is not None
        else None,
        bonds=convert(rust_dict["bonds"]) if rust_dict.get("bonds") is not None else None,
        bond_params=convert(rust_dict.get("bond_params"), dtype=np.float32)
        if rust_dict.get("bond_params") is not None
        else None,
        angles=convert(rust_dict["angles"]) if rust_dict.get("angles") is not None else None,
        angle_params=convert(rust_dict.get("angle_params"), dtype=np.float32)
        if rust_dict.get("angle_params") is not None
        else None,
        proper_dihedrals=convert(rust_dict["dihedrals"])
        if rust_dict.get("dihedrals") is not None
        else None,
        dihedral_params=convert(rust_dict.get("dihedral_params"), dtype=np.float32)
        if rust_dict.get("dihedral_params") is not None
        else None,
        impropers=convert(rust_dict["impropers"])
        if rust_dict.get("impropers") is not None
        else None,
        improper_params=convert(rust_dict.get("improper_params"), dtype=np.float32)
        if rust_dict.get("improper_params") is not None
        else None,
        vdw_features=convert(rust_dict["vdw_features"])
        if rust_dict.get("vdw_features") is not None
        else None,
        rbf_features=convert(rust_dict["rbf_features"])
        if rust_dict.get("rbf_features") is not None
        else None,
        neighbor_indices=convert(rust_dict["neighbor_indices"])
        if rust_dict.get("neighbor_indices") is not None
        else None,
        electrostatic_features=convert(rust_dict["electrostatic_features"])
        if rust_dict.get("electrostatic_features") is not None
        else None,
        format="Atom37",
        source=source,
        numbering=numbering,
        unread_force_field_elements=_unread_force_field_elements(rust_dict),
        # No vocabulary means the chain ids are unknown: None, not ["A", ...]
        # (debt #2354; writers then emit the PDB blank chain / raise for mmCIF).
        chain_ids=rust_dict.get("unique_chain_ids") or None,
        full_coordinates=convert(raw_coords, dtype=np.float32).reshape(-1, 3),
        full_atom_mask=convert(raw_mask, dtype=np.float32).flatten(),
        masses=convert(rust_dict["masses"]) if rust_dict.get("masses") is not None else None,
        constrained_bonds=convert(rust_dict.get("constrained_bonds"))
        if rust_dict.get("constrained_bonds") is not None
        else None,
        constrained_bond_lengths=convert(
          rust_dict.get("constrained_bond_lengths"), dtype=np.float32
        )
        if rust_dict.get("constrained_bond_lengths") is not None
        else None,
        gbsa_scales=convert(rust_dict.get("gbsa_scales"))
        if rust_dict.get("gbsa_scales") is not None
        else None,
        scaled_radii=convert(rust_dict.get("scaled_radii"), dtype=np.float32)
        if rust_dict.get("scaled_radii") is not None
        else None,
        urey_bradley_bonds=convert(rust_dict.get("urey_bradley_bonds"))
        if rust_dict.get("urey_bradley_bonds") is not None
        else None,
        urey_bradley_params=convert(rust_dict.get("urey_bradley_params"), dtype=np.float32)
        if rust_dict.get("urey_bradley_params") is not None
        else None,
        cmap_torsions=convert(rust_dict.get("cmap_torsions"))
        if rust_dict.get("cmap_torsions") is not None
        else None,
        cmap_energy_grids=convert(rust_dict.get("cmap_energy_grids"), dtype=np.float32)
        if rust_dict.get("cmap_energy_grids") is not None
        else None,
        cmap_indices=convert(rust_dict.get("cmap_indices"))
        if rust_dict.get("cmap_indices") is not None
        else None,
        virtual_site_def=convert(rust_dict.get("virtual_site_def"))
        if rust_dict.get("virtual_site_def") is not None
        else None,
        virtual_site_params=convert(rust_dict.get("virtual_site_params"))
        if rust_dict.get("virtual_site_params") is not None
        else None,
        atom_res_index=convert(rust_dict.get("atom_residue_ids"), dtype=np.int32)
        if rust_dict.get("atom_residue_ids") is not None
        else None,
        atom_residue_rows=convert(rust_dict.get("atom_residue_rows"), dtype=np.int32)
        if rust_dict.get("atom_residue_rows") is not None
        else None,
        coulomb14scale=rust_dict.get("coulomb14scale"),
        lj14scale=rust_dict.get("lj14scale"),
        unk_residues=tuple((int(i), str(n)) for i, n in rust_dict["unk_residues"])
        if rust_dict.get("unk_residues") is not None
        else None,
        unplaced_residues=tuple((int(i), str(n)) for i, n in rust_dict["unplaced_residues"])
        if rust_dict.get("unplaced_residues") is not None
        else None,
        missing_template_atoms=_missing_template_pairs(rust_dict.get("missing_template_atoms")),
        unmatched_template_residues=_unmatched_template_triples(
          rust_dict.get("unmatched_template_residues")
        ),
        missing_charge_atoms=_int_tuple_or_none(rust_dict.get("missing_charge_atoms")),
        missing_nonbonded_atoms=_int_tuple_or_none(rust_dict.get("missing_nonbonded_atoms")),
        missing_gbsa_atoms=_int_tuple_or_none(rust_dict.get("missing_gbsa_atoms")),
        missing_bond_params=_int_tuple_or_none(rust_dict.get("missing_bond_params")),
        missing_angle_params=_int_tuple_or_none(rust_dict.get("missing_angle_params")),
      )

    # Flat format (Full)
    atom_names = rust_dict.get("atom_names")
    # Elements come from the parser (the Full dict carries them since
    # debt #2353). If a dict lacks them they are unknown: None, never
    # re-derived here -- the old `name[0].upper() if name else "C"` read
    # "CL" as carbon, "NA" as nitrogen and an empty name as carbon (ledger
    # A1/A2/A5).
    elements = rust_dict.get("elements")

    # Slice parameters if they are padded (Match Atom37 count but format is Full)
    mask = convert(raw_mask, dtype=bool).flatten()
    n_atoms = mask.sum()

    def _slice_if_padded(val, dtype=None):
      if val is None:
        return None
      val = convert(val, dtype=dtype)
      if val is not None and val.shape[0] > n_atoms and val.shape[0] == len(mask):
        return val[mask]
      return val

    # Per-atom icodes and hetero follow the coordinates' padding rule, but icodes stay a
    # plain list[str] and hetero is cast to bool explicitly (never via _per_slot / float32).
    flat_mask = np.asarray(raw_mask, dtype=bool).ravel()
    n_atoms_int = int(flat_mask.sum())

    raw_codes = rust_dict.get("insertion_codes")
    insertion_codes = None
    if raw_codes is not None:
      codes = list(raw_codes)
      if len(codes) > n_atoms_int and len(codes) == flat_mask.size:
        codes = [c for c, keep in zip(codes, flat_mask, strict=True) if keep]
      insertion_codes = validate_insertion_codes(codes, n_atoms_int)

    raw_hetero = rust_dict.get("hetero")
    hetero = None
    if raw_hetero is not None:
      hetero_arr = np.asarray(raw_hetero)
      if len(hetero_arr) > n_atoms_int and len(hetero_arr) == flat_mask.size:
        hetero_arr = hetero_arr[flat_mask]
      hetero = validate_hetero(hetero_arr, n_atoms_int)

    return cls(
      coordinates=_slice_if_padded(raw_coords.reshape(-1, 3)),
      full_coordinates=_slice_if_padded(raw_coords.reshape(-1, 3)),
      aatype=convert(rust_dict["aatype"], dtype=np.int8),
      one_hot_sequence=convert(np.eye(21)[rust_dict["aatype"]]),
      mask=convert(np.ones(num_residues), dtype=np.float32),
      residue_index=_slice_if_padded(rust_dict["residue_index"], dtype=np.int32),
      chain_index=_slice_if_padded(rust_dict["chain_index"], dtype=np.int32),
      atom_mask=_slice_if_padded(raw_mask, dtype=np.float32),
      elements=elements,
      atom_names=atom_names,
      res_names=rust_dict.get("res_names"),
      atom_chain_ids=rust_dict.get("atom_chain_ids"),
      b_factors=_slice_if_padded(rust_dict.get("b_factors"), dtype=np.float32),
      occupancies=_slice_if_padded(rust_dict.get("occupancies"), dtype=np.float32),
      insertion_codes=insertion_codes,
      residue_file_rank=_file_rank(rust_dict.get("residue_file_rank"), convert),
      hetero=hetero,
      charges=_slice_if_padded(rust_dict.get("charges")),
      radii=_slice_if_padded(
        rust_dict.get("radii") or rust_dict.get("gbsa_radii"), dtype=np.float32
      ),
      sigmas=_slice_if_padded(rust_dict.get("sigmas"), dtype=np.float32),
      epsilons=_slice_if_padded(rust_dict.get("epsilons"), dtype=np.float32),
      molecule_type=convert(rust_dict["molecule_type"])
      if rust_dict.get("molecule_type") is not None
      else None,
      atom_types=rust_dict.get("atom_types"),
      unparameterized_atoms=convert(rust_dict.get("unparameterized_atoms"))
      if rust_dict.get("unparameterized_atoms") is not None
      else None,
      missing_template_atoms=_missing_template_pairs(rust_dict.get("missing_template_atoms")),
      unmatched_template_residues=_unmatched_template_triples(
        rust_dict.get("unmatched_template_residues")
      ),
      missing_charge_atoms=_int_tuple_or_none(rust_dict.get("missing_charge_atoms")),
      missing_nonbonded_atoms=_int_tuple_or_none(rust_dict.get("missing_nonbonded_atoms")),
      missing_gbsa_atoms=_int_tuple_or_none(rust_dict.get("missing_gbsa_atoms")),
      missing_bond_params=_int_tuple_or_none(rust_dict.get("missing_bond_params")),
      missing_angle_params=_int_tuple_or_none(rust_dict.get("missing_angle_params")),
      bonds=convert(rust_dict["bonds"]) if rust_dict.get("bonds") is not None else None,
      bond_params=convert(rust_dict.get("bond_params"), dtype=np.float32)
      if rust_dict.get("bond_params") is not None
      else None,
      angles=convert(rust_dict["angles"]) if rust_dict.get("angles") is not None else None,
      angle_params=convert(rust_dict.get("angle_params"), dtype=np.float32)
      if rust_dict.get("angle_params") is not None
      else None,
      proper_dihedrals=convert(rust_dict["dihedrals"])
      if rust_dict.get("dihedrals") is not None
      else None,
      dihedral_params=convert(rust_dict.get("dihedral_params"), dtype=np.float32)
      if rust_dict.get("dihedral_params") is not None
      else None,
      impropers=convert(rust_dict["impropers"]) if rust_dict.get("impropers") is not None else None,
      improper_params=convert(rust_dict.get("improper_params"), dtype=np.float32)
      if rust_dict.get("improper_params") is not None
      else None,
      vdw_features=convert(rust_dict["vdw_features"])
      if rust_dict.get("vdw_features") is not None
      else None,
      rbf_features=convert(rust_dict["rbf_features"])
      if rust_dict.get("rbf_features") is not None
      else None,
      electrostatic_features=convert(rust_dict["electrostatic_features"])
      if rust_dict.get("electrostatic_features") is not None
      else None,
      format="Full",
      source=source,
      numbering=numbering,
      unread_force_field_elements=_unread_force_field_elements(rust_dict),
      chain_ids=rust_dict.get("unique_chain_ids") or None,
      masses=_slice_if_padded(rust_dict.get("masses")),
      constrained_bonds=convert(rust_dict.get("constrained_bonds"))
      if rust_dict.get("constrained_bonds") is not None
      else None,
      constrained_bond_lengths=convert(rust_dict.get("constrained_bond_lengths"), dtype=np.float32)
      if rust_dict.get("constrained_bond_lengths") is not None
      else None,
      gbsa_scales=_slice_if_padded(rust_dict.get("gbsa_scales")),
      scaled_radii=_slice_if_padded(rust_dict.get("scaled_radii"), dtype=np.float32),
      urey_bradley_bonds=convert(rust_dict.get("urey_bradley_bonds"))
      if rust_dict.get("urey_bradley_bonds") is not None
      else None,
      urey_bradley_params=convert(rust_dict.get("urey_bradley_params"), dtype=np.float32)
      if rust_dict.get("urey_bradley_params") is not None
      else None,
      cmap_torsions=convert(rust_dict.get("cmap_torsions"))
      if rust_dict.get("cmap_torsions") is not None
      else None,
      cmap_energy_grids=convert(rust_dict.get("cmap_energy_grids"), dtype=np.float32)
      if rust_dict.get("cmap_energy_grids") is not None
      else None,
      cmap_indices=convert(rust_dict.get("cmap_indices"))
      if rust_dict.get("cmap_indices") is not None
      else None,
      virtual_site_def=convert(rust_dict.get("virtual_site_def"))
      if rust_dict.get("virtual_site_def") is not None
      else None,
      virtual_site_params=convert(rust_dict.get("virtual_site_params"))
      if rust_dict.get("virtual_site_params") is not None
      else None,
      pairs_14=convert(rust_dict.get("pairs_14"), dtype=np.int32)
      if rust_dict.get("pairs_14") is not None
      else None,
      exception_14_params=convert(rust_dict.get("exception_14_params"), dtype=np.float32)
      if rust_dict.get("exception_14_params") is not None
      else None,
      atom_res_index=convert(rust_dict.get("atom_residue_ids"), dtype=np.int32)
      if rust_dict.get("atom_residue_ids") is not None
      else None,
      atom_residue_rows=convert(rust_dict.get("atom_residue_rows"), dtype=np.int32)
      if rust_dict.get("atom_residue_rows") is not None
      else None,
      coulomb14scale=rust_dict.get("coulomb14scale"),
      lj14scale=rust_dict.get("lj14scale"),
      scale_matrix_vdw=convert(rust_dict.get("scale_matrix_vdw"))
      if rust_dict.get("scale_matrix_vdw") is not None
      else None,
      scale_matrix_elec=convert(rust_dict.get("scale_matrix_elec"))
      if rust_dict.get("scale_matrix_elec") is not None
      else None,
    )


# Keep AtomicSystem import for backward compat type hints

ProteinStream = Generator[Protein, None, None]
"""Generator yielding Protein instances."""

ProteinBatch = Sequence[Protein]
"""Sequence of Protein instances."""

OligomerType = Literal["monomer", "heteromer", "homooligomer", "tied_homooligomer"]
