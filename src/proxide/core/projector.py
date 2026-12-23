"""System projection interface for converting AtomicSystem to various formats.

This module provides:
- MPNNBatch: Training-ready batch structure for PrxteinMPNN
- Projection functions to convert AtomicSystem to different output formats
- Registry pattern for extensible format support
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Protocol

import numpy as np
from flax.struct import dataclass

if TYPE_CHECKING:
  from proxide.core.atomic_system import AtomicSystem

from proxide.core.types import (
  NeighborIndices,
  PerAtomChainIndex,
  PhysicsFeatures,
  ProteinSequence,
  RBFFeatures,
  ResidueIndex,
  ResidueMask,
)


class OutputSpec(Protocol):
  """Protocol for output format specifications."""

  # TODO: Allow for custom registration and use of specification functions within a Protocol.
  output_format_target: str


@dataclass
class MPNNBatch:
  """Training-ready batch for PrxteinMPNN.

  This is the canonical output format for training. It contains per-residue
  data with all derived features pre-computed. No coordinates are stored
  since RBF features encode geometric information directly.

  This structure is designed for efficient padding and batching since all
  fields are required (no Optional nesting) except physics_features.

  Attributes:
    aatype: Amino acid type for each residue (0-20). Shape (N_res,).
    residue_index: PDB residue numbering. Shape (N_res,).
    chain_index: Chain identifier per residue. Shape (N_res,).
    mask: Validity mask. 1.0=valid residue, 0.0=padding. Shape (N_res,).
    rbf_features: RBF distance features encoding backbone geometry.
      Shape (N_res, K_neighbors, F_rbf).
    neighbor_indices: Indices of K-nearest neighbors per residue.
      Shape (N_res, K_neighbors).
    physics_features: Combined electrostatic and vdW features. Optional.
      Shape (N_res, F_phys).

  Note:
    Coordinates are NOT included. Use rbf_features for geometric encoding.
    For coordinate-based operations (noising, sampling), use AtomicSystem directly.

  """

  aatype: ProteinSequence
  residue_index: ResidueIndex
  chain_index: PerAtomChainIndex
  mask: ResidueMask
  rbf_features: RBFFeatures
  neighbor_indices: NeighborIndices
  physics_features: PhysicsFeatures | None = None


# Registry of projector functions
_PROJECTORS: dict[str, Any] = {}


def register_projector(format_key: str):
  """Decorator to register a projector function.

  Args:
    format_key: String identifier for the output format.

  Returns:
    Decorator function.

  Example:
    >>> @register_projector("my_format")
    ... def project_my_format(system, spec):
    ...     return MyFormat(...)

  """

  def decorator(fn):
    _PROJECTORS[format_key] = fn
    return fn

  return decorator


def project(system: AtomicSystem, spec: OutputSpec) -> Any:
  """Project AtomicSystem to target format based on spec.

  Args:
    system: The AtomicSystem to project.
    spec: OutputSpec with output_format_target field.

  Returns:
    Projected output in the requested format.

  Raises:
    ValueError: If output format is not registered.

  """
  key = spec.output_format_target
  if key not in _PROJECTORS:
    msg = f"Unknown output format: {key}. Available: {list(_PROJECTORS.keys())}"
    raise ValueError(msg)
  return _PROJECTORS[key](system, spec)


@register_projector("mpnn")
def project_to_mpnn(system: AtomicSystem, spec: OutputSpec) -> MPNNBatch:
  """Project AtomicSystem to MPNNBatch for training.

  This function:
  1. Filters to protein atoms (molecule_type == 0)
  2. Groups atoms by residue to get per-residue features
  3. Computes RBF features from backbone geometry (via Rust)
  4. Computes physics features if requested

  Args:
    system: AtomicSystem with per-atom data.
    spec: OutputSpec controlling feature computation.

  Returns:
    MPNNBatch ready for training.

  Note:
    For best performance, use the Rust backend via:
    proxide._proxider.project_to_mpnn_batch()

  """
  # TODO: Implement full projection logic
  # For now, this is a placeholder that will be implemented with Rust backend
  raise NotImplementedError(
    "project_to_mpnn requires Rust backend. Use proxide._proxider.project_to_mpnn_batch() directly."
  )


@dataclass
class OpenMMSpec:
  """Specification for OpenMM projection."""

  output_format_target: str = "openmm"
  coulomb14scale: float = 1.0
  lj14scale: float = 1.0


def _require_elements(system: AtomicSystem, n_atoms: int, fn_name: str) -> list[str]:
  """One element symbol per projected atom, or a ValueError -- never carbon."""
  elements = system.topology.elements
  if not elements:
    raise ValueError(
      f"{fn_name}: the system has no element symbols; refusing to treat every atom as carbon"
    )
  if len(elements) != n_atoms:
    raise ValueError(f"{fn_name}: {len(elements)} element symbols for {n_atoms} atoms")
  return [str(e) for e in elements]


def _omm_element(symbol: str, index: int) -> Any:
  """OpenMM's Element for ``symbol`` (any case), or a ValueError naming the atom."""
  from openmm.app import Element

  try:
    return Element.getBySymbol(symbol.strip().capitalize())
  except KeyError as e:
    raise ValueError(f"atom {index}: unknown element symbol {symbol!r}") from e


_KJ_PER_KCAL = 4.184
_NM_PER_ANGSTROM = 0.1


def _finite(name: str, arr: np.ndarray) -> np.ndarray:
  if not np.all(np.isfinite(arr)):
    raise ValueError(f"{name}: non-finite value; the OpenMM export does not fill unknowns")
  return arr


def _index_array(name: str, idx: Any, width: int, n_atoms: int) -> np.ndarray:
  """Atom-index rows of a fixed width, each index inside the system."""
  arr = np.asarray(idx, dtype=np.int64)
  if arr.size == 0:
    return arr.reshape(0, width)
  if arr.ndim != 2 or arr.shape[1] != width:
    raise ValueError(f"{name}: expected rows of {width} atom indices, got shape {arr.shape}")
  if arr.min() < 0 or arr.max() >= n_atoms:
    raise ValueError(f"{name}: atom index out of range for {n_atoms} atoms")
  return arr


def _per_row_terms(name: str, params: Any, n_rows: int) -> np.ndarray:
  """Torsion parameters as (n_rows, n_terms, 3): periodicity, phase (rad), k (kcal/mol)."""
  arr = _finite(name, np.asarray(params, dtype=float))
  if arr.ndim == 2 and arr.shape == (n_rows, 3):
    arr = arr[:, None, :]
  if arr.ndim != 3 or arr.shape[0] != n_rows or arr.shape[2] != 3:
    raise ValueError(
      f"{name}: expected {n_rows} rows of (periodicity, phase, k), got shape {arr.shape}"
    )
  return arr


def _torsion_force(name: str, idx: Any, params: Any, n_atoms: int) -> Any:
  """PeriodicTorsionForce for one torsion list, or None when the list is empty.

  An all-zero term (periodicity 0, phase 0, k 0) is padding and is skipped. A term
  with k = 0 and a real periodicity is written, adds no energy, and is not an error.
  """
  from openmm import PeriodicTorsionForce
  from openmm import unit as u

  if idx is None:
    return None
  atoms = _index_array(name, idx, 4, n_atoms)
  if len(atoms) == 0:
    return None
  if params is None:
    raise ValueError(f"{name}: {len(atoms)} torsions but no torsion parameters")
  terms = _per_row_terms(f"{name} parameters", params, len(atoms))
  force = PeriodicTorsionForce()
  for row, row_terms in zip(atoms, terms, strict=True):
    for periodicity, phase, k in row_terms:
      if periodicity == 0.0 and phase == 0.0 and k == 0.0:
        continue  # padding after the last real term of a row
      if periodicity < 1.0 or periodicity != int(periodicity):
        raise ValueError(
          f"{name}: periodicity {periodicity} for atoms {row.tolist()} is not a positive integer"
        )
      a, b, c, d = (int(x) for x in row)
      force.addTorsion(
        a,
        b,
        c,
        d,
        int(periodicity),
        float(phase) * u.radian,
        float(k) * _KJ_PER_KCAL * u.kilojoule_per_mole,
      )
  return force if force.getNumTorsions() else None


def _bond_angle_forces(topology: Any, constants: Any, n_atoms: int) -> list[Any]:
  """HarmonicBondForce and HarmonicAngleForce. Units: bonds in Angstrom, angles in radians."""
  from openmm import HarmonicAngleForce, HarmonicBondForce
  from openmm import unit as u

  out = []
  if topology.bonds is not None and np.asarray(topology.bonds).size:
    bonds = _index_array("bonds", topology.bonds, 2, n_atoms)
    if constants is None or constants.bond_params is None:
      raise ValueError(f"bonds: {len(bonds)} bonds but no bond_params")
    params = _finite("bond_params", np.asarray(constants.bond_params, dtype=float))
    if params.shape != (len(bonds), 2):
      raise ValueError(f"bond_params: expected ({len(bonds)}, 2), got {params.shape}")
    if np.any(params[:, 0] <= 0.0):
      bad = int(np.flatnonzero(params[:, 0] <= 0.0)[0])
      raise ValueError(
        f"bond_params: bond {bonds[bad].tolist()} has length {params[bad, 0]}; a zero row marks a "
        "missing parameter"
      )
    force = HarmonicBondForce()
    for (i, j), (length, k) in zip(bonds, params, strict=True):
      # length: Angstrom -> nm; k: kcal/mol/Angstrom^2 -> kJ/mol/nm^2
      force.addBond(
        int(i),
        int(j),
        float(length) * _NM_PER_ANGSTROM * u.nanometer,
        float(k) * _KJ_PER_KCAL * 100.0 * u.kilojoule_per_mole / u.nanometer**2,
      )
    out.append(force)
  if topology.angles is not None and np.asarray(topology.angles).size:
    angles = _index_array("angles", topology.angles, 3, n_atoms)
    if constants is None or constants.angle_params is None:
      raise ValueError(f"angles: {len(angles)} angles but no angle_params")
    params = _finite("angle_params", np.asarray(constants.angle_params, dtype=float))
    if params.shape != (len(angles), 2):
      raise ValueError(f"angle_params: expected ({len(angles)}, 2), got {params.shape}")
    # The parser writes [0, 0] for an angle it could not parameterize (md_params.rs). Only that
    # all-zero row is refused. theta0 = 0 with k > 0 is a real term. A linear reference angle
    # is stored as float32 pi, which is slightly above np.pi, so the upper bound has a tolerance.
    missing = (params[:, 0] == 0.0) & (params[:, 1] == 0.0)
    if np.any(missing):
      bad = int(np.flatnonzero(missing)[0])
      raise ValueError(
        f"angle_params: angle {angles[bad].tolist()} has the all-zero row the parser writes for a "
        "missing parameter"
      )
    out_of_range = (params[:, 0] < 0.0) | (params[:, 0] > np.pi + 1e-6)
    if np.any(out_of_range):
      bad = int(np.flatnonzero(out_of_range)[0])
      raise ValueError(
        f"angle_params: angle {angles[bad].tolist()} has theta {params[bad, 0]} rad, "
        "outside [0, pi]"
      )
    force = HarmonicAngleForce()
    for (i, j, k_), (theta, k) in zip(angles, params, strict=True):
      # theta: radians (as stored); k: kcal/mol/rad^2 -> kJ/mol/rad^2
      force.addAngle(
        int(i),
        int(j),
        int(k_),
        float(theta) * u.radian,
        float(k) * _KJ_PER_KCAL * u.kilojoule_per_mole / u.radian**2,
      )
    out.append(force)
  return out


def _cmap_force(cmap: tuple[Any, Any, Any], n_atoms: int) -> Any:
  """CMAPTorsionForce from (torsions (M,5), map index (M,), grids (G,S,S) in kcal/mol).

  Grids are written row-major, which is OpenMM's addMap layout; the conversion
  to kJ/mol is the only change. Checked against OpenMM's own CMAP maps for ff19SB.
  """
  from openmm import CMAPTorsionForce

  torsions, map_index, grids = cmap
  grids = _finite("cmap_energy_grids", np.asarray(grids, dtype=float))
  if grids.ndim != 3 or grids.shape[1] != grids.shape[2]:
    raise ValueError(f"cmap_energy_grids: expected (G, S, S), got {grids.shape}")
  atoms = _index_array("cmap_torsions", torsions, 5, n_atoms)
  map_index = np.asarray(map_index, dtype=np.int64).reshape(-1)
  if len(map_index) != len(atoms):
    raise ValueError(f"cmap_indices: {len(map_index)} entries for {len(atoms)} CMAP torsions")
  if len(map_index) and (map_index.min() < 0 or map_index.max() >= len(grids)):
    raise ValueError(f"cmap_indices: map index outside the {len(grids)} grids")
  force = CMAPTorsionForce()
  for grid in grids:
    force.addMap(grid.shape[0], [float(x) * _KJ_PER_KCAL for x in grid.reshape(-1)])
  for m, (c0, n, ca, c, n1) in zip(map_index, atoms, strict=True):
    # phi = (C-1, N, CA, C), psi = (N, CA, C, N+1)
    force.addTorsion(int(m), int(c0), int(n), int(ca), int(c), int(n), int(ca), int(c), int(n1))
  return force


def _pairs_at_bond_distance(n_atoms: int, bonds: Any, distance: int) -> set[tuple[int, int]]:
  """Unordered atom pairs whose shortest bond path has exactly ``distance`` bonds.

  Distance 2 gives the 1-3 pairs and distance 3 the 1-4 pairs.
  """
  adjacency: list[set[int]] = [set() for _ in range(n_atoms)]
  for i, j in _index_array("bonds", bonds, 2, n_atoms):
    adjacency[int(i)].add(int(j))
    adjacency[int(j)].add(int(i))
  pairs: set[tuple[int, int]] = set()
  for start in range(n_atoms):
    depth = {start: 0}
    frontier = [start]
    for level in range(1, distance + 1):
      nxt: list[int] = []
      for atom in frontier:
        for neighbour in adjacency[atom]:
          if neighbour not in depth:
            depth[neighbour] = level
            nxt.append(neighbour)
      frontier = nxt
    pairs.update((start, t) for t, d in depth.items() if d == distance and t > start)
  return pairs


def _exclusions_and_14(
  n_atoms: int,
  topology: Any,
  coulomb14scale: float | None,
  lj14scale: float | None,
  charges: np.ndarray,
  sigmas: np.ndarray,
  epsilons: np.ndarray,
  pairs_14: Any,
  exception_14_params: Any,
  derive_14: bool,
) -> tuple[set[tuple[int, int]], dict[tuple[int, int], tuple[float, float, float]]]:
  """One exception per pair: 1-2 and 1-3 pairs are excluded and win over any 1-4 pair.

  1-4 pairs come from explicit rows (already scaled, Protein), or with
  ``derive_14`` (AtomicSystem) from the bond graph and the proper-dihedral ends,
  with the scales applied. A pair reached twice is written once; two rows for one
  pair must agree.
  """
  excluded: set[tuple[int, int]] = set()
  if topology.bonds is not None:
    for i, j in _index_array("bonds", topology.bonds, 2, n_atoms):
      excluded.add((min(i, j), max(i, j)))
  if topology.angles is not None:
    for i, _, k in _index_array("angles", topology.angles, 3, n_atoms):
      excluded.add((min(i, k), max(i, k)))
  if topology.bonds is not None:
    excluded |= _pairs_at_bond_distance(n_atoms, topology.bonds, 2)

  fourteen: dict[tuple[int, int], tuple[float, float, float]] = {}

  def _add(pair: tuple[int, int], value: tuple[float, float, float]) -> None:
    if pair in excluded:
      return
    if pair in fourteen and not np.allclose(fourteen[pair], value, rtol=0.0, atol=0.0):
      raise ValueError(f"1-4 pair {pair} has two different parameter rows")
    fourteen[pair] = value

  if pairs_14 is not None:
    rows = _index_array("pairs_14", pairs_14, 2, n_atoms)
    params = _finite("exception_14_params", np.asarray(exception_14_params, dtype=float))
    if params.shape != (len(rows), 3):
      raise ValueError(f"exception_14_params: expected ({len(rows)}, 3), got {params.shape}")
    for (i, j), (qq, sig, eps) in zip(rows, params, strict=True):
      # chargeProd (e^2), sigma (Angstrom), epsilon (kcal/mol) -> OpenMM units
      _add(
        (min(i, j), max(i, j)),
        (float(qq), float(sig) * _NM_PER_ANGSTROM, float(eps) * _KJ_PER_KCAL),
      )
  elif derive_14:
    # Without explicit rows: every pair three bonds apart, plus the ends of each proper
    # dihedral (a dihedral with no bond graph still gives its 1-4 pair).
    cs = 1.0 if coulomb14scale is None else float(coulomb14scale)
    ls = 1.0 if lj14scale is None else float(lj14scale)
    derived: set[tuple[int, int]] = set()
    if topology.bonds is not None:
      derived |= _pairs_at_bond_distance(n_atoms, topology.bonds, 3)
    if topology.proper_dihedrals is not None:
      for i, _, _, l_ in _index_array("proper_dihedrals", topology.proper_dihedrals, 4, n_atoms):
        derived.add((min(int(i), int(l_)), max(int(i), int(l_))))
    for i, l_ in sorted(derived):
      sig = 0.5 * (sigmas[i] + sigmas[l_]) * _NM_PER_ANGSTROM
      eps = np.sqrt(epsilons[i] * epsilons[l_]) * ls * _KJ_PER_KCAL
      _add((i, l_), (float(charges[i] * charges[l_] * cs), float(sig), float(eps)))
  return excluded, fourteen


def _build_openmm_system(
  system: AtomicSystem,
  *,
  coulomb14scale: float | None,
  lj14scale: float | None,
  nonbonded_cutoff: float | None,
  pairs_14: Any = None,
  exception_14_params: Any = None,
  cmap: tuple[Any, Any, Any] | None = None,
  derive_14: bool = False,
) -> Any:
  """Shared builder for AtomicSystem and Protein. Refuses rather than fills in values."""
  from openmm import NonbondedForce, System, Vec3
  from openmm import unit as u

  if nonbonded_cutoff is not None and not (np.isfinite(nonbonded_cutoff) and nonbonded_cutoff > 0):
    raise ValueError(f"nonbonded_cutoff must be a positive length in nm, got {nonbonded_cutoff!r}")

  coords = np.asarray(system.state.coordinates)
  if system.atom_mask is not None and not np.all(np.asarray(system.atom_mask) > 0.5):
    raise ValueError("atom_mask has padding atoms; the OpenMM export needs every atom valid")
  n_atoms = len(coords)
  if n_atoms == 0:
    raise ValueError("Cannot create OpenMM system with zero atoms")

  topology = system.topology
  omm_system = System()
  # Element masses. Every atom needs a known element; see _require_elements.
  for i, elem in enumerate(_require_elements(system, n_atoms, "project_to_openmm_system")):
    omm_system.addParticle(_omm_element(elem, i).mass)

  constants = system.constants
  names = ("charges", "sigmas", "epsilons")
  values = [getattr(constants, name, None) if constants is not None else None for name in names]
  missing = [name for name, v in zip(names, values, strict=True) if v is None]
  if missing and len(missing) < len(names):
    raise ValueError(f"nonbonded parameters are partial: missing {', '.join(missing)}")

  if not missing:
    charges, sigmas, epsilons = (
      _finite(name, np.asarray(v, dtype=float).reshape(-1))
      for name, v in zip(names, values, strict=True)
    )
    for name, arr in zip(names, (charges, sigmas, epsilons), strict=True):
      if len(arr) != n_atoms:
        raise ValueError(f"{name}: {len(arr)} values for {n_atoms} atoms")
    nonbonded = NonbondedForce()
    if system.state.box_vectors is None and nonbonded_cutoff is None:
      nonbonded.setNonbondedMethod(NonbondedForce.NoCutoff)
    elif system.state.box_vectors is None:
      nonbonded.setNonbondedMethod(NonbondedForce.CutoffNonPeriodic)
      nonbonded.setCutoffDistance(nonbonded_cutoff * u.nanometer)
    else:
      nonbonded.setNonbondedMethod(NonbondedForce.CutoffPeriodic)
      # OpenMM's own default cutoff when none is given.
      cutoff = 1.0 if nonbonded_cutoff is None else nonbonded_cutoff
      nonbonded.setCutoffDistance(cutoff * u.nanometer)
    # The reaction-field dielectric is left at OpenMM's default, 78.3: a fresh NonbondedForce
    # has it, and openmm/app/forcefield.py (createSystem) does not change it for these systems.
    for q, s, e in zip(charges, sigmas, epsilons, strict=True):
      nonbonded.addParticle(float(q), float(s) * _NM_PER_ANGSTROM * u.nanometer,
                            float(e) * _KJ_PER_KCAL * u.kilojoule_per_mole)
    excluded, fourteen = _exclusions_and_14(
      n_atoms, topology, coulomb14scale, lj14scale, charges, sigmas, epsilons,
      pairs_14, exception_14_params, derive_14,
    )
    for i, j in sorted(excluded):
      nonbonded.addException(i, j, 0.0, 0.0, 0.0)
    for (i, j), (qq, sig, eps) in sorted(fourteen.items()):
      nonbonded.addException(i, j, qq, sig, eps)
    omm_system.addForce(nonbonded)

  box = system.state.box_vectors
  if box is not None:
    vectors = _finite("box_vectors", np.asarray(box, dtype=float))
    if vectors.shape != (3, 3):
      raise ValueError(f"box_vectors: expected (3, 3), got {vectors.shape}")
    # Box vectors are in Angstrom, like the coordinates.
    omm_system.setDefaultPeriodicBoxVectors(
      *[Vec3(*(row * _NM_PER_ANGSTROM)) * u.nanometer for row in vectors]
    )

  for force in _bond_angle_forces(topology, constants, n_atoms):
    omm_system.addForce(force)

  # Torsion and improper params are radians (phase) and kcal/mol (k), as stored.
  proper = _torsion_force(
    "proper_dihedrals",
    topology.proper_dihedrals,
    None if constants is None else constants.dihedral_params,
    n_atoms,
  )
  if proper is not None:
    omm_system.addForce(proper)
  improper = _torsion_force(
    "impropers",
    topology.impropers,
    None if constants is None else constants.improper_params,
    n_atoms,
  )
  if improper is not None:
    omm_system.addForce(improper)

  if cmap is not None and np.asarray(cmap[1]).size:
    omm_system.addForce(_cmap_force(cmap, n_atoms))
  return omm_system


@register_projector("openmm")
def project_to_openmm_system(
    system: AtomicSystem,
    spec: OpenMMSpec | None = None,
    *,
    nonbonded_cutoff: float | None = None,
) -> Any:
  """Project AtomicSystem to an OpenMM System.

  Units in: Angstrom (coordinates, box, sigmas, bond lengths), kcal/mol (epsilons,
  bond and angle k, torsion k), radians (angles, phases), e (charges). Units out:
  OpenMM's nm, kJ/mol, radians.

  Nonbonded exceptions: 1-2 and 1-3 pairs (bond graph and angle list) are excluded.
  1-4 pairs are the pairs three bonds apart in the bond graph plus the ends of each
  proper dihedral, scaled by ``spec.coulomb14scale`` and ``spec.lj14scale``. A pair
  reached more than once is written once. Charges, sigmas and epsilons must all be
  present or all absent (no NonbondedForce). CMAP is refused: AtomicSystem has no
  CMAP grids to export.

  Torsions: a term with periodicity 0, phase 0 and k 0 is padding and is skipped. A
  term with k = 0 and a real periodicity is valid OpenMM and is written; it adds no
  energy.

  Box: with ``state.box_vectors`` the method is CutoffPeriodic and the box is set (Angstrom,
  like the coordinates). The cutoff is ``nonbonded_cutoff`` (nm), or OpenMM's own default of
  1.0 nm when none is given. Without a box it is NoCutoff, or CutoffNonPeriodic when
  ``nonbonded_cutoff`` is given.

  Args:
    system: AtomicSystem with topology and constants.
    spec: OpenMMSpec with the 1-4 scaling factors (default 1.0 each).
    nonbonded_cutoff: Cutoff in nm, or None for no cutoff.

  Returns:
    openmm.System with forces configured.

  Raises:
    ValueError: a parameter is missing, partial, non-finite, or out of range.
    TypeError: an unknown keyword argument.

  """
  try:
    import openmm  # noqa: F401
  except ImportError as e:
    raise ImportError(
      "OpenMM is required for MD parameterization. Install with: micromamba install openmm"
    ) from e

  has_cmap_grid = system.constants is not None and system.constants.cmap_grid is not None
  if system.topology.cmap_indices is not None or has_cmap_grid:
    # AtomicSystem has no CMAP path: exporting without it would drop the term silently.
    raise ValueError(
      "AtomicSystem.to_openmm_system: CMAP terms are not exported from AtomicSystem; "
      "use Protein.to_openmm_system, which carries the CMAP grids"
    )
  coulomb14scale = spec.coulomb14scale if spec is not None else 1.0
  lj14scale = spec.lj14scale if spec is not None else 1.0
  return _build_openmm_system(
    system,
    coulomb14scale=coulomb14scale,
    lj14scale=lj14scale,
    nonbonded_cutoff=nonbonded_cutoff,
    derive_14=True,
  )


@register_projector("openmm_topology")
def project_to_openmm_topology(system: AtomicSystem, spec: OutputSpec) -> Any:
  """Project AtomicSystem to OpenMM Topology.

  Args:
    system: AtomicSystem with topology info.
    spec: OutputSpec (unused).

  Returns:
    openmm.app.Topology.

  """
  try:
    from openmm.app import Topology
  except ImportError as e:
    raise ImportError(
      "OpenMM is required. Install with: conda install -c conda-forge openmm",
    ) from e

  import numpy as np

  topology = Topology()
  chain = topology.addChain()

  mask = np.asarray(system.atom_mask) if system.atom_mask is not None else np.ones(system.num_atoms)
  mask = mask > 0.5
  n_atoms = int(np.sum(mask))

  if n_atoms == 0:
    return topology

  residue = topology.addResidue("UNK", chain)
  elements = _require_elements(system, n_atoms, "project_to_openmm_topology")
  atom_names = system.topology.atom_names or [f"A{i}" for i in range(n_atoms)]

  atoms = []
  atom_idx = 0
  for i in range(len(mask)):
    if mask[i]:
      # No carbon stand-in for a missing or unknown element (review #8).
      elem = _omm_element(elements[atom_idx], atom_idx)
      name = atom_names[atom_idx] if atom_idx < len(atom_names) else f"A{atom_idx}"
      atom = topology.addAtom(name, elem, residue)
      atoms.append(atom)
      atom_idx += 1

  if system.topology.bonds is not None:
    bonds = np.asarray(system.topology.bonds)
    for b_idx in range(bonds.shape[0]):
      i, j = int(bonds[b_idx, 0]), int(bonds[b_idx, 1])
      if i < len(atoms) and j < len(atoms):
        topology.addBond(atoms[i], atoms[j])

  return topology
