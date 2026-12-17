"""Proxide: Protein I/O and processing utilities for JAX.

Proxide is a high-performance library that combines a Python/JAX frontend with a
Rust backend (`_proxider`) for fast protein I/O, force field parameterization,
and seamless integration with JAX MD.
"""

from __future__ import annotations

import importlib
import importlib.metadata
from typing import Any

try:
  __version__ = importlib.metadata.version("proxide")
except importlib.metadata.PackageNotFoundError:
  __version__ = "0+unknown"

# Re-export Rust extension functions for unified API (no JAX required).
# Expose subpackages so `import proxide; proxide.io.*` / `proxide.jaccard.*` work.
# `proxide.io` is importable without JAX (fixtures / FASTA); parsing is lazy.
from proxide import io, jaccard, tmalign  # noqa: E402
from proxide._proxider import (  # ty: ignore[unresolved-import]
  AtomicSystem,
  CoordFormat,
  ErrorMode,
  HydrogenSource,
  MissingResidueMode,
  # Types/Classes
  OutputSpec,
  UnitSystem,
  assign_gaff_atom_types,
  # Chemistry
  assign_masses,
  assign_mbondi2_radii,
  assign_mbondi2_radii_with_provenance,
  assign_obc2_scaling_factors,
  assign_obc2_scaling_factors_with_provenance,
  compute_bicubic_params,
  frame_count,
  get_mdcath_replicas,
  get_water_model,
  # Geometry
  kabsch_rmsd,
  kabsch_rmsd_batch,
  # Force fields
  load_forcefield,
  mbondi2_table_info,
  n_atoms,
  parameterize_molecule,
  parse_dcd,
  parse_mdcath_frame,
  parse_mdcath_metadata,
  parse_mdtraj_h5_frame,
  # HDF5/MDCATH
  parse_mdtraj_h5_metadata,
  parse_mmcif,
  parse_mmcif_batch,
  # Structure parsing
  parse_pdb,
  parse_pqr,
  parse_trr,
  # Trajectory parsing
  parse_xtc,
  radius_of_gyration,
  read_xtc_ca_distogram,
  read_xtc_lazy,
  read_xtc_parallel,
  weighted_radius_of_gyration,
)
from proxide.io.fetching import (
  fetch_afdb,
  fetch_foldcomp_database,
  fetch_rcsb,
)
from proxide.io.writing import format_mmcif, format_pdb, write_mmcif, write_npz, write_pdb

__all__ = [
  "geometry",
  "io",
  "jaccard",
  "seqqc",
  "tmalign",
  # Structure parsing
  "parse_pdb",
  "parse_mmcif",
  "parse_mmcif_batch",
  "parse_pqr",
  "parse_structure",
  "parse_parm7",
  "parse_amber_trajectory",
  # Force fields
  "load_forcefield",
  # Trajectory
  "parse_xtc",
  "parse_dcd",
  "parse_trr",
  "read_xtc_lazy",
  "read_xtc_parallel",
  "read_xtc_ca_distogram",
  "frame_count",
  "n_atoms",
  "TrajectoryStream",
  # Geometry
  "radius_of_gyration",
  "weighted_radius_of_gyration",
  "kabsch_rmsd",
  "kabsch_rmsd_batch",
  # HDF5
  "parse_mdtraj_h5_metadata",
  "parse_mdtraj_h5_frame",
  "parse_mdcath_metadata",
  "get_mdcath_replicas",
  "parse_mdcath_frame",
  # Chemistry
  "assign_masses",
  "assign_gaff_atom_types",
  "assign_mbondi2_radii",
  "assign_obc2_scaling_factors",
  "assign_mbondi2_radii_with_provenance",
  "assign_obc2_scaling_factors_with_provenance",
  "mbondi2_table_info",
  "get_water_model",
  "compute_bicubic_params",
  "parameterize_molecule",
  # Types
  "OutputSpec",
  "CoordFormat",
  "ErrorMode",
  "MissingResidueMode",
  "HydrogenSource",
  "AtomicSystem",
  "UnitSystem",
  "iterload",
  "write_dcd",
  # Fetching
  "fetch_rcsb",
  "fetch_afdb",
  "fetch_foldcomp_database",
  "format_pdb",
  "format_mmcif",
  "write_pdb",
  "write_mmcif",
  "write_npz",
  "Protein",
  # Geometry contacts & Slice 2 utilities
  "InterfaceContactResult",
  "aligned_contact_overlap",
  "associates",
  "compute_buried_sasa",
  "compute_interface_contacts",
  "compute_interface_contacts_batch",
  "compute_shrake_rupley",
  "contact_jaccard",
  "contacts_and_dock",
  "contacts_and_dock_batch",
  "interface_counts",
  "load_aligned_pairs",
  "screen_self_association",
  "selftest_contacts",
  "selftest_slice2",
]

# Stable surface at 0.1.0 is core IO only (see README "Stability"). Everything else in
# __all__ is experimental: not covered by the stability guarantee, may change in a minor release.
_STABLE = frozenset(
  {
    "io",
    "parse_pdb",
    "parse_mmcif",
    "parse_mmcif_batch",
    "parse_pqr",
    "parse_structure",
    "parse_parm7",
    "parse_amber_trajectory",
    "parse_xtc",
    "parse_dcd",
    "parse_trr",
    "read_xtc_lazy",
    "read_xtc_parallel",
    "read_xtc_ca_distogram",
    "frame_count",
    "n_atoms",
    "TrajectoryStream",
    "parse_mdtraj_h5_metadata",
    "parse_mdtraj_h5_frame",
    "parse_mdcath_metadata",
    "parse_mdcath_frame",
    "get_mdcath_replicas",
    "write_dcd",
    "fetch_rcsb",
    "fetch_afdb",
    "fetch_foldcomp_database",
    "OutputSpec",
    "CoordFormat",
    "ErrorMode",
    "HydrogenSource",
    "Protein",
    "format_pdb",
    "format_mmcif",
    "write_pdb",
    "write_mmcif",
    "write_npz",
  }
)
__experimental__ = tuple(name for name in __all__ if name not in _STABLE)


# geometry.contacts imports scipy; seqqc is NumPy-only. Both stay out of
# `import proxide` until a caller actually touches them.
_LAZY_GEOMETRY_EXPORTS = frozenset(
  {
    "InterfaceContactResult",
    "aligned_contact_overlap",
    "associates",
    "compute_buried_sasa",
    "compute_interface_contacts",
    "compute_interface_contacts_batch",
    "compute_shrake_rupley",
    "contact_jaccard",
    "contacts_and_dock",
    "contacts_and_dock_batch",
    "interface_counts",
    "load_aligned_pairs",
    "screen_self_association",
    "selftest_contacts",
    "selftest_slice2",
  }
)


def __getattr__(name: str) -> Any:
  if name in {"geometry", "seqqc"}:
    return importlib.import_module(f"{__name__}.{name}")
  if name in _LAZY_GEOMETRY_EXPORTS:
    contacts = importlib.import_module(f"{__name__}.geometry.contacts")
    return getattr(contacts, name)
  # Lazy: parsing.backend imports jax.numpy.
  if name in {
    "TrajectoryStream",
    "iterload",
    "parse_structure",
    "parse_parm7",
    "parse_amber_trajectory",
    "write_dcd",
  }:
    from proxide.io.parsing.backend import (
      TrajectoryStream,
      iterload,
      parse_amber_trajectory,
      parse_parm7,
      parse_structure,
      write_dcd,
    )

    return {
      "TrajectoryStream": TrajectoryStream,
      "iterload": iterload,
      "parse_structure": parse_structure,
      "parse_parm7": parse_parm7,
      "parse_amber_trajectory": parse_amber_trajectory,
      "write_dcd": write_dcd,
    }[name]
  if name == "Protein":
    # Lazy: containers imports JAX.
    from proxide.core.containers import Protein

    return Protein
  raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
