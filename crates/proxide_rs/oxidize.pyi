from typing import Any

class OutputSpec:
  force_field: str | None
  allow_unread_elements: bool
  parameterize_md: bool
  infer_bonds: bool
  add_hydrogens: bool  # must be False: True raises (Rust placement is wrong in proxide 0.3.1 and earlier)
  compute_electrostatics: bool
  include_hetatm: bool
  remove_hetatm: bool
  remove_solvent: bool
  coord_format: CoordFormat
  models: list[int] | None
  enable_caching: bool
  auto_terminal_caps: bool
  missing_residue_mode: MissingResidueMode
  compute_rbf: bool
  compute_vdw: bool
  rbf_num_neighbors: int
  unit_system: UnitSystem
  altloc: str
  modified_residue_typing: str

  def __init__(self, **kwargs) -> None: ...
  def copy(self) -> OutputSpec: ...

class CoordFormat:
  Atom37: CoordFormat
  Atom14: CoordFormat
  Full: CoordFormat
  BackboneOnly: CoordFormat

class ErrorMode:
  Warn: ErrorMode
  Skip: ErrorMode
  Fail: ErrorMode

class MissingResidueMode:
  SkipWarn: MissingResidueMode
  Fail: MissingResidueMode
  GaffFallback: MissingResidueMode
  ClosestMatch: MissingResidueMode

class UnitSystem:
  Amber: UnitSystem
  Gromacs: UnitSystem
  OpenMM: UnitSystem

class AtomicSystem:
  # Minimal stub based on usage, refine as needed
  pass

def parse_pdb(path: str, altloc: str = "all") -> dict[str, Any]: ...
def parse_mmcif(
  path: str, numbering: str = "auth", altloc: str = "all"
) -> dict[str, Any]: ...
def _resolve_altlocs(
  atom_names: list[str],
  res_ids: list[int],
  chain_ids: list[str],
  occupancies: list[float],
  b_factors: list[float],
  alt_locs: list[str] | None = None,
  insertion_codes: list[str] | None = None,
  model_ids: list[int] | None = None,
  mode: str = "occupancy",
) -> list[bool] | None: ...
def parse_pqr(path: str) -> dict[str, Any]: ...
def parse_structure(
  path: str, spec: OutputSpec | None = None, numbering: str = "auth"
) -> dict[str, Any]: ...
def project_to_mpnn_batch(
  path: str,
  num_neighbors: int = 30,
  noise_std: float | None = None,
  noise_seed: int = 0,
  compute_physics: bool = False,
  numbering: str = "auth",
  modified_residue_typing: str = "parent_residue",
) -> dict[str, Any]: ...
def load_forcefield(path: str, allow_unread_elements: bool = False) -> dict[str, Any]: ...
def assign_gaff_atom_types(coordinates: Any, elements: list[str]) -> list[str | None]: ...
def assign_masses(atom_names: list[str]) -> list[float]: ...
def assign_mbondi2_radii(atom_names: list[str], bonds: list[tuple[int, int]]) -> list[float]: ...
def assign_obc2_scaling_factors(atom_names: list[str]) -> list[float]: ...
# Provenance variants: keys values (float32), sources (uint8), unlicensed_atoms
# (uint64), num_unlicensed, all_licensed, source_code_meanings, schema_version,
# provenance.
def assign_mbondi2_radii_with_provenance(
  atom_names: list[str], bonds: list[tuple[int, int]]
) -> dict[str, Any]: ...
def assign_obc2_scaling_factors_with_provenance(atom_names: list[str]) -> dict[str, Any]: ...
def mbondi2_table_info() -> dict[str, Any]: ...
def get_water_model(name: str, rigid: bool) -> dict[str, Any]: ...
def compute_bicubic_params(grid: list[list[float]]) -> list[list[list[float]]]: ...
def parameterize_molecule(
  coordinates: Any, elements: list[str], bond_tolerance: float = 1.3
) -> dict[str, Any]: ...
def parse_xtc(path: str) -> dict[str, Any]: ...
def parse_parm7(path: str) -> dict[str, Any]: ...
def parse_amber_trajectory(
  topology: str, trajectory: str, frames: list[int] | None = None, spec: Any = None
) -> dict[str, Any]: ...
def parse_dcd(path: str) -> dict[str, Any]: ...
def parse_trr(path: str) -> dict[str, Any]: ...
def parse_mdtraj_h5_metadata(path: str) -> dict[str, Any]: ...
def parse_mdtraj_h5_frame(path: str, frame_idx: int) -> dict[str, Any]: ...
def parse_mdcath_metadata(path: str) -> dict[str, Any]: ...
def get_mdcath_replicas(path: str, domain_id: str, temperature: str) -> list[str]: ...
def parse_mdcath_frame(
  path: str, domain_id: str, temperature: str, replica: str, frame_idx: int
) -> dict[str, Any]: ...
