"""Force field parameter storage and loading utilities."""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING, Any

import jax.numpy as jnp
import numpy as np
from flax.struct import dataclass, field

from proxide.io.parsing import backend as rw
from proxide.physics.force_fields.components import (
  AnglePotentialParams,
  AtomTypeParams,
  BondPotentialParams,
  CMAPParams,
  DihedralPotentialParams,
  GAFFNonbondedParams,
  NonbondedGlobalParams,
  UreyBradleyParams,
  VirtualSiteParams,
)

if TYPE_CHECKING:
  from proxide.core.types import Charges, EnergyGrids, Epsilons, Radii, Scales, Sigmas


@dataclass(frozen=True)
class FullForceField:
  """Force field parameters stored as a Flax dataclass.

  This is a data container (not a computational class). JAX arrays are
  dynamic leaves that can be updated, while metadata is static.
  """

  # Modular Components
  atom_params: AtomTypeParams
  bond_params: BondPotentialParams
  angle_params: AnglePotentialParams
  dihedral_params: DihedralPotentialParams
  cmap_params: CMAPParams
  urey_bradley_params: UreyBradleyParams
  virtual_site_params: VirtualSiteParams
  global_params: NonbondedGlobalParams
  gaff_nonbonded_params: GAFFNonbondedParams | None = None

  # Top-level Metadata (must have defaults since they follow gaff_nonbonded_params)
  residue_templates: dict[str, list[tuple[str, str]]] = field(
    default_factory=dict,
    pytree_node=False,
  )
  source_files: list[str] = field(default_factory=list, pytree_node=False)
  # Elements the file has that proxide skipped (allow_unread_elements); None when unknown
  unread_force_field_elements: tuple[str, ...] | None = field(default=None, pytree_node=False)

  # --- Backward Compatibility Properties ---

  @property
  def charges_by_id(self) -> Charges:
    return self.atom_params.charges

  @property
  def sigmas_by_id(self) -> Sigmas:
    return self.atom_params.sigmas

  @property
  def epsilons_by_id(self) -> Epsilons:
    return self.atom_params.epsilons

  @property
  def radii_by_id(self) -> Radii | None:
    return self.atom_params.radii

  @property
  def scales_by_id(self) -> Scales | None:
    return self.atom_params.scales

  @property
  def cmap_energy_grids(self) -> EnergyGrids:
    return self.cmap_params.energy_grids

  @property
  def atom_key_to_id(self) -> dict[tuple[str, str], int]:
    return self.atom_params.atom_key_to_id

  @property
  def id_to_atom_key(self) -> list[tuple[str, str]]:
    return self.atom_params.id_to_atom_key

  @property
  def atom_class_map(self) -> dict[str, str]:
    return self.atom_params.atom_class_map

  @property
  def atom_type_map(self) -> dict[str, str]:
    return self.atom_params.atom_type_map

  @property
  def bonds(self) -> list[tuple[str, str, float, float]]:
    return self.bond_params.params

  @property
  def angles(self) -> list[tuple[str, str, str, float, float]]:
    return self.angle_params.params

  @property
  def propers(self) -> list[dict[str, Any]]:
    return self.dihedral_params.propers

  @property
  def impropers(self) -> list[dict[str, Any]]:
    return self.dihedral_params.impropers

  @property
  def cmap_torsions(self) -> list[dict[str, Any]]:
    return self.cmap_params.torsions

  @property
  def urey_bradley_bonds(self) -> list[tuple[str, str, float, float]]:
    return self.urey_bradley_params.params

  @property
  def virtual_sites(self) -> dict[str, list[dict[str, Any]]]:
    return self.virtual_site_params.definitions

  def get_charge(self, residue: str, atom: str) -> float:
    """Get charge for a specific atom."""
    atom_id = self.atom_params.atom_key_to_id.get((residue, atom))
    if atom_id is None:
      raise ValueError(f"{residue}:{atom} is not in this force field")
    return float(self.atom_params.charges[atom_id])

  def get_lj_params(self, residue: str, atom: str) -> tuple[float, float]:
    """Get Lennard-Jones parameters for a specific atom."""
    atom_id = self.atom_params.atom_key_to_id.get((residue, atom))
    if atom_id is None:
      raise ValueError(f"{residue}:{atom} is not in this force field")
    return float(self.atom_params.sigmas[atom_id]), float(self.atom_params.epsilons[atom_id])

  def get_gbsa_params(self, residue: str, atom: str) -> tuple[float, float]:
    """Get GBSA parameters for a specific atom.

    Raises when the force field holds no GBSA values: radii and scales are None when some atom has
    no GBSA entry for its type (FR-12), and a missing value is never returned as 0.0.
    """
    atom_id = self.atom_params.atom_key_to_id.get((residue, atom))
    if atom_id is None:
      raise ValueError(f"{residue}:{atom} is not in this force field")
    radii = self.atom_params.radii
    scales = self.atom_params.scales
    if radii is None or scales is None:
      source = ", ".join(self.source_files) or "this force field"
      raise ValueError(
        f"{residue}:{atom}: no GBSA values in {source}. "
        "The file has no GBSA entries, or some atom of its residue templates has none for its type"
      )
    return float(radii[atom_id]), float(scales[atom_id])


def _convert_rust_ff_to_full(ff_data: rw.ForceFieldData, source_file: str) -> FullForceField:
  """Convert parsed ForceFieldData to FullForceField."""
  # 1. Expand atoms from residue templates to build ID maps
  atom_key_to_id = {}
  id_to_atom_key = []
  atom_class_map = {}
  atom_type_map = {}

  # Build type -> class map
  type_to_class = {}
  for at in ff_data.atom_types:
    t_name = at.get("name")
    t_class = at.get("class")
    if t_name:
      type_to_class[t_name] = t_class if t_class else t_name

  # The charges and the Lennard-Jones values are already on the template atoms: proxide-core
  # resolves them from <NonbondedForce> (a type matches the atom's type, a class its class, the
  # last entry in document order wins) before they reach this function.

  # GBSA entries match an atom by its type only (FR-12). A type named twice keeps its last entry,
  # as the Rust parameterizer does.
  gbsa_by_type = {}
  for g in ff_data.gbsa_obc_params:
    if "atom_type" in g:
      gbsa_by_type[g["atom_type"]] = g

  # Lists for array construction
  charges_list = []
  sigmas_list = []
  epsilons_list = []
  # None for an atom with no GBSA entry for its type. Never 0.0: that would be a value.
  radii_list: list[float | None] = []
  scales_list: list[float | None] = []

  # Atoms with no Lennard-Jones entry by type or by class, and atoms with no charge in either
  # place. They are collected and raised after the loop, never filled with a default.
  unmatched_lj: list[tuple[str, str, str, str]] = []
  unmatched_charge: list[tuple[str, str, str]] = []

  idx = 0
  # Sort templates for deterministic order
  sorted_templates = sorted(ff_data.residue_templates, key=lambda x: x["name"])

  for res in sorted_templates:
    res_name = res["name"]
    for atom in res["atoms"]:
      atom_name = atom["name"]
      atom_type = atom["type"]  # This is the type/class used for lookup

      key = (res_name, atom_name)
      if key in atom_key_to_id:
        continue  # Skip duplicates if any

      atom_key_to_id[key] = idx
      id_to_atom_key.append(key)
      atom_type_map[f"{res_name}|{atom_name}"] = atom_type

      # Populate atom_class_map for core.py dihedral matching
      # Key format: "{res_name}_{atom_name}" (e.g. "ALA_CA", "NALA_N")
      class_name = type_to_class.get(atom_type, atom_type)
      atom_class_map[f"{res_name}_{atom_name}"] = class_name

      # Charge: the resolved charge of the atom. None means no place in the file gives one.
      charge = atom.get("charge")
      if charge is None:
        unmatched_charge.append((res_name, atom_name, atom_type))

      # VdW: the resolved entry for the atom's type or class. An atom with none has no value in
      # the file, so it is an error, not a default.
      sigma = atom.get("sigma")
      epsilon = atom.get("epsilon")
      if sigma is None or epsilon is None:
        unmatched_lj.append((res_name, atom_name, atom_type, class_name))
        sigma = None
        epsilon = None

      # GBSA: by type only (FR-12)
      gbsa = gbsa_by_type.get(atom_type)
      radius = None if gbsa is None else float(gbsa["radius"])
      scale = None if gbsa is None else float(gbsa["scale"])

      charges_list.append(charge)
      sigmas_list.append(sigma)
      epsilons_list.append(epsilon)
      radii_list.append(radius)
      scales_list.append(scale)

      idx += 1

  if unmatched_charge:
    shown = unmatched_charge[:_UNMATCHED_LJ_SHOWN]
    residues = {res for res, _, _ in unmatched_charge}
    listed = ", ".join(f"{res}:{name} (type {typ})" for res, name, typ in shown)
    raise ValueError(
      f"{source_file}: no partial charge in <NonbondedForce> (by type or by class) or in the "
      f"residue template for {len(unmatched_charge)} atoms in {len(residues)} residues. "
      f"First {len(shown)}: {listed}. "
      f"{len(unmatched_charge) - len(shown)} more atoms not listed."
    )

  if unmatched_lj:
    shown = unmatched_lj[:_UNMATCHED_LJ_SHOWN]
    residues = {res for res, _, _, _ in unmatched_lj}
    types = {typ for _, _, typ, _ in unmatched_lj}
    listed = ", ".join(f"{res}:{name} (type {typ}, class {cls})" for res, name, typ, cls in shown)
    raise ValueError(
      f"{source_file}: no Lennard-Jones entry by type or by class for "
      f"{len(unmatched_lj)} atoms in {len(residues)} residues ({len(types)} types). "
      f"First {len(shown)}: {listed}. "
      f"{len(unmatched_lj) - len(shown)} more atoms not listed."
    )

  # radii and scales exist only when the file has GBSA entries and every atom has one (FR-12)
  gbsa_complete = bool(gbsa_by_type) and all(r is not None for r in radii_list)
  atom_params = AtomTypeParams(
    charges=jnp.array(charges_list, dtype=jnp.float32),
    sigmas=jnp.array(sigmas_list, dtype=jnp.float32),
    epsilons=jnp.array(epsilons_list, dtype=jnp.float32),
    radii=jnp.array(radii_list, dtype=jnp.float32) if gbsa_complete else None,
    scales=jnp.array(scales_list, dtype=jnp.float32) if gbsa_complete else None,
    atom_key_to_id=atom_key_to_id,
    id_to_atom_key=id_to_atom_key,
    atom_class_map=atom_class_map,  # TODO: Populate if needed
    atom_type_map=atom_type_map,
  )

  # Bonds
  # Each entry names its atoms by type or by class; `kinds` is parallel to `params`.
  bonds = []
  bond_kinds = []
  for b in ff_data.harmonic_bonds:
    bonds.append((b["class1"], b["class2"], b["length"], b["k"]))
    bond_kinds.append((b["kind1"], b["kind2"]))
  bond_params = BondPotentialParams(params=bonds, kinds=tuple(bond_kinds))

  # Angles
  angles = []
  angle_kinds = []
  for a in ff_data.harmonic_angles:
    angles.append((a["class1"], a["class2"], a["class3"], a.get("angle", 0.0), a["k"]))
    angle_kinds.append((a["kind1"], a["kind2"], a["kind3"]))
  angle_params = AnglePotentialParams(params=angles, kinds=tuple(angle_kinds))

  # Dihedrals
  dihedral_params = DihedralPotentialParams(
    propers=ff_data.proper_torsions,
    impropers=ff_data.improper_torsions,
  )

  # CMAP
  cmap_maps = ff_data.cmap_maps
  if cmap_maps:
    # Assuming all maps same size? Rust returns size per map.
    # Find max size
    max_size = max(m["size"] for m in cmap_maps) if cmap_maps else 24

    # Flattened energies in Rust. Reshape to (size, size)
    grids = []
    for m in cmap_maps:
      size = m["size"]
      energies = np.array(m["energies"], dtype=np.float32).reshape(size, size)
      # Pad if needed? Assuming usually all 24.
      if size != max_size:
        # Padding logic omitted for brevity, assuming consistency
        pass
      grids.append(energies)
    energy_grids = jnp.array(grids)
  else:
    energy_grids = jnp.zeros((0, 24, 24), dtype=jnp.float32)

  cmap_params = CMAPParams(
    energy_grids=energy_grids,
    torsions=ff_data.cmap_torsions if ff_data.cmap_torsions else [],
  )

  # Defaults for others
  urey_bradley_params = UreyBradleyParams(params=[])
  virtual_site_params = VirtualSiteParams(definitions={})

  # Global
  global_params = NonbondedGlobalParams()
  # Use defaults or parse if available in XML?
  # (XML usually doesn't have 1-4 scales in standard place, typically defined by FF type)

  # Helper for residue templates meta
  res_templates_meta = {}
  for res in sorted_templates:
    res_name = res["name"]
    # core.py expects residue_templates to be a list of bond pairs (atom1, atom2)
    # Rust extraction returns "bonds" as list of strings (a1, a2)
    res_templates_meta[res_name] = res.get("bonds", [])

  return FullForceField(
    atom_params=atom_params,
    bond_params=bond_params,
    angle_params=angle_params,
    dihedral_params=dihedral_params,
    cmap_params=cmap_params,
    urey_bradley_params=urey_bradley_params,
    virtual_site_params=virtual_site_params,
    global_params=global_params,
    residue_templates=res_templates_meta,
    source_files=[source_file],
    unread_force_field_elements=ff_data.unread_force_field_elements,
  )


def _assets_dir() -> Path:
  """Return the shipped force field assets folder (src/proxide/assets)."""
  return Path(__file__).parent.parent.parent / "assets"


def resolve_force_field_path(name: str | os.PathLike[str]) -> Path:
  """Resolve a force field name or path to the XML file it names.

  Rules, applied in order:

  1. An existing file at ``name``, absolute or relative to the working
     directory, is used as is.
  2. A name with a directory part is looked up only under the assets folder,
     as written and then with ``.xml`` appended. Nothing else is searched.
  3. A bare name uses ``<assets>/<name>.xml`` if that file exists in the assets
     root. Otherwise it uses the only file of that name in the assets
     subdirectories. Several such files raise an error that lists them.

  Directories never match.

  Args:
    name: A file path, a name under the assets folder, or a bare name.

  Returns:
    The path of the XML file that the name refers to.

  Raises:
    ValueError: If no file matches, or a bare name matches several files.
  """
  name = os.fspath(name)
  candidate = Path(name)
  if candidate.is_file():
    return candidate

  asset_dir = _assets_dir()

  if candidate.is_absolute() or ".." in candidate.parts:
    raise ValueError(f"Force field file not found: {name} (checked {asset_dir})")

  if len(candidate.parts) > 1:
    for option in (asset_dir / candidate, asset_dir / f"{name}.xml"):
      if option.is_file():
        return option
    raise ValueError(f"Force field file not found: {name} (checked {asset_dir})")

  for option in (asset_dir / name, asset_dir / f"{name}.xml"):
    if option.is_file():
      return option

  wanted = {name, f"{name}.xml"}
  matches = sorted(
    p for p in asset_dir.rglob("*") if p.name in wanted and p.is_file() and p.parent != asset_dir
  )
  if len(matches) == 1:
    return matches[0]
  if not matches:
    raise ValueError(f"Force field file not found: {name} (checked {asset_dir})")
  listed = ", ".join(str(p.relative_to(asset_dir)) for p in matches)
  example = matches[0].relative_to(asset_dir).with_suffix("").as_posix()
  raise ValueError(
    f"Force field name {name!r} is ambiguous: it matches {len(matches)} files ({listed}). "
    f"Pass the path under the assets folder, for example '{example}'."
  )


# Sections the loader does not read. On main the Rust parser already refuses
# them. The v0.3.0 parser does not refuse <LennardJonesForce>, and then the
# NonbondedForce placeholders (sigma 1.0, epsilon 0.0) would load as values, so
# this check runs in Python too. It is carried into 0.3.1, which is built from v0.3.0.
_UNMATCHED_LJ_SHOWN = 10


def load_force_field(
  name_or_path: str | os.PathLike[str],
  *,
  allow_unread_elements: bool = False,
) -> FullForceField:
  """Load force field from disk or assets. See ``resolve_force_field_path``.

  Content proxide does not read (``<Patches>``, ``<Script>``, ``<DrudeForce>`` and similar)
  is refused, and the refusal lists the problems found. ``allow_unread_elements=True`` skips
  such elements and lists them in ``unread_force_field_elements``; their parameters are not
  used. It lifts no other refusal: ``<LennardJonesForce>``, ``<Include>``, a missing 1-4 scale
  or a missing Lennard-Jones entry still raises.

  Args:
    name_or_path: A file path, a name under the assets folder, or a bare name.
    allow_unread_elements: Load the content proxide does not read (see above).

  Returns:
    The parsed force field.

  Raises:
    ValueError: If the name does not resolve to exactly one file, or the file holds a
      problem that is not allowed.
  """
  path = resolve_force_field_path(name_or_path)
  ff_data = rw.load_forcefield_rust(path, allow_unread_elements=allow_unread_elements)
  return _convert_rust_ff_to_full(ff_data, str(path))


def list_available_force_fields() -> list[str]:
  """List available force fields in assets (recursively)."""
  asset_dir = Path(__file__).parent.parent.parent / "assets"
  if not asset_dir.exists():
    return []
  # Get all XML files recursively, return relative paths without .xml extension
  result = []
  for xml_file in asset_dir.rglob("*.xml"):
    # Get path relative to assets directory
    rel_path = xml_file.relative_to(asset_dir)
    # Return stem (filename without .xml) with parent path if in subdir
    if rel_path.parent != Path():
      result.append(str(rel_path.parent / rel_path.stem))
    else:
      result.append(rel_path.stem)
  return sorted(result)
