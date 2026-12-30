"""AC-1: bonds and angles of `parse_structure` equal OpenMM's, in both directions.

Structures: well-formed, committed, with all hydrogens (see the generator
`scripts/validation/make_ac1_structures.py`). Together they hold all 20 amino acids, the
disulfide cysteine CYX (1CRN), HID, HIE and HIP (copies of 1UBQ), and both chain ends. Force
fields: `amber14/protein.ff14SB.xml` and `amber14/protein.ff15ipq.xml`.

AC-1a (lysozyme 1LYZ, strained geometry) is a strict xfail until debt 4681 (template bonds,
FR-6a) is fixed; the next PR turns it on.

The comparison uses `constraints=None` and `rigidWater=False`. Atoms are matched by position,
since the two readers order atoms differently; every OpenMM atom must have one of ours at its
position, with the same name. Each bond and angle must be in both sets, must have a parameter,
and must agree within 1e-5 relative. OpenMM stores lengths in nm and force constants in
kJ/mol/nm^2 (bonds) or kJ/mol/rad^2 (angles); proxide stores Angstrom and kcal/mol/Angstrom^2
(bonds) or kcal/mol/rad^2 (angles).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
AC1 = REPO / "tests" / "data" / "ac1"
DATA = REPO / "tests" / "data"
FORCE_FIELDS = (
  REPO / "src" / "proxide" / "assets" / "openmm_bundled" / "amber14" / "protein.ff14SB.xml",
  REPO / "src" / "proxide" / "assets" / "openmm_bundled" / "amber14" / "protein.ff15ipq.xml",
)
# Well-formed structures (AC-1). Their union covers the 20 amino acids, the variants and the
# disulfide; each one also has both chain ends.
WELL_FORMED = (
  AC1 / "1crn_all_h.pdb",
  AC1 / "1ubq_his_hid.pdb",
  AC1 / "1ubq_his_hie.pdb",
  AC1 / "1ubq_his_hip.pdb",
  DATA / "1UBQ_protonated.pdb",
  DATA / "triosephosphate_1ypi_A_protonated.pdb",
)
LYSOZYME = AC1 / "lysozyme_1lyz_all_h.pdb"
TWENTY = {
  "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE", "LEU", "LYS", "MET",
  "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
}
KCAL_TO_KJ = 4.184
ANGSTROM_TO_NM = 0.1
MATCH_TOLERANCE_ANGSTROM = 1e-2


def _records(path: Path):
  for line in path.read_text().splitlines():
    if line.startswith(("ATOM", "HETATM")):
      yield line


def test_structures_contain_every_listed_residue():
  """The well-formed structures together contain all 20 amino acids, the variants HID, HIE and
  HIP, CYX (a disulfide), and each has both chain ends: an N-terminal NH3+ (H2 and H3 on the
  first residue) and a C-terminal OXT.

  Residue names are read from the file's own records: OpenMM's reader folds variant names into
  their standard names, which would hide HID, HIE, HIP and CYX."""
  names: set[str] = set()
  for path in WELL_FORMED:
    assert path.exists(), f"missing committed structure {path}"
    records = list(_records(path))
    names.update(line[17:20].strip() for line in records)
    first_residue = records[0][22:26]
    first_atoms = {line[12:16].strip() for line in records if line[22:26] == first_residue}
    assert {"H2", "H3"} <= first_atoms, f"{path.name}: no N-terminal NH3+ hydrogens"
    assert any(line[12:16].strip() == "OXT" for line in records), f"{path.name}: no C-terminal OXT"
  # Cysteine is CYX in 1CRN (every cysteine there is in a disulfide), so CYS may be absent.
  amino = names - {"HID", "HIE", "HIP", "CYX"} | ({"CYS"} if "CYX" in names else set())
  assert TWENTY <= amino, f"residues missing from the structures used: {sorted(TWENTY - amino)}"
  assert {"HID", "HIE", "HIP", "CYX"} <= names, "a residue variant is missing from the structures used"
  # The disulfide: CYX in 1CRN, with its two SG atoms within a disulfide distance of each other.
  crambin = np.array([
    [float(line[30:38]), float(line[38:46]), float(line[46:54])]
    for line in _records(AC1 / "1crn_all_h.pdb") if line[12:16].strip() == "SG"
  ])
  assert len(crambin) >= 2, "1CRN has no SG atoms"
  distances = np.linalg.norm(crambin[:, None] - crambin[None, :], axis=-1)
  assert np.any((distances > 0) & (distances < 2.5)), "no disulfide in 1CRN"


def _openmm_terms(ff_path: Path, structure: Path):
  import openmm as mm
  from openmm import app
  from openmm import unit as u

  # OpenMM ships no type stubs; getattr keeps the unit names out of static checks.
  nanometer = getattr(u, "nanometer")
  radian = getattr(u, "radian")
  kj_per_mol = getattr(u, "kilojoule_per_mole")
  angstrom = getattr(u, "angstrom")

  pdb = app.PDBFile(str(structure))
  system = app.ForceField(str(ff_path)).createSystem(
    pdb.topology,
    nonbondedMethod=app.NoCutoff,
    constraints=None,
    rigidWater=False,
    removeCMMotion=False,
  )
  positions = np.asarray(pdb.positions.value_in_unit(angstrom))
  names = [atom.name for atom in pdb.topology.atoms()]
  bonds = {}
  angles = {}
  for force in system.getForces():
    if isinstance(force, mm.HarmonicBondForce):
      for n in range(force.getNumBonds()):
        i, j, length, k = force.getBondParameters(n)
        bonds[(i, j) if i < j else (j, i)] = (length.value_in_unit(nanometer), k.value_in_unit(kj_per_mol / nanometer**2))
    if isinstance(force, mm.HarmonicAngleForce):
      for n in range(force.getNumAngles()):
        i, j, k, theta, kk = force.getAngleParameters(n)
        angles[(i, j, k) if i < k else (k, j, i)] = (theta.value_in_unit(radian), kk.value_in_unit(kj_per_mol / radian**2))
  return positions, names, bonds, angles


def _proxide_terms(ff_path: Path, structure: Path):
  from proxide import CoordFormat, OutputSpec, parse_structure

  protein = parse_structure(
    structure,
    OutputSpec(
      coord_format=CoordFormat.Full,
      parameterize_md=True,
      force_field=str(ff_path),
      add_hydrogens=False,
    ),
    use_jax=False,
  )
  coords = np.asarray(protein.coordinates).reshape(-1, 3)
  return protein, coords


def _match(omm_positions, coords):
  """OpenMM atom index -> our atom index, by position. Fails when an atom has no partner."""
  mapping = {}
  for k, position in enumerate(omm_positions):
    distances = np.linalg.norm(coords - position, axis=1)
    i = int(np.argmin(distances))
    assert distances[i] < MATCH_TOLERANCE_ANGSTROM, f"OpenMM atom {k} has no atom of ours at its position"
    mapping[k] = i
  assert len(set(mapping.values())) == len(mapping), "two OpenMM atoms match one of ours"
  return mapping


def _assert_equal_to_openmm(ff_path, structure):
  omm_positions, omm_names, omm_bonds, omm_angles = _openmm_terms(ff_path, structure)
  protein, coords = _proxide_terms(ff_path, structure)
  mapping = _match(omm_positions, coords)
  for k, i in mapping.items():
    assert omm_names[k] == protein.atom_names[i], f"atom {k} name differs"

  # Missing parameters are listed by the parser; none may be listed.
  assert len(protein.missing_bond_params) == 0, f"{len(protein.missing_bond_params)} bonds without a parameter"
  assert len(protein.missing_angle_params) == 0, f"{len(protein.missing_angle_params)} angles without a parameter"

  ours_bonds = {}
  for n, (i, j) in enumerate(np.asarray(protein.bonds)):
    key = (int(i), int(j)) if i < j else (int(j), int(i))
    ours_bonds[key] = (float(protein.bond_params[n][0]) * ANGSTROM_TO_NM, float(protein.bond_params[n][1]) * KCAL_TO_KJ * 100.0)
  omm_bonds_ours = {(mapping[i], mapping[j]) if mapping[i] < mapping[j] else (mapping[j], mapping[i]): v for (i, j), v in omm_bonds.items()}
  only_omm = sorted(set(omm_bonds_ours) - set(ours_bonds))
  only_ours = sorted(set(ours_bonds) - set(omm_bonds_ours))
  assert not only_omm, f"{len(only_omm)} bonds in OpenMM and not ours, e.g. {[(protein.atom_names[a], protein.atom_names[b]) for a, b in only_omm[:5]]}"
  assert not only_ours, f"{len(only_ours)} bonds in ours and not OpenMM, e.g. {[(protein.atom_names[a], protein.atom_names[b]) for a, b in only_ours[:5]]}"
  for key, (length, k) in omm_bonds_ours.items():
    assert ours_bonds[key][0] == pytest.approx(length, rel=1e-5), key
    assert ours_bonds[key][1] == pytest.approx(k, rel=1e-5), key

  ours_angles = {}
  for n, (i, j, k) in enumerate(np.asarray(protein.angles)):
    key = (int(i), int(j), int(k)) if i < k else (int(k), int(j), int(i))
    ours_angles[key] = (float(protein.angle_params[n][0]), float(protein.angle_params[n][1]) * KCAL_TO_KJ)
  omm_angles_ours = {
    tuple(mapping[x] for x in key) if key[0] < key[2] else (mapping[key[2]], mapping[key[1]], mapping[key[0]]): v
    for key, v in omm_angles.items()
  }
  only_omm = sorted(set(omm_angles_ours) - set(ours_angles))
  only_ours = sorted(set(ours_angles) - set(omm_angles_ours))
  assert not only_omm, f"{len(only_omm)} angles in OpenMM and not ours"
  assert not only_ours, f"{len(only_ours)} angles in ours and not OpenMM"
  for key, (theta, k) in omm_angles_ours.items():
    assert ours_angles[key][0] == pytest.approx(theta, rel=1e-5), key
    assert ours_angles[key][1] == pytest.approx(k, rel=1e-5), key


@pytest.mark.parametrize("ff_path", FORCE_FIELDS, ids=lambda p: p.name)
@pytest.mark.parametrize("structure", WELL_FORMED, ids=lambda p: p.name)
def test_bonds_and_angles_equal_openmm(ff_path, structure):
  _assert_equal_to_openmm(ff_path, structure)


@pytest.mark.xfail(
  strict=True,
  reason="debt 4681: parameterize_md takes bonds from distances, so the strained lysozyme 1LYZ "
  "gets false bonds (FR-6a, PR 2a2). Turn this on in PR 2a2.",
)
@pytest.mark.parametrize("ff_path", FORCE_FIELDS, ids=lambda p: p.name)
def test_lysozyme_1lyz_equal_openmm(ff_path):
  """AC-1a: the same comparison on strained lysozyme 1LYZ, with hydrogens."""
  _assert_equal_to_openmm(ff_path, LYSOZYME)
