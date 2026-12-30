"""Partial charges from ``<NonbondedForce>``, checked against OpenMM 8.6.1.

OpenMM takes a charge from the residue template when ``<NonbondedForce>`` says
``<UseAttributeFromResidue name="charge"/>``, and otherwise from the ``<Atom>`` entry of
``<NonbondedForce>`` (by type or by class; the last matching entry in document order wins, and
it takes precedence over the template). proxide read the template only, so the 15 bundled files
that put charges in ``<NonbondedForce>`` loaded with zero charges.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest

from tests._optional import requires_optional
from tests.validation.test_openmm_export_parity import (
  _energies_by_class,
  _protonated_with_disulfides,
)

_ROOT = Path(__file__).resolve().parents[2]
_CRAMBIN = _ROOT / "crates" / "proxide-io" / "tests" / "data" / "1CRN.pdb"

# The 15 bundled files whose charges are in <NonbondedForce> and which load by default. Three
# more (amber99Test, charmm_polar_2013, swm4ndp) are refused by default (debt 4513).
_PROTEIN_FILES = (
  "amber03",
  "amber10",
  "amber96",
  "amber99sb",
  "amber99sbildn",
  "amber99sbnmr",
  "amberfb15",
)
_WATER_FILES = (
  "opc",
  "opc3",
  "spce",
  "tip3p",
  "tip3pfb",
  "tip4pew",
  "tip4pfb",
  "tip5p",
)
_NONBONDED_FILES = _PROTEIN_FILES + _WATER_FILES


def _charge_unit():
  from openmm import unit as u

  return u.elementary_charge


def _nonbonded(system):
  import openmm as mm

  return next(f for f in system.getForces() if isinstance(f, mm.NonbondedForce))


def _openmm_residue_charges(forcefield, residue: str) -> dict[str, float]:
  """OpenMM's charge per atom name for one residue template, by its own createSystem.

  Builds a one-residue topology from the template (names, elements, bonds) so that OpenMM
  matches the template. Uses OpenMM's private ``_templates``; the template is its own data.
  """
  from openmm import app

  template = forcefield._templates[residue]
  top = app.Topology()
  chain = top.addChain()
  res = top.addResidue(residue, chain)
  atoms = []
  for atom in template.atoms:
    element = forcefield._atomTypes[atom.type].element
    atoms.append(top.addAtom(atom.name, element, res))
  for bond in template.bonds:
    i, j = (bond[0], bond[1]) if isinstance(bond, tuple | list) else (bond, bond)
    top.addBond(atoms[i], atoms[j])
  system = forcefield.createSystem(top)
  nb = _nonbonded(system)
  return {
    atom.name: nb.getParticleParameters(index)[0].value_in_unit(_charge_unit())
    for index, atom in enumerate(atoms)
  }


def _write_xml(path: Path, *, nb_lines: str, template: tuple, residue_charge: bool) -> Path:
  """A two-atom residue RES (X of type A, Y of type B) with its own NonbondedForce entries."""

  def attr(q):
    return f' charge="{q}"' if q is not None else ""

  xml = (
    "<ForceField>\n"
    "  <AtomTypes>\n"
    '    <Type name="A" class="CA" element="C" mass="12.011"/>\n'
    '    <Type name="B" class="CB" element="C" mass="12.011"/>\n'
    "  </AtomTypes>\n"
    "  <Residues>\n"
    '    <Residue name="RES">\n'
    f'      <Atom name="X" type="A"{attr(template[0])}/>\n'
    f'      <Atom name="Y" type="B"{attr(template[1])}/>\n'
    '      <Bond atomName1="X" atomName2="Y"/>\n'
    "    </Residue>\n"
    "  </Residues>\n"
    '  <NonbondedForce coulomb14scale="0.833333" lj14scale="0.5">\n'
    + ('    <UseAttributeFromResidue name="charge"/>\n' if residue_charge else "")
    + nb_lines
    + "  </NonbondedForce>\n"
    "</ForceField>\n"
  )
  path.write_text(xml)
  return path


def _nb_entry(kind: str, key: str, charge: float | None) -> str:
  charge_attr = f' charge="{charge}"' if charge is not None else ""
  return f'    <Atom {kind}="{key}"{charge_attr} sigma="0.3" epsilon="0.5"/>\n'


def _sigma_only(kind: str, key: str) -> str:
  return f'    <Atom {kind}="{key}" sigma="0.3" epsilon="0.5"/>\n'


def _proxide_charges(path: Path) -> dict[str, float | None]:
  from proxide.physics.force_fields.loader import load_force_field

  ff = load_force_field(str(path))
  return {"X": ff.get_charge("RES", "X"), "Y": ff.get_charge("RES", "Y")}


# --- Synthetic residue: precedence against OpenMM -------------------------------------------


@requires_optional("openmm", extra="openmm")
@pytest.mark.parametrize(
  ("nb_lines", "template", "residue_charge"),
  [
    pytest.param(
      _nb_entry("type", "A", 0.11) + _nb_entry("type", "B", -0.22),
      (None, None),
      False,
      id="type-entry-only",
    ),
    pytest.param(
      _nb_entry("class", "CA", 0.31) + _nb_entry("type", "B", -0.22),
      (None, None),
      False,
      id="class-entry-only",
    ),
    pytest.param(
      _nb_entry("class", "CA", 0.31)
      + _nb_entry("type", "A", 0.11)
      + _nb_entry("type", "B", -0.22),
      (None, None),
      False,
      id="class-then-type-last-is-type",
    ),
    pytest.param(
      _nb_entry("type", "A", 0.11)
      + _nb_entry("class", "CA", 0.31)
      + _nb_entry("type", "B", -0.22),
      (None, None),
      False,
      id="type-then-class-last-is-class",
    ),
    pytest.param(
      _nb_entry("type", "A", 0.11) + _nb_entry("type", "B", -0.22),
      (0.5, -0.6),
      False,
      id="both-places-atom-entry-wins",
    ),
    pytest.param(
      _sigma_only("type", "A") + _sigma_only("type", "B"),
      (0.5, -0.6),
      True,
      id="use-attribute-from-residue-template-wins",
    ),
    pytest.param(
      _nb_entry("type", "A", 0.11)
      + _nb_entry("type", "A", 0.31)
      + _nb_entry("type", "B", -0.22),
      (None, None),
      False,
      id="same-type-twice-last-wins",
    ),
    pytest.param(
      _nb_entry("class", "CA", 0.11)
      + _nb_entry("class", "CA", 0.31)
      + _nb_entry("type", "B", -0.22),
      (None, None),
      False,
      id="same-class-twice-last-wins",
    ),
  ],
)
def test_charges_follow_openmm_precedence(nb_lines, template, residue_charge, tmp_path):
  """Type against class, last entry in document order, and atom entry against template."""
  from openmm import app

  path = _write_xml(
    tmp_path / "precedence.xml",
    nb_lines=nb_lines,
    template=template,
    residue_charge=residue_charge,
  )
  reference = _openmm_residue_charges(app.ForceField(str(path)), "RES")
  ours = _proxide_charges(path)
  assert ours["X"] == pytest.approx(reference["X"], abs=1e-6)
  assert ours["Y"] == pytest.approx(reference["Y"], abs=1e-6)


@requires_optional("openmm", extra="openmm")
def test_neither_place_is_refused_by_openmm_and_missing_in_proxide(tmp_path):
  """No charge in either place: OpenMM refuses the file, so proxide must not invent a value."""
  from openmm import app

  path = _write_xml(
    tmp_path / "neither.xml",
    nb_lines=_sigma_only("type", "A") + _nb_entry("type", "B", 0.4),
    template=(None, None),
    residue_charge=False,
  )
  with pytest.raises(ValueError, match="charge"):
    app.ForceField(str(path))
  with pytest.raises(ValueError, match="charge"):
    _proxide_charges(path)


def test_real_zero_is_a_value_not_missing(tmp_path):
  """A charge of 0.0 written in the file is a value, and proxide returns it as 0.0."""
  path = _write_xml(
    tmp_path / "zero.xml",
    nb_lines=_nb_entry("type", "A", 0.0) + _nb_entry("type", "B", 0.0),
    template=(None, None),
    residue_charge=False,
  )
  assert _proxide_charges(path) == {"X": 0.0, "Y": 0.0}


@requires_optional("openmm", extra="openmm")
def test_atom_with_both_type_and_class_is_refused(tmp_path):
  """OpenMM refuses an <Atom> that names both a type and a class; proxide must too."""
  from openmm import app

  path = _write_xml(
    tmp_path / "both_keys.xml",
    nb_lines=(
      '    <Atom type="A" class="CA" charge="0.1" sigma="0.3" epsilon="0.5"/>\n'
      + _nb_entry("type", "B", 0.4)
    ),
    template=(None, None),
    residue_charge=False,
  )
  with pytest.raises(ValueError):
    app.ForceField(str(path))
  with pytest.raises(ValueError, match="type"):
    _proxide_charges(path)


@requires_optional("openmm", extra="openmm")
def test_charge_in_atom_and_use_attribute_from_residue_is_refused(tmp_path):
  """OpenMM refuses a charge given both in <Atom> and by UseAttributeFromResidue."""
  from openmm import app

  path = _write_xml(
    tmp_path / "conflict.xml",
    nb_lines=_nb_entry("type", "A", 0.1) + _nb_entry("type", "B", 0.4),
    template=(0.5, -0.6),
    residue_charge=True,
  )
  with pytest.raises(ValueError):
    app.ForceField(str(path))
  with pytest.raises(ValueError, match="charge"):
    _proxide_charges(path)


# --- The 15 bundled files --------------------------------------------------------------------


@pytest.fixture(scope="module")
def protonated_crambin(tmp_path_factory):
  """1CRN with hydrogens placed by OpenMM, once per force field (cached for the module)."""
  from openmm import app

  from proxide.physics.force_fields.loader import resolve_force_field_path

  cache: dict[str, Path] = {}

  def get(name: str) -> Path:
    if name not in cache:
      ff_path = str(resolve_force_field_path(f"openmm_bundled/{name}"))
      out_dir = tmp_path_factory.mktemp(f"crn_{name}")
      cache[name] = _protonated_with_disulfides(_CRAMBIN, ff_path, out_dir)
    return cache[name]

  return get


@requires_optional("openmm", extra="openmm")
@pytest.mark.parametrize("name", _WATER_FILES)
def test_bundled_water_charges_equal_openmm(name):
  """One water of each water file: every template atom's charge equals OpenMM's.

  Solvent in proxide takes its charges from its own water models (``water.rs``), not from the
  XML, so for the water files this compares the loaded template charges only.
  """
  from openmm import app

  from proxide.physics.force_fields.loader import load_force_field, resolve_force_field_path

  path = str(resolve_force_field_path(f"openmm_bundled/{name}"))
  forcefield = app.ForceField(path)
  loaded = load_force_field(path)
  residue = next(r for r in forcefield._templates if r in ("HOH", "WAT"))
  reference = _openmm_residue_charges(forcefield, residue)
  assert reference, name
  for atom, charge in reference.items():
    assert loaded.get_charge(residue, atom) == pytest.approx(charge, abs=1e-6), (name, atom)
  assert any(abs(v) > 0 for v in reference.values()), name


@requires_optional("openmm", extra="openmm")
@pytest.mark.parametrize("name", _PROTEIN_FILES)
def test_bundled_protein_charges_match_openmm_per_atom(name, protonated_crambin):
  """Every atom of 1CRN has OpenMM's charge; total charge and the nonbonded energy match too."""
  from openmm import app

  from proxide import CoordFormat, OutputSpec, parse_structure
  from proxide.physics.force_fields.loader import resolve_force_field_path

  ff_path = str(resolve_force_field_path(f"openmm_bundled/{name}"))
  protonated = protonated_crambin(name)
  pdb = app.PDBFile(str(protonated))
  reference = app.ForceField(ff_path).createSystem(
    pdb.topology, nonbondedMethod=app.NoCutoff, constraints=None, removeCMMotion=False
  )
  ref_nb = _nonbonded(reference)
  ref_charges = np.array(
    [ref_nb.getParticleParameters(i)[0].value_in_unit(_charge_unit())
     for i in range(ref_nb.getNumParticles())]
  )

  protein = parse_structure(
    str(protonated),
    OutputSpec(
      coord_format=CoordFormat.Full,
      parameterize_md=True,
      force_field=ff_path,
      add_hydrogens=False,
      strict_parameterization=True,
    ),
    use_jax=False,
  )
  charges = np.asarray(protein.charges, dtype=np.float64)
  assert charges.shape == ref_charges.shape, name
  np.testing.assert_allclose(charges, ref_charges, atol=1e-6, err_msg=name)
  assert ref_charges.sum() == pytest.approx(charges.sum(), abs=1e-4)
  assert np.count_nonzero(charges) > 0.9 * charges.size, name

  ours_energy = _energies_by_class(protein.to_openmm_system(), pdb.positions)["NonbondedForce"]
  ref_energy = _energies_by_class(reference, pdb.positions)["NonbondedForce"]
  assert ours_energy == pytest.approx(ref_energy, rel=1e-6, abs=1e-3), name


@requires_optional("openmm", extra="openmm")
@pytest.mark.parametrize("name", _NONBONDED_FILES)
def test_load_force_field_opens_each_file_with_xml_charges(name):
  """load_force_field opens each of the 15 files, and every atom it holds has a charge.

  Water residues are also compared with OpenMM. Protein residues are compared with OpenMM on
  1CRN in the test above: an isolated residue has no terminal caps, so OpenMM cannot build it.
  """
  from openmm import app

  from proxide.physics.force_fields.loader import load_force_field, resolve_force_field_path

  path = str(resolve_force_field_path(f"openmm_bundled/{name}"))
  loaded = load_force_field(path)
  keys = list(loaded.atom_params.atom_key_to_id)
  assert keys, name
  charges = np.array([loaded.get_charge(res, atom) for res, atom in keys])
  assert np.all(np.isfinite(charges)), name
  assert np.any(charges != 0.0), name
  if name in _WATER_FILES:
    forcefield = app.ForceField(path)
    residue = next(r for r in forcefield._templates if r in ("HOH", "WAT"))
    for atom, charge in _openmm_residue_charges(forcefield, residue).items():
      assert loaded.get_charge(residue, atom) == pytest.approx(charge, abs=1e-6), (name, atom)


# --- Missing charges: listed, strict raises, export refuses ----------------------------------


def _amber99sb_text() -> str:
  from proxide.physics.force_fields.loader import resolve_force_field_path

  return Path(resolve_force_field_path("openmm_bundled/amber99sb")).read_text()


def _amber99sb_without_entry_charges_text() -> str:
  """amber99sb with every charge removed from its <NonbondedForce> entries.

  The file gives no charge anywhere, and its residue templates carry none, so every atom is
  missing a charge. Removing one type's charge while the others keep theirs would be a mix
  that OpenMM and proxide refuse, so this is the input for a missing charge.
  """
  stripped, n = re.subn(r' charge="[^"]*"', "", _amber99sb_text())
  assert n > 1000, "amber99sb has fewer entry charges than expected"
  return stripped


@requires_optional("openmm", extra="openmm")
def test_missing_charge_is_listed_strict_raises_and_export_refuses(tmp_path, protonated_crambin):
  """amber99sb with no entry charge: every atom is listed, strict raises, export refuses."""
  from proxide import CoordFormat, OutputSpec, parse_structure
  from proxide.physics.force_fields.loader import resolve_force_field_path

  # The file is stripped for proxide only. OpenMM refuses it (no charge for any atom), so the
  # structure is protonated with the original force field.
  ff_path = tmp_path / "amber99sb_no_entry_charge.xml"
  ff_path.write_text(_amber99sb_without_entry_charges_text())
  protonated = protonated_crambin("amber99sb")

  def spec(strict: bool):
    return OutputSpec(
      coord_format=CoordFormat.Full,
      parameterize_md=True,
      force_field=str(ff_path),
      add_hydrogens=False,
      strict_parameterization=strict,
    )

  protein = parse_structure(str(protonated), spec(False), use_jax=False)
  missing = tuple(protein.missing_charge_atoms or ())
  assert missing, "no atom listed as missing a charge"
  assert np.all(np.asarray(protein.charges)[list(missing)] == 0.0)
  with pytest.raises(Exception, match="charge"):
    parse_structure(str(protonated), spec(True), use_jax=False)
  with pytest.raises(ValueError, match="missing_charge_atoms"):
    protein.to_openmm_system()


@requires_optional("openmm", extra="openmm")
def test_real_zero_in_file_is_not_listed_as_missing(tmp_path, protonated_crambin):
  """amber99sb with the type 1 charge written as 0.0: a value, so not listed."""
  from proxide import CoordFormat, OutputSpec, parse_structure

  zeroed, n = re.subn(
    r'(<Atom type="1"[^>]*?) charge="[^"]*"', r'\1 charge="0.0"', _amber99sb_text()
  )
  assert n == 1
  ff_path = tmp_path / "amber99sb_zero_type1.xml"
  ff_path.write_text(zeroed)
  protein = parse_structure(
    str(protonated_crambin("amber99sb")),
    OutputSpec(
      coord_format=CoordFormat.Full,
      parameterize_md=True,
      force_field=str(ff_path),
      add_hydrogens=False,
      strict_parameterization=True,
    ),
    use_jax=False,
  )
  assert tuple(protein.missing_charge_atoms or ()) == ()


@requires_optional("openmm", extra="openmm")
def test_geometry_matched_hydrogens_get_openmm_charges(tmp_path, protonated_crambin):
  """Hydrogens renamed so that no template name matches go through the geometry pass.

  The renamed structure keeps OpenMM's atom order, so each charge is compared with OpenMM's
  charge for the same atom index.
  """
  from openmm import app

  from proxide import CoordFormat, OutputSpec, parse_structure
  from proxide.physics.force_fields.loader import resolve_force_field_path

  ff_path = str(resolve_force_field_path("openmm_bundled/amber99sb"))
  src = Path(protonated_crambin("amber99sb"))
  lines = src.read_text().splitlines(keepends=True)
  count = 0
  renamed = []
  for line in lines:
    if line.startswith("ATOM") and line[76:78].strip() == "H":
      count += 1
      renamed.append(line[:12] + f"Q{count:03d}".ljust(4) + line[16:])
    else:
      renamed.append(line)
  assert count > 100, "1CRN has too few hydrogens to test the geometry pass"
  out = tmp_path / "renamed_hydrogens.pdb"
  out.write_text("".join(renamed))

  # OpenMM matches templates by name, so it takes the original names; the atom order is the same
  original = app.PDBFile(str(src))
  reference = app.ForceField(ff_path).createSystem(
    original.topology, nonbondedMethod=app.NoCutoff, constraints=None, removeCMMotion=False
  )
  ref_nb = _nonbonded(reference)
  ref_charges = np.array(
    [ref_nb.getParticleParameters(i)[0].value_in_unit(_charge_unit())
     for i in range(ref_nb.getNumParticles())]
  )
  protein = parse_structure(
    str(out),
    OutputSpec(
      coord_format=CoordFormat.Full,
      parameterize_md=True,
      force_field=ff_path,
      add_hydrogens=False,
    ),
    use_jax=False,
  )
  # The geometry pass leaves some renamed hydrogens unassigned: a gap of its own, listed in
  # unparameterized_atoms. Every other atom must carry OpenMM's charge.
  unassigned = set(np.asarray(protein.unparameterized_atoms, dtype=int).tolist())
  assert unassigned, "the renamed structure should leave some hydrogens unassigned"
  assigned = np.array([i for i in range(len(ref_charges)) if i not in unassigned])
  assert assigned.size > 600
  assert not tuple(protein.missing_charge_atoms or ()), "a renamed hydrogen lost its charge"
  np.testing.assert_allclose(
    np.asarray(protein.charges)[assigned], ref_charges[assigned], atol=1e-6
  )


# --- Round 2: uncharged winners, refusals, the geometry pass and the export -----------------


def _two_section_xml(path: Path, *, template: tuple[str, str], first: str, second: str) -> Path:
  """RES with X (type A) and Y (type B), and two <NonbondedForce> sections, in that order."""
  xml = (
    "<ForceField>\n"
    "  <AtomTypes>\n"
    '    <Type name="A" class="CA" element="C" mass="12.011"/>\n'
    '    <Type name="B" class="CB" element="C" mass="12.011"/>\n'
    "  </AtomTypes>\n"
    "  <Residues>\n"
    '    <Residue name="RES">\n'
    f'      <Atom name="X" type="A" {template[0]}/>\n'
    f'      <Atom name="Y" type="B" {template[1]}/>\n'
    '      <Bond atomName1="X" atomName2="Y"/>\n'
    "    </Residue>\n"
    "  </Residues>\n"
    '  <NonbondedForce coulomb14scale="0.833333" lj14scale="0.5">\n'
    + first
    + "  </NonbondedForce>\n"
    '  <NonbondedForce coulomb14scale="0.833333" lj14scale="0.5">\n'
    + second
    + "  </NonbondedForce>\n"
    "</ForceField>\n"
  )
  path.write_text(xml)
  return path


@requires_optional("openmm", extra="openmm")
def test_uncharged_last_entry_falls_back_to_the_template_as_openmm_does(tmp_path):
  """Section 2 has no charge for A or B, so the template gives 0.5 and -0.6, as in OpenMM.

  The earlier section's 0.11 and -0.22 must not survive the uncharged winner.
  """
  from openmm import app

  path = _two_section_xml(
    tmp_path / "uncharged_winner.xml",
    template=('charge="0.5"', 'charge="-0.6"'),
    first=_nb_entry("type", "A", 0.11) + _nb_entry("type", "B", -0.22),
    second='    <UseAttributeFromResidue name="charge"/>\n'
    + _sigma_only("type", "A")
    + _sigma_only("type", "B"),
  )
  reference = _openmm_residue_charges(app.ForceField(str(path)), "RES")
  assert reference == pytest.approx({"X": 0.5, "Y": -0.6})
  ours = _proxide_charges(path)
  assert ours["X"] == pytest.approx(0.5, abs=1e-6)
  assert ours["Y"] == pytest.approx(-0.6, abs=1e-6)


@requires_optional("openmm", extra="openmm")
def test_all_uncharged_file_without_use_attribute_takes_the_template_charge(tmp_path):
  """A known difference from OpenMM, pinned so that a change to it shows up here.

  No <NonbondedForce> entry gives a charge and there is no UseAttributeFromResidue, so the
  residue template is the only source. OpenMM refuses this file ("No value specified for
  charge"); proxide accepts it and takes X = 0.5 and Y = -0.6 from the template.
  """
  from openmm import app

  path = _write_xml(
    tmp_path / "uncharged_no_uaf.xml",
    nb_lines=_sigma_only("type", "A") + _sigma_only("type", "B"),
    template=(0.5, -0.6),
    residue_charge=False,
  )
  with pytest.raises(ValueError, match="charge"):
    app.ForceField(str(path))
  ours = _proxide_charges(path)
  assert ours["X"] == pytest.approx(0.5, abs=1e-6)
  assert ours["Y"] == pytest.approx(-0.6, abs=1e-6)


@requires_optional("openmm", extra="openmm")
def test_uncharged_entry_without_use_attribute_is_refused_when_another_entry_gives_a_charge(
  tmp_path,
):
  """OpenMM raises for this file. proxide refuses it too, naming the entry and the missing UseAttributeFromResidue."""
  from openmm import app

  path = _write_xml(
    tmp_path / "refused_no_uaf.xml",
    nb_lines=_sigma_only("type", "A") + _nb_entry("type", "B", -0.22),
    template=(0.5, -0.6),
    residue_charge=False,
  )
  with pytest.raises(ValueError, match="charge"):
    app.ForceField(str(path))
  with pytest.raises(ValueError, match="UseAttributeFromResidue"):
    _proxide_charges(path)


def test_empty_type_or_class_is_refused_not_read_as_every_type(tmp_path):
  """OpenMM reads type="" or class="" as every type. proxide refuses the file instead."""
  for kind, key in (("type", ""), ("class", "")):
    path = _write_xml(
      tmp_path / f"blank_{kind}.xml",
      nb_lines=f'    <Atom {kind}="{key}" charge="0.77" sigma="0.3" epsilon="0.5"/>\n'
      + _nb_entry("type", "B", -0.22),
      template=(None, None),
      residue_charge=False,
    )
    with pytest.raises(Exception, match="is empty"):
      _proxide_charges(path)


@requires_optional("openmm", extra="openmm")
def test_geometry_matched_hydrogen_without_a_charge_is_listed(tmp_path, protonated_crambin):
  """Hydrogens matched only by geometry, with no charge, are listed as missing.

  No entry gives a charge, and the hydrogens are renamed, so no hydrogen matches by name: the
  only way they can be placed is the geometry pass. Each hydrogen that pass places must be
  listed. Some renamed hydrogens stay unplaced (the N-terminal H1 to H3 among them), with or
  without charges, so they are not expected in the list.
  """
  from proxide import CoordFormat, OutputSpec, parse_structure

  ff_path = tmp_path / "amber99sb_no_entry_charge.xml"
  ff_path.write_text(_amber99sb_without_entry_charges_text())

  src = Path(protonated_crambin("amber99sb"))
  count = 0
  renamed = []
  for i, line in enumerate(src.read_text().splitlines(keepends=True)):
    if line.startswith("ATOM") and line[76:78].strip() == "H":
      count += 1
      renamed.append(line[:12] + f"Q{count:03d}".ljust(4) + line[16:])
    else:
      renamed.append(line)
  out = tmp_path / "renamed_geometry.pdb"
  out.write_text("".join(renamed))

  protein = parse_structure(
    str(out),
    OutputSpec(
      coord_format=CoordFormat.Full,
      parameterize_md=True,
      force_field=str(ff_path),
      add_hydrogens=False,
      strict_parameterization=False,
    ),
    use_jax=False,
  )
  missing = set(int(i) for i in (protein.missing_charge_atoms or ()))
  names = [str(n).strip() for n in protein.atom_names]
  renamed_hydrogens = {i for i, n in enumerate(names) if n.startswith("Q")}
  assert len(renamed_hydrogens) == count > 100
  unassigned = set(np.asarray(protein.unparameterized_atoms, dtype=int).tolist())
  placed = renamed_hydrogens - unassigned
  assert len(placed) > 100, "the geometry pass placed too few renamed hydrogens for this test"
  assert placed <= missing, "a geometry-matched hydrogen was not listed as missing"
  assert np.all(np.asarray(protein.charges)[sorted(missing)] == 0.0)


@requires_optional("openmm", extra="openmm")
def test_export_refuses_an_unknown_missing_charge_list(protonated_crambin):
  """missing_charge_atoms=None is unknown, and the export refuses it as it does the template list."""
  from proxide import CoordFormat, OutputSpec, parse_structure
  from proxide.physics.force_fields.loader import resolve_force_field_path

  protein = parse_structure(
    str(protonated_crambin("amber99sb")),
    OutputSpec(
      coord_format=CoordFormat.Full,
      parameterize_md=True,
      force_field=str(resolve_force_field_path("openmm_bundled/amber99sb")),
      add_hydrogens=False,
      strict_parameterization=True,
    ),
    use_jax=False,
  )
  assert protein.missing_charge_atoms is not None
  unknown = protein.replace(missing_charge_atoms=None)
  with pytest.raises(ValueError, match="unknown"):
    unknown.to_openmm_system()
