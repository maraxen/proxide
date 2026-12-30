"""AC-3 and the FR-6 part of AC-5: type and class selectors match as OpenMM matches them.

AC-3: type-then-class, class-then-type and a class entry whose name is also a type give
OpenMM's sigma and epsilon, through `parse_structure` and through `load_force_field`.

The variants are copies of the bundled `amber14/protein.ff14SB.xml` with one extra
`<NonbondedForce>` entry each; OpenMM reads the same copy, so it is the reference.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
BASE_FF = REPO / "src" / "proxide" / "assets" / "openmm_bundled" / "amber14" / "protein.ff14SB.xml"
STRUCTURE = REPO / "tests" / "data" / "1UBQ_protonated.pdb"

# The ALA CB atom has type protein-CT, class CT; the ALA CA atom has type protein-CX, class CX.
CT_ENTRY = '<Atom epsilon="0.4577296" sigma="0.3399669508423535" type="protein-CT"/>'
CLASS_CT = '<Atom class="CT" epsilon="0.6000" sigma="0.3600"/>'
CLASS_COLLIDES = '<Atom class="protein-CX" epsilon="0.7000" sigma="0.4000"/>'


def _variant(tmp_path: Path, name: str, *, before: str = "", after: str = "") -> Path:
  text = BASE_FF.read_text()
  assert text.count(CT_ENTRY) == 1, "the bundled file changed; update CT_ENTRY"
  text = text.replace(CT_ENTRY, before + CT_ENTRY + after, 1)
  out = tmp_path / f"{name}.xml"
  out.write_text(text)
  return out


VARIANTS = {
  # The class entry comes after the type entry, so it is the last in document order and wins.
  "type_then_class": {"after": CLASS_CT},
  # The class entry comes first, so the type entry after it wins.
  "class_then_type": {"before": CLASS_CT},
  # A class named like a type must not match the atoms of that type: CA is protein-CX of class CX.
  "class_named_as_type": {"after": CLASS_COLLIDES},
}


def _openmm_nonbonded(ff_path: Path):
  """Per-atom (sigma nm, epsilon kJ/mol) of the structure, from OpenMM's createSystem."""
  import openmm as mm
  from openmm import app
  from openmm import unit as u

  pdb = app.PDBFile(str(STRUCTURE))
  system = app.ForceField(str(ff_path)).createSystem(
    pdb.topology,
    nonbondedMethod=app.NoCutoff,
    constraints=None,
    rigidWater=False,
    removeCMMotion=False,
  )
  force = next(f for f in system.getForces() if isinstance(f, mm.NonbondedForce))
  positions = np.asarray(pdb.positions.value_in_unit(u.angstrom))
  rows = []
  for index in range(system.getNumParticles()):
    _, sigma, epsilon = force.getParticleParameters(index)
    rows.append((
      float(sigma.value_in_unit(u.nanometers)),  # ty: ignore[unresolved-attribute]  # openmm ships no stubs
      float(epsilon.value_in_unit(u.kilojoule_per_mole)),
    ))
  return positions, rows


def _proxide_nonbonded(ff_path: Path):
  """Per-atom (position, sigma nm, epsilon kJ/mol) from parse_structure."""
  from proxide import CoordFormat, OutputSpec, parse_structure

  protein = parse_structure(
    STRUCTURE,
    OutputSpec(
      coord_format=CoordFormat.Full,
      parameterize_md=True,
      force_field=str(ff_path),
      add_hydrogens=False,
    ),
    use_jax=False,
  )
  coords = np.asarray(protein.coordinates).reshape(-1, 3)
  sigma = np.asarray(protein.sigmas, dtype=float).reshape(-1) * 0.1  # Angstrom -> nm
  epsilon = np.asarray(protein.epsilons, dtype=float).reshape(-1) * 4.184  # kcal -> kJ
  return coords, sigma, epsilon


@pytest.mark.parametrize("name", sorted(VARIANTS))
def test_parse_structure_matches_openmm_sigma_and_epsilon(tmp_path, name):
  ff_path = _variant(tmp_path, name, **VARIANTS[name])
  omm_positions, omm_rows = _openmm_nonbonded(ff_path)
  coords, sigma, epsilon = _proxide_nonbonded(ff_path)
  assert len(omm_rows) == len(coords) == len(sigma)
  # Map each OpenMM atom to ours by its position: the two readers order atoms differently.
  for k, row in enumerate(omm_rows):
    distances = np.linalg.norm(coords - omm_positions[k], axis=1)
    i = int(np.argmin(distances))
    assert distances[i] < 1e-2, f"atom {k} of OpenMM has no atom at its position"
    assert sigma[i] == pytest.approx(row[0], rel=1e-5), f"sigma of atom {k}"
    assert epsilon[i] == pytest.approx(row[1], rel=1e-5), f"epsilon of atom {k}"


def test_variants_differ_from_the_bundled_file():
  """Guard: the variants must change the ALA CB values, or the test proves nothing."""
  base = BASE_FF.read_text()
  assert base.count(CT_ENTRY) == 1
  assert CLASS_CT not in base and CLASS_COLLIDES not in base


@pytest.mark.parametrize("name", sorted(VARIANTS))
def test_load_force_field_matches_openmm_for_ala_cb(tmp_path, name):
  from proxide.physics.force_fields import load_force_field

  ff_path = _variant(tmp_path, name, **VARIANTS[name])
  ff = load_force_field(str(ff_path))
  cb = ff.atom_key_to_id[("ALA", "CB")]
  ca = ff.atom_key_to_id[("ALA", "CA")]
  omm_positions, omm_rows = _openmm_nonbonded(ff_path)
  # Any ALA CB of the structure has the same type; take the first.
  import openmm.app as app

  names = [a for a in app.PDBFile(str(STRUCTURE)).topology.atoms()]
  ala_cb = next(k for k, atom in enumerate(names) if atom.residue.name == "ALA" and atom.name == "CB")
  ala_ca = next(k for k, atom in enumerate(names) if atom.residue.name == "ALA" and atom.name == "CA")
  assert ff.sigmas_by_id[cb] == pytest.approx(omm_rows[ala_cb][0], rel=1e-5)
  assert ff.epsilons_by_id[cb] == pytest.approx(omm_rows[ala_cb][1], rel=1e-5)
  assert ff.sigmas_by_id[ca] == pytest.approx(omm_rows[ala_ca][0], rel=1e-5)
  assert ff.epsilons_by_id[ca] == pytest.approx(omm_rows[ala_ca][1], rel=1e-5)


def test_bond_naming_both_type_and_class_is_refused_by_name(tmp_path):
  """AC-5 (FR-6): an atom with both attributes raises, and the message names the file, the
  element, the atom and both values."""
  from proxide.physics.force_fields import load_force_field

  text = BASE_FF.read_text()
  bond = 'length="0.1525" type1="protein-C" type2="protein-C"'
  assert text.count(bond) == 1
  bad = tmp_path / "both_attributes.xml"
  bad.write_text(text.replace(bond, 'length="0.1525" type1="protein-C" class1="C" type2="protein-C"', 1))
  with pytest.raises(ValueError) as info:
    load_force_field(str(bad))
  message = str(info.value)
  assert "both_attributes.xml" in message
  assert "<Bond>" in message
  assert "protein-C" in message and "\"C\"" in message
  assert re.search(r"atom 1 names both", message)
