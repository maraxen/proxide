"""Improper torsions match OpenMM's for the same force-field file (FR-25, debt 4378).

The reference is OpenMM. For each (structure, force field) pair it builds a System from a
copy of the XML with every ``<Proper>`` entry removed, so each ``PeriodicTorsionForce``
term it creates is an improper. Proxide's impropers are compared with that list, quad by
quad: atom order, periodicity, phase and force constant. The improper energy of proxide's
quads, evaluated by OpenMM, must match OpenMM's own energy to 0.01 kJ/mol.

The reference never reads proxide's arrays. The two sides share only the PDB file, which
is written once from OpenMM's hydrogen-complete topology, so atom indices agree by
construction. The test also checks atom names on both sides.

Requires OpenMM (``uv sync --extra openmm``).
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from tests._optional import requires_optional

REPO = Path(__file__).resolve().parents[2]
ASSETS = REPO / "src" / "proxide" / "assets"
IO_DATA = REPO / "crates" / "proxide-io" / "tests" / "data"

# proxide stores improper k in kcal/mol; OpenMM works in kJ/mol
KCAL_TO_KJ = 4.184
ENERGY_TOL_KJ = 0.01

STRUCTURES = {"1UBQ": IO_DATA / "1UBQ.cif", "1CRN": IO_DATA / "1CRN.cif"}
FORCE_FIELDS = {
    # shipped with `ordering="amber"`
    "ff14SB": ASSETS / "protein.ff14SB.xml",
    "ff19SB": ASSETS / "protein.ff19SB.xml",
    # no `ordering` attribute, so OpenMM's `default` ordering
    "amber99sb-default": ASSETS / "openmm_bundled" / "amber99sb.xml",
}


def _protonated_pdb(structure: Path, ff_xml: Path, out_dir: Path) -> Path:
    """Strip waters and hydrogens, then rebuild hydrogens with OpenMM's Modeller."""
    from openmm import app

    source = app.PDBxFile(str(structure)) if structure.suffix == ".cif" else app.PDBFile(str(structure))
    modeller = app.Modeller(source.topology, source.positions)
    modeller.delete([r for r in modeller.topology.residues() if r.name in ("HOH", "WAT")])
    modeller.delete(
        [a for a in modeller.topology.atoms() if a.element is not None and a.element.symbol == "H"]
    )
    modeller.addHydrogens(app.ForceField(str(ff_xml)))
    out = out_dir / f"{structure.stem}_{ff_xml.stem}.pdb"
    with open(out, "w") as handle:
        app.PDBFile.writeFile(modeller.topology, modeller.positions, handle, keepIds=True)
    return out


def _openmm_impropers(pdb: Path, ff_xml: Path, out_dir: Path):
    """Return (torsions, positions, atom names) from OpenMM alone.

    ``torsions`` holds ``((a, b, c, d), periodicity, phase_rad, k_kJ)`` for each term OpenMM
    adds. With the ``<Proper>`` entries removed from the XML, these are the impropers.
    """
    from openmm import PeriodicTorsionForce, unit
    from openmm.app import PDBFile, ForceField, NoCutoff

    tree = ET.parse(ff_xml)
    for force in tree.getroot().iter("PeriodicTorsionForce"):
        for proper in list(force.findall("Proper")):
            force.remove(proper)
    stripped = out_dir / f"{ff_xml.stem}_impropers_only.xml"
    tree.write(stripped)

    pdb_file = PDBFile(str(pdb))
    system = ForceField(str(stripped)).createSystem(pdb_file.topology, nonbondedMethod=NoCutoff)
    torsions = []
    for force in system.getForces():
        if isinstance(force, PeriodicTorsionForce):
            for i in range(force.getNumTorsions()):
                a, b, c, d, per, phase, k = force.getTorsionParameters(i)
                torsions.append(
                    (
                        (a, b, c, d),
                        per,
                        phase.value_in_unit(unit.radian),
                        k.value_in_unit(unit.kilojoule_per_mole),
                    )
                )
    names = [atom.name for atom in pdb_file.topology.atoms()]
    positions = pdb_file.positions
    return torsions, positions, names


def _proxide_impropers(pdb: Path, ff_xml: Path):
    """Return ``(torsions, names, n_atoms)`` from proxide's parameterized output."""
    from proxide import CoordFormat, OutputSpec, parse_structure

    parsed = parse_structure(
        str(pdb),
        OutputSpec(
            coord_format=CoordFormat.Full,
            parameterize_md=True,
            force_field=str(ff_xml),
            add_hydrogens=False,
        ),
    )
    quads = np.asarray(parsed.impropers).reshape(-1, 4)
    torsions = []
    if len(quads):
        terms = np.asarray(parsed.improper_params).reshape(len(quads), -1, 3)
        for quad, rows in zip(quads, terms):
            for per, phase, k in rows:
                if k != 0.0:
                    torsions.append(
                        (
                            tuple(int(x) for x in quad),
                            int(per),
                            float(phase),
                            float(k) * KCAL_TO_KJ,
                        )
                    )
    names = [str(n).strip() for n in parsed.atom_names]
    return torsions, names, len(parsed.charges)


def _energy_kj(n_atoms: int, positions, torsions) -> float:
    """Evaluate a PeriodicTorsionForce built from explicit quads, on the Reference platform."""
    from openmm import Context, PeriodicTorsionForce, Platform, System, VerletIntegrator, unit

    system = System()
    for _ in range(n_atoms):
        system.addParticle(1.0)
    force = PeriodicTorsionForce()
    for (a, b, c, d), per, phase, k in torsions:
        force.addTorsion(a, b, c, d, per, phase, k)
    system.addForce(force)
    context = Context(
        system,
        VerletIntegrator(0.001),
        Platform.getPlatformByName("Reference"),
    )
    context.setPositions(positions)
    state = context.getState(getEnergy=True)
    return state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)


@requires_optional("openmm", extra="openmm")
@pytest.mark.parametrize("ff_name", sorted(FORCE_FIELDS))
@pytest.mark.parametrize("structure_name", sorted(STRUCTURES))
class TestImproperParity:
    """Every improper, and its energy, matches OpenMM for the same XML."""

    def test_impropers_match_openmm(self, tmp_path: Path, structure_name: str, ff_name: str):
        ff_xml = FORCE_FIELDS[ff_name]
        pdb = _protonated_pdb(STRUCTURES[structure_name], ff_xml, tmp_path)

        reference, positions, ref_names = _openmm_impropers(pdb, ff_xml, tmp_path)
        proxide, names, n_atoms = _proxide_impropers(pdb, ff_xml)

        assert names == ref_names, "atom names differ between proxide and OpenMM"
        assert n_atoms == len(ref_names)
        assert reference, "OpenMM produced no impropers: the reference is not informative"

        # Same multiset of (quad in OpenMM's order, periodicity, phase, k)
        def key(term):
            quad, per, phase, k = term
            # f32 storage on proxide's side: compare to 1e-3 kJ/mol and 1e-3 rad
            return (tuple(quad), per, round(phase, 3), round(k, 3))

        ref_counts = Counter(key(t) for t in reference)
        prx_counts = Counter(key(t) for t in proxide)
        only_ref = ref_counts - prx_counts
        only_prx = prx_counts - ref_counts
        assert not only_ref and not only_prx, (
            f"{len(only_ref)} OpenMM terms missing from proxide, "
            f"{len(only_prx)} extra in proxide; first missing: {list(only_ref)[:3]}, "
            f"first extra: {list(only_prx)[:3]}"
        )

        # Energy of proxide's quads, evaluated by OpenMM, against OpenMM's own energy
        e_ref = _energy_kj(n_atoms, positions, reference)
        e_prx = _energy_kj(n_atoms, positions, proxide)
        assert abs(e_ref - e_prx) < ENERGY_TOL_KJ, (
            f"improper energy differs: OpenMM {e_ref:.6f}, proxide {e_prx:.6f} kJ/mol"
        )
