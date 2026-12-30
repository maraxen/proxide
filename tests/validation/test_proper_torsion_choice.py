"""Proper torsions follow OpenMM's choice, and a missing Lennard-Jones entry is refused.

Debt 4598. OpenMM 8.6.1 `PeriodicTorsionGenerator.createForce` adds the terms of one entry per
proper quadruple: the first specific (no wildcard) match, else the first wildcard match. Exact
duplicates, reversed duplicates and further wildcards are not added.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

from tests._optional import requires_optional

CRN_PDB = Path("crates/proxide-io/tests/data/1CRN.pdb")
AMBER03 = "openmm_bundled/amber03.xml"


def _protonated_copy(ff_path: str, out: Path) -> Path:
    """1CRN with hydrogens placed by OpenMM, as the parity tests place them (seeded, Reference)."""
    from openmm import app

    from tests.validation.test_openmm_export_parity import _add_hydrogens

    forcefield = app.ForceField(ff_path)
    pdb = app.PDBFile(str(CRN_PDB))
    modeller = app.Modeller(pdb.topology, pdb.positions)
    _add_hydrogens(modeller, forcefield)
    with open(out, "w") as handle:
        app.PDBFile.writeFile(modeller.topology, modeller.positions, handle, keepIds=True)
    return out


# ------------------------------------------------------------------ debt 4598: amber03 torsions


@requires_optional("openmm", extra="openmm")
def test_amber03_proper_torsion_energy_matches_openmm_on_1crn(tmp_path):
    """amber03's proper torsion energy on 1CRN equals OpenMM's, with one term per quadruple.

    amber03.xml has reversed pairs such as C-N-CT-CT and CT-CT-N-C with different terms. OpenMM
    applies only the first. Before the fix the proper energy was off by tens to hundreds of kJ/mol.
    """
    from openmm import app

    from proxide import CoordFormat, OutputSpec, parse_structure
    from proxide.physics.force_fields.loader import resolve_force_field_path
    from tests.validation.test_openmm_export_parity import _energies_by_class

    ff_path = str(resolve_force_field_path(AMBER03))
    protonated = _protonated_copy(ff_path, tmp_path / "1crn_amber03.pdb")
    pdb = app.PDBFile(str(protonated))

    stripped = tmp_path / "amber03_proper_only.xml"
    stripped.write_text(
        "\n".join(line for line in Path(ff_path).read_text().splitlines() if "<Improper" not in line)
    )
    reference = _energies_by_class(
        app.ForceField(str(stripped)).createSystem(
            pdb.topology,
            nonbondedMethod=app.NoCutoff,
            constraints=None,
            rigidWater=False,
            removeCMMotion=False,
        ),
        pdb.positions,
    )["PeriodicTorsionForce"]

    protein = parse_structure(
        str(protonated),
        OutputSpec(
            coord_format=CoordFormat.Full,
            parameterize_md=True,
            force_field=ff_path,
            add_hydrogens=False,
        ),
        use_jax=False,
    )
    protein = dataclasses.replace(protein, impropers=None, improper_params=None)
    omm = _energies_by_class(protein.to_openmm_system(), pdb.positions)

    assert abs(reference) > 100.0, "the comparison must not be vacuous"
    assert omm["PeriodicTorsionForce"] == pytest.approx(reference, abs=0.01 + 1e-5 * abs(reference))


# ------------------------------------------------------- debt 4598: synthetic proper-torsion cases

# One residue per scenario. Each has its own classes, so no other residue's entries match it.
# The wildcard class "" matches any atom, so the wildcard entries are keyed on the middle classes.
#   RVA  reversed duplicate: A1-A2-A3-A4 (first) and its reverse A4-A3-A2-A1 (second)
#   RVB  two duplicates in the same direction, different periodicity
#   RVC  wildcard before the exact entry
#   RVE  wildcard after the exact entry
#   RVD  two wildcard entries, no exact entry
_SCENARIOS = ("RVA", "RVB", "RVC", "RVE", "RVD")


def _synthetic_forcefield_xml() -> str:
    def cls(prefix: str) -> list[str]:
        return [f"{prefix}{i}" for i in range(1, 5)]

    names = [n for p in "ABCED" for n in cls(p)]
    types = "".join(
        f'<Type name="{n}" class="{n}" element="C" mass="12.011"/>' for n in names
    )
    # Atom names differ per residue: OpenMM matches templates by atom name, so identical names
    # would make every residue match every template.
    residues = "".join(
        f'<Residue name="RV{p}">'
        + "".join(f'<Atom name="{p}{i}" type="{p}{i}"/>' for i in range(1, 5))
        + "".join(
            f'<Bond atomName1="{p}{i}" atomName2="{p}{i + 1}"/>' for i in range(1, 4)
        )
        + "</Residue>"
        for p in "ABCED"
    )
    bonds = "".join(
        f'<Bond class1="{p}{i}" class2="{p}{i + 1}" length="0.15" k="250000"/>'
        for p in "ABCED"
        for i in range(1, 4)
    )
    angles = "".join(
        f'<Angle class1="{p}{i}" class2="{p}{i + 1}" class3="{p}{i + 2}" angle="1.9" k="400"/>'
        for p in "ABCED"
        for i in range(1, 3)
    )
    nonbonded = "".join(
        f'<Atom type="{n}" charge="0.0" sigma="0.34" epsilon="0.4"/>' for n in names
    )

    def proper(c1, c2, c3, c4, *terms):
        attrs = f'class1="{c1}" class2="{c2}" class3="{c3}" class4="{c4}"'
        for index, (per, phase, k) in enumerate(terms, start=1):
            attrs += f' periodicity{index}="{per}" phase{index}="{phase}" k{index}="{k}"'
        return f"<Proper {attrs}/>"

    a, b, c, e, d = cls("A"), cls("B"), cls("C"), cls("E"), cls("D")
    propers = "".join(
        [
            # RVA: reversed duplicate, the first entry wins.
            proper(a[0], a[1], a[2], a[3], (1, 0.0, 2.0)),
            proper(a[3], a[2], a[1], a[0], (2, 0.0, 1.5)),
            # RVB: two duplicates in the same direction, the first entry wins.
            proper(b[0], b[1], b[2], b[3], (1, 0.0, 1.0)),
            proper(b[0], b[1], b[2], b[3], (3, 3.14159265359, 0.7)),
            # RVC: wildcard before the exact entry.
            proper("", c[1], c[2], "", (2, 0.0, 3.0)),
            proper(c[0], c[1], c[2], c[3], (1, 0.0, 1.0)),
            # RVE: the exact entry before a wildcard entry.
            proper(e[0], e[1], e[2], e[3], (1, 0.0, 1.0)),
            proper("", e[1], e[2], "", (4, 0.0, 0.4)),
            # RVD: two wildcards, the first wins.
            proper("", d[1], d[2], "", (1, 0.0, 1.0)),
            proper("", d[1], d[2], "", (2, 0.0, 0.5)),
        ]
    )
    return (
        "<ForceField><AtomTypes>" + types + "</AtomTypes>"
        + "<Residues>" + residues + "</Residues>"
        + "<HarmonicBondForce>" + bonds + "</HarmonicBondForce>"
        + "<HarmonicAngleForce>" + angles + "</HarmonicAngleForce>"
        + "<PeriodicTorsionForce>" + propers + "</PeriodicTorsionForce>"
        + '<NonbondedForce coulomb14scale="0.833333" lj14scale="0.5">' + nonbonded
        + "</NonbondedForce></ForceField>"
    )


def _one_residue_pdb(path: Path, residue: str) -> Path:
    """A four-atom zig-zag chain of one residue, as ATOM records.

    ATOM, not HETATM: proxide sends HETATM residues to the ligand path, and OpenMM's writer
    would write a non-standard residue as HETATM.
    """
    prefix = residue[-1]  # RV<letter>: the atom names of that residue's template
    coords = [(0.0, 0.0, 0.0), (1.5, 0.0, 0.0), (2.0, 1.4, 0.0), (3.0, 1.6, 1.0)]  # angstrom
    lines = [
        f"ATOM  {i:5d} {prefix + str(i):<3s}  {residue:>3s} A{1:4d}    "
        f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {'C':>2s}"
        for i, (x, y, z) in enumerate(coords, start=1)
    ]
    path.write_text("\n".join(lines) + "\nEND\n")
    return path


@pytest.mark.parametrize("residue", _SCENARIOS)
@requires_optional("openmm", extra="openmm")
def test_synthetic_proper_torsion_choice_matches_openmm(tmp_path, residue):
    """Each scenario's proper torsion energy equals OpenMM's, for the entry OpenMM applies."""
    from openmm import app

    from proxide import CoordFormat, OutputSpec, parse_structure
    from tests.validation.test_openmm_export_parity import _energies_by_class

    ff_path = tmp_path / "synthetic_torsions.xml"
    ff_path.write_text(_synthetic_forcefield_xml())
    pdb_path = _one_residue_pdb(tmp_path / f"{residue}.pdb", residue)
    pdb = app.PDBFile(str(pdb_path))
    # OpenMM's PDB reader adds bonds only for standard residues, so the chain's bonds are added
    # here. The four-atom chains have the same shape, so OpenMM cannot pick the template by
    # graph; the residue's own template is named explicitly.
    atoms = list(pdb.topology.atoms())
    for left, right in zip(atoms, atoms[1:]):
        pdb.topology.addBond(left, right)
    residue_obj = next(iter(pdb.topology.residues()))

    reference = _energies_by_class(
        app.ForceField(str(ff_path)).createSystem(
            pdb.topology,
            nonbondedMethod=app.NoCutoff,
            constraints=None,
            rigidWater=False,
            removeCMMotion=False,
            residueTemplates={residue_obj: residue},
        ),
        pdb.positions,
    )["PeriodicTorsionForce"]

    protein = parse_structure(
        str(pdb_path),
        OutputSpec(
            coord_format=CoordFormat.Full,
            parameterize_md=True,
            force_field=str(ff_path),
            add_hydrogens=False,
        ),
        use_jax=False,
    )
    omm = _energies_by_class(protein.to_openmm_system(), pdb.positions)

    assert abs(reference) > 0.01, "the comparison must not be vacuous"
    assert omm["PeriodicTorsionForce"] == pytest.approx(reference, abs=0.01 + 1e-5 * abs(reference))
