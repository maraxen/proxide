"""Water from a force-field file's own water template (FR-8 to FR-10, AC-4, AC-5).

The table lists every shipped file that has a water template, found by composition (one O,
two H and otherwise only massless sites). Its expected result is one of:

- ``refused: <reason>``: ``load_forcefield`` raises a ValueError whose message contains the reason
  and names the file. These are the files the parser refused at 2dabad4.
- ``parameterized``: three sites. A three-atom water takes the file's charge, sigma and epsilon
  on each site, and those equal OpenMM's.
- ``unparameterized``: more than three sites. A three-atom water is listed in
  ``unparameterized_atoms`` and strict mode raises; a complete water takes the file's values,
  which equal OpenMM's.

Values are compared in OpenMM's units (nm, kJ/mol) with ``UnitSystem.OpenMM``.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

from proxide import UnitSystem, _proxider
from proxide.io.parsing.backend import OutputSpec
from tests._optional import require_optional

ASSETS_DIR = Path(__file__).parents[2] / "src" / "proxide" / "assets"
FF14SB = ASSETS_DIR / "protein.ff14SB.xml"
SOLVENT_NAMES = ("HOH", "WAT")

# (path under ASSETS_DIR, template residue name, number of sites, expected result)
TABLE: list[tuple[str, str, int, str]] = [
    ("charmm/waters_ions_default.xml", "TIP3", 3, "refused: is not implemented"),
    ("charmm/waters_ions_tip3p_pme_b.xml", "TP3B", 3, "refused: is not implemented"),
    ("openmm_bundled/amber14/opc.xml", "HOH", 4, "unparameterized"),
    ("openmm_bundled/amber14/opc3.xml", "HOH", 3, "parameterized"),
    ("openmm_bundled/amber14/spce.xml", "HOH", 3, "parameterized"),
    ("openmm_bundled/amber14/tip3p.xml", "HOH", 3, "parameterized"),
    ("openmm_bundled/amber14/tip3pfb.xml", "HOH", 3, "parameterized"),
    ("openmm_bundled/amber14/tip4pew.xml", "HOH", 4, "unparameterized"),
    ("openmm_bundled/amber14/tip4pfb.xml", "HOH", 4, "unparameterized"),
    ("openmm_bundled/amber19/opc.xml", "HOH", 4, "unparameterized"),
    ("openmm_bundled/amber19/opc3.xml", "HOH", 3, "parameterized"),
    ("openmm_bundled/amber19/spce.xml", "HOH", 3, "parameterized"),
    ("openmm_bundled/amber19/tip3p.xml", "HOH", 3, "parameterized"),
    ("openmm_bundled/amber19/tip3pfb.xml", "HOH", 3, "parameterized"),
    ("openmm_bundled/amber19/tip4pew.xml", "HOH", 4, "unparameterized"),
    ("openmm_bundled/amber19/tip4pfb.xml", "HOH", 4, "unparameterized"),
    ("openmm_bundled/amoeba2009.xml", "HOH", 3, "refused: is not implemented"),
    ("openmm_bundled/amoeba2013.xml", "HOH", 3, "refused: is not implemented"),
    ("openmm_bundled/amoeba2018.xml", "HOH", 3, "refused: is not implemented"),
    ("openmm_bundled/charmm36/spce.xml", "SPCE", 3, "refused: is not implemented"),
    ("openmm_bundled/charmm36/tip3p-pme-b.xml", "TP3B", 3, "refused: is not implemented"),
    ("openmm_bundled/charmm36/tip3p-pme-f.xml", "TP3F", 3, "refused: is not implemented"),
    ("openmm_bundled/charmm36/tip4p2005.xml", "TP45", 4, "refused: is not implemented"),
    ("openmm_bundled/charmm36/tip4pew.xml", "TP4E", 4, "refused: is not implemented"),
    ("openmm_bundled/charmm36/tip5p.xml", "TIP5", 5, "refused: is not implemented"),
    ("openmm_bundled/charmm36/tip5pew.xml", "TP5E", 5, "refused: is not implemented"),
    ("openmm_bundled/charmm36/water.xml", "TIP3", 3, "refused: is not implemented"),
    ("openmm_bundled/charmm36_2024/spce.xml", "SPCE", 3, "refused: is not implemented"),
    ("openmm_bundled/charmm36_2024/tip3p-pme-b.xml", "TP3B", 3, "refused: is not implemented"),
    ("openmm_bundled/charmm36_2024/tip3p-pme-f.xml", "TP3F", 3, "refused: is not implemented"),
    ("openmm_bundled/charmm36_2024/tip4p2005.xml", "TP45", 4, "refused: is not implemented"),
    ("openmm_bundled/charmm36_2024/tip4pew.xml", "TP4E", 4, "refused: is not implemented"),
    ("openmm_bundled/charmm36_2024/tip5p.xml", "TIP5", 5, "refused: is not implemented"),
    ("openmm_bundled/charmm36_2024/tip5pew.xml", "TP5E", 5, "refused: is not implemented"),
    ("openmm_bundled/charmm36_2024/water.xml", "TIP3", 3, "refused: is not implemented"),
    ("openmm_bundled/charmm_polar_2013.xml", "SWM4", 5, "refused: is not read"),
    ("openmm_bundled/charmm_polar_2019.xml", "SWM4", 5, "refused: is not implemented"),
    ("openmm_bundled/charmm_polar_2023.xml", "SWM4", 5, "refused: is not implemented"),
    ("openmm_bundled/iamoeba.xml", "HOH", 3, "refused: is not implemented"),
    ("openmm_bundled/opc.xml", "HOH", 4, "unparameterized"),
    ("openmm_bundled/opc3.xml", "HOH", 3, "parameterized"),
    ("openmm_bundled/spce.xml", "HOH", 3, "parameterized"),
    ("openmm_bundled/swm4ndp.xml", "HOH", 5, "refused: is not read"),
    ("openmm_bundled/tip3p.xml", "HOH", 3, "parameterized"),
    ("openmm_bundled/tip3pfb.xml", "HOH", 3, "parameterized"),
    ("openmm_bundled/tip4pew.xml", "HOH", 4, "unparameterized"),
    ("openmm_bundled/tip4pfb.xml", "HOH", 4, "unparameterized"),
    ("openmm_bundled/tip5p.xml", "HOH", 5, "unparameterized"),
    ("water/tip3p_standard.xml", "HOH", 3, "parameterized"),
    ("water/tip4pew_standard.xml", "HOH", 4, "unparameterized"),
    ("water/tip4pfb_standard.xml", "HOH", 4, "unparameterized"),
]


def _water_template(path: Path) -> tuple[str, list[tuple[str, str]]]:
    """Name and (site name, element) of the water template of a file, by composition."""
    root = ET.parse(path).getroot()
    types = {t.get("name"): t.get("element", "") for t in root.iter("Type")}
    for res in root.iter("Residue"):
        atoms = [(a.get("name"), types.get(a.get("type"), "?")) for a in res.iter("Atom")]
        elements = [element for _, element in atoms]
        if elements.count("O") == 1 and elements.count("H") == 2 and all(e in ("O", "H", "") for e in elements):
            return res.get("name"), atoms
    raise AssertionError(f"no water template in {path}")


def _sites(path: Path, n_sites: int) -> tuple[str, list[tuple[str, str]]]:
    name, atoms = _water_template(path)
    assert len(atoms) == n_sites, f"{path}: table says {n_sites} sites, file has {len(atoms)}"
    return name, atoms


def _pdb(path: Path, res_name: str, sites: list[tuple[str, str]]) -> None:
    """A structure of one HETATM water with the given (name, element) sites. Only sites with an
    element are written: PDB cannot carry a massless site (see test_pdb_refuses_a_massless_site)."""
    lines = []
    for i, (name, element) in enumerate(sites, start=1):
        lines.append(
            f"HETATM{i:5d} {name:<4s} HOH W   1    "
            f"{0.5 * i:8.3f}{0.25:8.3f}{0.0:8.3f}  1.00 20.00          {element:>2s}"
        )
    lines.append("END")
    path.write_text("\n".join(lines) + "\n")


def _openmm_nonbonded(path: Path, res_name: str, sites: list[tuple[str, str]]) -> np.ndarray:
    """Charge (e), sigma (nm) and epsilon (kJ/mol) per site, from OpenMM for the same file."""
    openmm = require_optional("openmm", extra="openmm")
    from openmm import app, unit

    elements = {"O": app.element.oxygen, "H": app.element.hydrogen}
    topology = app.Topology()
    residue = topology.addResidue(res_name, topology.addChain())
    atoms = [topology.addAtom(name, elements.get(element), residue) for name, element in sites]
    # The O-H bonds, so that OpenMM matches the template by its graph. A massless site has none.
    oxygen = next(a for a, (_, element) in zip(atoms, sites) if element == "O")
    for atom, (_, element) in zip(atoms, sites):
        if element == "H":
            topology.addBond(oxygen, atom)
    system = app.ForceField(str(path)).createSystem(topology)
    nonbonded = next(f for f in system.getForces() if isinstance(f, openmm.NonbondedForce))
    values = []
    for i in range(len(sites)):
        charge, sigma, epsilon = nonbonded.getParticleParameters(i)
        values.append(
            (
                charge.value_in_unit(unit.elementary_charge),
                sigma.value_in_unit(unit.nanometer),
                epsilon.value_in_unit(unit.kilojoule_per_mole),
            )
        )
    return np.asarray(values)


def _parse(pdb: Path, path: Path, **options):
    spec = OutputSpec(
        parameterize_md=True,
        remove_solvent=False,
        force_field=str(path),
        unit_system=UnitSystem.OpenMM,
        **options,
    )
    return _proxider.parse_structure(str(pdb), spec)


def _assert_matches_openmm(result, expected: np.ndarray, atoms: list[int]) -> None:
    got = np.column_stack(
        [
            np.asarray(result["charges"])[atoms],
            np.asarray(result["sigmas"])[atoms],
            np.asarray(result["epsilons"])[atoms],
        ]
    )
    np.testing.assert_allclose(got, expected, rtol=1e-5, atol=1e-6)


def test_table_lists_every_shipped_water_template():
    """A file added to, or removed from, the assets must be added to, or removed from, the table."""
    found = set()
    for path in ASSETS_DIR.rglob("*.xml"):
        try:
            root = ET.parse(path).getroot()
        except ET.ParseError:
            continue
        types = {t.get("name"): t.get("element", "") for t in root.iter("Type")}
        for res in root.iter("Residue"):
            elements = [types.get(a.get("type"), "?") for a in res.iter("Atom")]
            if elements.count("O") == 1 and elements.count("H") == 2 and all(e in ("O", "H", "") for e in elements):
                found.add(path.relative_to(ASSETS_DIR).as_posix())
    assert found == {row[0] for row in TABLE}


@pytest.mark.parametrize(("rel", "res_name", "n_sites", "expected"), TABLE, ids=[r[0] for r in TABLE])
def test_file_gives_its_expected_result(tmp_path, rel, res_name, n_sites, expected):
    path = ASSETS_DIR / rel
    if expected.startswith("refused"):
        # The refusal names the file and the reason the table gives (`refused: <reason>`).
        reason = expected.split(": ", 1)[1]
        with pytest.raises(ValueError, match=re.escape(reason)) as info:
            _proxider.load_forcefield(str(path))
        assert rel.rsplit("/", 1)[-1] in str(info.value), str(info.value)
        return

    template_name, atoms = _sites(path, n_sites)
    assert template_name == res_name
    o_sites = [s for s in atoms if s[1] == "O"]
    h_sites = [s for s in atoms if s[1] == "H"]
    massless = [s for s in atoms if s[1] not in ("O", "H")]

    if expected == "parameterized":
        assert not massless, rel
        for solvent in SOLVENT_NAMES:
            pdb = tmp_path / f"{solvent}.pdb"
            _pdb(pdb, solvent, atoms)
            result = _parse(pdb, path)
            assert list(result["unparameterized_atoms"]) == []
            expected_values = _openmm_nonbonded(path, template_name, atoms)
            _assert_matches_openmm(result, expected_values, list(range(len(atoms))))
        return

    assert expected == "unparameterized", rel
    assert massless, rel
    # A three-atom water against this template is listed, and strict mode refuses it.
    three = [o_sites[0], h_sites[0], h_sites[1]]
    pdb = tmp_path / "three.pdb"
    _pdb(pdb, "HOH", three)
    result = _parse(pdb, path)
    assert list(result["unparameterized_atoms"]) == [0, 1, 2]
    with pytest.raises(ValueError, match="could not be parameterized"):
        _parse(pdb, path, strict_parameterization=True)

    # A complete water with a massless site cannot be read from PDB, so its values are checked in
    # Rust (complete_*_from_the_file_gives_openmm_values_on_every_site). Here a sodium in the
    # water, with a known element, must not take the massless site's values.
    sodium = tmp_path / "sodium.pdb"
    _pdb(sodium, "HOH", three + [("NA", "NA")])
    result = _parse(sodium, path)
    assert list(result["unparameterized_atoms"]) == [0, 1, 2, 3]


def test_swm4ndp_template_with_a_massful_site_is_refused_when_the_structure_has_water(tmp_path):
    """swm4ndp's site OD has mass. It is refused only once the file is read past its Drude force."""
    path = ASSETS_DIR / "openmm_bundled" / "swm4ndp.xml"
    pdb = tmp_path / "swm4ndp.pdb"
    # Three sites with an element: PDB cannot carry swm4ndp's massless M or OD site.
    _pdb(pdb, "HOH", [("O", "O"), ("H1", "H"), ("H2", "H")])
    with pytest.raises(ValueError, match=r"OD.*HOH|HOH.*OD"):
        _proxider.parse_structure(
            str(pdb),
            OutputSpec(parameterize_md=True, remove_solvent=False, force_field=str(path), allow_unread_elements=True),
        )


def test_water_model_with_a_file_template_is_refused_and_both_names_are_given(tmp_path):
    path = ASSETS_DIR / "openmm_bundled" / "amber14" / "tip3p.xml"
    _, atoms = _sites(path, 3)
    pdb = tmp_path / "water.pdb"
    _pdb(pdb, "HOH", atoms)
    with pytest.raises(ValueError, match="water_model") as info:
        _parse(pdb, path, water_model="TIP3P")
    assert "tip3p" in str(info.value), str(info.value)
    assert "HOH" in str(info.value)
    assert "remove one" in str(info.value)


def test_unknown_water_model_is_refused_when_the_structure_has_water(tmp_path):
    pdb = tmp_path / "water.pdb"
    _pdb(pdb, "HOH", [("O", "O"), ("H1", "H"), ("H2", "H")])
    with pytest.raises(ValueError, match="XYZ"):
        _parse(pdb, FF14SB, water_model="XYZ")


def test_protein_with_water_and_ff14sb_is_unchanged(tmp_path):
    """ff14SB has no water template: its protein values are the same with water in the file, and
    the water is the built-in model, as before."""
    protein = """\
ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00 20.00           N
ATOM      2  CA  ALA A   1       1.458   0.000   0.000  1.00 20.00           C
ATOM      3  C   ALA A   1       2.009   1.420   0.000  1.00 20.00           C
ATOM      4  O   ALA A   1       1.251   2.390   0.000  1.00 20.00           O
ATOM      5  CB  ALA A   1       1.978  -0.760   1.230  1.00 20.00           C
END
"""
    water = """\
HETATM    6  O   HOH W   1      20.000   0.000   0.000  1.00 20.00           O
HETATM    7  H1  HOH W   1      20.957   0.000   0.000  1.00 20.00           H
HETATM    8  H2  HOH W   1      19.760   0.927   0.000  1.00 20.00           H
END
"""
    alone = tmp_path / "alone.pdb"
    alone.write_text(protein)
    both = tmp_path / "both.pdb"
    both.write_text(protein.replace("END\n", "") + water)

    spec = dict(parameterize_md=True, remove_solvent=False, force_field=str(FF14SB))
    a = _proxider.parse_structure(str(alone), OutputSpec(**spec))
    b = _proxider.parse_structure(str(both), OutputSpec(**spec))
    for key in ("charges", "sigmas", "epsilons"):
        np.testing.assert_array_equal(np.asarray(b[key])[:5], np.asarray(a[key])[:5], err_msg=key)
    np.testing.assert_allclose(np.asarray(b["charges"])[5], -0.834, atol=1e-3)


def test_sodium_in_a_water_takes_the_builtin_tip4pew_virtual_site_never(tmp_path):
    """Through the built-in model: with water_model TIP4PEW, a sodium in the water is not the
    virtual site, and the whole water is listed."""
    pdb = tmp_path / "sodium_builtin.pdb"
    _pdb(pdb, "HOH", [("O", "O"), ("H1", "H"), ("H2", "H"), ("NA", "NA")])
    result = _parse(pdb, FF14SB, water_model="TIP4PEW")
    assert list(result["unparameterized_atoms"]) == [0, 1, 2, 3]


def test_pdb_refuses_a_massless_site(tmp_path):
    """Readers: PDB has no massless-site element. A blank element column is read from the atom
    name, and M, EP and EPW are not elements, so the file is refused, and the water with it."""
    for name, element in (("M", ""), ("EP", ""), ("M", "M"), ("M", "EP")):
        pdb = tmp_path / f"massless-{name}-{element or 'blank'}.pdb"
        _pdb(pdb, "HOH", [("O", "O"), ("H1", "H"), ("H2", "H"), (name, element)])
        with pytest.raises(ValueError, match="unknown element"):
            _parse(pdb, ASSETS_DIR / "openmm_bundled" / "amber14" / "tip4pew.xml")


def _two_waters_pdb(path: Path, record: str, name: str) -> None:
    """Two complete three-site waters (O, H1, H2), 5 Å apart, written as `record` (HETATM or ATOM)."""
    lines = []
    serial = 0
    for resseq, origin in ((1, 0.0), (2, 5.0)):
        for atom, element, dx, dy in (("O", "O", 0.0, 0.0), ("H1", "H", 0.9572, 0.0), ("H2", "H", -0.2397, 0.9266)):
            serial += 1
            lines.append(
                f"{record:<6s}{serial:5d} {atom:<4s} {name} W{resseq:4d}    "
                f"{origin + dx:8.3f}{dy:8.3f}{0.0:8.3f}  1.00  0.00          {element:>2s}"
            )
    lines.append("END")
    path.write_text("\n".join(lines) + "\n")


def _openmm_water_terms(path: Path, pdb: Path):
    """Bonds and angles of OpenMM for the structure, keyed by atom index pairs and triples."""
    require_optional("openmm", extra="openmm")
    from openmm import HarmonicAngleForce, HarmonicBondForce, app, unit

    system = app.ForceField(str(path)).createSystem(
        app.PDBFile(str(pdb)).topology,
        nonbondedMethod=app.NoCutoff,
        constraints=None,
        rigidWater=False,
        removeCMMotion=False,
    )
    bonds, angles = {}, {}
    for force in system.getForces():
        if isinstance(force, HarmonicBondForce):
            for n in range(force.getNumBonds()):
                i, j, length, k = force.getBondParameters(n)
                key = (min(i, j), max(i, j))
                bonds[key] = (
                    length.value_in_unit(unit.nanometer),
                    k.value_in_unit(unit.kilojoule_per_mole / unit.nanometer**2),
                )
        if isinstance(force, HarmonicAngleForce):
            for n in range(force.getNumAngles()):
                i, j, k, theta, kk = force.getAngleParameters(n)
                key = (min(i, k), j, max(i, k))
                angles[key] = (
                    theta.value_in_unit(unit.radian),
                    kk.value_in_unit(unit.kilojoule_per_mole / unit.radian**2),
                )
    return bonds, angles


@pytest.mark.parametrize("record", ["HETATM", "ATOM"])
@pytest.mark.parametrize("name", ["HOH", "WAT"])
def test_three_site_water_bonds_and_angles_equal_openmm(tmp_path, record, name):
    """The water's bonds and angles from the file's template equal OpenMM's, for water written as
    HETATM and as ATOM records (rigidWater=False, constraints=None, as in test_ac1)."""
    path = ASSETS_DIR / "openmm_bundled" / "amber14" / "tip3p.xml"
    pdb = tmp_path / f"two_waters_{record}.pdb"
    _two_waters_pdb(pdb, record, name)
    result = _parse(pdb, path)
    assert list(result["unparameterized_atoms"]) == []
    assert len(result["missing_bond_params"]) == 0
    assert len(result["missing_angle_params"]) == 0

    omm_bonds, omm_angles = _openmm_water_terms(path, pdb)
    ours_bonds = {}
    for n, (i, j) in enumerate(np.asarray(result["bonds"])):
        ours_bonds[(min(int(i), int(j)), max(int(i), int(j)))] = result["bond_params"][n]
    ours_angles = {}
    for n, (i, j, k) in enumerate(np.asarray(result["angles"])):
        ours_angles[(min(int(i), int(k)), int(j), max(int(i), int(k)))] = result["angle_params"][n]

    assert set(ours_bonds) == set(omm_bonds), (sorted(ours_bonds), sorted(omm_bonds))
    assert set(ours_angles) == set(omm_angles), (sorted(ours_angles), sorted(omm_angles))
    assert len(omm_bonds) == 4 and len(omm_angles) == 2
    for key, (length, k) in omm_bonds.items():
        np.testing.assert_allclose(ours_bonds[key][:2], [length, k], rtol=1e-5, err_msg=str(key))
    for key, (theta, k) in omm_angles.items():
        np.testing.assert_allclose(ours_angles[key][:2], [theta, k], rtol=1e-5, err_msg=str(key))


@pytest.mark.parametrize("strict", [False, True])
def test_a_water_template_without_its_second_hydrogen_does_not_give_the_builtin_water(tmp_path, strict):
    """A file whose HOH is not a whole water is refused; its water must not become TIP3P."""
    source = (ASSETS_DIR / "openmm_bundled" / "amber14" / "spce.xml").read_text()
    lines = source.splitlines(keepends=True)
    start = next(i for i, line in enumerate(lines) if '<Residue name="HOH"' in line)
    end = next(i for i in range(start, len(lines)) if "</Residue>" in lines[i])
    kept = [line for i, line in enumerate(lines) if not (start < i < end and "H2" in line)]
    assert len(kept) < len(lines)
    broken = tmp_path / "broken_spce.xml"
    broken.write_text("".join(kept))
    pdb = tmp_path / "water.pdb"
    _pdb(pdb, "HOH", [("O", "O"), ("H1", "H"), ("H2", "H")])
    with pytest.raises(ValueError, match=r"broken_spce.*HOH.*1 O, 1 H"):
        _parse(pdb, broken, strict_parameterization=strict)
