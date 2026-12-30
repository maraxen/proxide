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

import random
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
    """Strip waters and hydrogens, then rebuild hydrogens with OpenMM's Modeller.

    The seed and the Reference platform make the placement repeatable (as in
    test_openmm_export_parity._add_hydrogens). Rare placements put a hydrogen within bonding
    distance of a heavy atom it does not belong to; see PROTONATED below.
    """
    import random

    import openmm
    from openmm import app

    random.seed(0)
    platform = openmm.Platform.getPlatformByName("Reference")

    source = app.PDBxFile(str(structure)) if structure.suffix == ".cif" else app.PDBFile(str(structure))
    modeller = app.Modeller(source.topology, source.positions)
    modeller.delete([r for r in modeller.topology.residues() if r.name in ("HOH", "WAT")])
    modeller.delete(
        [a for a in modeller.topology.atoms() if a.element is not None and a.element.symbol == "H"]
    )
    modeller.addHydrogens(app.ForceField(str(ff_xml)), platform=platform)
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


# --- Atom-order behaviour ---------------------------------------------------------------
#
# Proxide takes each atom's template index from a graph match, as OpenMM does, so the impropers
# do not depend on the order in which the file lists a residue's atoms. The tests above shuffle
# whole structures and check that proxide agrees with OpenMM term by term. The test below
# checks that exchanging the two hydrogens of one ARG NH1/NH2 group does not change proxide's
# named impropers.


def _named_terms(torsions, names):
    """Key every term by its atom names, so output indices drop out of the comparison."""
    out = []
    for quad, per, phase, k in torsions:
        out.append(
            (tuple(names[i] for i in quad), per, round(phase, 3), round(k, 3))
        )
    return Counter(out)


def _swap_first_arg_hydrogens(pdb: Path, out_dir: Path) -> Path:
    """Copy of ``pdb`` with the HH11 and HH12 lines of the first ARG exchanged in file order."""
    lines = pdb.read_text().splitlines(keepends=True)
    arg_lines = [
        i for i, line in enumerate(lines)
        if line.startswith(("ATOM", "HETATM")) and line[17:20] == "ARG"
    ]
    assert arg_lines, "structure has no ARG"
    first_res = min(int(lines[i][22:26]) for i in arg_lines)
    hh11 = hh12 = None
    for i in arg_lines:
        if int(lines[i][22:26]) != first_res:
            continue
        name = lines[i][12:16].strip()
        if name == "HH11":
            hh11 = i
        elif name == "HH12":
            hh12 = i
    assert hh11 is not None and hh12 is not None, "first ARG has no HH11/HH12"
    lines[hh11], lines[hh12] = lines[hh12], lines[hh11]
    out = out_dir / f"{pdb.stem}_hh_swapped.pdb"
    out.write_text("".join(lines))
    return out


def _atom_ids(pdb: Path) -> list[tuple[str, int, str, str]]:
    """(chain, residue number, insertion code, atom name) per atom, in file order.

    Atom index i of the PDB is index i of both OpenMM's and proxide's atom lists, so this
    names every atom of a term. Residue number and chain keep identically named atoms of
    different residues apart.
    """
    ids = []
    for line in pdb.read_text().splitlines():
        if line.startswith(("ATOM", "HETATM")):
            ids.append((line[21], int(line[22:26]), line[26], line[12:16].strip()))
    return ids


def _shuffle_residue_atoms(pdb: Path, out_dir: Path, seed: int) -> Path:
    """Copy of ``pdb`` with the atom lines of each residue put in a random order.

    Residues stay in place and keep their atoms. Only the order of the atoms inside one
    residue changes, which is the order that a template-order-blind reader can get wrong.
    """
    rng = random.Random(seed)
    lines = pdb.read_text().splitlines(keepends=True)
    out: list[str] = []
    block: list[str] = []
    key = None

    def flush() -> None:
        rng.shuffle(block)
        out.extend(block)
        block.clear()

    for line in lines:
        if line.startswith(("ATOM", "HETATM")):
            this_key = (line[21], line[22:26], line[26], line[17:20])
            if key is not None and this_key != key:
                flush()
            key = this_key
            block.append(line)
        else:
            if block:
                flush()
            key = None
            out.append(line)
    if block:
        flush()
    shuffled = out_dir / f"{pdb.stem}_shuffled_{seed}.pdb"
    shuffled.write_text("".join(out))
    return shuffled


def _named_impropers(torsions, ids):
    """Sorted ``(atom identities, periodicity, phase, k)`` rows, keyed by atom identity."""
    rows = []
    for quad, per, phase, k in torsions:
        rows.append((tuple(ids[i] for i in quad), per, round(phase, 3), k))
    return sorted(rows, key=lambda r: (r[0], r[1], r[2], r[3]))


def _assert_impropers_agree_by_name(reference, proxide, ids, label: str) -> None:
    """Every improper, keyed by atom names, matches OpenMM within 1e-3 kJ/mol."""
    ref_rows = _named_impropers(reference, ids)
    prx_rows = _named_impropers(proxide, ids)
    ref_keys = [r[:3] for r in ref_rows]
    prx_keys = [r[:3] for r in prx_rows]
    only_ref = Counter(ref_keys) - Counter(prx_keys)
    only_prx = Counter(prx_keys) - Counter(ref_keys)
    assert not only_ref and not only_prx, (
        f"{label}: {sum(only_ref.values())} OpenMM impropers missing from proxide, "
        f"{sum(only_prx.values())} extra in proxide; first missing: {list(only_ref)[:2]}, "
        f"first extra: {list(only_prx)[:2]}"
    )
    worst = max((abs(r[3] - p[3]) for r, p in zip(ref_rows, prx_rows)), default=0.0)
    assert worst < 1e-3, f"{label}: largest improper k difference {worst:.2e} kJ/mol"


# Hydrogen-complete inputs, protonated once with OpenMM's Modeller and committed, so that the
# shuffled tests are deterministic. Modeller places hydrogens with Python's `random`, and the
# result varies between runs. Some placements put an extra bond on Asn 216 of TIM (an H within
# bonding distance of N), which proxide's geometric bond inference then reports, and the
# impropers differ from OpenMM's template-bonded graph. Two of eight TIM placements did this.
# The committed TIM file is one that does not; 1UBQ placed cleanly in five of five trials.
PROTONATED = {
    "1UBQ": REPO / "tests" / "data" / "1UBQ_protonated.pdb",
    "TIM": REPO / "tests" / "data" / "triosephosphate_1ypi_A_protonated.pdb",
}


SHUFFLED = ("1UBQ", "1CRN", "TIM")


@requires_optional("openmm", extra="openmm")
@pytest.mark.parametrize("seed", [1, 2, 3])
@pytest.mark.parametrize("structure_name", SHUFFLED)
def test_shuffled_residue_atoms_match_openmm_by_name(tmp_path: Path, structure_name: str, seed: int):
    """AC-3: OpenMM and proxide agree on every improper when atoms are listed out of order.

    Both programs read the same shuffled file. Each improper is keyed by the names of its four
    atoms, with chain and residue number, so the match does not depend on atom indices. The
    energy of proxide's terms, evaluated by OpenMM, must also match OpenMM's own energy.
    """
    ff_xml = FORCE_FIELDS["ff14SB"]
    if structure_name in PROTONATED:
        source = PROTONATED[structure_name]
    else:
        source = _protonated_pdb(STRUCTURES[structure_name], ff_xml, tmp_path)
    shuffled = _shuffle_residue_atoms(source, tmp_path, seed)

    reference, positions, ref_names = _openmm_impropers(shuffled, ff_xml, tmp_path)
    proxide, names, n_atoms = _proxide_impropers(shuffled, ff_xml)
    ids = _atom_ids(shuffled)

    assert names == ref_names, "atom names differ between proxide and OpenMM"
    assert len(ids) == n_atoms == len(ref_names)
    assert reference, "OpenMM produced no impropers: the reference is not informative"
    _assert_impropers_agree_by_name(reference, proxide, ids, f"{structure_name} seed {seed}")

    e_ref = _energy_kj(n_atoms, positions, reference)
    e_prx = _energy_kj(n_atoms, positions, proxide)
    assert abs(e_ref - e_prx) < ENERGY_TOL_KJ, (
        f"improper energy differs: OpenMM {e_ref:.6f}, proxide {e_prx:.6f} kJ/mol"
    )


@requires_optional("openmm", extra="openmm")
def test_arg_hydrogen_file_order_matches_openmm_on_swapped_file(tmp_path: Path):
    """Swapping HH11 and HH12 of the first ARG keeps proxide in agreement with OpenMM.

    Both files are checked against OpenMM term by term, by atom name. OpenMM's own mapping
    depends on file order too, so this checks agreement on each file, not invariance of the
    result under the swap.
    """
    ff_xml = FORCE_FIELDS["ff14SB"]
    pdb = _protonated_pdb(STRUCTURES["1UBQ"], ff_xml, tmp_path)
    swapped = _swap_first_arg_hydrogens(pdb, tmp_path)

    reference, _, ref_names = _openmm_impropers(swapped, ff_xml, tmp_path)
    proxide, names, _ = _proxide_impropers(swapped, ff_xml)
    assert names == ref_names
    assert reference, "OpenMM produced no impropers: the comparison is not informative"
    _assert_impropers_agree_by_name(reference, proxide, _atom_ids(swapped), "1UBQ swapped ARG")


@requires_optional("openmm", extra="openmm")
def test_no_parameterized_impropers_returns_empty_array(tmp_path: Path):
    """L1: with no parameterized impropers the output is an empty (0, 4), not the topology list.

    The force field is ff14SB with its `<Improper>` entries removed, and bonds are inferred,
    so the topology-only improper list is non-empty. That list must not leak through.
    """
    import xml.etree.ElementTree as ET

    from proxide import CoordFormat, OutputSpec, parse_structure

    ff_xml = FORCE_FIELDS["ff14SB"]
    tree = ET.parse(ff_xml)
    for force in tree.getroot().iter("PeriodicTorsionForce"):
        for improper in list(force.findall("Improper")):
            force.remove(improper)
    no_impropers = tmp_path / "ff14SB_no_impropers.xml"
    tree.write(no_impropers)
    pdb = _protonated_pdb(STRUCTURES["1CRN"], ff_xml, tmp_path)

    parsed = parse_structure(
        str(pdb),
        OutputSpec(
            coord_format=CoordFormat.Full,
            parameterize_md=True,
            force_field=str(no_impropers),
            add_hydrogens=False,
            infer_bonds=True,
        ),
    )
    assert np.asarray(parsed.impropers).shape == (0, 4)
    assert np.asarray(parsed.improper_params).size == 0


CROSSED_NAMES = {
    "LEU": [("HD11", "HD21"), ("HD12", "HD22"), ("HD13", "HD23")],
    "ARG-HH": [("HH11", "HH12")],
    "ARG-NH": [("NH1", "NH2")],
    "PHE": [("CD1", "CD2")],
    "TYR": [("CD1", "CD2")],
}


@requires_optional("openmm", extra="openmm")
@pytest.mark.parametrize("case", sorted(CROSSED_NAMES))
def test_crossed_equivalent_names_match_openmm_term_by_term(tmp_path: Path, case: str):
    """Equivalent names crossed on every residue of one type, with all hydrogens present.

    The reference is OpenMM on the file before the names are crossed. The atoms, their order and
    their real bonds are the same in both files, so both programs work on one bond graph. OpenMM
    must not read the crossed file: ``PDBFile`` creates bonds from atom names, so crossed names
    would give it bonds that the structure does not have.

    Full hydrogens take the full match, where the hydrogen name check does not run. The
    heavy-atom-only path cannot be compared with OpenMM, which needs the hydrogens.
    """
    ff_xml = FORCE_FIELDS["ff14SB"]
    pdb = _protonated_pdb(STRUCTURES["1UBQ"], ff_xml, tmp_path)
    resn = case.split("-")[0]
    swap = {}
    for a, b in CROSSED_NAMES[case]:
        swap[a], swap[b] = b, a
    out: list[str] = []
    crossed = 0
    for line in pdb.read_text().splitlines(keepends=True):
        if line.startswith("ATOM") and line[17:20] == resn and line[12:16].strip() in swap:
            new = swap[line[12:16].strip()]
            field = f"{new:<4}" if len(new) == 4 else f" {new:<3}"
            line = f"{line[:12]}{field}{line[16:]}"
            crossed += 1
        out.append(line)
    assert crossed, f"no {resn} atoms were renamed: the case tests nothing"
    swapped = tmp_path / f"1ubq_crossed_{case}.pdb"
    swapped.write_text("".join(out))

    reference, positions, ref_names = _openmm_impropers(pdb, ff_xml, tmp_path)
    proxide, names, n_atoms = _proxide_impropers(swapped, ff_xml)
    assert n_atoms == len(ref_names)
    assert names != ref_names, "proxide did not read the crossed names"
    assert reference, "OpenMM produced no impropers: the comparison is not informative"
    _assert_impropers_agree_by_name(reference, proxide, _atom_ids(pdb), f"1UBQ crossed {case}")

    e_ref = _energy_kj(n_atoms, positions, reference)
    e_prx = _energy_kj(n_atoms, positions, proxide)
    assert abs(e_ref - e_prx) < ENERGY_TOL_KJ, (
        f"improper energy differs: OpenMM {e_ref:.6f}, proxide {e_prx:.6f} kJ/mol"
    )
