"""OpenMM export parity (sprint 236 FR-23 and FR-24).

The reference is OpenMM's own ``ForceField.createSystem`` on the same file and
coordinates, read from the force-field XML. Energies are compared per term on
the Reference platform with ``NoCutoff``. Tolerance: 0.01 kJ/mol plus 1e-5 of
the reference term.

``protein_export`` tests go through ``Protein.to_openmm_system``; ``atomic_export``
tests go through ``AtomicSystem.to_openmm_system``.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from tests._optional import requires_optional

UBIQUITIN_PDB = Path("crates/proxide-tmalign/tests/data/ubiquitin_1ubq_A.pdb")
FORCE_FIELDS = ["protein.ff14SB.xml", "protein.ff19SB.xml"]
# AMBER's 1-4 scaling, from the NonbondedForce element of both XML files.
COULOMB14 = 0.8333333333333334
LJ14 = 0.5
TERM_CLASSES = (
    "HarmonicBondForce",
    "HarmonicAngleForce",
    "NonbondedForce",
    "CMAPTorsionForce",
)


def _add_hydrogens(modeller, forcefield) -> None:
    """Place hydrogens the same way on every run.

    addHydrogens starts from random positions and minimizes them on the fastest platform. A rare
    placement leaves a hydrogen so close to a second atom that proxide infers a false bond. The
    seed and the Reference platform make the result repeatable.
    """
    import random

    import openmm

    random.seed(0)
    platform = openmm.Platform.getPlatformByName("Reference")
    modeller.addHydrogens(forcefield, platform=platform)


def _energies_by_class(system, positions) -> dict[str, float]:
    """Potential energy per force class (kJ/mol), each force in its own group."""
    import openmm as mm
    from openmm import unit as u

    for i, force in enumerate(system.getForces()):
        force.setForceGroup(i)
        if isinstance(force, mm.NonbondedForce):
            force.setNonbondedMethod(mm.NonbondedForce.NoCutoff)
    context = mm.Context(
        system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference")
    )
    context.setPositions(positions)
    out: dict[str, float] = {}
    for i, force in enumerate(system.getForces()):
        name = type(force).__name__
        state = context.getState(getEnergy=True, groups={i})
        energy = state.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
        out[name] = out.get(name, 0.0) + energy
    return out


def _assert_parity(omm: dict[str, float], ref: dict[str, float], terms) -> None:
    for term in terms:
        assert term in omm, f"{term}: no force in the proxide system"
        tol = 0.01 + 1e-5 * abs(ref[term])
        assert omm[term] == pytest.approx(ref[term], abs=tol), (
            f"{term}: proxide {omm[term]:.4f} kJ/mol, OpenMM {ref[term]:.4f} kJ/mol"
        )


@pytest.fixture(scope="module", params=FORCE_FIELDS)
def ubiquitin(request, tmp_path_factory):
    """1UBQ with hydrogens placed by OpenMM, the OpenMM reference system and its energies."""
    from openmm import app

    from proxide.physics.force_fields.loader import resolve_force_field_path

    ff_name = request.param
    ff_path = str(resolve_force_field_path(ff_name))
    forcefield = app.ForceField(ff_path)
    pdb = app.PDBFile(str(UBIQUITIN_PDB))
    modeller = app.Modeller(pdb.topology, pdb.positions)
    _add_hydrogens(modeller, forcefield)
    out = tmp_path_factory.mktemp("openmm_parity") / f"ubq_{ff_name}.pdb"
    with open(out, "w") as handle:
        app.PDBFile.writeFile(modeller.topology, modeller.positions, handle, keepIds=True)
    pdb = app.PDBFile(str(out))
    reference = forcefield.createSystem(
        pdb.topology,
        nonbondedMethod=app.NoCutoff,
        constraints=None,
        rigidWater=False,
        removeCMMotion=False,
    )
    return {
        "name": ff_name,
        "path": ff_path,
        "pdb": str(out),
        "positions": pdb.positions,
        "atom_names": [a.name for a in pdb.topology.atoms()],
        "reference": _energies_by_class(reference, pdb.positions),
        "reference_system": reference,
    }


def _parameterized_protein(ubq):
    from proxide import CoordFormat, OutputSpec, parse_structure

    spec = OutputSpec(
        coord_format=CoordFormat.Full,
        parameterize_md=True,
        force_field=ubq["path"],
        add_hydrogens=False,
    )
    return parse_structure(ubq["pdb"], spec)


def _torsion_total(omm: dict[str, float]) -> float:
    return omm.get("PeriodicTorsionForce", 0.0)


# ---------------------------------------------------------------- protein_export


@requires_optional("openmm", extra="openmm")
def test_protein_export_bonds_angles_nonbonded_cmap_match_openmm(ubiquitin):
    """Every term except torsions-with-impropers: bonds, angles, nonbonded and CMAP."""
    protein = _parameterized_protein(ubiquitin)
    assert list(protein.atom_names) == ubiquitin["atom_names"]
    omm = _energies_by_class(protein.to_openmm_system(), ubiquitin["positions"])
    ref = ubiquitin["reference"]
    # The export writes CMAP only when the force field has it (ff19SB).
    assert ("CMAPTorsionForce" in omm) == ("CMAPTorsionForce" in ref)
    _assert_parity(omm, ref, [t for t in TERM_CLASSES if t in ref])


@requires_optional("openmm", extra="openmm")
def test_protein_export_torsions_with_impropers_match_openmm(ubiquitin):
    """Proper and improper torsions match createSystem: energy and forces (FR-25, debt 4378).

    The energy is summed over every PeriodicTorsionForce of the export, so the impropers
    are included. Forces are compared atom by atom. The fixture gives both FFs.
    """
    protein = _parameterized_protein(ubiquitin)
    omm_e, omm_f = _torsion_energy_and_forces(protein.to_openmm_system(), ubiquitin["positions"])
    ref_e, ref_f = _torsion_energy_and_forces(ubiquitin["reference_system"], ubiquitin["positions"])
    assert abs(omm_e - ref_e) <= 0.01 + 1e-5 * abs(ref_e), (omm_e, ref_e)
    assert np.max(np.abs(omm_f - ref_f)) <= 0.01, "torsion forces differ from OpenMM"

@requires_optional("openmm", extra="openmm")
def test_protein_export_empty_impropers_shapes_export_like_none(ubiquitin):
    """No impropers: the parser gives (0, 4) and (0, 0, 3) arrays; the export accepts them.

    The result must equal the export of a Protein whose impropers are None.
    """
    protein = _parameterized_protein(ubiquitin)
    empty = dataclasses.replace(
        protein,
        impropers=np.zeros((0, 4), dtype=np.int32),
        improper_params=np.zeros((0, 0, 3), dtype=np.float32),
    )
    absent = dataclasses.replace(protein, impropers=None, improper_params=None)
    e_empty, f_empty = _torsion_energy_and_forces(empty.to_openmm_system(), ubiquitin["positions"])
    e_absent, f_absent = _torsion_energy_and_forces(absent.to_openmm_system(), ubiquitin["positions"])
    assert e_empty == pytest.approx(e_absent, abs=1e-9)
    assert np.array_equal(f_empty, f_absent)


def _torsion_energy_and_forces(system, positions):
    """Energy (kJ/mol) and forces (kJ/mol/nm) of all PeriodicTorsionForce terms together."""
    import openmm as mm
    from openmm import unit as u

    for i, force in enumerate(system.getForces()):
        force.setForceGroup(1 if isinstance(force, mm.PeriodicTorsionForce) else 0)
    context = mm.Context(
        system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference")
    )
    context.setPositions(positions)
    state = context.getState(getEnergy=True, getForces=True, groups={1})
    energy = state.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
    forces = np.asarray(
        state.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer)
    )
    return energy, forces


def _protonated_copy(src: Path, ff_path: str, out_dir: Path, *, rename=None) -> Path:
    """ATOM/TER records of ``src`` (first model), optional residue renames, hydrogens by OpenMM."""
    from openmm import app

    lines = []
    for line in Path(src).read_text().splitlines(keepends=True):
        if line.startswith("ENDMDL"):
            break
        if line.startswith(("ATOM", "TER")):
            if rename is not None:
                line = rename(line)
            lines.append(line)
    heavy = out_dir / f"heavy_{Path(src).name}"
    heavy.write_text("".join(lines) + "END\n")
    pdb = app.PDBFile(str(heavy))
    modeller = app.Modeller(pdb.topology, pdb.positions)
    _add_hydrogens(modeller, app.ForceField(ff_path))
    out = out_dir / f"protonated_{Path(src).name}"
    with open(out, "w") as handle:
        app.PDBFile.writeFile(modeller.topology, modeller.positions, handle, keepIds=True)
    return out


def _protonated_with_disulfides(src: Path, ff_path: str, out_dir: Path) -> Path:
    """Protonated copy whose disulfide cysteines are named CYX.

    OpenMM does not keep CYX when the file has no SSBOND records: it writes those CYS
    residues without HG. The disulfide cysteines are the ones with no HG; renaming them CYX
    gives the CYX template, which has no HG, so the structure is complete.
    """
    out = _protonated_copy(src, ff_path, out_dir)
    lines = out.read_text().splitlines(keepends=True)
    cys = {ln[22:26] for ln in lines if ln.startswith("ATOM") and ln[17:20] == "CYS"}
    with_hg = {
        ln[22:26] for ln in lines
        if ln.startswith("ATOM") and ln[17:20] == "CYS" and ln[12:16].strip() == "HG"
    }
    disulfide = cys - with_hg
    assert disulfide, f"{src.name} has no disulfide cysteines"
    out.write_text("".join(
        ln[:17] + "CYX" + ln[20:]
        if ln.startswith("ATOM") and ln[17:20] == "CYS" and ln[22:26] in disulfide
        else ln
        for ln in lines
    ))
    return out


def _parse_parameterized(path, ff_path: str):
    from proxide import CoordFormat, OutputSpec, parse_structure

    return parse_structure(
        str(path),
        OutputSpec(
            coord_format=CoordFormat.Full,
            parameterize_md=True,
            force_field=ff_path,
            add_hydrogens=False,
        ),
        use_jax=False,
    )


@requires_optional("openmm", extra="openmm")
def test_protein_export_missing_atoms_heavy_only_raises_and_names_atoms(ubiquitin):
    """1UBQ with no hydrogens: the export refuses and names the first missing template atoms.

    The file has 602 heavy atoms and no hydrogens. Nothing is unparameterized, so the
    missing-atom check is the one that refuses it.
    """
    from proxide.physics.force_fields.loader import resolve_force_field_path

    heavy = _parse_parameterized(UBIQUITIN_PDB, str(resolve_force_field_path(ubiquitin["name"])))
    assert heavy.missing_template_atoms, "a heavy-atom-only structure must list missing atoms"
    res_idx, atom_name = heavy.missing_template_atoms[0]
    with pytest.raises(ValueError, match="template atoms are missing") as info:
        heavy.to_openmm_system()
    message = str(info.value)
    assert f"0-based index {res_idx}" in message and f"atom {atom_name}" in message
    assert f"{len(heavy.missing_template_atoms)} template atoms" in message


@requires_optional("openmm", extra="openmm")
def test_protein_export_missing_atoms_complete_structure_lists_none(ubiquitin):
    """Known and empty: a complete structure has missing_template_atoms == ()."""
    protein = _parameterized_protein(ubiquitin)
    assert protein.missing_template_atoms == ()
    protein.to_openmm_system()


@requires_optional("openmm", extra="openmm")
def test_protein_export_missing_atoms_unknown_status_raises(ubiquitin):
    """None is unknown, not "none missing": a Protein without the list is refused."""
    protein = dataclasses.replace(_parameterized_protein(ubiquitin), missing_template_atoms=None)
    with pytest.raises(ValueError, match="missing-atom status is unknown"):
        protein.to_openmm_system()


@requires_optional("openmm", extra="openmm")
def test_protein_export_missing_atoms_cyx_termini_his_do_not_raise(ubiquitin, tmp_path):
    """Complete structures with disulfide CYX, histidine variants and termini export.

    Crambin (1CRN) with its cysteines renamed CYX. Lysozyme (1LYZ) has histidines.
    Both are protonated by OpenMM, so every template atom is present.
    """
    from proxide.physics.force_fields.loader import resolve_force_field_path

    ff_path = str(resolve_force_field_path(ubiquitin["name"]))

    crambin = _protonated_with_disulfides(Path("crates/proxide-io/tests/data/1CRN.pdb"), ff_path, tmp_path)
    cyx = _parse_parameterized(crambin, ff_path)
    assert cyx.missing_template_atoms == ()
    cyx.to_openmm_system()

    lyz = _protonated_with_disulfides(
        Path("crates/proxide-tmalign/tests/data/lysozyme_1lyz_A.pdb"), ff_path, tmp_path
    )
    his = [ln for ln in lyz.read_text().splitlines() if ln.startswith("ATOM") and ln[17:20] in ("HIS", "HIE", "HID", "HIP")]
    assert his, "the structure must contain histidines"
    lysozyme = _parse_parameterized(lyz, ff_path)
    # Only the missing-atom check is asserted here: lysozyme has a bond with no parameter row
    # (a separate refusal, see the parser), so the full export is not asserted.
    assert lysozyme.missing_template_atoms == ()


def _openmm_reference_system(ubq):
    from openmm import app

    forcefield = app.ForceField(ubq["path"])
    pdb = app.PDBFile(ubq["pdb"])
    system = forcefield.createSystem(
        pdb.topology,
        nonbondedMethod=app.NoCutoff,
        constraints=None,
        rigidWater=False,
        removeCMMotion=False,
    )
    return system, pdb.positions


@requires_optional("openmm", extra="openmm")
def test_protein_export_torsions_with_injected_openmm_impropers_match_openmm(ubiquitin):
    """Impropers are exact once given OpenMM's quads and parameters (the export is not at fault).

    The improper terms are the OpenMM torsions whose atom quad is not a proper dihedral of
    proxide's list. They are injected into the Protein, and the torsion total must match.
    """
    import openmm as mm
    from openmm import unit as u

    reference, positions = _openmm_reference_system(ubiquitin)
    torsion = [f for f in reference.getForces() if isinstance(f, mm.PeriodicTorsionForce)][0]
    protein = _parameterized_protein(ubiquitin)
    proper = set()
    for row in np.asarray(protein.proper_dihedrals):
        quad = tuple(int(x) for x in row)
        proper.add(min(quad, quad[::-1]))
    improper_rows, improper_params = [], []
    for i in range(torsion.getNumTorsions()):
        a, b, c, d, per, phase, k = torsion.getTorsionParameters(i)
        key = min((a, b, c, d), (d, c, b, a))
        if key in proper:
            continue
        improper_rows.append([a, b, c, d])
        improper_params.append(
            [
                per,
                phase.value_in_unit(u.radian),
                k.value_in_unit(u.kilojoule_per_mole) / 4.184,
            ]
        )
    assert len(improper_rows) > 0, "the OpenMM reference has no improper terms to inject"
    injected = dataclasses.replace(
        protein,
        impropers=np.asarray(improper_rows, dtype=np.int32),
        improper_params=np.asarray(improper_params, dtype=np.float32),
    )
    omm = _energies_by_class(injected.to_openmm_system(), positions)
    ref = _energies_by_class(reference, positions)
    _assert_parity(
        {"PeriodicTorsionForce": _torsion_total(omm)},
        {"PeriodicTorsionForce": ref["PeriodicTorsionForce"]},
        ["PeriodicTorsionForce"],
    )


@requires_optional("openmm", extra="openmm")
def test_protein_export_without_parameters_raises():
    from proxide import CoordFormat, OutputSpec, parse_structure

    bare = parse_structure("tests/data/5awl.pdb", OutputSpec(coord_format=CoordFormat.Full))
    with pytest.raises(ValueError, match="no force-field parameters"):
        bare.to_openmm_system()


@requires_optional("openmm", extra="openmm")
def test_protein_export_unparameterized_atoms_raise(ubiquitin):
    protein = _parameterized_protein(ubiquitin)
    flagged = dataclasses.replace(protein, unparameterized_atoms=np.array([0]))
    with pytest.raises(ValueError, match="unparameterized_atoms"):
        flagged.to_openmm_system()


@requires_optional("openmm", extra="openmm")
def test_protein_export_urey_bradley_raises(ubiquitin):
    protein = _parameterized_protein(ubiquitin)
    flagged = dataclasses.replace(protein, urey_bradley_bonds=np.array([[0, 1, 2]]))
    with pytest.raises(ValueError, match="urey_bradley"):
        flagged.to_openmm_system()


@requires_optional("openmm", extra="openmm")
def test_protein_export_virtual_sites_raise(ubiquitin):
    protein = _parameterized_protein(ubiquitin)
    flagged = dataclasses.replace(protein, virtual_site_def=np.array([[0, 1, 2, 3]]))
    with pytest.raises(ValueError, match="virtual_site"):
        flagged.to_openmm_system()


@requires_optional("openmm", extra="openmm")
def test_protein_export_coulomb14scale_argument_raises(ubiquitin):
    protein = _parameterized_protein(ubiquitin)
    with pytest.raises(ValueError, match="coulomb14scale"):
        protein.to_openmm_system(coulomb14scale=COULOMB14)


@requires_optional("openmm", extra="openmm")
def test_protein_export_lj14scale_argument_raises(ubiquitin):
    protein = _parameterized_protein(ubiquitin)
    with pytest.raises(ValueError, match="lj14scale"):
        protein.to_openmm_system(lj14scale=LJ14)


@requires_optional("openmm", extra="openmm")
def test_protein_export_proper_torsions_match_openmm(ubiquitin, tmp_path):
    """Proper torsions alone. The reference XML has its <Improper> lines removed.

    This isolates the phase and k units of the torsion term from the improper list.
    """
    from openmm import app

    stripped = tmp_path / "no_impropers.xml"
    stripped.write_text(
        "\n".join(
            line for line in Path(ubiquitin["path"]).read_text().splitlines() if "<Improper" not in line
        )
    )
    pdb = app.PDBFile(ubiquitin["pdb"])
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
    protein = dataclasses.replace(_parameterized_protein(ubiquitin), impropers=None, improper_params=None)
    omm = _energies_by_class(protein.to_openmm_system(), ubiquitin["positions"])
    _assert_parity(omm, {"PeriodicTorsionForce": reference}, ["PeriodicTorsionForce"])


@requires_optional("openmm", extra="openmm")
def test_protein_export_pairs_14_missing_raises(ubiquitin):
    """Dihedrals with no pairs_14 rows: the 1-4 pairs cannot be written, so the export refuses."""
    protein = _parameterized_protein(ubiquitin)
    flagged = dataclasses.replace(protein, pairs_14=None, exception_14_params=None)
    with pytest.raises(ValueError, match="pairs_14"):
        flagged.to_openmm_system()


@requires_optional("openmm", extra="openmm")
def test_protein_export_partial_cmap_raises(ubiquitin):
    """CMAP torsions without their grids are refused, not dropped."""
    protein = _parameterized_protein(ubiquitin)
    flagged = dataclasses.replace(
        protein,
        cmap_torsions=np.array([[0, 1, 2, 3, 4]]),
        cmap_indices=None,
        cmap_energy_grids=None,
    )
    with pytest.raises(ValueError, match="CMAP"):
        flagged.to_openmm_system()


@requires_optional("openmm", extra="openmm")
def test_protein_export_missing_nonbonded_raises(ubiquitin):
    """Bonds present but no charges: the export would drop the nonbonded force, so it refuses."""
    protein = _parameterized_protein(ubiquitin)
    flagged = dataclasses.replace(protein, charges=None, sigmas=None, epsilons=None)
    with pytest.raises(ValueError, match="charges, sigmas or epsilons"):
        flagged.to_openmm_system()


@requires_optional("openmm", extra="openmm")
def test_protein_export_bonds_without_params_raise(ubiquitin):
    """Bonds with no bond_params: the export would drop the bond term, so it refuses."""
    protein = _parameterized_protein(ubiquitin)
    flagged = dataclasses.replace(protein, bond_params=None)
    with pytest.raises(ValueError, match="bonds"):
        flagged.to_openmm_system()


def _nonbonded_energy_and_forces(system, positions):
    """NonbondedForce energy (kJ/mol) and forces (kJ/mol/nm), keeping the system's own method."""
    import openmm as mm
    from openmm import unit as u

    nb = [i for i, f in enumerate(system.getForces()) if isinstance(f, mm.NonbondedForce)][0]
    for i, force in enumerate(system.getForces()):
        force.setForceGroup(1 if i == nb else 0)
    context = mm.Context(
        system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference")
    )
    context.setPositions(positions)
    state = context.getState(getEnergy=True, getForces=True, groups={1})
    energy = state.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
    forces = np.asarray(
        state.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer)
    )
    return energy, forces


def _assert_nonbonded_matches(omm_system, ref_system, positions) -> None:
    omm_e, omm_f = _nonbonded_energy_and_forces(omm_system, positions)
    ref_e, ref_f = _nonbonded_energy_and_forces(ref_system, positions)
    assert omm_e == pytest.approx(ref_e, abs=0.01 + 1e-5 * abs(ref_e)), (
        f"NonbondedForce: proxide {omm_e:.4f} kJ/mol, OpenMM {ref_e:.4f} kJ/mol"
    )
    assert np.max(np.abs(omm_f - ref_f)) <= 0.01, "NonbondedForce forces differ from OpenMM"


@requires_optional("openmm", extra="openmm")
def test_protein_export_cutoff_nonbonded_matches_openmm(ubiquitin):
    """Reaction-field cutoff (1.0 nm, non-periodic): energy and forces match createSystem.

    OpenMM's reaction-field dielectric is 78.3; a different value moves the energy by
    about 0.15 kJ/mol on 1UBQ.
    """
    from openmm import app
    from openmm import unit as u

    pdb = app.PDBFile(ubiquitin["pdb"])
    reference = app.ForceField(ubiquitin["path"]).createSystem(
        pdb.topology,
        nonbondedMethod=app.CutoffNonPeriodic,
        nonbondedCutoff=1.0 * u.nanometer,
        constraints=None,
        rigidWater=False,
        removeCMMotion=False,
    )
    protein = _parameterized_protein(ubiquitin)
    omm = protein.to_openmm_system(nonbonded_cutoff=1.0)
    _assert_nonbonded_matches(omm, reference, pdb.positions)


@requires_optional("openmm", extra="openmm")
def test_atomic_export_periodic_nonbonded_matches_openmm(ubiquitin):
    """AtomicSystem with a 6 nm periodic box, default cutoff (1.0 nm): matches createSystem."""
    from openmm import app
    from openmm import unit as u

    from proxide.core.atomic_system import AtomicConstants, AtomicState, AtomicSystem, MolecularTopology

    pdb = app.PDBFile(ubiquitin["pdb"])
    pdb.topology.setPeriodicBoxVectors(
        [[6.0, 0, 0], [0, 6.0, 0], [0, 0, 6.0]] * u.nanometer
    )
    reference = app.ForceField(ubiquitin["path"]).createSystem(
        pdb.topology,
        nonbondedMethod=app.CutoffPeriodic,
        nonbondedCutoff=1.0 * u.nanometer,
        constraints=None,
        rigidWater=False,
        removeCMMotion=False,
    )
    protein = _parameterized_protein(ubiquitin)
    system = AtomicSystem(
        topology=MolecularTopology(
            elements=protein.elements,
            atom_names=protein.atom_names,
            bonds=protein.bonds,
            angles=protein.angles,
            proper_dihedrals=protein.proper_dihedrals,
        ),
        state=AtomicState(
            coordinates=jnp.asarray(np.asarray(protein.full_coordinates)),
            box_vectors=jnp.asarray(np.diag([60.0, 60.0, 60.0])),  # Angstrom
        ),
        constants=AtomicConstants(
            charges=protein.charges,
            sigmas=protein.sigmas,
            epsilons=protein.epsilons,
            bond_params=protein.bond_params,
            angle_params=protein.angle_params,
            dihedral_params=protein.dihedral_params,
        ),
        atom_mask=protein.full_atom_mask,
    )
    omm = system.to_openmm_system(coulomb14scale=COULOMB14, lj14scale=LJ14)
    _assert_nonbonded_matches(omm, reference, pdb.positions)


# ---------------------------------------------------------------- atomic_export


def _ring_system(n: int, *, angle_theta: float = 1.9, charges=None, sigmas=None, epsilons=None):
    """An n-membered ring of carbons with every 1-2, 1-3 and 1-4 term listed once per path."""
    from proxide.core.atomic_system import AtomicConstants, AtomicState, AtomicSystem, MolecularTopology

    bonds = [(i, (i + 1) % n) for i in range(n)]
    angles = [((i - 1) % n, i, (i + 1) % n) for i in range(n)]
    dihedrals = []
    for i in range(n):
        # Walk three bonds one way round the ring, both directions.
        dihedrals.append((i, (i + 1) % n, (i + 2) % n, (i + 3) % n))
        dihedrals.append((i, (i - 1) % n, (i - 2) % n, (i - 3) % n))
    ones = np.ones(n)
    constants = AtomicConstants(
        charges=jnp.asarray(charges if charges is not None else ones * 0.1),
        sigmas=jnp.asarray(sigmas if sigmas is not None else ones * 3.4),
        epsilons=jnp.asarray(epsilons if epsilons is not None else ones * 0.1),
        bond_params=jnp.asarray(np.tile([1.5, 300.0], (n, 1))),
        angle_params=jnp.asarray(np.tile([angle_theta, 50.0], (n, 1))),
        dihedral_params=jnp.asarray(np.tile([2.0, 0.0, 1.0], (len(dihedrals), 1))),
    )
    return AtomicSystem(
        topology=MolecularTopology(
            elements=["C"] * n,
            atom_names=[f"C{i}" for i in range(n)],
            bonds=jnp.asarray(bonds, dtype=jnp.int32),
            angles=jnp.asarray(angles, dtype=jnp.int32),
            proper_dihedrals=jnp.asarray(dihedrals, dtype=jnp.int32),
        ),
        state=AtomicState(coordinates=jnp.zeros((n, 3))),
        constants=constants,
        atom_mask=jnp.ones(n),
    )


def _plain(value) -> float:
    """A float from an OpenMM Quantity in its own unit, or a plain float."""
    return float(value.value_in_unit(value.unit)) if hasattr(value, "unit") else float(value)


def _nonbonded_exceptions(omm_system) -> dict[tuple[int, int], tuple[float, float, float]]:
    from openmm import NonbondedForce

    nb = [f for f in omm_system.getForces() if isinstance(f, NonbondedForce)][0]
    out = {}
    for i in range(nb.getNumExceptions()):
        a, b, q, s, e = nb.getExceptionParameters(i)
        key = tuple(sorted((a, b)))
        assert key not in out, f"pair {key} written twice"
        out[key] = (_plain(q), _plain(s), _plain(e))
    return out


@requires_optional("openmm", extra="openmm")
def test_atomic_export_1ubq_bonds_angles_nonbonded_match_openmm(ubiquitin):
    """AtomicSystem on 1UBQ: bonds, angles and nonbonded energies match OpenMM term by term.

    The 1-4 pairs come from the bond graph (pairs three bonds apart, which is the
    Protein's pairs_14 set) and the proper-dihedral ends.
    """
    from proxide.core.atomic_system import AtomicConstants, AtomicState, AtomicSystem, MolecularTopology

    protein = _parameterized_protein(ubiquitin)
    system = AtomicSystem(
        topology=MolecularTopology(
            elements=protein.elements,
            atom_names=protein.atom_names,
            bonds=protein.bonds,
            angles=protein.angles,
            proper_dihedrals=protein.proper_dihedrals,
        ),
        state=AtomicState(coordinates=jnp.asarray(np.asarray(protein.full_coordinates))),
        constants=AtomicConstants(
            charges=protein.charges,
            sigmas=protein.sigmas,
            epsilons=protein.epsilons,
            bond_params=protein.bond_params,
            angle_params=protein.angle_params,
            dihedral_params=protein.dihedral_params,
        ),
        atom_mask=protein.full_atom_mask,
    )
    omm = _energies_by_class(
        system.to_openmm_system(coulomb14scale=COULOMB14, lj14scale=LJ14), ubiquitin["positions"]
    )
    _assert_parity(omm, ubiquitin["reference"], ["HarmonicBondForce", "HarmonicAngleForce", "NonbondedForce"])


@requires_optional("openmm", extra="openmm")
def test_atomic_export_1ubq_exceptions_equal_protein_exceptions(ubiquitin):
    """The AtomicSystem exception list is the Protein's, pair for pair and value for value."""
    from proxide.core.atomic_system import AtomicConstants, AtomicState, AtomicSystem, MolecularTopology

    protein = _parameterized_protein(ubiquitin)
    system = AtomicSystem(
        topology=MolecularTopology(
            elements=protein.elements,
            atom_names=protein.atom_names,
            bonds=protein.bonds,
            angles=protein.angles,
            proper_dihedrals=protein.proper_dihedrals,
        ),
        state=AtomicState(coordinates=jnp.asarray(np.asarray(protein.full_coordinates))),
        constants=AtomicConstants(
            charges=protein.charges,
            sigmas=protein.sigmas,
            epsilons=protein.epsilons,
            bond_params=protein.bond_params,
            angle_params=protein.angle_params,
            dihedral_params=protein.dihedral_params,
        ),
        atom_mask=protein.full_atom_mask,
    )
    from_protein = _nonbonded_exceptions(protein.to_openmm_system())
    from_atoms = _nonbonded_exceptions(
        system.to_openmm_system(coulomb14scale=COULOMB14, lj14scale=LJ14)
    )
    assert set(from_atoms) == set(from_protein)
    for pair, values in from_protein.items():
        assert from_atoms[pair] == pytest.approx(values, rel=1e-6, abs=1e-9), pair


@requires_optional("openmm", extra="openmm")
def test_atomic_export_torsion_phase_is_radians():
    """Stored phase pi (radians), periodicity 2, k 1 kcal/mol, dihedral 60 degrees.

    E = k (1 + cos(2 phi - pi)) = 1.5 k. With phase read as degrees the energy is different.
    """
    import openmm as mm
    from openmm import unit as u

    from proxide.core.atomic_system import AtomicConstants, AtomicState, AtomicSystem, MolecularTopology

    phi = np.pi / 3.0
    coords = np.array(
        [[0.0, 1.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, np.cos(phi), np.sin(phi)]]
    )
    system = AtomicSystem(
        topology=MolecularTopology(
            elements=["C"] * 4, proper_dihedrals=jnp.asarray([[0, 1, 2, 3]], dtype=jnp.int32)
        ),
        state=AtomicState(coordinates=jnp.asarray(coords)),
        constants=AtomicConstants(dihedral_params=jnp.asarray([[2.0, np.pi, 1.0]])),
        atom_mask=jnp.ones(4),
    )
    omm = system.to_openmm_system()
    torsion = [f for f in omm.getForces() if isinstance(f, mm.PeriodicTorsionForce)][0]
    _, _, _, _, periodicity, phase, k = torsion.getTorsionParameters(0)
    assert periodicity == 2
    assert phase.value_in_unit(u.radian) == pytest.approx(np.pi, abs=1e-6)  # float32 input
    assert k.value_in_unit(u.kilojoule_per_mole) == pytest.approx(4.184)
    energy = _energies_by_class(omm, coords * 0.1)["PeriodicTorsionForce"]
    assert energy == pytest.approx(1.5 * 4.184, rel=1e-6)


@requires_optional("openmm", extra="openmm")
def test_atomic_export_cmap_raises():
    """AtomicSystem with CMAP data is refused: exporting it without the CMAP force drops the term."""
    system = _ring_system(4)
    topology = dataclasses.replace(system.topology, cmap_indices=jnp.zeros((1, 5), dtype=jnp.int32))
    constants = dataclasses.replace(system.constants, cmap_grid=jnp.zeros((24, 24)))
    with pytest.raises(ValueError, match="CMAP"):
        dataclasses.replace(system, topology=topology, constants=constants).to_openmm_system()


@requires_optional("openmm", extra="openmm")
def test_atomic_export_nan_parameter_raises():
    """A NaN charge is an unknown; the export raises rather than writing it."""
    system = _ring_system(4)
    charges = np.asarray(system.constants.charges).copy()
    charges[1] = np.nan
    constants = dataclasses.replace(system.constants, charges=jnp.asarray(charges))
    with pytest.raises(ValueError, match="non-finite"):
        dataclasses.replace(system, constants=constants).to_openmm_system()


@requires_optional("openmm", extra="openmm")
def test_atomic_export_padding_atom_mask_raises():
    """An atom_mask with a padding atom is refused: the export needs every atom valid."""
    system = _ring_system(4)
    mask = jnp.asarray([1.0, 1.0, 1.0, 0.0])
    with pytest.raises(ValueError, match="padding"):
        dataclasses.replace(system, atom_mask=mask).to_openmm_system()


@requires_optional("openmm", extra="openmm")
def test_atomic_export_non_integer_periodicity_raises():
    """A torsion periodicity must be a positive integer; 1.5 is refused."""
    system = _ring_system(4)
    constants = dataclasses.replace(
        system.constants,
        dihedral_params=jnp.asarray(np.tile([1.5, 0.0, 1.0], (len(system.topology.proper_dihedrals), 1))),
    )
    with pytest.raises(ValueError, match="positive integer"):
        dataclasses.replace(system, constants=constants).to_openmm_system()


@requires_optional("openmm", extra="openmm")
def test_protein_export_duplicate_14_row_with_other_values_raises(ubiquitin):
    """Two pairs_14 rows for one pair must agree; a conflicting duplicate is refused."""
    protein = _parameterized_protein(ubiquitin)
    pairs = np.asarray(protein.pairs_14)
    params = np.asarray(protein.exception_14_params).copy()
    # The parser's row order varies between runs (hash-seeded), and a row whose pair the
    # exporter excludes as a 1-2 or 1-3 pair is dropped before the check. Try the first rows
    # until one is a 1-4 pair that the check sees.
    for k in range(5):
        dup_pairs = np.vstack([pairs, pairs[k : k + 1]])
        dup_params = np.vstack([params, params[k : k + 1] * np.array([1.0, 1.0, 2.0])])  # epsilon
        flagged = dataclasses.replace(protein, pairs_14=dup_pairs, exception_14_params=dup_params)
        try:
            flagged.to_openmm_system()
        except ValueError as err:
            assert "two different parameter rows" in str(err)
            return
    pytest.fail("no conflicting duplicate among the first five 1-4 rows was refused")


@requires_optional("openmm", extra="openmm")
def test_atomic_export_zero_bond_row_raises():
    """A zero bond row is how the parser marks a missing parameter; the export refuses it."""
    system = _ring_system(4)
    bad = np.asarray(system.constants.bond_params).copy()
    bad[0] = [0.0, 0.0]
    system = dataclasses.replace(
        system, constants=dataclasses.replace(system.constants, bond_params=jnp.asarray(bad))
    )
    with pytest.raises(ValueError, match="missing parameter"):
        system.to_openmm_system()


def _single_angle_system(theta: float, k: float, coords):
    from proxide.core.atomic_system import AtomicConstants, AtomicState, AtomicSystem, MolecularTopology

    return AtomicSystem(
        topology=MolecularTopology(
            elements=["C", "C", "C"], angles=jnp.asarray([[0, 1, 2]], dtype=jnp.int32)
        ),
        state=AtomicState(coordinates=jnp.asarray(coords)),
        constants=AtomicConstants(angle_params=jnp.asarray([[theta, k]])),
        atom_mask=jnp.ones(3),
    )


@requires_optional("openmm", extra="openmm")
def test_atomic_export_linear_angle_float32_pi_accepted():
    """A linear reference angle, stored as float32 pi, is valid input (it is > np.pi as float64)."""
    import openmm as mm

    theta = float(np.float32(np.pi))
    coords = np.array([[-1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])  # straight: angle pi
    omm = _single_angle_system(theta, 50.0, coords).to_openmm_system()
    assert any(isinstance(f, mm.HarmonicAngleForce) for f in omm.getForces())
    energies = _energies_by_class(omm, coords * 0.1)
    assert energies["HarmonicAngleForce"] == pytest.approx(0.0, abs=1e-6)


@requires_optional("openmm", extra="openmm")
def test_atomic_export_zero_theta0_with_k_accepted():
    """theta0 = 0 with k > 0 is a real term (the parser's missing marker is only all-zero)."""
    k_kcal = 2.0
    coords = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])  # 90 degrees
    omm = _single_angle_system(0.0, k_kcal, coords).to_openmm_system()
    energies = _energies_by_class(omm, coords * 0.1)
    expected = 0.5 * k_kcal * 4.184 * (np.pi / 2) ** 2
    assert energies["HarmonicAngleForce"] == pytest.approx(expected, rel=1e-6)


@requires_optional("openmm", extra="openmm")
def test_atomic_export_zero_marker_angle_row_raises():
    """The parser writes [0, 0] for an angle it could not parameterize; the export refuses it."""
    coords = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    with pytest.raises(ValueError, match="missing parameter"):
        _single_angle_system(0.0, 0.0, coords).to_openmm_system()


@requires_optional("openmm", extra="openmm")
def test_atomic_export_angle_is_read_as_radians():
    """FR-24: angle_params hold theta in radians. At theta0 + 0.1 rad the energy is 0.5 k (0.1)^2."""
    import openmm as mm
    from openmm import unit as u

    from proxide.core.atomic_system import AtomicConstants, AtomicState, AtomicSystem, MolecularTopology

    theta0, k_kcal = 1.8242, 50.0
    theta = theta0 + 0.1
    coords = np.array(
        [[np.cos(theta), np.sin(theta), 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]
    )
    system = AtomicSystem(
        topology=MolecularTopology(
            elements=["C", "C", "C"], angles=jnp.asarray([[0, 1, 2]], dtype=jnp.int32)
        ),
        state=AtomicState(coordinates=jnp.asarray(coords)),
        constants=AtomicConstants(angle_params=jnp.asarray([[theta0, k_kcal]])),
        atom_mask=jnp.ones(3),
    )
    omm = system.to_openmm_system()
    force = [f for f in omm.getForces() if isinstance(f, mm.HarmonicAngleForce)][0]
    _, _, _, theta_omm, k_omm = force.getAngleParameters(0)
    assert theta_omm.value_in_unit(u.radian) == pytest.approx(theta0, abs=1e-6)
    assert k_omm.value_in_unit(u.kilojoule_per_mole / u.radian**2) == pytest.approx(k_kcal * 4.184)
    energies = _energies_by_class(omm, coords * 0.1)
    expected = 0.5 * k_kcal * 4.184 * 0.1**2
    assert energies["HarmonicAngleForce"] == pytest.approx(expected, rel=1e-6)


@requires_optional("openmm", extra="openmm")
def test_atomic_export_one_exception_per_pair_six_ring():
    """6-ring: each 1-4 pair is reached by two dihedrals and no 1-4 pair is a 1-3 pair.

    Expected exceptions: 6 (1-2) + 6 (1-3) + 3 (1-4, each once) = 15.
    """
    system = _ring_system(6)
    omm = system.to_openmm_system(coulomb14scale=COULOMB14, lj14scale=LJ14)
    exc = _nonbonded_exceptions(omm)
    assert len(exc) == 15
    q, sig, eps = exc[(0, 3)]
    assert q == pytest.approx(0.1 * 0.1 * COULOMB14)
    assert eps == pytest.approx(0.1 * LJ14 * 4.184)


def _chain_without_angles(n: int):
    """A chain of n carbons with bonds and nonbonded parameters, and no angle list."""
    from proxide.core.atomic_system import AtomicConstants, AtomicState, AtomicSystem, MolecularTopology

    bonds = [(i, i + 1) for i in range(n - 1)]
    ones = np.ones(n)
    coords = np.stack([np.arange(n, dtype=float), np.zeros(n), np.zeros(n)], axis=1)
    return AtomicSystem(
        topology=MolecularTopology(
            elements=["C"] * n,
            atom_names=[f"C{i}" for i in range(n)],
            bonds=jnp.asarray(bonds, dtype=jnp.int32),
        ),
        state=AtomicState(coordinates=jnp.asarray(coords)),
        constants=AtomicConstants(
            charges=jnp.asarray(ones * 0.1),
            sigmas=jnp.asarray(ones * 3.4),
            epsilons=jnp.asarray(ones * 0.1),
            bond_params=jnp.asarray(np.tile([1.5, 300.0], (len(bonds), 1))),
        ),
        atom_mask=jnp.ones(n),
    )


@requires_optional("openmm", extra="openmm")
def test_atomic_export_1_3_pairs_excluded_from_bond_graph_without_angles():
    """With no angle list, 1-3 pairs still get zero exceptions (FR-24: 1-3 wins over 1-4).

    In a four-atom chain, (0,2) and (1,3) are 1-3 pairs: no interaction at all. (0,3) is 1-4.
    """
    system = _chain_without_angles(4)
    exceptions = _nonbonded_exceptions(system.to_openmm_system(coulomb14scale=COULOMB14, lj14scale=LJ14))
    for pair in [(0, 2), (1, 3)]:
        q, _, e = exceptions[pair]
        assert q == 0.0 and e == 0.0, f"1-3 pair {pair} must be excluded, got {exceptions[pair]}"
    q, _, e = exceptions[(0, 3)]
    assert q == pytest.approx(0.01 * COULOMB14) and e > 0.0


@requires_optional("openmm", extra="openmm")
def test_atomic_export_five_ring_without_angles_writes_no_1_4_for_1_3_pairs():
    """A five-ring without angles: its (i, i+2) pairs are 1-3, so they are excluded, not 1-4."""
    from proxide.core.atomic_system import AtomicConstants, AtomicState, AtomicSystem, MolecularTopology

    n = 5
    bonds = [(i, (i + 1) % n) for i in range(n)]
    ones = np.ones(n)
    system = AtomicSystem(
        topology=MolecularTopology(
            elements=["C"] * n, atom_names=[f"C{i}" for i in range(n)],
            bonds=jnp.asarray(bonds, dtype=jnp.int32),
        ),
        state=AtomicState(coordinates=jnp.asarray(np.random.default_rng(0).normal(size=(n, 3)))),
        constants=AtomicConstants(
            charges=jnp.asarray(ones * 0.1),
            sigmas=jnp.asarray(ones * 3.4),
            epsilons=jnp.asarray(ones * 0.1),
            bond_params=jnp.asarray(np.tile([1.5, 300.0], (n, 1))),
        ),
        atom_mask=jnp.ones(n),
    )
    exceptions = _nonbonded_exceptions(system.to_openmm_system(coulomb14scale=COULOMB14, lj14scale=LJ14))
    for i in range(n):
        pair = tuple(sorted((i, (i + 2) % n)))
        q, _, e = exceptions[pair]
        assert q == 0.0 and e == 0.0, f"1-3 pair {pair} written as {exceptions[pair]}"


@requires_optional("openmm", extra="openmm")
def test_protein_export_without_pairs_14_raises_even_without_dihedrals(ubiquitin):
    """A Protein never derives 1-4 pairs: missing pairs_14 raises, with or without dihedrals."""
    protein = _parameterized_protein(ubiquitin)
    flagged = dataclasses.replace(
        protein,
        pairs_14=None,
        exception_14_params=None,
        proper_dihedrals=None,
        dihedral_params=None,
    )
    with pytest.raises(ValueError, match="pairs_14"):
        flagged.to_openmm_system()


@requires_optional("openmm", extra="openmm")
def test_atomic_export_1_3_pair_wins_over_1_4_five_ring():
    """5-ring: every 1-4 pair is also a 1-3 pair, so it is excluded and written once."""
    system = _ring_system(5)
    omm = system.to_openmm_system(coulomb14scale=COULOMB14, lj14scale=LJ14)
    exc = _nonbonded_exceptions(omm)
    assert len(exc) == 10  # 5 (1-2) + 5 (1-3)
    for pair in [(0, 2), (1, 3), (2, 4), (0, 3), (1, 4)]:
        assert exc[tuple(sorted(pair))][0] == 0.0
        assert exc[tuple(sorted(pair))][2] == 0.0


@requires_optional("openmm", extra="openmm")
def test_atomic_export_partial_nonbonded_raises():
    system = _ring_system(4)
    system = dataclasses.replace(system, constants=dataclasses.replace(system.constants, sigmas=None))
    with pytest.raises(ValueError, match="sigmas"):
        system.to_openmm_system()


@requires_optional("openmm", extra="openmm")
def test_atomic_export_no_nonbonded_force_without_nonbonded_params():
    import openmm as mm

    system = _ring_system(4)
    system = dataclasses.replace(
        system,
        constants=dataclasses.replace(system.constants, charges=None, sigmas=None, epsilons=None),
    )
    omm = system.to_openmm_system()
    assert not [f for f in omm.getForces() if isinstance(f, mm.NonbondedForce)]


@requires_optional("openmm", extra="openmm")
def test_atomic_export_unknown_keyword_raises():
    with pytest.raises(TypeError, match="unexpected keyword"):
        _ring_system(4).to_openmm_system(not_a_keyword=1)


@requires_optional("openmm", extra="openmm")
def test_atomic_export_box_gives_cutoff_periodic_with_box_set():
    import openmm as mm
    from openmm import unit as u

    from proxide.core.atomic_system import AtomicState

    system = _ring_system(4)
    box = np.diag([30.0, 31.0, 32.0])  # Angstrom
    system = dataclasses.replace(
        system,
        state=AtomicState(coordinates=system.state.coordinates, box_vectors=jnp.asarray(box)),
    )
    omm = system.to_openmm_system(nonbonded_cutoff=0.9)
    nb = [f for f in omm.getForces() if isinstance(f, mm.NonbondedForce)][0]
    assert nb.getNonbondedMethod() == mm.NonbondedForce.CutoffPeriodic
    assert nb.getCutoffDistance().value_in_unit(u.nanometer) == pytest.approx(0.9)
    vectors = omm.getDefaultPeriodicBoxVectors()
    assert [v[i].value_in_unit(u.nanometer) for i, v in enumerate(vectors)] == pytest.approx(
        [3.0, 3.1, 3.2]
    )


@requires_optional("openmm", extra="openmm")
def test_atomic_export_no_box_is_no_cutoff_or_cutoff_non_periodic():
    import openmm as mm
    from openmm import unit as u

    system = _ring_system(4)
    nb = [f for f in system.to_openmm_system().getForces() if isinstance(f, mm.NonbondedForce)][0]
    assert nb.getNonbondedMethod() == mm.NonbondedForce.NoCutoff
    nb = [
        f
        for f in system.to_openmm_system(nonbonded_cutoff=1.2).getForces()
        if isinstance(f, mm.NonbondedForce)
    ][0]
    assert nb.getNonbondedMethod() == mm.NonbondedForce.CutoffNonPeriodic
    assert nb.getCutoffDistance().value_in_unit(u.nanometer) == pytest.approx(1.2)



def _two_chain_proteins(tmp_path):
    """Crambin in chains A and B, chain B with one HA removed (its residue 1).

    Chain A is complete, so the missing list is exactly ((46, "HA"),): residue 46 is the
    first residue of chain B. Returns the Full and the Atom37 parse of the same file.
    """
    from proxide import CoordFormat, OutputSpec, parse_structure
    from proxide.physics.force_fields.loader import resolve_force_field_path

    ff_path = str(resolve_force_field_path(FORCE_FIELDS[0]))
    src = _protonated_with_disulfides(Path("crates/proxide-io/tests/data/1CRN.pdb"), ff_path, tmp_path)
    atoms = [ln for ln in src.read_text().splitlines(keepends=True) if ln.startswith("ATOM")]
    chain_a = [ln[:21] + "A" + ln[22:] for ln in atoms]
    chain_b = [ln[:21] + "B" + ln[22:] for ln in atoms]
    drop = next(i for i, ln in enumerate(chain_b) if ln[12:16].strip() == "HA" and ln[22:26].strip() == "1")
    del chain_b[drop]
    out = tmp_path / "two_chain_1crn.pdb"
    out.write_text("".join(chain_a) + "TER\n" + "".join(chain_b) + "TER\nEND\n")
    full = _parse_parameterized(out, ff_path)
    atom37 = parse_structure(
        str(out), OutputSpec(coord_format=CoordFormat.Atom37), use_jax=False
    )
    return full, atom37


@requires_optional("openmm", extra="openmm")
def test_missing_atoms_chain_filter_remaps_to_chain_b_index(tmp_path):
    from proxide.io.parsing.backend import _filter_protein_by_chains

    full, _ = _two_chain_proteins(tmp_path)
    assert full.missing_template_atoms == ((46, "HA"),)
    assert _filter_protein_by_chains(full, "B").missing_template_atoms == ((0, "HA"),)
    assert _filter_protein_by_chains(full, "A").missing_template_atoms == ()


@requires_optional("openmm", extra="openmm")
def test_missing_atoms_truncation_full_is_unknown_atom37_remaps_with_offset(tmp_path):
    from proxide.ops.transforms import truncate_protein

    full, atom37 = _two_chain_proteins(tmp_path)
    # A Full crop can cut through a residue, so what is missing is unknown and the export refuses it.
    cropped_full = truncate_protein(full, 20, strategy="center_crop")
    assert cropped_full.missing_template_atoms is None
    complete = truncate_protein(
        dataclasses.replace(full, missing_template_atoms=()), 20, strategy="center_crop"
    )
    with pytest.raises(ValueError, match="missing-atom status is unknown.*cropped"):
        complete.to_openmm_system()

    n = atom37.coordinates.shape[0]
    every = dataclasses.replace(atom37, missing_template_atoms=tuple((i, "HA") for i in range(n)))
    cut = truncate_protein(every, 40, strategy="center_crop")
    # The crop's first residue sits at some offset in the original; find it from coordinates.
    start = next(
        s for s in range(n)
        if np.array_equal(np.asarray(atom37.coordinates[s]), np.asarray(cut.coordinates[0]))
    )
    assert start > 0, "the crop must not start at residue 0, or the offset is not tested"
    assert cut.missing_template_atoms == tuple((i, "HA") for i in range(len(cut.aatype)))


@requires_optional("openmm", extra="openmm")
def test_missing_atoms_concatenation_offsets_and_unknown_part_is_unknown(tmp_path):
    from proxide.ops.transforms import concatenate_proteins_for_inter_mode

    _, atom37 = _two_chain_proteins(tmp_path)
    n = len(atom37.aatype)
    first = dataclasses.replace(atom37, missing_template_atoms=((3, "HA"),))
    second = dataclasses.replace(atom37, missing_template_atoms=((2, "HG"),))
    both = concatenate_proteins_for_inter_mode([first, second])
    assert both.missing_template_atoms == ((3, "HA"), (n + 2, "HG"))
    unknown = dataclasses.replace(atom37, missing_template_atoms=None)
    assert concatenate_proteins_for_inter_mode([first, unknown]).missing_template_atoms is None


@requires_optional("openmm", extra="openmm")
def test_missing_atoms_stacking_into_a_batch_is_unknown(tmp_path):
    from proxide.ops.transforms import pad_and_collate_proteins

    _, atom37 = _two_chain_proteins(tmp_path)
    known = dataclasses.replace(atom37, missing_template_atoms=((3, "HA"),))
    assert pad_and_collate_proteins([known, known]).missing_template_atoms is None


@requires_optional("openmm", extra="openmm")
def test_missing_atoms_message_names_residue_chain_and_cys_hint(tmp_path):
    """L1: Full has no residue names, so the message gives a 0-based index and the chain.

    L2: a cysteine that lacks only HG gets a hint. The parser names bonded pairs CYX itself
    (debt 4449), so stock 1CRN lacks nothing and the gap is set by hand here.
    """
    from proxide import CoordFormat, OutputSpec, parse_structure
    from proxide.physics.force_fields.loader import resolve_force_field_path

    full, _ = _two_chain_proteins(tmp_path)
    with pytest.raises(ValueError, match=r"residue at 0-based index 46 chain B"):
        full.to_openmm_system()

    ff_path = str(resolve_force_field_path(FORCE_FIELDS[0]))
    stock = _protonated_copy(Path("crates/proxide-io/tests/data/1CRN.pdb"), ff_path, tmp_path)
    atom37 = parse_structure(
        str(stock),
        OutputSpec(
            coord_format=CoordFormat.Atom37,
            parameterize_md=True,
            force_field=ff_path,
            add_hydrogens=False,
        ),
        use_jax=False,
    )
    assert atom37.missing_template_atoms == ()
    names = ["CYS" if name == "CYX" else name for name in atom37.residue_names]
    assert names.count("CYS") == 6
    gap = dataclasses.replace(
        atom37, residue_names=names, missing_template_atoms=((names.index("CYS"), "HG"),)
    )
    with pytest.raises(ValueError, match="CYS") as excinfo:
        gap.to_openmm_system()
    message = str(excinfo.value)
    assert "chain A" in message
    assert "name both cysteines CYX" in message


@requires_optional("openmm", extra="openmm")
def test_stock_disulfides_named_cys_export_with_openmm_energy(tmp_path):
    """1CRN writes its bonded cysteines as CYS. They export as CYX, with OpenMM's energy (4449)."""
    import openmm as mm
    from openmm import app, unit
    from proxide import CoordFormat, OutputSpec, parse_structure
    from proxide.physics.force_fields.loader import resolve_force_field_path

    ff_path = str(resolve_force_field_path(FORCE_FIELDS[0]))
    stock = _protonated_copy(Path("crates/proxide-io/tests/data/1CRN.pdb"), ff_path, tmp_path)
    assert {line[17:20] for line in stock.read_text().splitlines() if line[17:19] == "CY"} == {"CYS"}
    full = parse_structure(
        str(stock),
        OutputSpec(
            coord_format=CoordFormat.Full,
            parameterize_md=True,
            force_field=ff_path,
            add_hydrogens=False,
        ),
        use_jax=False,
    )
    pdb = app.PDBFile(str(stock))
    reference = app.ForceField(ff_path).createSystem(pdb.topology, removeCMMotion=False)

    def energy(system):
        platform = mm.Platform.getPlatformByName("Reference")
        context = mm.Context(system, mm.VerletIntegrator(0.001), platform)
        context.setPositions(pdb.positions)
        state = context.getState(getEnergy=True)
        return state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)

    assert energy(full.to_openmm_system()) == pytest.approx(energy(reference), abs=0.01)
