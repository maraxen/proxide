
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from proxide.core.atomic_system import AtomicSystem
from tests._optional import requires_optional


@requires_optional("openmm", extra="openmm")
def test_openmm_exclusions_and_scaling():
    """Test verification of 1-3 and 1-4 exclusions/scaling in OpenMM export."""
    from openmm import NonbondedForce
    
    # 4 atoms: 0-1-2-3
    n_atoms = 4
    # Charges: +1, -1, +1, -1
    charges = jnp.array([1.0, -1.0, 1.0, -1.0])
    # Sigmas (Å): 2.0, 2.0, 2.0, 2.0
    sigmas = jnp.array([2.0, 2.0, 2.0, 2.0])
    # Epsilons (kcal/mol): 0.1, 0.1, 0.1, 0.1
    epsilons = jnp.array([0.1, 0.1, 0.1, 0.1])
    
    # Coordinates (dummy)
    coords = jnp.zeros((n_atoms, 3))
    mask = jnp.ones(n_atoms)
    
    # Topology
    bonds = jnp.array([[0, 1], [1, 2], [2, 3]]) # 1-2 pairs
    angles = jnp.array([[0, 1, 2], [1, 2, 3]])  # 1-3 pairs: (0,2), (1,3)
    dihedrals = jnp.array([[0, 1, 2, 3]])       # 1-4 pairs: (0,3)
    
    system = AtomicSystem.from_arrays(
        coordinates=coords,
        atom_mask=mask,
        # Explicit: the projector no longer assumes carbon for missing elements.
        elements=["C"] * n_atoms,
        charges=charges,
        sigmas=sigmas,
        epsilons=epsilons,
        bonds=bonds,
        angles=angles,
        proper_dihedrals=dihedrals,
        # Bonded parameters: bonds are written only with params (sprint 236 FR-24).
        bond_params=jnp.array([[1.5, 300.0], [1.5, 300.0], [1.5, 300.0]]),
        angle_params=jnp.array([[1.9, 50.0], [1.9, 50.0]]),  # radians, kcal/mol/rad^2
        dihedral_params=jnp.array([[3.0, 0.0, 0.5]]),
    )
    
    # Use standard AMBER scaling
    c_scale = 0.8333
    lj_scale = 0.5
    
    omm_system = system.to_openmm_system(
        coulomb14scale=c_scale,
        lj14scale=lj_scale
    )
    
    # Get NonbondedForce
    nonbonded = None
    for force in omm_system.getForces():
        if isinstance(force, NonbondedForce):
            nonbonded = force
            break
            
    assert nonbonded is not None
    
    # Check number of exceptions
    # 1-2 pairs: (0,1), (1,2), (2,3) -> 3
    # 1-3 pairs: (0,2), (1,3) -> 2
    # 1-4 pairs: (0,3) -> 1
    # Total = 6
    num_expect = nonbonded.getNumExceptions()
    assert num_expect == 6
    
    exceptions = {}
    for i in range(num_expect):
        p1, p2, q, sig, eps = nonbonded.getExceptionParameters(i)
        pair = tuple(sorted((p1, p2)))
        exceptions[pair] = (q, sig, eps)
        
    # Check 1-2 (Exclusions)
    for pair in [(0,1), (1,2), (2,3)]:
        assert pair in exceptions
        q, sig, eps = exceptions[pair]
        assert q._value == 0.0
        assert eps._value == 0.0
        
    # Check 1-3 (Exclusions)
    for pair in [(0,2), (1,3)]:
        assert pair in exceptions
        q, sig, eps = exceptions[pair]
        assert q._value == 0.0
        assert eps._value == 0.0
        
    # Check 1-4 (Scaled)
    pair = (0, 3)
    assert pair in exceptions
    q, sig, eps = exceptions[pair]
    
    # Expected values
    # q1=1.0, q2=-1.0 -> prod = -1.0 * 0.8333 = -0.8333
    expected_q = 1.0 * -1.0 * c_scale
    
    # sig1=2.0A=0.2nm. sig_mix = (0.2+0.2)/2 = 0.2
    expected_sig = 0.2
    
    # eps1=0.1 kcal/mol. eps_mix = sqrt(0.1*0.1) * 0.5 = 0.05 kcal/mol
    # Convert to kJ/mol: 0.05 * 4.184 = 0.2092
    expected_eps = 0.1 * lj_scale * 4.184
    
    assert pytest.approx(q._value, rel=1e-4) == expected_q
    assert pytest.approx(sig._value, rel=1e-4) == expected_sig
    assert pytest.approx(eps._value, rel=1e-4) == expected_eps


def test_openmm_projector_registry_points_at_project_to_openmm_system():
    """1b4e87e inserted helpers between @register_projector("openmm") and
    project_to_openmm_system, so the registry held _require_elements -- any
    generic project(system, spec) to OpenMM called the wrong function. Found
    only via CI's ty check (the undecorated function's signature changed)."""
    from proxide.core import projector

    assert projector._PROJECTORS["openmm"] is projector.project_to_openmm_system


@requires_optional("openmm", extra="openmm")
def test_protein_openmm_masses_follow_its_elements_not_carbon(tmp_path):
    """Review #8: Protein.to_openmm_system built an EMPTY topology, so the
    projector gave every atom carbon's 12.011 amu. Masses must follow the
    Protein's own elements; a system without elements must raise."""
    from openmm import unit as u
    from openmm.app import Element

    from proxide import CoordFormat, OutputSpec, parse_structure

    from proxide.physics.force_fields.loader import resolve_force_field_path

    # Protein atoms only (ATOM records), hydrogens placed by OpenMM from the force field. A
    # structure with missing template atoms is refused (sprint 236), and the 12 waters of
    # the file have no ff14SB parameters, so the copy keeps the protein records only.
    from openmm import app

    ff_path = str(resolve_force_field_path("protein.ff14SB.xml"))
    heavy = tmp_path / "5awl_protein.pdb"
    heavy.write_text("".join(
        line for line in Path("tests/data/5awl.pdb").read_text().splitlines(keepends=True)
        if line.startswith(("ATOM", "TER", "END"))
    ))
    pdb = app.PDBFile(str(heavy))
    modeller = app.Modeller(pdb.topology, pdb.positions)
    modeller.addHydrogens(app.ForceField(ff_path))
    complete = tmp_path / "5awl_protonated.pdb"
    with open(complete, "w") as handle:
        app.PDBFile.writeFile(modeller.topology, modeller.positions, handle, keepIds=True)
    protein = parse_structure(
        complete,
        OutputSpec(
            coord_format=CoordFormat.Full,
            parameterize_md=True,
            force_field=ff_path,
            add_hydrogens=False,
        ),
    )
    omm = protein.to_openmm_system()
    masses = [omm.getParticleMass(i).value_in_unit(u.dalton) for i in range(omm.getNumParticles())]
    expected = [Element.getBySymbol(e.capitalize()).mass.value_in_unit(u.dalton) for e in protein.elements]
    assert masses == pytest.approx(expected)
    # C, N, O and H (from OpenMM's hydrogens) -- not all carbon
    assert {12.011, 14.007, 15.999, 1.008} <= {round(m, 3) for m in masses}

    no_elements = AtomicSystem.from_arrays(coordinates=jnp.zeros((2, 3)), atom_mask=jnp.ones(2))
    with pytest.raises(ValueError, match="no element symbols"):
        no_elements.to_openmm_system()

