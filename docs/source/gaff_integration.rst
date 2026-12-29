GAFF and MD Parameterization
============================

Proxide supports assigning GAFF (General Amber Force Field) atom types and full Molecular Dynamics (MD) parameterization via its Rust backend.

This functionality is accessible through the :class:`~proxide.io.parsing.backend.OutputSpec` class,
which is passed to :func:`~proxide.io.parsing.backend.parse_structure` as ``spec``.

Assigning GAFF Atom Types
-------------------------

To assign GAFF atom types to a small molecule or protein, you need to:

1. Enable **infer_bonds** (required for ring perception and aromaticity detection).
2. Set **force_field** to ``"gaff"``, with **parameterize_md** left off. ``"gaff"`` assigns the
   GAFF atom types; setting **parameterize_md** instead reads a force-field XML file from a path.

.. code-block:: python

    from proxide.io.parsing.backend import OutputSpec, parse_structure

    # Create configuration
    spec = OutputSpec(
        force_field="gaff",
        infer_bonds=True,
        include_hetatm=True,  # If loading a ligand
    )

    # Load structure
    system = parse_structure("ligand.pdb", spec=spec)

    # Access atom types, e.g. ['ca', 'ca', 'ca', 'ca', 'ca', 'ca', 'ha', ...] for benzene
    print("Atom Types:", system.atom_types)

    # Access topology
    print("Bonds shape:", system.bonds.shape)
    print("Proper Dihedrals:", system.proper_dihedrals.shape)

Full MD Parameterization
------------------------

You can also parameterize a structure using an OpenMM-style XML force field file. This will assign partial charges, VdW parameters (sigma/epsilon), and GBSA radii/scales.

.. code-block:: python

    from proxide.io.parsing.backend import OutputSpec, parse_structure
    from proxide.physics.force_fields import resolve_force_field_path

    spec = OutputSpec(
        parameterize_md=True,
        # OutputSpec.force_field opens a literal path, so pass the resolved file as a string
        force_field=str(resolve_force_field_path("protein.ff14SB.xml")),
        # The file must already have its hydrogens, placed for example by OpenMM's
        # Modeller.addHydrogens. add_hydrogens=True raises: the Rust placement is wrong in proxide 0.3.1 and earlier.
        add_hydrogens=False,
    )

    protein = parse_structure("1crn.pdb", spec=spec)

    # Access MD parameters
    print("Charges:", protein.charges)
    print("Sigmas:", protein.sigmas)
    print("Epsilons:", protein.epsilons)

Data Structure Integration
--------------------------

The returned :class:`~proxide.core.containers.Protein` object (which inherits from :class:`~proxide.core.atomic_system.AtomicSystem`) is populated with:

- ``atom_types``: Sequence of string atom types (GAFF or Force Field types).
- ``proper_dihedrals``: (N, 4) array of torsion indices.
- ``impropers``: (N, 4) array of improper torsion indices.
- ``charges``, ``sigmas``, ``epsilons``: Arrays of physical parameters (if parameterize_md=True).

Topology Graph
^^^^^^^^^^^^^^

``bonds`` is an (N, 2) array of atom index pairs. Build a sparse adjacency matrix from it
with scipy if a graph neural network needs one:

.. code-block:: python

    import numpy as np
    import scipy.sparse as sp

    n_atoms = protein.charges.shape[0]  # one entry per atom
    i, j = np.asarray(protein.bonds).T
    adj_matrix = sp.coo_matrix((np.ones(len(i)), (i, j)), shape=(n_atoms, n_atoms)).tocsr()
