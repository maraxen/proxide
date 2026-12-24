Improper torsions
=================

``parse_structure`` with ``parameterize_md=True`` assigns improper torsions the way OpenMM's
``PeriodicTorsionGenerator`` does for the same force-field file. Candidates are atoms with
three or more bonds. The ``ordering`` attribute on ``<PeriodicTorsionForce>`` sets the order
of the outer atoms. ``default`` (or no attribute) and ``amber`` are supported. Any other value
is an error that names it.

Index meaning
-------------

The two kinds of output use different index conventions:

- **Parameterized** (``parsed.impropers`` with ``parameterize_md=True``): each quad is written
  ``(a, b, centre, c)``. The centre is at index 2.
- **Topology-only** (``infer_bonds=True`` without parameterization): each quad is
  ``(i, j, k, l)``. The centre is at index 1.

When a parameterized system has no impropers, ``impropers`` is an empty ``(0, 4)`` array. It
is not the topology-only list.

Atom order with ``amber`` ordering
----------------------------------

Proxide takes an atom's residue-template index from its name in the template. OpenMM maps
atoms to template positions with its own residue matcher. The two agree when a file lists the
atoms of a residue in template order.

They can disagree when the file lists interchangeable atoms in another order: the two ARG
NH1/NH2 hydrogens (HH11/HH12, HH21/HH22), PHE and TYR ring atoms, LEU and VAL methyls, and
methylene hydrogens. Then the written order of some impropers differs from OpenMM's, and so do
their energies and forces. The difference is small: on yeast triosephosphate isomerase with
``protein.ff14SB.xml``, exchanging the HH11 and HH12 lines of the first ARG changes the
OpenMM energy by 0.034 kJ/mol. Files in template order match OpenMM.

Proxide keeps the name-based index on purpose. Its result is still not independent of atom order:
the type-signature cache also depends on it, so exchanging that pair of lines changes proxide's
own named impropers for 1UBQ with ``protein.ff14SB.xml``.
