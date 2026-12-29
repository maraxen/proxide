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

Proxide takes each atom's residue-template index from a graph match, as OpenMM does. The
residue's elements, bonds and external bonds are matched to the template's, so interchangeable
atoms (the two ARG NH1/NH2 hydrogens, PHE and TYR ring atoms, LEU and VAL methyls, methylene
hydrogens) get the index OpenMM gives them, whatever order the file lists them in. On shuffled
copies of 1UBQ, 1CRN and triosephosphate isomerase (``protein.ff14SB.xml``), every improper term
agrees with OpenMM's by atom name, and the energies agree within 1e-3 kJ/mol.

A residue whose graph match fails keeps the name-based index. It is listed in
``Protein.unmatched_template_residues`` with a reason:

- no graph match: an element count differs from the template, a bond count differs, a bond
  between matched atoms is missing or extra, or some atom has more external bonds than its
  template atom (for example a bond to a metal or ligand that the template does not have);
- heavy atoms: when some hydrogens are absent, the heavy atoms are matched on their own. A
  heavy-atom count or graph that does not fit is reported with the prefix ``heavy atoms:``;
- hydrogen bonds: when some hydrogens are absent, a present hydrogen that does not have exactly
  one bond to a heavy atom, or that is bonded to a heavy atom with a different name from the one
  its template hydrogen (of the same name) is bonded to. For example, HB2 bonded to CG where the
  template bonds HB2 to CB is reported. A hydrogen whose name the template does not have is not
  reported for that reason;
- a search that needs more than 100,000 checks.

A residue with fewer external bonds than its template (a chain gap or an open chain end) is
matched with external bonds ignored. Its graph index is kept, and it is listed with the reason
``external bonds ignored: chain gap or open end``. If such a residue also has a second fault, it
is listed once, with both: the fault, then ``; also external bonds fewer than template (chain gap
or open end)``.

An atom whose type has no element, such as the M atom of a four-point water (tip4pew, tip5p,
OPC), is not an error. The residue is listed with the reason ``template atom without an element:``
and the template atom name, and its atoms keep their name-based indices, as before.

A template that is itself faulty (a bond or external bond names an atom it does not have, or an
atom has a type the force field does not define) is an error, not a listed residue.

A file whose hydrogen names do not match the template (for example PDB v2 names) can now get
hydrogens assigned in terminal and renamed residues, and in repeated chains. Its charges, atom
types and parameters can therefore change compared with earlier releases.
