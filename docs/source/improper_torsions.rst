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

The agreement is not total when equivalent heavy-atom names are crossed on a complete-hydrogen
residue. OpenMM then follows the template names for the ring impropers of PHE (CD1 bonded to CE1),
while proxide follows the bonds in the file (CD1 bonded to CE2). Both assignments are valid ring
automorphisms, and the impropers differ between the two programs. The test for this is marked as
an expected failure.

A residue whose graph match fails keeps the name-based index. It is listed in
``Protein.unmatched_template_residues`` with a reason:

- no graph match: an element count differs from the template, a bond count differs, a bond
  between matched atoms is missing or extra, or some atom has more external bonds than its
  template atom (for example a bond to a metal or ligand that the template does not have);
- heavy atoms: when some hydrogens are absent, a heavy-atom count that differs from the template's
  is reported with the prefix ``heavy atoms:``. A graph that differs with the same count gets no
  prefix;
- hydrogen bonds: when some hydrogens are absent, a present hydrogen that does not have exactly
  one bond to a heavy atom, or one that is bonded to a heavy atom other than the one its template
  hydrogen of the same name is bonded to. For example, HB2 bonded to CG where the template bonds
  HB2 to CB is reported. The two heavy atoms are compared by their template index, and a
  difference is not reported when the two atoms are interchangeable in the template: when colour
  refinement over the whole template graph (starting from element and external-bond count) gives
  them the same colour. Interchangeable atoms are, for example, the two LEU methyls, the two ARG
  NH groups, and the ring atoms of PHE and TYR. A hydrogen whose name the template does not have
  is not reported for that reason;
- a search that needs more than 100,000 checks, reported as ``search exceeded 100000 steps``.

A residue with fewer external bonds than its template (a chain gap or an open chain end) is
matched with external bonds ignored. Its graph index is kept, and it is listed with the reason
``external bonds ignored: chain gap or open end``. If such a residue also has a no-match or
hydrogen-bond fault, it is listed once, with both: the fault, then ``; also external bonds fewer
than template (chain gap or open end)``. A step limit and an element-less atom are listed without
that note.

An atom whose type has no element is not an error. Such an atom is a virtual site: the M atom of
a four-point water (tip4pew, OPC) or the M1 and M2 atoms of a five-point water (tip5p). The
residue is listed with the reason ``template atom without an element:`` and the template atom
name, and its atoms keep their name-based indices, as before.

A template that is itself faulty (a bond or external bond names an atom it does not have, or an
atom has a type the force field does not define) is an error, not a listed residue.

A file whose hydrogen names do not match the template (for example PDB v2 names) can now get
hydrogens assigned in terminal and renamed residues, and in repeated chains. Its charges, atom
types and parameters can therefore change compared with earlier releases.
