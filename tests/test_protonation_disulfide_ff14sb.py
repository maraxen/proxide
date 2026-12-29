"""A disulfide in a real structure is typed as a disulfide under ff14SB (debt 4449).

The tfr1 structures carry no hydrogens, so the disulfide has to be recognised from SG-SG
geometry. Before the unit fix, both SG stayed a free thiol (protein-SH).
"""

from pathlib import Path

import numpy as np

from proxide import CoordFormat, OutputSpec, parse_structure
from proxide.physics.force_fields.loader import resolve_force_field_path

TFR1_PDB = (
  Path(__file__).parent / "validation" / "fixtures" / "tfr1" / "structures" / "f2c025r15_H60.pdb"
)


def test_tfr1_disulfide_sulfurs_are_typed_protein_s_with_bond_parameters():
  spec = OutputSpec(
    parameterize_md=True,
    force_field=str(resolve_force_field_path("protein.ff14SB.xml")),
    coord_format=CoordFormat.Full,
  )
  protein = parse_structure(TFR1_PDB, spec)

  atom_names = np.asarray(protein.atom_names)
  atom_types = np.asarray(protein.atom_types)
  sg = np.flatnonzero(atom_names == "SG")
  assert sg.size == 2, f"expected the S-S pair's two SG atoms, found {sg.size}"
  assert [str(atom_types[i]) for i in sg] == ["protein-S", "protein-S"]

  bonds = np.asarray(protein.bonds)
  ss_rows = [
    row for row, (i, j) in enumerate(bonds) if {int(i), int(j)} == {int(sg[0]), int(sg[1])}
  ]
  assert len(ss_rows) == 1, "the S-S bond must be listed once in bonds"
  # Output columns are (length, k); a missing parameter row is filled with zeros.
  length, k = np.asarray(protein.bond_params)[ss_rows[0]]
  assert np.isfinite(length) and length > 0.0, f"S-S bond length missing: {length}"
  assert np.isfinite(k) and k > 0.0, f"S-S bond force constant missing: {k}"
