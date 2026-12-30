"""Debt 4553: a hydrogen is placed on the heavy atoms of its own residue, not a same-named one.

`assign_template_hydrogens` used to find its residue by template name and residue number. Two
identical chains share both, so chain B's hydrogens were placed on chain A's residue and went
unassigned. The residue is now found by the hydrogen's atom index.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from tests._optional import requires_optional
from tests.gap_list_fixtures import UBQ_PDB, _load

REPO_ROOT = Path(__file__).resolve().parents[3]
FF14SB = REPO_ROOT / "src" / "proxide" / "assets" / "protein.ff14SB.xml"


@requires_optional("openmm", extra="openmm")
def test_hydrogens_with_nonstandard_names_match_their_own_chain(tmp_path):
  """Debt 4553. Two identical chains whose hydrogens have non-standard names.

  Each chain's hydrogens are placed on the heavy atoms of their own residue. The residue is
  found by atom index, not by name and residue number, which chain A and chain B share.
  """
  from openmm import app

  protonated = tmp_path / "two_ala_protonated.pdb"
  source = app.PDBFile(str(UBQ_PDB))
  modeller = app.Modeller(source.topology, source.positions)
  modeller.addHydrogens(app.ForceField(str(FF14SB)))
  with open(protonated, "w") as handle:
    app.PDBFile.writeFile(modeller.topology, modeller.positions, handle, keepIds=True)

  # Rename every hydrogen to a name that no template uses, and copy the structure to chain B
  # shifted by 30 A along x.
  lines_a, lines_b = [], []
  counter = 0
  for line in protonated.read_text().splitlines(keepends=True):
    if not line.startswith("ATOM"):
      continue
    if line[76:78].strip() == "H":
      counter += 1
      line = line[:12] + f"Q{counter:03d}" + line[16:]
    lines_a.append(line)
    x = float(line[30:38]) + 30.0
    lines_b.append(line[:21] + "B" + line[22:30] + f"{x:8.3f}" + line[38:])
  pdb = tmp_path / "two_identical_chains.pdb"
  pdb.write_text("".join(lines_a) + "TER\n" + "".join(lines_b) + "TER\nEND\n")

  chain_a = _load(pdb, FF14SB, chain_id="A")
  chain_b = _load(pdb, FF14SB, chain_id="B")

  n = len(np.asarray(chain_a.charges))
  assert n == len(np.asarray(chain_b.charges)) and n > 0
  assert list(chain_a.atom_names) == list(chain_b.atom_names)
  # Chain B must come out exactly as chain A does. With the residue found by name and number,
  # chain B's hydrogens found no heavy atom of their own residue and went unassigned.
  assert list(chain_a.missing_template_atoms) == list(chain_b.missing_template_atoms)
  np.testing.assert_array_equal(np.asarray(chain_a.charges), np.asarray(chain_b.charges))
  assert list(chain_a.atom_types) == list(chain_b.atom_types)
