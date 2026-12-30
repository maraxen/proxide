"""Build the committed structures of AC-1 (MD parameters against OpenMM's bonds and angles).

Source: `crates/proxide-tmalign/tests/data/lysozyme_1lyz_A.pdb` (hen lysozyme, chain A, heavy atoms
and a few hydrogens, one N-terminus and one C-terminus, all 20 amino acids, four disulfides).

Outputs, all with every hydrogen that the bundled OpenMM force field places:

* `tests/data/ac1/lysozyme_1lyz_all_h.pdb`: the whole chain. His15 is HIE; the eight cysteines
  that form the four disulfides are CYX (SG to SG within 2.5 Angstrom).
* `tests/data/ac1/lysozyme_1lyz_hid.pdb` and `lysozyme_1lyz_hip.pdb`: the same chain with His15
  as HID and as HIP. Together with the first file these cover HID, HIE and HIP.

Hydrogens are placed by OpenMM's Modeller with `amber14/protein.ff14SB.xml`; the files carry
the residue names of the protonation state, so a reader needs no variant list.

Usage: python scripts/validation/make_ac1_structures.py [--outdir DIR]
"""

from __future__ import annotations

import argparse
import io
import logging
import sys
from pathlib import Path

import numpy as np

logger = logging.getLogger("make_ac1_structures")

REPO = Path(__file__).resolve().parents[2]
SOURCE = REPO / "crates" / "proxide-tmalign" / "tests" / "data" / "lysozyme_1lyz_A.pdb"
FORCE_FIELD = (
  REPO / "src" / "proxide" / "assets" / "openmm_bundled" / "amber14" / "protein.ff14SB.xml"
)
DISULFIDE_CUTOFF_NM = 0.25


def _protonate(topology, positions, residue_names: dict[int, str], disulfides=()):
  """Rename residues by number, drop the hydrogens, let OpenMM place them, then make CYX.

  Cysteines in a disulfide are placed as CYS first (OpenMM places HG), then the HG of each is
  removed and the residue renamed CYX. The PDB file has no SSBOND or CONECT records, so OpenMM
  would not see the bond itself.
  """
  from openmm import app

  modeller = app.Modeller(topology, positions)
  # OpenMM places hydrogens for a histidine by its variant, not by a name it does not know.
  variants = [residue_names.get(int(residue.id)) for residue in modeller.topology.residues()]
  hydrogens = [
    atom
    for atom in modeller.topology.atoms()
    if atom.element is not None and atom.element.symbol == "H"
  ]
  modeller.delete(hydrogens)
  forcefield = app.ForceField(str(FORCE_FIELD))
  modeller.addHydrogens(forcefield, variants=variants)

  cyx_ids = {number for pair in disulfides for number in pair}
  for residue in modeller.topology.residues():
    if int(residue.id) in residue_names:
      residue.name = residue_names[int(residue.id)]
  drop = [
    atom
    for atom in modeller.topology.atoms()
    if int(atom.residue.id) in cyx_ids and atom.name == "HG"
  ]
  modeller.delete(drop)
  for residue in modeller.topology.residues():
    if int(residue.id) in cyx_ids:
      residue.name = "CYX"
  return modeller


PROTEIN_RESIDUES = {
  "ALA",
  "ARG",
  "ASN",
  "ASP",
  "CYS",
  "CYX",
  "GLN",
  "GLU",
  "GLY",
  "HIS",
  "HID",
  "HIE",
  "HIP",
  "ILE",
  "LEU",
  "LYS",
  "MET",
  "PHE",
  "PRO",
  "SER",
  "THR",
  "TRP",
  "TYR",
  "VAL",
}


def _write_pdb(modeller, path: Path) -> None:
  """Write ATOM records for the amino acids. OpenMM writes HETATM for residue names it does not
  know as standard (CYX, HID, HIE, HIP); a protein residue is an ATOM record."""
  from openmm import app

  buffer = io.StringIO()
  app.PDBFile.writeFile(modeller.topology, modeller.positions, buffer, keepIds=True)
  lines = []
  for line in buffer.getvalue().splitlines(keepends=True):
    if line.startswith("HETATM") and line[17:20].strip() in PROTEIN_RESIDUES:
      line = "ATOM  " + line[6:]
    lines.append(line)
  path.write_text("".join(lines))


def _disulfide_pairs(topology, positions) -> set[tuple[int, int]]:
  """Residue-number pairs whose SG atoms lie within the disulfide cutoff of each other."""
  from openmm import unit

  sulfur = [
    (int(atom.residue.id), np.asarray(positions[atom.index].value_in_unit(unit.nanometer)))
    for atom in topology.atoms()
    if atom.name == "SG" and atom.residue.name in ("CYS", "CYX")
  ]
  found: set[tuple[int, int]] = set()
  for a in range(len(sulfur)):
    for b in range(a + 1, len(sulfur)):
      if np.linalg.norm(sulfur[a][1] - sulfur[b][1]) < DISULFIDE_CUTOFF_NM:
        found.add((sulfur[a][0], sulfur[b][0]))
  return found


def main(argv: list[str] | None = None) -> int:
  logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
  parser = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
  )
  parser.add_argument("--outdir", type=Path, default=REPO / "tests" / "data" / "ac1")
  args = parser.parse_args(argv)

  from openmm import app

  args.outdir.mkdir(parents=True, exist_ok=True)
  pdb = app.PDBFile(str(SOURCE))
  pairs = sorted(_disulfide_pairs(pdb.topology, pdb.positions))
  logger.info("disulfide pairs: %s", pairs)
  his15 = {15: "HIE"}  # keyed by residue number

  full = _protonate(pdb.topology, pdb.positions, his15, disulfides=pairs)
  out = args.outdir / "lysozyme_1lyz_all_h.pdb"
  _write_pdb(full, out)
  logger.info("wrote %s", out)

  for variant in ("HID", "HIP"):
    protonated = _protonate(pdb.topology, pdb.positions, {15: variant}, disulfides=pairs)
    out = args.outdir / f"lysozyme_1lyz_{variant.lower()}.pdb"
    _write_pdb(protonated, out)
    logger.info("wrote %s", out)
  return 0


if __name__ == "__main__":
  sys.exit(main())
