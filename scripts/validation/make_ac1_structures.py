"""Build the committed structures of AC-1 and AC-1a (MD bonds and angles against OpenMM's).

Every output has all hydrogens, placed by OpenMM's Modeller with `amber14/protein.ff14SB.xml`.
Disulfide cysteines are CYX and histidines carry their variant name in the file, so a reader
needs no variant list.

AC-1 (well-formed structures; the test is `tests/validation/test_ac1_bonds_angles_openmm.py`):

* `tests/data/ac1/1crn_all_h.pdb`: crambin 1CRN, heavy atoms from `crates/proxide-io/tests/data`,
  with its disulfides as CYX. Gives the disulfide and the chain ends.
* `tests/data/ac1/1ubq_his_hid.pdb`, `1ubq_his_hie.pdb`, `1ubq_his_hip.pdb`: ubiquitin
  (`tests/data/1UBQ_protonated.pdb`), its His68 as HID, HIE and HIP. Together with ubiquitin
  itself and `triosephosphate_1ypi_A_protonated.pdb` they cover all 20 amino acids.

AC-1a (strained geometry; strict xfail until debt 4681 is fixed):

* `tests/data/ac1/lysozyme_1lyz_all_h.pdb`: hen lysozyme, chain A from
  `crates/proxide-tmalign/tests/data/lysozyme_1lyz_A.pdb`; His15 as HIE, the four disulfides as
  CYX.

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
FORCE_FIELD = (
  REPO / "src" / "proxide" / "assets" / "openmm_bundled" / "amber14" / "protein.ff14SB.xml"
)
CRAMBIN = REPO / "crates" / "proxide-io" / "tests" / "data" / "1CRN.pdb"
UBIQUITIN = REPO / "tests" / "data" / "1UBQ_protonated.pdb"
LYSOZYME = REPO / "crates" / "proxide-tmalign" / "tests" / "data" / "lysozyme_1lyz_A.pdb"
DISULFIDE_CUTOFF_NM = 0.25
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


def _disulfide_pairs(topology, positions) -> set[tuple[int, int]]:
  """Residue-number pairs whose SG atoms lie within the disulfide cutoff of each other."""
  from openmm import unit

  # OpenMM ships no type stubs, so the unit name is not visible to ty.
  nanometer = unit.nanometer  # ty: ignore[unresolved-attribute]  # OpenMM ships no stubs
  sulfur = [
    (int(atom.residue.id), np.asarray(positions[atom.index].value_in_unit(nanometer)))
    for atom in topology.atoms()
    if atom.name == "SG" and atom.residue.name in ("CYS", "CYX")
  ]
  found: set[tuple[int, int]] = set()
  for a in range(len(sulfur)):
    for b in range(a + 1, len(sulfur)):
      if np.linalg.norm(sulfur[a][1] - sulfur[b][1]) < DISULFIDE_CUTOFF_NM:
        found.add((sulfur[a][0], sulfur[b][0]))
  return found


def _protonate(topology, positions, variants: dict[int, str], disulfides=()):
  """Drop the hydrogens, let OpenMM place them, then make the disulfide cysteines CYX.

  `variants` maps a residue number to its histidine variant (HID, HIE or HIP). Cysteines in a
  disulfide are placed as CYS first (OpenMM places HG), then HG is removed and the residue is
  renamed CYX. The PDB files have no SSBOND or CONECT records, so OpenMM would not see the bond.
  """
  from openmm import app

  modeller = app.Modeller(topology, positions)
  residue_variants = [variants.get(int(residue.id)) for residue in modeller.topology.residues()]
  hydrogens = [
    atom
    for atom in modeller.topology.atoms()
    if atom.element is not None and atom.element.symbol == "H"
  ]
  modeller.delete(hydrogens)
  forcefield = app.ForceField(str(FORCE_FIELD))
  modeller.addHydrogens(forcefield, variants=residue_variants)

  cyx_ids = {number for pair in disulfides for number in pair}
  drop = [
    atom
    for atom in modeller.topology.atoms()
    if int(atom.residue.id) in cyx_ids and atom.name == "HG"
  ]
  modeller.delete(drop)
  # addHydrogens places the variant's hydrogens but keeps the name HIS; name the residue here.
  for residue in modeller.topology.residues():
    if int(residue.id) in variants:
      residue.name = variants[int(residue.id)]
    if int(residue.id) in cyx_ids:
      residue.name = "CYX"
  return modeller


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


def _his_numbers(topology) -> list[int]:
  return sorted({int(r.id) for r in topology.residues() if r.name == "HIS"})


def main(argv: list[str] | None = None) -> int:
  logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
  parser = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
  )
  parser.add_argument("--outdir", type=Path, default=REPO / "tests" / "data" / "ac1")
  args = parser.parse_args(argv)

  from openmm import app

  args.outdir.mkdir(parents=True, exist_ok=True)

  crambin = app.PDBFile(str(CRAMBIN))
  pairs = sorted(_disulfide_pairs(crambin.topology, crambin.positions))
  logger.info("crambin disulfide pairs: %s", pairs)
  _write_pdb(
    _protonate(crambin.topology, crambin.positions, {}, disulfides=pairs),
    args.outdir / "1crn_all_h.pdb",
  )

  ubiquitin = app.PDBFile(str(UBIQUITIN))
  his = _his_numbers(ubiquitin.topology)
  logger.info("ubiquitin histidines: %s", his)
  for variant in ("HID", "HIE", "HIP"):
    modeller = _protonate(
      ubiquitin.topology, ubiquitin.positions, {number: variant for number in his}
    )
    _write_pdb(modeller, args.outdir / f"1ubq_his_{variant.lower()}.pdb")

  lysozyme = app.PDBFile(str(LYSOZYME))
  pairs = sorted(_disulfide_pairs(lysozyme.topology, lysozyme.positions))
  logger.info("lysozyme disulfide pairs: %s", pairs)
  full = _protonate(lysozyme.topology, lysozyme.positions, {15: "HIE"}, disulfides=pairs)
  _write_pdb(full, args.outdir / "lysozyme_1lyz_all_h.pdb")
  return 0


if __name__ == "__main__":
  sys.exit(main())
