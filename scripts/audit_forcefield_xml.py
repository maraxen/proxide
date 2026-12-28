# ruff: noqa: E501  (the disposition reasons are long sentences in the tables below)
"""List every element path and attribute in the shipped force field XML files.

Each row is one (element path, attribute) pair, or one element path with no
attribute. The path is the chain of element names from the root, for example
``ForceField/NonbondedForce/Atom@charge``. Each row also lists the files that
contain it and its disposition from the checked-in table
(``tests/assets/forcefield_xml_audit.tsv``). A row with no table entry is
``UNREVIEWED``.

Usage:
    python scripts/audit_forcefield_xml.py [--root src/proxide/assets] [--table PATH]
        [--format tsv|json] [--check | --write-table]

``--check`` exits 1 when a row is UNREVIEWED, a row is missing from the table, a table
entry matches no row, or a table entry differs from the reviewed disposition.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

LOG = logging.getLogger("audit_forcefield_xml")
REPO = Path(__file__).resolve().parent.parent
DEFAULT_ROOT = REPO / "src" / "proxide" / "assets"
DEFAULT_TABLE = REPO / "tests" / "assets" / "forcefield_xml_audit.tsv"


def walk(elem: ET.Element, path: str, rows: dict[tuple[str, str], set[str]], fname: str) -> None:
  """Record the element path (attribute ``""``) and each of its attributes."""
  rows[(path, "")].add(fname)
  for attr in elem.attrib:
    rows[(path, attr)].add(fname)
  for child in elem:
    tag = child.tag if isinstance(child.tag, str) else "#comment"
    if tag == "#comment":
      continue
    walk(child, f"{path}/{tag}", rows, fname)


def scan(root: Path) -> dict[tuple[str, str], set[str]]:
  rows: dict[tuple[str, str], set[str]] = defaultdict(set)
  files = sorted(root.rglob("*.xml"))
  LOG.info("scanning %d XML files under %s", len(files), root)
  for xml_path in files:
    tree = ET.parse(xml_path)
    rel = xml_path.relative_to(root).as_posix()
    walk(tree.getroot(), tree.getroot().tag, rows, rel)
  return rows


# ---------------------------------------------------------------------------
# Dispositions. The READ sets mirror what crates/proxide-core/src/forcefield/xml_parser.rs
# reads; the Rust tests pin the loads and refusals that follow from them
# (tests/shipped_forcefield_xml.rs). Every other row needs a reasoned entry in HARMLESS,
# or it is refused by its top-level element, or it has no entry and is UNREVIEWED.
# Paths omit the root: "Residues/Residue" means the element under a root that is either
# ForceField or Residues (library files have Residues as the root).
# ---------------------------------------------------------------------------

READ_ELEMENTS = {
  "AtomTypes",
  "AtomTypes/Type",
  "Residues",
  "Residues/Residue",
  "Residues/Residue/Atom",
  "Residues/Residue/Bond",
  "Residues/Residue/ExternalBond",
  "HarmonicBondForce",
  "HarmonicBondForce/Bond",
  "HarmonicAngleForce",
  "HarmonicAngleForce/Angle",
  "PeriodicTorsionForce",
  "PeriodicTorsionForce/Proper",
  "PeriodicTorsionForce/Improper",
  "NonbondedForce",
  "NonbondedForce/Atom",
  "NonbondedForce/Exception",
  "GBSAOBCForce",
  "GBSAOBCForce/Atom",
  "CMAPTorsionForce",
  "CMAPTorsionForce/Map",
  "CMAPTorsionForce/Torsion",
}

READ_ATTRIBUTES = {
  "AtomTypes/Type": {"name", "class", "type", "element", "mass", "charge"},
  "Residues/Residue": {"name", "override"},
  "Residues/Residue/Atom": {"name", "type", "charge"},
  "Residues/Residue/Bond": {"atomName1", "atomName2", "from", "to"},
  "Residues/Residue/ExternalBond": {"atomName", "from"},
  "HarmonicBondForce/Bond": {"class1", "class2", "type1", "type2", "k", "length"},
  "HarmonicAngleForce/Angle": {
    "class1",
    "class2",
    "class3",
    "type1",
    "type2",
    "type3",
    "k",
    "angle",
  },
  "PeriodicTorsionForce": {"ordering"},
  "PeriodicTorsionForce/Proper": {
    "class1",
    "class2",
    "class3",
    "class4",
    "type1",
    "type2",
    "type3",
    "type4",
    "periodicity1",
    "periodicity2",
    "periodicity3",
    "periodicity4",
    "periodicity5",
    "periodicity6",
    "phase1",
    "phase2",
    "phase3",
    "phase4",
    "phase5",
    "phase6",
    "k1",
    "k2",
    "k3",
    "k4",
    "k5",
    "k6",
    "periodicity",
    "phase",
    "k",
  },
  "PeriodicTorsionForce/Improper": {
    "class1",
    "class2",
    "class3",
    "class4",
    "type1",
    "type2",
    "type3",
    "type4",
    "periodicity1",
    "phase1",
    "k1",
    "periodicity",
    "phase",
    "k",
  },
  "NonbondedForce": {"lj14scale", "coulomb14scale"},
  "NonbondedForce/Atom": {"type", "class", "charge", "sigma", "epsilon"},
  "NonbondedForce/Exception": {"type1", "type2", "chargeProd", "sigma", "epsilon"},
  "GBSAOBCForce/Atom": {"type", "radius", "scale"},
  "CMAPTorsionForce/Torsion": {
    "class1",
    "class2",
    "class3",
    "class4",
    "class5",
    "type1",
    "type2",
    "type3",
    "type4",
    "type5",
    "map",
  },
}

TOP_HARMLESS = {"Info": "metadata: source, reference and date of the file, no force-field content"}
TOP_REFUSED = {
  "LennardJonesForce": "refused: not read, so the Lennard-Jones parameters would be missing",
  "Include": "refused: the included file is not resolved",
}
TOP_REFUSED_UNLESS_OPTION = {
  "Script": "unread: Python that changes the force field",
  "InitializationScript": "unread: Python that runs at initialisation",
  "Patches": "unread: CHARMM residue patches",
  "DrudeForce": "unread: Drude polarisation",
  "CustomTorsionForce": "unread: custom torsion expression",
}

# Whole subtrees that are read as nothing: every row under the prefix gets this reason
SUBTREE_HARMLESS = {
  "Residues/Residue/VirtualSite": "virtual sites: not read, and the parameters are not taken from XML (plan FR-14 keeps it loading); not verified that md_params values equal these",
  "Residues/Residue/AllowPatch": "CHARMM patch permission: not read; the patches themselves are refused by default under Patches",
}

HARMLESS = {
  (
    "NonbondedForce",
    "useDispersionCorrection",
  ): "not read; proxide applies no dispersion correction; kept loading as today (plan FR-14). Energies differ from OpenMM where it is true (not verified here)",
  (
    "NonbondedForce",
    "charge14scale",
  ): "REFUSED: spelling of amber99Test.xml; the file has no coulomb14scale, so it is refused",
  (
    "NonbondedForce",
    "epsilon14scale",
  ): "REFUSED: spelling of amber99Test.xml; the file has no lj14scale, so it is refused",
  (
    "NonbondedForce/UseAttributeFromResidue",
    "",
  ): "charges come from the residue templates (Residues/Residue/Atom@charge, read); not verified that md_params never uses the 0.0 stored for these atoms",
  (
    "NonbondedForce/UseAttributeFromResidue",
    "name",
  ): "names the attribute taken from the residue; read through Residues/Residue/Atom@charge",
  (
    "Residues/Residue",
    "rigidWater",
  ): "rigid-water flag: a constraint choice of the simulation, not a parameter; water templates keep their parameters",
  (
    "Residues/Residue",
    "alt1",
  ): "alternate atom-name aliases of another tool; proxide matches template names only (not verified)",
  (
    "Residues/Residue",
    "alt2",
  ): "alternate atom-name aliases of another tool; proxide matches template names only (not verified)",
  (
    "Residues/Residue",
    "alt3",
  ): "alternate atom-name aliases of another tool; proxide matches template names only (not verified)",
  (
    "Residues/Residue",
    "alt4",
  ): "alternate atom-name aliases of another tool; proxide matches template names only (not verified)",
  (
    "Residues/Residue",
    "alt5",
  ): "alternate atom-name aliases of another tool; proxide matches template names only (not verified)",
  (
    "Residues/Residue",
    "alt6",
  ): "alternate atom-name aliases of another tool; proxide matches template names only (not verified)",
  (
    "Residues/Residue",
    "alt7",
  ): "alternate atom-name aliases of another tool; proxide matches template names only (not verified)",
  (
    "Residues/Residue/Atom",
    "alt1",
  ): "alternate atom-name aliases of another tool; proxide matches template names only (not verified)",
  (
    "Residues/Residue/Atom",
    "alt2",
  ): "alternate atom-name aliases of another tool; proxide matches template names only (not verified)",
  (
    "Residues/Residue/Atom",
    "alt3",
  ): "alternate atom-name aliases of another tool; proxide matches template names only (not verified)",
  (
    "Residues/Residue/Atom",
    "alt4",
  ): "alternate atom-name aliases of another tool; proxide matches template names only (not verified)",
  (
    "Residues/Residue/Atom",
    "alt5",
  ): "alternate atom-name aliases of another tool; proxide matches template names only (not verified)",
  (
    "Residues/Residue/Atom",
    "atl2",
  ): "alternate atom-name alias of another tool; proxide matches template names only (not verified)",
  (
    "Residues/Residue/H",
    "",
  ): "protonation variants (pH and pKa data); not read: proxide keeps its own pH rules (plan non-goal: pKa prediction)",
  ("Residues/Residue/H", "maxph"): "protonation variant data; not read (see Residues/Residue/H)",
  ("Residues/Residue/H", "name"): "protonation variant data; not read (see Residues/Residue/H)",
  ("Residues/Residue/H", "parent"): "protonation variant data; not read (see Residues/Residue/H)",
  ("Residues/Residue/H", "terminal"): "protonation variant data; not read (see Residues/Residue/H)",
  ("Residues/Residue/H", "variant"): "protonation variant data; not read (see Residues/Residue/H)",
  (
    "Residues/Residue/Variant",
    "",
  ): "named residue variant; the template is still selected by its name, as today; the variant itself is not read",
  (
    "Residues/Residue/Variant",
    "name",
  ): "named residue variant; not read (see Residues/Residue/Variant)",
  (
    "Residues/Residue/VirtualSite",
    "",
  ): "virtual sites: not read, and the parameters are not taken from XML (plan FR-14 keeps it loading); not verified that md_params values equal these",
  (
    "GBSAOBCForce/Atom",
    "charge",
  ): "GBSA charge not read. Correct only where residue templates carry the charge: implicit/ and amber{03,96,99,10}_obc.xml have GBSA atoms with charges and no templates, so proxide holds no charge for those atoms (not verified against OpenMM's GBSA)",
  (
    "Residues/Residue",
    "type",
  ): "library class label of the residue; not read, template selection is by name (not verified)",
  ("Info", ""): "metadata",
  ("Info/Source", ""): "metadata",
  ("Info/Reference", ""): "metadata",
  ("Info/DateGenerated", ""): "metadata",
}


def disposition(path: str, attr: str) -> str:
  """The reviewed disposition of one row, or UNREVIEWED when no rule covers it"""
  parts = path.split("/")
  top = parts[1] if len(parts) > 1 and parts[0] == "ForceField" else parts[0]
  if path in ("ForceField", "Residues") and attr == "":
    return "READ"
  if top in TOP_HARMLESS:
    return "HARMLESS: " + TOP_HARMLESS[top]
  if top in TOP_REFUSED:
    return "REFUSED: " + TOP_REFUSED[top]
  if top in TOP_REFUSED_UNLESS_OPTION:
    return "REFUSED_UNLESS_OPTION: " + TOP_REFUSED_UNLESS_OPTION[top]
  if top.startswith("Amoeba") or top == "MultipoleForce":
    return f"REFUSED: <{top}> is not implemented"
  rel = "/".join(parts[1:]) if parts[0] == "ForceField" else path
  for prefix, text in SUBTREE_HARMLESS.items():
    if rel == prefix or rel.startswith(prefix + "/"):
      return "HARMLESS: " + text
  if (rel, attr) in HARMLESS:
    text = HARMLESS[(rel, attr)]
    return text if text.startswith(("REFUSED", "HARMLESS")) else "HARMLESS: " + text
  if attr == "" and rel in READ_ELEMENTS:
    return "READ"
  if attr and attr in READ_ATTRIBUTES.get(rel, set()):
    return "READ"
  return "UNREVIEWED"


def load_table(table: Path) -> dict[tuple[str, str], str]:
  entries: dict[tuple[str, str], str] = {}
  if not table.exists():
    return entries
  for lineno, line in enumerate(table.read_text().splitlines(), start=1):
    if not line.strip() or line.startswith("#"):
      continue
    parts = line.split("\t")
    if len(parts) != 3:
      raise SystemExit(f"{table}:{lineno}: expected path<TAB>attribute<TAB>disposition")
    entries[(parts[0], parts[1])] = parts[2]
  return entries


def propose(rows: dict[tuple[str, str], set[str]]) -> dict[tuple[str, str], str]:
  """Reviewed disposition for every row of the scan"""
  return {key: disposition(*key) for key in rows}


def main(argv: list[str] | None = None) -> int:
  parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
  parser.add_argument("--table", type=Path, default=DEFAULT_TABLE)
  parser.add_argument("--format", choices=["tsv", "json"], default="tsv")
  parser.add_argument(
    "--check",
    action="store_true",
    help="exit 1 unless every row has a reviewed disposition and the table matches the files",
  )
  parser.add_argument(
    "--write-table", action="store_true", help="write the reviewed dispositions to --table"
  )
  parser.add_argument("-v", "--verbose", action="store_true")
  args = parser.parse_args(argv)
  logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO)

  rows = scan(args.root)
  if not rows:
    LOG.error("no elements found under %s: refusing to report an empty audit", args.root)
    return 1
  proposed = propose(rows)

  if args.write_table:
    lines = [
      "# Reviewed disposition of every element path and attribute in the shipped force field XML.",
      "# Generated by scripts/audit_forcefield_xml.py --write-table; the test compares it with the files.",
      "# path<TAB>attribute<TAB>disposition (attribute empty for the element itself)",
    ]
    lines += [f"{p}\t{a}\t{d}" for (p, a), d in sorted(proposed.items())]
    args.table.write_text("\n".join(lines) + "\n")
    LOG.info("wrote %d rows to %s", len(proposed), args.table)
    return 0

  table = load_table(args.table)
  unreviewed = [key for key, d in proposed.items() if d == "UNREVIEWED"]
  new = sorted(set(proposed) - set(table))
  stale = sorted(set(table) - set(proposed))
  changed = sorted(k for k in proposed if k in table and table[k] != proposed[k])

  if args.format == "json":
    json.dump(
      [
        {
          "path": key[0],
          "attribute": key[1],
          "disposition": proposed[key],
          "files": sorted(rows[key]),
        }
        for key in sorted(rows)
      ],
      sys.stdout,
      indent=1,
    )
    sys.stdout.write("\n")
  else:
    print("path\tattribute\tdisposition\tnfiles\tfiles_sample")
    for key in sorted(rows):
      files = sorted(rows[key])
      print(f"{key[0]}\t{key[1]}\t{proposed[key]}\t{len(files)}\t{','.join(files[:3])}")
  for key in unreviewed:
    LOG.warning("UNREVIEWED %s @ %s", key[0], key[1] or "(element)")
  for key in new:
    LOG.warning("NOT IN TABLE %s @ %s", key[0], key[1] or "(element)")
  for key in stale:
    LOG.warning("STALE table entry %s @ %s", key[0], key[1] or "(element)")
  for key in changed:
    LOG.warning(
      "CHANGED %s @ %s: table %s, now %s", key[0], key[1] or "(element)", table[key], proposed[key]
    )
  failed = bool(unreviewed or new or stale or changed)
  if args.check and failed:
    return 1
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
