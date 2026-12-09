"""Track C2 scaffold: build sealed reference dumps for ``gaff2_typing``.

Gated on ``bathos #7113`` (``StringArray`` support in ``sealed_dump.v1``) and
owner-staged ``antechamber`` / ``geostd`` corpora.

Design constraints (FR-5, FR-9):
- Decodes ``.mol2`` files independently of
  ``proxide.io.parsing.molecule.Molecule.from_mol2`` so the parity reference
  path shares no parser code with ``proxide``'s own mol2 reader.
- Never fetches or stubs ``ATOMTYPE_GFF2.DEF``.
- Isolates ``gaff2-antechamber-independent`` (SMILES-to-SDF) from
  ``gaff2-geostd`` (AmberTools ``.mol2``) with disjoint ``corpus_sha256`` sets.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_ELEMENT_SYMBOLS = frozenset(
  {
    "H",
    "He",
    "Li",
    "Be",
    "B",
    "C",
    "N",
    "O",
    "F",
    "Ne",
    "Na",
    "Mg",
    "Al",
    "Si",
    "P",
    "S",
    "Cl",
    "Ar",
    "K",
    "Ca",
    "Sc",
    "Ti",
    "V",
    "Cr",
    "Mn",
    "Fe",
    "Co",
    "Ni",
    "Cu",
    "Zn",
    "Ga",
    "Ge",
    "As",
    "Se",
    "Br",
    "Kr",
    "Rb",
    "Sr",
    "Y",
    "Zr",
    "Nb",
    "Mo",
    "Tc",
    "Ru",
    "Rh",
    "Pd",
    "Ag",
    "Cd",
    "In",
    "Sn",
    "Sb",
    "Te",
    "I",
    "Xe",
    "Cs",
    "Ba",
    "Pt",
    "Au",
    "Hg",
    "Tl",
    "Pb",
    "Bi",
  }
)

# Common GAFF2 / SYBYL two-letter tokens whose first letter is also an element,
# or vice versa, mapped deterministically to IUPAC element symbols.
_GAFF_PREFIX_TO_ELEMENT: tuple[tuple[str, str], ...] = (
  ("cl", "Cl"),
  ("br", "Br"),
  ("si", "Si"),
  ("fe", "Fe"),
  ("zn", "Zn"),
  ("mg", "Mg"),
  ("ca", "Ca"),
  ("cu", "Cu"),
  ("mn", "Mn"),
  ("se", "Se"),
  ("as", "As"),
  ("du", "C"),
  ("c", "C"),
  ("n", "N"),
  ("o", "O"),
  ("s", "S"),
  ("p", "P"),
  ("f", "F"),
  ("i", "I"),
  ("h", "H"),
  ("b", "B"),
)


@dataclass(frozen=True)
class Mol2Record:
  """Independent Tripos MOL2 decode used solely for Track C2 reference dumps."""

  name: str
  elements: tuple[str, ...]
  gaff_types: tuple[str, ...]
  bonds: tuple[tuple[int, int, str], ...]
  coords: tuple[tuple[float, float, float], ...]


def _infer_element(atom_type_token: str, atom_name: str) -> str:
  raw_type = atom_type_token.strip()
  sybyl_base = raw_type.split(".", 1)[0].strip()
  if sybyl_base.capitalize() in _ELEMENT_SYMBOLS and "." in raw_type:
    return sybyl_base.capitalize()
  if raw_type in {"Na", "Na+"} or raw_type.startswith(("Na.", "Na+")):
    return "Na"

  low_type = raw_type.lower()
  # Exact GAFF2 calcium/strontium/etc. vs 'ca' (aromatic carbon) disambiguation:
  # in GAFF2 mol2 files 'ca' is aromatic carbon, whereas 'Cl'/'Br' are halogens.
  if low_type == "ca":
    name_alpha = "".join(ch for ch in atom_name if ch.isalpha())
    if name_alpha.upper().startswith("CA") and len(name_alpha) >= 2 and atom_name[:2] == "Ca":
      return "Ca"
    return "C"
  for prefix, element in _GAFF_PREFIX_TO_ELEMENT:
    if low_type.startswith(prefix):
      return element

  letters = "".join(ch for ch in atom_name if ch.isalpha())
  if len(letters) >= 2 and letters[:2].capitalize() in _ELEMENT_SYMBOLS:
    return letters[:2].capitalize()
  if letters and letters[0].upper() in _ELEMENT_SYMBOLS:
    return letters[0].upper()
  raise ValueError(f"Cannot infer element from atom_type={atom_type_token!r}, name={atom_name!r}")


def parse_mol2_independent(path: Path) -> Mol2Record:
  """Decode a single-molecule Tripos ``.mol2`` file without importing ``proxide.io.parsing``."""
  section: str | None = None
  molecule_sections = 0
  mol_line_idx = 0
  name = path.stem
  elements: list[str] = []
  gaff_types: list[str] = []
  coords: list[tuple[float, float, float]] = []
  bonds: list[tuple[int, int, str]] = []

  for raw_line in path.read_text(encoding="utf-8", errors="replace").splitlines():
    line = raw_line.strip()
    if line.startswith("@<TRIPOS>"):
      section = line[len("@<TRIPOS>") :]
      if section == "MOLECULE":
        molecule_sections += 1
        if molecule_sections > 1:
          raise ValueError(f"{path}: multi-MOLECULE .mol2 files are not supported")
      continue
    if section == "MOLECULE":
      if line.startswith("#"):
        continue
      if mol_line_idx == 0 and line:
        name = line
      mol_line_idx += 1
      continue
    if not line or line.startswith("#"):
      continue
    if section == "ATOM":
      parts = line.split()
      if len(parts) < 6:
        raise ValueError(f"{path}: malformed ATOM line {raw_line!r}")
      atom_name = parts[1]
      x, y, z = float(parts[2]), float(parts[3]), float(parts[4])
      atom_type = parts[5]
      elements.append(_infer_element(atom_type, atom_name))
      gaff_types.append(atom_type)
      coords.append((x, y, z))
    elif section == "BOND":
      parts = line.split()
      if len(parts) < 4:
        raise ValueError(f"{path}: malformed BOND line {raw_line!r}")
      bonds.append((int(parts[1]) - 1, int(parts[2]) - 1, parts[3].lower()))

  if not elements:
    raise ValueError(f"{path}: no ATOM records decoded")
  if len(gaff_types) != len(elements):
    raise ValueError(
      f"{path}: gaff_types length {len(gaff_types)} != elements length {len(elements)}"
    )
  n_atoms = len(elements)
  for a1, a2, _btype in bonds:
    if not (0 <= a1 < n_atoms) or not (0 <= a2 < n_atoms) or a1 == a2:
      raise ValueError(
        f"{path}: bond ({a1 + 1}, {a2 + 1}) out of bounds or self-loop for {n_atoms} atoms"
      )
  return Mol2Record(
    name=name,
    elements=tuple(elements),
    gaff_types=tuple(gaff_types),
    bonds=tuple(bonds),
    coords=tuple(coords),
  )


def mol2_record_to_rdkit(record: Mol2Record) -> Any:
  """Build and sanitize an RDKit ``Mol`` from an independently parsed ``Mol2Record``.

  Tripos ``.mol2`` records decoded without formal charges can raise RDKit
  ``AtomValenceException`` on charged nitrogens/oxygens (e.g. quaternary
  amines); ``build_geostd_cases`` captures those rejections per ``FR-5``.
  """
  from rdkit import Chem

  rw = Chem.RWMol()
  for idx, elem in enumerate(record.elements):
    atom = Chem.Atom(elem)
    atom.SetAtomMapNum(idx + 1)
    atom.SetNoImplicit(True)
    rw.AddAtom(atom)

  order_map = {
    "1": Chem.BondType.SINGLE,
    "2": Chem.BondType.DOUBLE,
    "3": Chem.BondType.TRIPLE,
    "am": Chem.BondType.SINGLE,
  }
  aromatic_atoms: set[int] = set()
  for a1, a2, btype in record.bonds:
    if btype == "ar":
      rw.AddBond(a1, a2, Chem.BondType.AROMATIC)
      aromatic_atoms.add(a1)
      aromatic_atoms.add(a2)
    else:
      rw.AddBond(a1, a2, order_map.get(btype, Chem.BondType.SINGLE))

  for idx in aromatic_atoms:
    rw.GetAtomWithIdx(idx).SetIsAromatic(True)

  mol = rw.GetMol()
  conf = Chem.Conformer(len(record.elements))
  for idx, (x, y, z) in enumerate(record.coords):
    conf.SetAtomPosition(idx, (x, y, z))
  mol.AddConformer(conf, assignId=True)
  Chem.SanitizeMol(mol)
  return mol


def check_string_array_sealed_dump_support() -> tuple[bool, str]:
  """Verify whether installed ``bathos`` supports ``StringArray`` in ``sealed_dump.v1``."""
  from bathos.parity.npy_stdlib import StringArray
  from bathos.parity.sealed_dump_writer import _coerce_case_arrays

  try:
    _coerce_case_arrays({"atom_types": StringArray((1,), ("c3",))}, context_label="gate_check")
  except Exception as exc:  # noqa: BLE001 -- explicit gate probe for bathos #7113
    return False, f"{type(exc).__name__}: {exc}"
  return True, "ok"


def build_geostd_cases(
  mol2_paths: Sequence[Path],
) -> tuple[dict[str, dict[str, Any]], list[dict[str, str]]]:
  """Decode *mol2_paths* independently and split accepted vs rejected cases."""
  from bathos.parity.npy_stdlib import StringArray

  cases: dict[str, dict[str, Any]] = {}
  rejected: list[dict[str, str]] = []
  for path in sorted(mol2_paths):
    raw_bytes = path.read_bytes()
    input_sha = hashlib.sha256(raw_bytes).hexdigest()
    try:
      record = parse_mol2_independent(path)
      _mol = mol2_record_to_rdkit(record)
    except Exception as exc:  # noqa: BLE001 -- record malformed corpus entries per FR-5
      rejected.append(
        {
          "path": str(path),
          "input_sha256": input_sha,
          "error": f"{type(exc).__name__}: {exc}",
        }
      )
      continue
    cases[input_sha] = {
      "atom_types": StringArray((len(record.gaff_types),), record.gaff_types),
    }
  return cases, rejected


def main(argv: Sequence[str] | None = None) -> int:
  parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  parser.add_argument("--geostd-dir", type=Path, required=True)
  parser.add_argument("--parity-store", type=Path, required=True)
  parser.add_argument(
    "--upstream-repo", type=str, default="https://github.com/phenix-project/geostd"
  )
  parser.add_argument("--upstream-commit", type=str, required=True)
  parser.add_argument("--out-manifest", type=Path, default=None)
  args = parser.parse_args(argv)

  supported, detail = check_string_array_sealed_dump_support()
  if not supported:
    print(
      "BLOCKED (bathos #7113): sealed_dump_writer does not support StringArray yet "
      f"({detail}). Refusing to write Track C2 sealed dump on bathos 0.20.0.",
      file=sys.stderr,
    )
    return 2

  mol2_paths = sorted(
    p for p in args.geostd_dir.rglob("*.mol2") if not p.name.endswith(".min.mol2")
  )
  if not mol2_paths:
    print(f"No .mol2 inputs found under {args.geostd_dir}", file=sys.stderr)
    return 1

  cases, rejected = build_geostd_cases(mol2_paths)
  if not cases:
    print(f"All {len(rejected)} .mol2 inputs failed independent sanitization.", file=sys.stderr)
    return 1

  from bathos.parity.sealed_dump_writer import write_sealed_dump

  res = write_sealed_dump(
    store=args.parity_store,
    upstream_repo=args.upstream_repo,
    upstream_commit=args.upstream_commit,
    producer_script=Path(__file__),
    cases=cases,
    input_quantization="single_arm",
    frameworks=("none",),
  )
  summary = {
    "dump_sha256": res.dump_sha256,
    "accepted_count": len(cases),
    "rejected_count": len(rejected),
    "rejected": rejected,
  }
  if args.out_manifest is not None:
    args.out_manifest.write_text(json.dumps(summary, indent=2), encoding="utf-8")
  print(json.dumps(summary, indent=2))
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
