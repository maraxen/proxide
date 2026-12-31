"""Residue file rank: the position of each residue in the file, kept through every step (FR-13, FR-14, AC-6).

Every expected rank in this file is written by hand from the file text. Ranks count all residues
of the first selected model in the order of their first atoms in the file; waters, ligands and
ions count. The returned order is the sorted order and does not change.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from proxide import CoordFormat, OutputSpec, parse_structure
from proxide._proxider import _format_cache_stats
from proxide.io.parsing.backend import _filter_protein_by_chains
from proxide.ops.transforms import concatenate_proteins_for_inter_mode, pad_and_collate_proteins, truncate_protein

FF14SB = Path(__file__).resolve().parents[2] / "src" / "proxide" / "assets" / "protein.ff14SB.xml"

# Residue keys (residue number, insertion code) of the five-residue fixture, in file order.
FILE_ORDER_111_112B_112A_112_113 = [(111, ""), (112, "B"), (112, "A"), (112, ""), (113, "")]
# The expected rank of each residue, written by hand from its file position (0 = first in file).
RANK_111_112B_112A_112_113 = {(111, ""): 0, (112, "B"): 1, (112, "A"): 2, (112, ""): 3, (113, ""): 4}


def _atom(serial: int, name: str, resname: str, chain: str, resseq: int, icode: str, xyz, element: str, hetatm=False) -> str:
  record = "HETATM" if hetatm else "ATOM  "
  x, y, z = xyz
  return (
    f"{record}{serial:5d} {' ' + name:<4s} {resname:>3s} {chain}{resseq:4d}{icode}   "
    f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {element:>2s}\n"
  )


def _ala(serial: int, chain: str, resseq: int, icode: str = " ", origin: float = 0.0) -> str:
  """N, CA, C, O of one alanine, in that order. Coordinates are distinct per residue."""
  base = origin + 10.0 * resseq
  atoms = [("N", base), ("CA", base + 1.5), ("C", base + 2.5), ("O", base + 3.5)]
  return "".join(
    _atom(serial + k, name, "ALA", chain, resseq, icode, (x, 0.0, 0.0), name[0]) for k, (name, x) in enumerate(atoms)
  )


def _water(serial: int, chain: str, resseq: int) -> str:
  return _atom(serial, "O", "HOH", chain, resseq, " ", (50.0, 50.0, 50.0), "O", hetatm=True)


def _pdb_residues(path: Path, residues: list[tuple[int, str]], chain: str = "A", serial0: int = 1) -> Path:
  lines = []
  serial = serial0
  for resseq, icode in residues:
    lines.append(_ala(serial, chain, resseq, icode or " ", origin=float(serial)))
    serial += 4
  lines.append("END\n")
  path.write_text("".join(lines))
  return path


def _rank_by_key(protein) -> dict:
  """Map (residue number, insertion code) to file rank, for every returned residue."""
  ranks = np.asarray(protein.residue_file_rank)
  codes = [str(c).strip() for c in protein.insertion_codes]
  numbers = [int(n) for n in np.asarray(protein.residue_index)]
  return {(n, c): int(r) for n, c, r in zip(numbers, codes, ranks, strict=True)}


OUTPUTS = [CoordFormat.Atom37, CoordFormat.Full]


@pytest.fixture
def five_residues_pdb(tmp_path: Path) -> Path:
  return _pdb_residues(tmp_path / "five.pdb", FILE_ORDER_111_112B_112A_112_113)


def _cif_text(rows: list[tuple[str, int, str, int, str, str]]) -> str:
  """rows: (chain, resseq, icode, serial, atom name, model). ALA throughout, element from name."""
  header = """data_RANK
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_seq_id
_atom_site.auth_asym_id
_atom_site.auth_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.pdbx_PDB_model_num
"""
  body = []
  for chain, resseq, icode, serial, name, model in rows:
    icode_field = "?" if icode == "" else icode
    x = 10.0 * resseq + serial * 0.01
    body.append(
      f"ATOM {serial} {name[0]} {name} ALA {chain} {resseq} {chain} {resseq} {icode_field} {x:.3f} 0.000 0.000 {model}\n"
    )
  return header + "".join(body)


def _cif_residues(path: Path, residues: list[tuple[int, str]]) -> Path:
  rows = []
  serial = 1
  for resseq, icode in residues:
    for name in ("N", "CA", "C", "O"):
      rows.append(("A", resseq, icode, serial, name, 1))
      serial += 1
  path.write_text(_cif_text(rows))
  return path


# --- AC-6 case 1: file order 111, 112B, 112A, 112, 113, PDB and mmCIF, Atom37 and Full. ---


@pytest.mark.parametrize("coord_format", OUTPUTS)
def test_pdb_insertion_codes_keep_file_rank(five_residues_pdb: Path, coord_format) -> None:
  protein = parse_structure(str(five_residues_pdb), OutputSpec(coord_format=coord_format))
  # Returned sorted as today: 112 before 112A before 112B.
  assert list(np.asarray(protein.residue_index)) == [111, 112, 112, 112, 113]
  assert list(np.asarray(protein.residue_file_rank)) == [0, 3, 2, 1, 4]
  if coord_format == CoordFormat.Atom37:
    assert [str(c).strip() for c in protein.insertion_codes] == ["", "", "A", "B", ""]
    assert _rank_by_key(protein) == RANK_111_112B_112A_112_113


@pytest.mark.parametrize("coord_format", OUTPUTS)
def test_mmcif_insertion_codes_keep_file_rank(tmp_path: Path, coord_format) -> None:
  path = _cif_residues(tmp_path / "five.cif", FILE_ORDER_111_112B_112A_112_113)
  protein = parse_structure(str(path), OutputSpec(coord_format=coord_format))
  assert list(np.asarray(protein.residue_index)) == [111, 112, 112, 112, 113]
  assert list(np.asarray(protein.residue_file_rank)) == [0, 3, 2, 1, 4]
  if coord_format == CoordFormat.Atom37:
    assert _rank_by_key(protein) == RANK_111_112B_112A_112_113


# --- AC-6 case 2: a water before the first residue counts. ---


@pytest.mark.parametrize("coord_format", OUTPUTS)
def test_water_before_first_residue_takes_rank_zero(tmp_path: Path, coord_format) -> None:
  path = tmp_path / "water_first.pdb"
  path.write_text(_water(1, "A", 100) + _ala(2, "A", 1, origin=10.0) + _ala(6, "A", 2, origin=20.0) + "END\n")
  protein = parse_structure(str(path), OutputSpec(coord_format=coord_format))
  assert list(np.asarray(protein.residue_index)) == [1, 2]
  assert list(np.asarray(protein.residue_file_rank)) == [1, 2]


# --- AC-6 case 3: chain B written before chain A, then A selected. ---


@pytest.mark.parametrize("coord_format", OUTPUTS)
def test_chain_b_before_a_then_chain_a_selected(tmp_path: Path, coord_format) -> None:
  path = tmp_path / "chain_b_first.pdb"
  path.write_text(
    _ala(1, "B", 5, origin=0.0) + _ala(5, "B", 6, origin=10.0) + _ala(9, "A", 1, origin=20.0) + _ala(13, "A", 2, origin=30.0) + "END\n"
  )
  full = parse_structure(str(path), OutputSpec(coord_format=coord_format))
  assert list(np.asarray(full.residue_file_rank)) == [2, 3, 0, 1]
  chain_a = _filter_protein_by_chains(full, "A")
  assert list(np.asarray(chain_a.residue_index)) == [1, 2]
  assert list(np.asarray(chain_a.residue_file_rank)) == [2, 3]


# --- AC-6 case 4: remove_solvent=True keeps the gaps; the water had rank 1. ---


@pytest.mark.parametrize("remove_solvent", [False, True])
def test_remove_solvent_keeps_ranks_with_gaps(tmp_path: Path, remove_solvent: bool) -> None:
  path = tmp_path / "solvent_between.pdb"
  path.write_text(_ala(1, "A", 1, origin=0.0) + _water(5, "A", 100) + _ala(6, "A", 2, origin=20.0) + "END\n")
  protein = parse_structure(str(path), OutputSpec(coord_format=CoordFormat.Atom37, remove_solvent=remove_solvent))
  assert list(np.asarray(protein.residue_index)) == [1, 2]
  assert list(np.asarray(protein.residue_file_rank)) == [0, 2]


# --- AC-6 case 5: a file that already has hydrogens, with a force field. ---


def _ala_with_h(serial: int, resseq: int, origin: float) -> str:
  atoms = [("N", "N"), ("H", "H"), ("CA", "C"), ("HA", "H"), ("CB", "C"), ("HB1", "H"), ("HB2", "H"), ("HB3", "H"), ("C", "C"), ("O", "O")]
  return "".join(
    _atom(serial + k, name, "ALA", "A", resseq, " ", (origin + 0.1 * k, 1.0 * k, 0.5 * (k % 3)), el)
    for k, (name, el) in enumerate(atoms)
  )


@pytest.mark.parametrize("coord_format", OUTPUTS)
def test_hydrogens_in_file_with_force_field_keep_file_rank(tmp_path: Path, coord_format) -> None:
  # Residue 2 is written first, then residue 1. Hydrogens are in the file.
  path = tmp_path / "dipeptide_h_reversed.pdb"
  path.write_text(_ala_with_h(1, 2, 0.0) + _ala_with_h(11, 1, 20.0) + "END\n")
  spec = OutputSpec(coord_format=coord_format, parameterize_md=True, force_field=str(FF14SB))
  protein = parse_structure(str(path), spec)
  assert list(np.asarray(protein.residue_index)) == [1, 2]
  assert list(np.asarray(protein.residue_file_rank)) == [1, 0]
  assert np.asarray(protein.charges).shape[0] > 0


# --- Models: the rank comes from the first selected model; stacking keeps one rank per residue. ---


def _two_models(path: Path) -> Path:
  model1 = [(111, ""), (112, "B"), (112, "A"), (112, ""), (113, "")]
  model2 = [(113, ""), (112, "B"), (112, "A"), (112, ""), (111, "")]
  text = "".join(
    [f"MODEL        1\n"]
    + [_ala(1 + 4 * i, "A", n, (c or " "), origin=float(i)) for i, (n, c) in enumerate(model1)]
    + ["ENDMDL\n", "MODEL        2\n"]
    + [_ala(1 + 4 * i, "A", n, (c or " "), origin=float(i) + 0.5) for i, (n, c) in enumerate(model2)]
    + ["ENDMDL\n", "END\n"]
  )
  path.write_text(text)
  return path


def test_stacked_models_keep_one_rank_per_residue(tmp_path: Path) -> None:
  path = _two_models(tmp_path / "two_models.pdb")
  stacked = parse_structure(str(path), OutputSpec(coord_format=CoordFormat.Atom37))
  assert np.shape(stacked.coordinates)[0] == 2
  assert list(np.asarray(stacked.residue_file_rank)) == [0, 3, 2, 1, 4]


def test_rank_comes_from_first_selected_model(tmp_path: Path) -> None:
  path = _two_models(tmp_path / "two_models_select.pdb")
  second = parse_structure(str(path), OutputSpec(coord_format=CoordFormat.Atom37, models=[2]))
  assert list(np.asarray(second.residue_index)) == [111, 112, 112, 112, 113]
  # Model 2 is written 113, 112B, 112A, 112, 111.
  assert list(np.asarray(second.residue_file_rank)) == [4, 3, 2, 1, 0]


# --- Crop and pad: ranks follow their residues, padding uses -1 only in padded slots. ---


def test_crop_keeps_ranks_of_the_kept_residues(five_residues_pdb: Path) -> None:
  protein = parse_structure(str(five_residues_pdb), OutputSpec(coord_format=CoordFormat.Atom37))
  cropped = truncate_protein(protein, max_length=3, strategy="center_crop")
  # Start (5 - 3) // 2 = 1: the kept residues are 112, 112A, 112B, with ranks 3, 2, 1.
  assert list(np.asarray(cropped.residue_index)) == [112, 112, 112]
  assert list(np.asarray(cropped.residue_file_rank)) == [3, 2, 1]


def test_full_crop_keeps_ranks_of_the_residues_it_keeps(five_residues_pdb: Path) -> None:
  # Full is cropped by atom: 5 residues x 4 atoms = 20 atoms; the window of 8 starts at (20 - 8) // 2 = 6
  # and holds atoms 6 to 13, which belong to residues 1, 2 and 3 (112, 112A, 112B) with ranks 3, 2, 1.
  full = parse_structure(str(five_residues_pdb), OutputSpec(coord_format=CoordFormat.Full))
  cropped = truncate_protein(full, max_length=8, strategy="center_crop")
  assert list(np.asarray(cropped.residue_index)) == [112, 112, 112]
  assert list(np.asarray(cropped.residue_file_rank)) == [3, 2, 1]


def test_pad_uses_minus_one_only_in_padded_slots(tmp_path: Path, five_residues_pdb: Path) -> None:
  short = _pdb_residues(tmp_path / "two.pdb", [(1, ""), (2, "")])
  long_protein = parse_structure(str(five_residues_pdb), OutputSpec(coord_format=CoordFormat.Atom37))
  short_protein = parse_structure(str(short), OutputSpec(coord_format=CoordFormat.Atom37))
  batch = pad_and_collate_proteins([long_protein, short_protein])
  assert list(np.asarray(batch.residue_file_rank[0])) == [0, 3, 2, 1, 4]
  assert list(np.asarray(batch.residue_file_rank[1])) == [0, 1, -1, -1, -1]
  mask = np.asarray(batch.mask[1])
  assert list(mask) == [1, 1, 0, 0, 0]


# --- Join: residues from different sources have no common file order, so the rank is None. ---


def test_join_of_proteins_sets_rank_none(tmp_path: Path, five_residues_pdb: Path) -> None:
  short = _pdb_residues(tmp_path / "two_join.pdb", [(1, ""), (2, "")])
  a = parse_structure(str(five_residues_pdb), OutputSpec(coord_format=CoordFormat.Atom37))
  b = parse_structure(str(short), OutputSpec(coord_format=CoordFormat.Atom37))
  joined = concatenate_proteins_for_inter_mode([a, b])
  assert joined.residue_file_rank is None


# --- A source with no file order gives None for the whole field. ---


def test_raw_without_file_order_has_no_rank() -> None:
  # Covered in Rust (residues.rs, file_order=false); here the Python field must be None
  # when the dict carries no rank, which is what every non-file producer returns.
  from proxide.core.containers import Protein

  protein = Protein.from_rust_dict(
    {
      "coordinates": np.zeros((1, 37, 3), dtype=np.float32),
      "atom_mask": np.zeros((1, 37), dtype=np.float32),
      "aatype": np.zeros((1,), dtype=np.int32),
      "residue_index": np.array([1], dtype=np.int32),
      "chain_index": np.zeros((1,), dtype=np.int32),
      "insertion_codes": [" "],
    },
    use_jax=False,
  )
  assert protein.residue_file_rank is None


# --- Cache: a second parse with caching on returns the same ranks from the cache. ---


def test_cached_parse_returns_same_ranks(tmp_path: Path, five_residues_pdb: Path) -> None:
  spec = OutputSpec(coord_format=CoordFormat.Atom37, enable_caching=True)
  first = parse_structure(str(five_residues_pdb), spec)
  hits0, _, _ = _format_cache_stats()
  second = parse_structure(str(five_residues_pdb), spec)
  hits1, _, _ = _format_cache_stats()
  assert hits1 - hits0 == 1, "the second parse must be a cache hit for this test to mean anything"
  assert list(np.asarray(first.residue_file_rank)) == [0, 3, 2, 1, 4]
  assert list(np.asarray(second.residue_file_rank)) == [0, 3, 2, 1, 4]
