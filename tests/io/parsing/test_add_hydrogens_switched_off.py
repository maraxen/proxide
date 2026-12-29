"""Track 2 (sprint 244): the Rust hydrogen placement is switched off.

AC-1: every entry point refuses ``add_hydrogens=True`` with the one shared message, and the
refusal comes before any file or stream is read.
AC-2: ``load_rust`` with the default flag adds no hydrogens (checked with ``CoordFormat.Full``).
AC-6: ``create_protein_dataset`` hands each loader the value the plan names.
FR-9: the two hydride loaders keep their default of True and still run.
"""

from __future__ import annotations

import inspect
import io
from pathlib import Path

import pytest

from proxide import CoordFormat, OutputSpec, tools
from proxide import _proxider
from proxide.cli.main import app
from proxide.io.parsing import dispatch
from proxide.io.parsing.backend import load_rust, parse_amber_trajectory, parse_structure
from proxide.io.parsing.dispatch import load_structure as parse_input
from proxide.io.parsing.mdtraj import load_mdtraj
from proxide.io.parsing.pqr import load_pqr
from proxide.io.parsing.registry import ParsingError
from proxide.io.streaming.mdcath import parse_mdcath_to_processed_structure
from proxide.ops import dataset as dataset_module
from typer.testing import CliRunner

DATA = Path(__file__).resolve().parents[2] / "data"
PDB_NO_H = DATA / "2ala.pdb"
PQR = DATA / "1a00.pqr"
XTC = DATA / "trajectories" / "test.dcd"
H5 = DATA / "trajectories" / "test.h5"
MISSING_PDB = "/nonexistent/track2/missing.pdb"
MISSING_PARM7 = "/nonexistent/track2/missing.parm7"
MISSING_XTC = "/nonexistent/track2/missing.xtc"

# The phrases the FR-6 message must carry; the exact wording lives in one Rust constant.
FR6_PHRASES = (
  "placement is wrong in released versions",
  "Modeller.addHydrogens",
  "add_hydrogens=False",
)


def _assert_fr6_message(exc: BaseException) -> None:
  text = " ".join(str(exc).split())
  for phrase in FR6_PHRASES:
    assert phrase in text, f"missing {phrase!r} in refusal: {text!r}"


def _consume(result: object) -> object:
  """Drain a generator so that errors raised during iteration surface."""
  if inspect.isgenerator(result):
    return list(result)
  return result


# --- AC-1: refusals -------------------------------------------------------------------------


def test_rust_parse_structure_refuses_before_reading_the_file() -> None:
  # The file does not exist: a refusal that comes first shows the check precedes any read.
  with pytest.raises(ValueError) as info:
    _proxider.parse_structure(MISSING_PDB, OutputSpec(add_hydrogens=True), "auth")
  _assert_fr6_message(info.value)


def test_rust_parse_amber_trajectory_refuses_before_reading_the_files() -> None:
  with pytest.raises(ValueError) as info:
    _proxider.parse_amber_trajectory(
      MISSING_PARM7, MISSING_XTC, [0], OutputSpec(add_hydrogens=True)
    )
  _assert_fr6_message(info.value)


def test_parse_structure_python_refuses_add_hydrogens() -> None:
  with pytest.raises(ValueError) as info:
    parse_structure(PDB_NO_H, OutputSpec(add_hydrogens=True))
  _assert_fr6_message(info.value)


def test_parse_amber_trajectory_python_refuses_add_hydrogens() -> None:
  with pytest.raises(ValueError) as info:
    parse_amber_trajectory(MISSING_PARM7, MISSING_XTC, spec=OutputSpec(add_hydrogens=True))
  _assert_fr6_message(info.value)


def test_load_rust_path_refuses_before_reading() -> None:
  # Missing path: a refusal raised before the read proves the check comes first.
  with pytest.raises(Exception) as info:
    _consume(load_rust(MISSING_PDB, add_hydrogens=True))
  _assert_fr6_message(info.value)


def test_load_rust_stream_refuses_and_does_not_consume_the_stream() -> None:
  stream = io.StringIO(PDB_NO_H.read_text())
  with pytest.raises(Exception) as info:
    _consume(load_rust(stream, add_hydrogens=True))
  _assert_fr6_message(info.value)
  assert stream.tell() == 0, "the stream was read before the refusal"


def test_load_rust_refusal_reaches_the_user_even_when_wrapped() -> None:
  # load_rust wraps parser errors in ParsingError; the message must survive the wrapping.
  with pytest.raises((ValueError, ParsingError)) as info:
    _consume(load_rust(PDB_NO_H, add_hydrogens=True))
  _assert_fr6_message(info.value)


def test_parse_input_refuses_add_hydrogens() -> None:
  with pytest.raises(Exception) as info:
    _consume(parse_input(str(PDB_NO_H), add_hydrogens=True))
  _assert_fr6_message(info.value)


def test_load_pqr_refuses_add_hydrogens() -> None:
  with pytest.raises(Exception) as info:
    _consume(load_pqr(str(PQR), add_hydrogens=True))
  _assert_fr6_message(info.value)


def test_tools_convert_structure_refuses_add_hydrogens(tmp_path: Path) -> None:
  with pytest.raises(Exception) as info:
    tools.convert(str(PDB_NO_H), str(tmp_path / "out.pdb"), add_hydrogens=True)
  _assert_fr6_message(info.value)


def test_tools_convert_trajectory_refuses_add_hydrogens_before_streaming(tmp_path: Path) -> None:
  out = tmp_path / "out.dcd"
  with pytest.raises(Exception) as info:
    tools.convert(str(XTC), str(out), add_hydrogens=True)
  _assert_fr6_message(info.value)
  assert not out.exists(), "the trajectory was written before the refusal"


def test_cli_convert_refuses_add_hydrogens(tmp_path: Path) -> None:
  result = CliRunner().invoke(
    app,
    ["convert", str(PDB_NO_H), str(tmp_path / "out.pdb"), "--add-hydrogens"],
  )
  assert result.exit_code != 0
  text = " ".join(result.output.split())
  for phrase in FR6_PHRASES:
    assert phrase in text, f"missing {phrase!r} in CLI output: {text!r}"


def test_default_output_spec_does_not_refuse() -> None:
  # OutputSpec() must stay valid: the refusal fires only on an explicit True.
  assert OutputSpec().add_hydrogens is False


# --- FR-9: the hydride loaders keep their default of True and still run ---------------------


def test_load_mdtraj_default_still_passes_add_hydrogens_true(monkeypatch: pytest.MonkeyPatch) -> None:
  from proxide.io.parsing import mdtraj as mdtraj_module

  assert inspect.signature(load_mdtraj).parameters["add_hydrogens"].default is True
  assert inspect.signature(parse_mdcath_to_processed_structure).parameters[
    "add_hydrogens"
  ].default is True

  received: list[object] = []
  original = mdtraj_module.parse_mdtraj_to_processed_structure

  def spy(source, chain_id, **kwargs):  # noqa: ANN001, ANN003, ANN202
    received.append(kwargs.get("add_hydrogens"))
    return original(source, chain_id, **kwargs)

  monkeypatch.setattr(mdtraj_module, "parse_mdtraj_to_processed_structure", spy)
  result = _consume(load_mdtraj(str(H5), None))
  assert result is not None
  assert received == [True], "load_mdtraj with the default must keep add_hydrogens=True"


# --- AC-2: load_rust with the default flag adds no hydrogens -------------------------------


def _heavy_atom_count(path: Path) -> int:
  return sum(
    1
    for line in path.read_text().splitlines()
    if line.startswith(("ATOM", "HETATM")) and line[76:78].strip() != "H"
  )


def test_load_rust_default_returns_input_atoms_only() -> None:
  # The fixture has no hydrogens; Full format lists every atom slot, so added hydrogens show.
  assert not any(
    line[76:78].strip() == "H" or line[12:16].strip().startswith("H")
    for line in PDB_NO_H.read_text().splitlines()
    if line.startswith(("ATOM", "HETATM"))
  )
  protein = _consume(load_rust(PDB_NO_H, coord_format=CoordFormat.Full))
  protein = protein[0] if isinstance(protein, list) else protein
  present = int(protein.atom_mask.sum())
  assert present == _heavy_atom_count(PDB_NO_H)


def test_load_rust_default_is_add_hydrogens_false() -> None:
  assert inspect.signature(load_rust).parameters["add_hydrogens"].default is False


# --- AC-6: create_protein_dataset hands each loader the plan's value -----------------------


@pytest.fixture
def recorded_loaders(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str, object]]:
  """Replace the parser lookup and record (format, source, add_hydrogens) per call.

  Each recorded call yields one real Protein, so the dataset gets valid frames.
  """
  from proxide.ops.dataset import ProteinDataSource  # noqa: F401 - imports the dataset module

  real_protein = _consume(load_rust(PDB_NO_H))
  real_protein = real_protein[0] if isinstance(real_protein, list) else real_protein
  records: list[tuple[str, str, object]] = []
  real_get_parser = dispatch.get_parser

  def fake_get_parser(file_format: str):  # noqa: ANN202
    def recorder(file_path, chain_id=None, return_type="Protein", **kwargs):  # noqa: ANN001, ANN202, ARG001
      records.append((file_format, str(file_path), kwargs.get("add_hydrogens", "<absent>")))
      return iter([real_protein])

    return recorder

  # Ensure the real registry is loaded before patching the lookup.
  real_get_parser("pdb")
  monkeypatch.setattr(dispatch, "get_parser", fake_get_parser)
  return records


def _by_source(records: list[tuple[str, str, object]]) -> dict[str, object]:
  return {source: value for _fmt, source, value in records}


@pytest.mark.parametrize(
  ("use_electrostatics", "use_vdw", "expected_trajectory"),
  [(False, False, False), (True, False, True), (False, True, True), (True, True, True)],
)
def test_dataset_flags_reach_loaders_as_planned(
  recorded_loaders: list,
  use_electrostatics: bool,
  use_vdw: bool,
  expected_trajectory: bool,
) -> None:
  dataset_module.create_protein_dataset(
    [str(PDB_NO_H), str(PQR), str(H5)],
    batch_size=1,
    use_electrostatics=use_electrostatics,
    use_vdw=use_vdw,
  )
  by_source = _by_source(recorded_loaders)
  # Rust structure parser: False unless the user passed a value.
  assert by_source[str(PDB_NO_H)] is False
  # PQR is not a trajectory: it gets False too, since load_pqr now raises on True.
  assert by_source[str(PQR)] is False
  # Trajectory loader keeps the value it gets today.
  assert by_source[str(H5)] is expected_trajectory


def test_dataset_explicit_true_reaches_every_loader(recorded_loaders: list) -> None:
  dataset_module.create_protein_dataset(
    [str(PDB_NO_H), str(H5)],
    batch_size=1,
    parse_kwargs={"add_hydrogens": True},
  )
  by_source = _by_source(recorded_loaders)
  assert by_source[str(PDB_NO_H)] is True
  assert by_source[str(H5)] is True


def test_dataset_explicit_false_reaches_every_loader(recorded_loaders: list) -> None:
  dataset_module.create_protein_dataset(
    [str(PDB_NO_H), str(H5)],
    batch_size=1,
    parse_kwargs={"add_hydrogens": False},
    use_electrostatics=True,
  )
  by_source = _by_source(recorded_loaders)
  assert by_source[str(PDB_NO_H)] is False
  assert by_source[str(H5)] is False


def test_dataset_does_not_mutate_the_callers_parse_kwargs(recorded_loaders: list) -> None:
  parse_kwargs: dict[str, object] = {"infer_bonds": True}  # non-empty: `{} or {}` hides a mutation
  dataset_module.create_protein_dataset(
    [str(PDB_NO_H)],
    batch_size=1,
    parse_kwargs=parse_kwargs,
    use_electrostatics=True,
  )
  assert parse_kwargs == {"infer_bonds": True}


def test_dataset_explicit_true_on_pdb_raises_the_fr6_message() -> None:
  # Unmocked: the user's explicit True reaches the Rust parser and raises.
  with pytest.raises(Exception) as info:
    dataset_module.create_protein_dataset(
      [str(PDB_NO_H)],
      batch_size=1,
      parse_kwargs={"add_hydrogens": True},
    )
  _assert_fr6_message(info.value)
