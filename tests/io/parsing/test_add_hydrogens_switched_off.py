"""The Rust hydrogen placement is switched off.

Every entry point refuses ``add_hydrogens=True`` with one shared message, and the refusal comes
before any file or stream is read. ``load_rust`` with the default flag adds no hydrogens. The
dataset hands each loader the value it should get. The two MDTraj-based loaders keep their
default of True.
"""

from __future__ import annotations

import inspect
import io
import subprocess
import sys
from pathlib import Path

import pytest

from proxide import CoordFormat, OutputSpec, tools
from proxide import _proxider
from proxide.cli.main import app
from proxide.io.parsing import backend as _backend_module  # registers the pdb/cif/rust formats
from proxide.io.parsing import dispatch
from proxide.io.parsing import mdtraj as _mdtraj_module
from proxide.io.parsing import pqr as _pqr_module  # registers the pqr format
from proxide.io.parsing.backend import load_rust, parse_amber_trajectory, parse_structure
from proxide.io.parsing.dispatch import load_structure as parse_input
from proxide.io.parsing.mdtraj import load_mdtraj
from proxide.io.parsing.pqr import load_pqr
from proxide.io.parsing.registry import ParsingError, get_parser, list_supported_formats
from proxide.io.streaming.mdcath import parse_mdcath_to_processed_structure
from proxide.ops import dataset as dataset_module
from proxide.ops import processing as processing_module
from proxide.io.parsing._add_hydrogens import loader_refuses_add_hydrogens
from proxide.io.parsing.registry import _PARSER_REGISTRY, FormatNotSupportedError
from proxide.ops.processing import add_hydrogens_for_source, reaches_refusing_loader
from typer.testing import CliRunner

DATA = Path(__file__).resolve().parents[2] / "data"
PDB_NO_H = DATA / "2ala.pdb"
PQR = DATA / "1a00.pqr"
XTC = DATA / "trajectories" / "test.dcd"
H5 = DATA / "trajectories" / "test.h5"
MISSING_PDB = "/nonexistent/track2/missing.pdb"
MISSING_PARM7 = "/nonexistent/track2/missing.parm7"
MISSING_XTC = "/nonexistent/track2/missing.xtc"

# The phrases the refusal must carry; the exact wording lives in one Rust constant.
FR6_PHRASES = (
  "placement is wrong and switched off",
  "Modeller.addHydrogens",
  "add_hydrogens=False",
)


def _assert_refusal(exc: BaseException) -> None:
  text = " ".join(str(exc).split())
  for phrase in FR6_PHRASES:
    assert phrase in text, f"missing {phrase!r} in refusal: {text!r}"
  assert "0.3.1" not in text


def _consume(result: object) -> object:
  """Drain a generator so that errors raised during iteration surface."""
  if inspect.isgenerator(result):
    return list(result)
  return result


# --- refusals -------------------------------------------------------------------------


def test_rust_parse_structure_refuses_before_reading_the_file() -> None:
  # The file does not exist: a refusal that comes first shows the check precedes any read.
  with pytest.raises(ValueError) as info:
    _proxider.parse_structure(MISSING_PDB, OutputSpec(add_hydrogens=True), "auth")
  _assert_refusal(info.value)


def test_rust_parse_amber_trajectory_refuses_before_reading_the_files() -> None:
  with pytest.raises(ValueError) as info:
    _proxider.parse_amber_trajectory(
      MISSING_PARM7, MISSING_XTC, [0], OutputSpec(add_hydrogens=True)
    )
  _assert_refusal(info.value)


def test_parse_structure_python_refuses_add_hydrogens() -> None:
  with pytest.raises(ValueError) as info:
    parse_structure(PDB_NO_H, OutputSpec(add_hydrogens=True))
  _assert_refusal(info.value)


def test_parse_amber_trajectory_python_refuses_add_hydrogens() -> None:
  with pytest.raises(ValueError) as info:
    parse_amber_trajectory(MISSING_PARM7, MISSING_XTC, spec=OutputSpec(add_hydrogens=True))
  _assert_refusal(info.value)


def test_load_rust_path_refuses_before_reading() -> None:
  # Missing path: a refusal raised before the read proves the check comes first.
  with pytest.raises(Exception) as info:
    _consume(load_rust(MISSING_PDB, add_hydrogens=True))
  _assert_refusal(info.value)


def test_load_rust_stream_refuses_and_does_not_consume_the_stream() -> None:
  stream = io.StringIO(PDB_NO_H.read_text())
  with pytest.raises(Exception) as info:
    _consume(load_rust(stream, add_hydrogens=True))
  _assert_refusal(info.value)
  assert stream.tell() == 0, "the stream was read before the refusal"


def test_load_rust_refusal_reaches_the_user_even_when_wrapped() -> None:
  # load_rust wraps parser errors in ParsingError; the message must survive the wrapping.
  with pytest.raises((ValueError, ParsingError)) as info:
    _consume(load_rust(PDB_NO_H, add_hydrogens=True))
  _assert_refusal(info.value)


def test_parse_input_refuses_add_hydrogens() -> None:
  with pytest.raises(Exception) as info:
    _consume(parse_input(str(PDB_NO_H), add_hydrogens=True))
  _assert_refusal(info.value)


def test_load_pqr_refuses_add_hydrogens() -> None:
  with pytest.raises(Exception) as info:
    _consume(load_pqr(str(PQR), add_hydrogens=True))
  _assert_refusal(info.value)


def test_tools_convert_structure_refuses_add_hydrogens(tmp_path: Path) -> None:
  with pytest.raises(Exception) as info:
    tools.convert(str(PDB_NO_H), str(tmp_path / "out.pdb"), add_hydrogens=True)
  _assert_refusal(info.value)


def test_tools_convert_trajectory_refuses_add_hydrogens_before_streaming(tmp_path: Path) -> None:
  out = tmp_path / "out.dcd"
  with pytest.raises(Exception) as info:
    tools.convert(str(XTC), str(out), add_hydrogens=True)
  _assert_refusal(info.value)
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
  # A bad option is an invalid argument, not a file that failed to parse.
  assert "PROX-IO-INVALID-ARGUMENT" in text, text
  assert "PROX-IO-PARSE-FAILED" not in text, text


def test_default_output_spec_does_not_refuse() -> None:
  # OutputSpec() must stay valid: the refusal fires only on an explicit True.
  assert OutputSpec().add_hydrogens is False


# --- the MDTraj-based loaders keep their default of True and still run ---------------------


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


# --- load_rust with the default flag adds no hydrogens -------------------------------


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


# --- create_protein_dataset hands each loader its value -----------------------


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

    # The stand-in keeps the refusal marker of the loader it replaces: routing reads the marker.
    recorder._refuses_add_hydrogens = loader_refuses_add_hydrogens(real_get_parser(file_format))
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


def test_dataset_explicit_true_reaches_the_mdtraj_loader(recorded_loaders: list) -> None:
  dataset_module.create_protein_dataset(
    [str(H5)],
    batch_size=1,
    parse_kwargs={"add_hydrogens": True},
  )
  assert _by_source(recorded_loaders) == {str(H5): True}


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
  _assert_refusal(info.value)


# --- the value a source gets when the caller set nothing -----------------------------------


def _real_protein() -> object:
    protein = _consume(load_rust(PDB_NO_H))
    return protein[0] if isinstance(protein, list) else protein


def test_refusing_loaders_are_marked_and_the_others_are_not() -> None:
    assert loader_refuses_add_hydrogens(get_parser("pdb")) is True
    assert loader_refuses_add_hydrogens(get_parser("cif")) is True
    assert loader_refuses_add_hydrogens(get_parser("pqr")) is True
    assert loader_refuses_add_hydrogens(get_parser("h5")) is False
    assert loader_refuses_add_hydrogens(get_parser("mdc")) is False


@pytest.mark.parametrize("fmt", list_supported_formats())
def test_default_for_each_registered_format_follows_its_loader(fmt: str) -> None:
    refuses = loader_refuses_add_hydrogens(dispatch.resolve_parser(fmt))
    assert add_hydrogens_for_source(str(H5), {"file_format": fmt}, True) is (not refuses)
    assert add_hydrogens_for_source(str(H5), {"file_format": fmt}, False) is False


def test_stream_with_explicit_mdtraj_format_gets_the_flag() -> None:
    assert add_hydrogens_for_source(io.StringIO(""), {"file_format": "h5"}, True) is True


def test_stream_without_format_is_pdb_and_gets_false() -> None:
    assert add_hydrogens_for_source(io.StringIO(""), {}, True) is False


@pytest.mark.parametrize(
    ("item", "file_format", "expected"),
    [
        ("1UBQ", None, True),  # PDB ID: fetched and parsed as a structure
        ("1UBQ", "h5", False),  # an explicit format names the loader that runs
        (str(PDB_NO_H), None, True),
        (str(H5), None, False),
        (str(DATA), None, False),  # a directory: its files are not known yet
        ("1a0rA00", None, False),  # MD-CATH ID
        ("no-such-thing", None, False),
        (str(H5), "custom", False),
        (io.StringIO(""), None, True),
    ],
)
def test_reaches_refusing_loader_is_certain_only_when_the_loader_is_known(
    item: object, file_format: str | None, expected: bool
) -> None:
    parse_kwargs = {} if file_format is None else {"file_format": file_format}
    assert reaches_refusing_loader(item, parse_kwargs) is expected


# --- dispatch keeps origin/main's resolution -----------------------------------------------


def test_unknown_explicit_format_raises_format_not_supported() -> None:
    with pytest.raises(FormatNotSupportedError):
        parse_input(str(PDB_NO_H), file_format="no-such-format")


def test_fcz_suffix_raises_format_not_supported(tmp_path: Path) -> None:
    path = tmp_path / "structure.fcz"
    path.write_bytes(b"")
    with pytest.raises(FormatNotSupportedError):
        parse_input(path)


def test_foldcomp_and_unknown_formats_raise_when_mdtraj_is_missing() -> None:
    code = (
        "import sys\n"
        "sys.modules['mdtraj'] = None\n"
        "from proxide.io.parsing.dispatch import load_structure\n"
        "from proxide.io.parsing.registry import FormatNotSupportedError\n"
        "for fmt in ('foldcomp', 'no-such-format'):\n"
        "    try:\n"
        "        load_structure('/nonexistent/x', file_format=fmt)\n"
        "    except FormatNotSupportedError:\n"
        "        continue\n"
        "    raise SystemExit(f'no FormatNotSupportedError for {fmt}')\n"
        "print('OK')\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False, timeout=600
    )
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip().endswith("OK")


def test_explicit_h5_resolves_when_the_mdtraj_parser_is_registered() -> None:
    # This test process imports the MDTraj module, so the registration exists.
    assert dispatch.resolve_parser("h5") is load_mdtraj


# --- the dataset passes each source the value it should get --------------------------------


@pytest.fixture
def pdb_fetch(monkeypatch: pytest.MonkeyPatch) -> None:
    """RCSB fetch replaced by the local two-atom test structure."""
    import proxide.io.fetching as fetching

    monkeypatch.setattr(fetching, "fetch_rcsb", lambda *_a, **_k: str(PDB_NO_H))


def test_fetched_pdb_id_gets_false_when_nothing_is_set(
    recorded_loaders: list, pdb_fetch: None
) -> None:
    dataset_module.create_protein_dataset(["1UBQ"], batch_size=1, use_electrostatics=True)
    assert _by_source(recorded_loaders) == {str(PDB_NO_H): False}


def test_directory_with_one_h5_gets_explicit_true(
    recorded_loaders: list, tmp_path: Path
) -> None:
    (tmp_path / "traj.h5").write_bytes(H5.read_bytes())
    dataset_module.create_protein_dataset(
        [str(tmp_path)], batch_size=1, parse_kwargs={"add_hydrogens": True}
    )
    assert list(_by_source(recorded_loaders).values()) == [True]


def test_directory_with_one_h5_gets_the_flag_when_nothing_is_set(
    recorded_loaders: list, tmp_path: Path
) -> None:
    (tmp_path / "traj.h5").write_bytes(H5.read_bytes())
    dataset_module.create_protein_dataset([str(tmp_path)], batch_size=1, use_electrostatics=True)
    assert list(_by_source(recorded_loaders).values()) == [True]


def test_directory_with_a_pdb_raises_when_explicit_true_reaches_load_rust(tmp_path: Path) -> None:
    (tmp_path / "a.pdb").write_bytes(PDB_NO_H.read_bytes())
    with pytest.raises(ValueError) as info:
        dataset_module.create_protein_dataset(
            [str(tmp_path)], batch_size=1, parse_kwargs={"add_hydrogens": True}
        )
    _assert_refusal(info.value)


def test_md_cath_id_passes_explicit_true_and_nothing_set(
    recorded_loaders: list, monkeypatch: pytest.MonkeyPatch
) -> None:
    import proxide.io.fetching as fetching

    monkeypatch.setattr(fetching, "fetch_md_cath", lambda *_a, **_k: str(H5))
    dataset_module.create_protein_dataset(
        ["1a0rA00"], batch_size=1, parse_kwargs={"add_hydrogens": True}
    )
    dataset_module.create_protein_dataset(["1a0rA00"], batch_size=1, use_vdw=True)
    assert [value for _fmt, _src, value in recorded_loaders] == [True, True]


@pytest.fixture
def registered_custom(monkeypatch: pytest.MonkeyPatch) -> list:
    """A user-registered loader with no refusal marker, under the format name 'custom'."""
    records: list = []
    real_protein = _real_protein()

    def custom_loader(file_path, chain_id=None, return_type="Protein", **kwargs):  # noqa: ANN001, ANN202, ARG001
        records.append(("custom", str(file_path), kwargs.get("add_hydrogens", "<absent>")))
        return iter([real_protein])

    monkeypatch.setitem(_PARSER_REGISTRY, "custom", custom_loader)
    return records


def test_custom_format_passes_explicit_true(registered_custom: list) -> None:
    dataset_module.create_protein_dataset(
        [str(H5)], batch_size=1, parse_kwargs={"file_format": "custom", "add_hydrogens": True}
    )
    assert registered_custom == [("custom", str(H5), True)]


def test_custom_format_gets_the_flag_when_nothing_is_set(registered_custom: list) -> None:
    dataset_module.create_protein_dataset(
        [str(H5)], batch_size=1, parse_kwargs={"file_format": "custom"}, use_electrostatics=True
    )
    assert registered_custom == [("custom", str(H5), True)]


@pytest.fixture
def registered_wrapper(monkeypatch: pytest.MonkeyPatch) -> list:
    """A load_mdtraj-like wrapper without functools.wraps, under the format name 'wrapped'."""
    records: list = []
    real_protein = _real_protein()

    def wrapper(file_path, chain_id=None, return_type="Protein", **kwargs):  # noqa: ANN001, ANN202, ARG001
        records.append(("wrapped", str(file_path), kwargs.get("add_hydrogens", "<absent>")))
        return iter([real_protein])

    monkeypatch.setitem(_PARSER_REGISTRY, "wrapped", wrapper)
    return records


def test_wrapper_passes_explicit_true(registered_wrapper: list) -> None:
    dataset_module.create_protein_dataset(
        [str(H5)], batch_size=1, parse_kwargs={"file_format": "wrapped", "add_hydrogens": True}
    )
    assert registered_wrapper == [("wrapped", str(H5), True)]


def test_wrapper_gets_the_flag_when_nothing_is_set(registered_wrapper: list) -> None:
    dataset_module.create_protein_dataset(
        [str(H5)], batch_size=1, parse_kwargs={"file_format": "wrapped"}, use_vdw=True
    )
    assert registered_wrapper == [("wrapped", str(H5), True)]


def test_explicit_true_is_refused_before_a_pdb_id_is_resolved(
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  def resolve_must_not_run(*_args: object, **_kwargs: object) -> None:
    raise AssertionError("inputs were resolved before the refusal")

  monkeypatch.setattr(processing_module, "_resolve_inputs", resolve_must_not_run)
  with pytest.raises(ValueError) as info:
    dataset_module.create_protein_dataset(
      ["1UBQ"], batch_size=1, parse_kwargs={"add_hydrogens": True}
    )
  _assert_refusal(info.value)


def test_explicit_true_is_refused_before_the_first_source_is_parsed(
  recorded_loaders: list,
) -> None:
  with pytest.raises(ValueError) as info:
    dataset_module.create_protein_dataset(
      [str(H5), str(PDB_NO_H)], batch_size=1, parse_kwargs={"add_hydrogens": True}
    )
  _assert_refusal(info.value)
  assert recorded_loaders == [], "a source was parsed before the refusal"
