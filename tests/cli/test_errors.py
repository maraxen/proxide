"""Tests for proxide.errors and PROX-IO-* error-code parity with Rust."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

import pytest
from typer.testing import CliRunner

from proxide import errors, tools
from proxide.cli.main import app
from proxide.io.parsing.registry import FormatNotSupportedError, ParsingError

REPO_ROOT = Path(__file__).resolve().parents[2]
PDB_FIELDS_RS = REPO_ROOT / "crates/proxide-io/src/formats/pdb_fields.rs"
MALFORMED_PDB = REPO_ROOT / "tests/data/coercion/malformed_occupancy.pdb"

runner = CliRunner()


def test_error_registry_matches_pdb_fields_rs() -> None:
  """Assert PROX-IO-MALFORMED-RECORD and PdbFieldErrorKind variants match pdb_fields.rs."""
  src = PDB_FIELDS_RS.read_text(encoding="utf-8")

  code_match = re.search(
    r'pub\s+const\s+PDB_MALFORMED_RECORD_CODE\s*:\s*&str\s*=\s*"([^"]+)"\s*;',
    src,
  )
  assert code_match is not None, "PDB_MALFORMED_RECORD_CODE not found in pdb_fields.rs"
  rust_code = code_match.group(1)

  enum_match = re.search(
    r"pub\s+enum\s+PdbFieldErrorKind\s*\{(.*?)\}",
    src,
    re.S,
  )
  assert enum_match is not None, "PdbFieldErrorKind enum not found in pdb_fields.rs"
  body = re.sub(r"//.*", "", enum_match.group(1))
  rust_variants = tuple(re.findall(r"\b([A-Z][A-Za-z0-9_]*)\s*,", body))
  assert rust_variants, "No variants parsed from PdbFieldErrorKind"

  spec = errors.get_error_spec(rust_code)
  assert spec.code == errors.CODE_MALFORMED_RECORD == rust_code
  assert spec.owner == "crates/proxide-io/src/formats/pdb_fields.rs"
  assert spec.rust_constant == "PDB_MALFORMED_RECORD_CODE"
  assert spec.rust_error_enum == "PdbFieldErrorKind"
  assert spec.variants == errors.PDB_FIELD_ERROR_KINDS == rust_variants


def test_proxide_error_hierarchy_and_serialization() -> None:
  assert issubclass(errors.ProxideIOError, errors.ProxideError)
  assert issubclass(ParsingError, errors.ProxideError)
  assert issubclass(FormatNotSupportedError, errors.ProxideError)

  err = errors.MalformedRecordError("bad occupancy", details={"line": 6})
  assert isinstance(err, errors.ProxideIOError)
  assert err.code == "PROX-IO-MALFORMED-RECORD"
  assert "[PROX-IO-MALFORMED-RECORD]" in str(err)
  assert err.to_dict() == {
    "code": "PROX-IO-MALFORMED-RECORD",
    "message": "bad occupancy",
    "details": {"line": 6},
  }


def test_malformed_pdb_raises_coded_error_on_tools_and_cli() -> None:
  with pytest.raises(errors.MalformedRecordError) as exc_info:
    tools.validate(str(MALFORMED_PDB))
  assert exc_info.value.code == errors.CODE_MALFORMED_RECORD
  assert errors.CODE_MALFORMED_RECORD in str(exc_info.value)

  result = runner.invoke(app, ["validate", str(MALFORMED_PDB), "--json"])
  assert result.exit_code == 1
  assert result.stdout == ""
  payload = json.loads(result.stderr)
  assert payload["error"]["code"] == errors.CODE_MALFORMED_RECORD


def test_missing_file_raises_coded_error(tmp_path: Path) -> None:
  missing = tmp_path / "does_not_exist.pdb"
  with pytest.raises(errors.FileNotFoundIOError) as exc_info:
    tools.info(str(missing))
  assert exc_info.value.code == errors.CODE_FILE_NOT_FOUND


def test_invalid_arguments_raise_coded_error(tmp_path: Path) -> None:
  with pytest.raises(errors.InvalidIOArgumentError) as exc_info:
    tools.fetch("rcsb", "../../../etc/passwd", str(tmp_path))
  assert exc_info.value.code == errors.CODE_INVALID_ARGUMENT

  with pytest.raises(errors.InvalidIOArgumentError) as bench_exc:
    tools.bench(str(MALFORMED_PDB), iterations=0)
  assert bench_exc.value.code == errors.CODE_INVALID_ARGUMENT


def test_unsupported_streaming_output_raises_coded_error(tmp_path: Path) -> None:
  traj = REPO_ROOT / "tests/data/trajectories/frame0.xtc"
  out = tmp_path / "out.xtc"
  with pytest.raises(errors.UnsupportedFormatError) as exc_info:
    tools.convert(str(traj), str(out))
  assert exc_info.value.code == errors.CODE_UNSUPPORTED_FORMAT


def test_timeout_raises_coded_error(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
  pdb = REPO_ROOT / "tests/data/1crn.pdb"

  def slow_fetch(pdb_id: str, output_dir: str, format_type: str = "mmcif") -> str:
    time.sleep(0.3)
    return str(Path(output_dir) / f"{pdb_id}.{format_type}")

  monkeypatch.setattr(tools, "fetch_rcsb", slow_fetch)
  with pytest.raises(errors.IOTimeoutError) as exc_info:
    tools.fetch("rcsb", "1crn", str(tmp_path), timeout_seconds=0.05)
  assert exc_info.value.code == errors.CODE_TIMEOUT

  # Keep pdb referenced so fixture path is validated in the same module.
  assert pdb.is_file()


@pytest.mark.parametrize("bad_out", ["", "   ", ".", "..", "./"])
def test_convert_rejects_empty_or_dot_output_path(tmp_path: Path, bad_out: str) -> None:
  pdb = REPO_ROOT / "tests/data/1crn.pdb"
  with pytest.raises(errors.InvalidIOArgumentError) as exc_info:
    tools.convert(str(pdb), bad_out)
  assert exc_info.value.code == errors.CODE_INVALID_ARGUMENT


def test_convert_rejects_existing_directory_and_writes_nothing(tmp_path: Path) -> None:
  pdb = REPO_ROOT / "tests/data/1crn.pdb"
  out_dir = tmp_path / "target_dir"
  out_dir.mkdir()
  with pytest.raises(errors.InvalidIOArgumentError) as exc_info:
    tools.convert(str(pdb), str(out_dir))
  assert exc_info.value.code == errors.CODE_INVALID_ARGUMENT
  assert not (tmp_path / "target_dir.npz").exists()


def test_convert_rejects_mismatched_trajectory_and_structure_pairs(tmp_path: Path) -> None:
  traj = REPO_ROOT / "tests/data/trajectories/frame0.xtc"
  pdb = REPO_ROOT / "tests/data/1crn.pdb"

  with pytest.raises(errors.UnsupportedFormatError) as exc_traj:
    tools.convert(str(traj), str(tmp_path / "out.pdb"))
  assert exc_traj.value.code == errors.CODE_UNSUPPORTED_FORMAT

  with pytest.raises(errors.UnsupportedFormatError) as exc_struct:
    tools.convert(str(pdb), str(tmp_path / "out.dcd"))
  assert exc_struct.value.code == errors.CODE_UNSUPPORTED_FORMAT


def test_classify_io_error_ignores_timeout_in_path() -> None:
  path = "/tmp/timeout_case/bad.pdb"
  err = errors.classify_io_error(
    ValueError(f"Failed to parse {path}: invalid atom line"),
    operation="parse",
    path=path,
  )
  assert isinstance(err, errors.ParseIOError)
  assert err.code == errors.CODE_PARSE_FAILED


def test_cli_non_json_error_with_rich_brackets_does_not_crash(
  monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
  bad_file = tmp_path / "1crn.pdb"
  bad_file.write_text("ATOM\n", encoding="utf-8")

  def boom(_path: str, timeout_seconds: float | None = None) -> dict[str, object]:
    raise errors.ParseIOError("raw token [/red][bold] here")

  monkeypatch.setattr(tools, "validate", boom)
  result = runner.invoke(app, ["validate", str(bad_file)])
  assert result.exit_code == 1
  assert "[/red][bold]" in result.output
