"""Canonical error hierarchy and PROX-IO-* code registry for Proxide."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

# Literal PROX-IO-* error code constants (OBS-110: never assembled dynamically).
CODE_MALFORMED_RECORD = "PROX-IO-MALFORMED-RECORD"
CODE_FILE_NOT_FOUND = "PROX-IO-FILE-NOT-FOUND"
CODE_INVALID_ARGUMENT = "PROX-IO-INVALID-ARGUMENT"
CODE_UNSUPPORTED_FORMAT = "PROX-IO-UNSUPPORTED-FORMAT"
CODE_PARSE_FAILED = "PROX-IO-PARSE-FAILED"
CODE_WRITE_FAILED = "PROX-IO-WRITE-FAILED"
CODE_FETCH_FAILED = "PROX-IO-FETCH-FAILED"
CODE_TIMEOUT = "PROX-IO-TIMEOUT"

# Must stay in lockstep with `PdbFieldErrorKind` in
# `crates/proxide-io/src/formats/pdb_fields.rs` (#1921).
PDB_FIELD_ERROR_KINDS: tuple[str, ...] = (
  "NonAscii",
  "LineTooShort",
  "Unparseable",
  "NonFinite",
  "InvalidModel",
  "ResidueReappears",
  "UnknownElement",
  "Io",
)


class ProxideError(Exception):
  """Base class for all Proxide exceptions."""

  def __init__(
    self,
    message: str = "",
    *,
    code: str | None = None,
    details: dict[str, Any] | None = None,
  ) -> None:
    self.message = message
    self.code = code
    self.details: dict[str, Any] = dict(details) if details is not None else {}
    if code is not None:
      prefix = f"[{code}]"
      formatted = message if prefix in message else (f"{prefix} {message}" if message else prefix)
    else:
      formatted = message
    super().__init__(formatted)

  def to_dict(self) -> dict[str, Any]:
    """Serialize error metadata to a JSON-compatible dictionary."""
    return {
      "code": self.code,
      "message": self.message,
      "details": dict(self.details),
    }


class ProxideIOError(ProxideError):
  """Base class for coded stable IO/CLI/MCP tool errors (``PROX-IO-*``)."""

  default_code: str = CODE_PARSE_FAILED

  def __init__(
    self,
    message: str = "",
    *,
    code: str | None = None,
    details: dict[str, Any] | None = None,
  ) -> None:
    resolved_code = code if code is not None else type(self).default_code
    super().__init__(message, code=resolved_code, details=details)


class MalformedRecordError(ProxideIOError):
  """Malformed fixed-column PDB/structure record (``PROX-IO-MALFORMED-RECORD``)."""

  default_code = CODE_MALFORMED_RECORD


class FileNotFoundIOError(ProxideIOError, FileNotFoundError):
  """Requested input file or directory does not exist (``PROX-IO-FILE-NOT-FOUND``)."""

  default_code = CODE_FILE_NOT_FOUND


class InvalidIOArgumentError(ProxideIOError, ValueError):
  """Invalid argument or identifier supplied to a stable tool (``PROX-IO-INVALID-ARGUMENT``)."""

  default_code = CODE_INVALID_ARGUMENT


class UnsupportedFormatError(ProxideIOError):
  """File format or extension is unsupported (``PROX-IO-UNSUPPORTED-FORMAT``)."""

  default_code = CODE_UNSUPPORTED_FORMAT


class ParseIOError(ProxideIOError):
  """Structure or trajectory parsing failed (``PROX-IO-PARSE-FAILED``)."""

  default_code = CODE_PARSE_FAILED


class WriteIOError(ProxideIOError):
  """Writing an output structure or trajectory failed (``PROX-IO-WRITE-FAILED``)."""

  default_code = CODE_WRITE_FAILED


class FetchIOError(ProxideIOError):
  """Fetching a remote structure or database failed (``PROX-IO-FETCH-FAILED``)."""

  default_code = CODE_FETCH_FAILED


class IOTimeoutError(ProxideIOError, TimeoutError):
  """Operation exceeded its configured timeout (``PROX-IO-TIMEOUT``)."""

  default_code = CODE_TIMEOUT


@dataclass(frozen=True)
class ErrorCodeSpec:
  """Registered specification for a canonical ``PROX-IO-*`` error code."""

  code: str
  summary: str
  owner: str
  exception_cls: type[ProxideIOError]
  rust_constant: str | None = None
  rust_error_enum: str | None = None
  variants: tuple[str, ...] = ()


ERROR_REGISTRY: dict[str, ErrorCodeSpec] = {
  CODE_MALFORMED_RECORD: ErrorCodeSpec(
    code=CODE_MALFORMED_RECORD,
    summary=(
      "Malformed PDB/structure record (short line, non-ASCII, bad number, or residue reappearance)."
    ),
    owner="crates/proxide-io/src/formats/pdb_fields.rs",
    exception_cls=MalformedRecordError,
    rust_constant="PDB_MALFORMED_RECORD_CODE",
    rust_error_enum="PdbFieldErrorKind",
    variants=PDB_FIELD_ERROR_KINDS,
  ),
  CODE_FILE_NOT_FOUND: ErrorCodeSpec(
    code=CODE_FILE_NOT_FOUND,
    summary="Input file or directory path does not exist or is not accessible.",
    owner="src/proxide/tools.py",
    exception_cls=FileNotFoundIOError,
  ),
  CODE_INVALID_ARGUMENT: ErrorCodeSpec(
    code=CODE_INVALID_ARGUMENT,
    summary="Caller passed an invalid identifier, option value, or parameter.",
    owner="src/proxide/tools.py",
    exception_cls=InvalidIOArgumentError,
  ),
  CODE_UNSUPPORTED_FORMAT: ErrorCodeSpec(
    code=CODE_UNSUPPORTED_FORMAT,
    summary="Input or output file format is not supported for this operation.",
    owner="src/proxide/tools.py",
    exception_cls=UnsupportedFormatError,
  ),
  CODE_PARSE_FAILED: ErrorCodeSpec(
    code=CODE_PARSE_FAILED,
    summary="Structure or trajectory parsing failed.",
    owner="src/proxide/tools.py",
    exception_cls=ParseIOError,
  ),
  CODE_WRITE_FAILED: ErrorCodeSpec(
    code=CODE_WRITE_FAILED,
    summary="Writing converted output or creating output directory failed.",
    owner="src/proxide/tools.py",
    exception_cls=WriteIOError,
  ),
  CODE_FETCH_FAILED: ErrorCodeSpec(
    code=CODE_FETCH_FAILED,
    summary="Remote fetch from RCSB, AFDB, or FoldComp failed.",
    owner="src/proxide/tools.py",
    exception_cls=FetchIOError,
  ),
  CODE_TIMEOUT: ErrorCodeSpec(
    code=CODE_TIMEOUT,
    summary="Operation timed out before completing.",
    owner="src/proxide/tools.py",
    exception_cls=IOTimeoutError,
  ),
}


def get_error_spec(code: str) -> ErrorCodeSpec:
  """Return the registered :class:`ErrorCodeSpec` for ``code``."""
  if code not in ERROR_REGISTRY:
    raise KeyError(f"Unregistered Proxide error code: {code!r}")
  return ERROR_REGISTRY[code]


def list_error_codes() -> tuple[str, ...]:
  """Return all registered ``PROX-IO-*`` error codes."""
  return tuple(ERROR_REGISTRY.keys())


def _full_error_text(exc: BaseException) -> str:
  parts: list[str] = []
  cur: BaseException | None = exc
  seen: set[int] = set()
  while cur is not None and id(cur) not in seen:
    seen.add(id(cur))
    text = str(cur)
    if text:
      parts.append(text)
    cur = cur.__cause__ or cur.__context__
  return " | ".join(parts)


def classify_io_error(
  exc: BaseException,
  *,
  operation: str,
  path: str | None = None,
) -> ProxideIOError:
  """Translate a raw Python or Rust exception into a coded :class:`ProxideIOError`."""
  if isinstance(exc, ProxideIOError):
    return exc

  details: dict[str, Any] = {"operation": operation}
  if path is not None:
    details["path"] = path

  message = str(exc) or type(exc).__name__
  full_text = _full_error_text(exc)
  heuristic_text = full_text.replace(path, "") if path else full_text
  lower = heuristic_text.lower()

  if CODE_MALFORMED_RECORD in full_text:
    return MalformedRecordError(message, details=details)

  if isinstance(exc, TimeoutError) or "timed out" in lower or "timeout" in lower:
    return IOTimeoutError(message, details=details)

  if isinstance(exc, FileNotFoundError) or "no such file or directory" in lower:
    return FileNotFoundIOError(message, details=details)

  if "invalid id" in lower or (isinstance(exc, ValueError) and operation == "fetch"):
    return InvalidIOArgumentError(message, details=details)

  if (
    "unsupported" in lower
    or "formatnotsupportederror" in type(exc).__name__.lower()
    or "not supported" in lower
  ):
    return UnsupportedFormatError(message, details=details)

  if operation == "fetch":
    return FetchIOError(message, details=details)
  if operation == "write":
    return WriteIOError(message, details=details)
  return ParseIOError(message, details=details)


__all__ = [
  "CODE_FETCH_FAILED",
  "CODE_FILE_NOT_FOUND",
  "CODE_INVALID_ARGUMENT",
  "CODE_MALFORMED_RECORD",
  "CODE_PARSE_FAILED",
  "CODE_TIMEOUT",
  "CODE_UNSUPPORTED_FORMAT",
  "CODE_WRITE_FAILED",
  "ERROR_REGISTRY",
  "ErrorCodeSpec",
  "FetchIOError",
  "FileNotFoundIOError",
  "IOTimeoutError",
  "InvalidIOArgumentError",
  "MalformedRecordError",
  "PDB_FIELD_ERROR_KINDS",
  "ParseIOError",
  "ProxideError",
  "ProxideIOError",
  "UnsupportedFormatError",
  "WriteIOError",
  "classify_io_error",
  "get_error_spec",
  "list_error_codes",
]
