"""Shared module-keyed optional-dependency test helpers.

This module MUST NOT import ``jax`` or ``proxide`` eagerly so tests that run
without ``proxide`` installed (see ``tests/conftest.py``) preserve isolation.
"""

from __future__ import annotations

import functools
import importlib
import importlib.util
import os
import sys
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, TypeVar, overload

import pytest

_F = TypeVar("_F", bound=Callable[..., Any])
_T = TypeVar("_T", bound=type[Any])

STRICT_OPTIONAL_DEPS_ENV = "PROXIDE_STRICT_OPTIONAL_DEPS"


@dataclass(frozen=True)
class OptionalDepSpec:
  """Policy metadata for an optional dependency root package."""

  extra: str | None = None
  ci_expected: bool = True


# Keyed by top-level module name (`module_name.split(".", 1)[0]`).
OPTIONAL_DEP_SPECS: dict[str, OptionalDepSpec] = {
  # Installed in CI `tests` and `tests-unlocked`:
  "rdkit": OptionalDepSpec(extra="molecules", ci_expected=True),
  "mdtraj": OptionalDepSpec(extra="trajectories", ci_expected=True),
  "h5py": OptionalDepSpec(extra="trajectories", ci_expected=True),
  "tables": OptionalDepSpec(extra="trajectories", ci_expected=True),
  "biotite": OptionalDepSpec(extra="trajectories", ci_expected=True),
  "openmm": OptionalDepSpec(extra="openmm", ci_expected=True),
  "hydride": OptionalDepSpec(extra=None, ci_expected=True),
  "alphex": OptionalDepSpec(extra=None, ci_expected=True),
  # Not installed in CI `tests` or `tests-unlocked`:
  "expaloma": OptionalDepSpec(extra="espaloma", ci_expected=False),
  "foldcomp": OptionalDepSpec(extra="foldcomp", ci_expected=False),
  "openmmforcefields": OptionalDepSpec(extra="openmm", ci_expected=False),
  "pytest_benchmark": OptionalDepSpec(extra=None, ci_expected=False),
  "cisternal": OptionalDepSpec(extra="mcp", ci_expected=False),
  "fastmcp": OptionalDepSpec(extra="mcp", ci_expected=False),
}


def is_strict_optional_deps() -> bool:
  """Return True when ``PROXIDE_STRICT_OPTIONAL_DEPS=1`` is active."""
  return os.environ.get(STRICT_OPTIONAL_DEPS_ENV) == "1"


def _can_find_spec(module_name: str) -> bool:
  """Check module availability via import machinery without importing it."""
  if module_name in sys.modules:
    return sys.modules[module_name] is not None
  root_name = module_name.split(".", 1)[0]
  try:
    if importlib.util.find_spec(root_name) is None:
      return False
    return importlib.util.find_spec(module_name) is not None
  except (ImportError, ValueError):
    return False


def resolve_optional_spec(
  module_name: str,
  *,
  extra: str | None = None,
  ci_expected: bool | None = None,
) -> OptionalDepSpec:
  """Resolve effective ``extra`` and ``ci_expected`` for ``module_name``."""
  root_name = module_name.split(".", 1)[0]
  known = OPTIONAL_DEP_SPECS.get(root_name)
  resolved_extra = extra if extra is not None else (known.extra if known is not None else None)
  resolved_ci_expected = (
    ci_expected if ci_expected is not None else (known.ci_expected if known is not None else True)
  )
  return OptionalDepSpec(extra=resolved_extra, ci_expected=resolved_ci_expected)


def require_optional(
  module_name: str,
  *,
  extra: str | None = None,
  reason: str | None = None,
  ci_expected: bool | None = None,
) -> Any:
  """Import and return ``module_name``, or fail/skip per CI optional-dep policy.

  When ``PROXIDE_STRICT_OPTIONAL_DEPS=1`` is set and ``ci_expected`` is True
  (either explicitly or via ``OPTIONAL_DEP_SPECS``), a missing import fails
  loudly via ``pytest.fail(...)`` instead of silently skipping. Otherwise it
  skips cleanly via ``pytest.skip(..., allow_module_level=True)``.
  """
  spec = resolve_optional_spec(module_name, extra=extra, ci_expected=ci_expected)
  try:
    return importlib.import_module(module_name)
  except ImportError as exc:
    extra_hint = (
      f" (install the '{spec.extra}' extra, e.g. `uv sync --extra {spec.extra}`)"
      if spec.extra
      else ""
    )
    msg = reason or f"Optional dependency {module_name!r} is not installed{extra_hint}: {exc}"
    if is_strict_optional_deps() and spec.ci_expected:
      pytest.fail(
        f"Required CI optional dependency {module_name!r} failed to import under "
        f"{STRICT_OPTIONAL_DEPS_ENV}=1: {msg}"
      )
    pytest.skip(msg, allow_module_level=True)


@overload
def requires_optional(
  module_name: str,
  *,
  extra: str | None = None,
  reason: str | None = None,
  ci_expected: bool | None = None,
) -> Callable[[_F], _F]: ...


@overload
def requires_optional(
  module_name: str,
  *,
  extra: str | None = None,
  reason: str | None = None,
  ci_expected: bool | None = None,
) -> Callable[[_T], _T]: ...


def requires_optional(
  module_name: str,
  *,
  extra: str | None = None,
  reason: str | None = None,
  ci_expected: bool | None = None,
) -> Callable[[Any], Any]:
  """Decorator gating a test function or class on ``require_optional``."""
  spec = resolve_optional_spec(module_name, extra=extra, ci_expected=ci_expected)
  skip_reason = reason or (
    f"Optional dependency {module_name!r} is not installed"
    + (f" (extra '{spec.extra}')" if spec.extra else "")
  )
  skip_before_fixtures = not (is_strict_optional_deps() and spec.ci_expected) and not _can_find_spec(
    module_name
  )

  def _wrap_callable(fn: _F) -> _F:
    @functools.wraps(fn)
    def _wrapper(*args: Any, **kwargs: Any) -> Any:
      require_optional(module_name, extra=extra, reason=reason, ci_expected=ci_expected)
      return fn(*args, **kwargs)

    return _wrapper  # type: ignore[return-value]

  def _decorator(target: Any) -> Any:
    if isinstance(target, type):
      for attr_name, raw_attr in list(target.__dict__.items()):
        if not attr_name.startswith("test_"):
          continue
        if isinstance(raw_attr, staticmethod):
          setattr(target, attr_name, staticmethod(_wrap_callable(raw_attr.__func__)))
        elif isinstance(raw_attr, classmethod):
          setattr(target, attr_name, classmethod(_wrap_callable(raw_attr.__func__)))
        elif callable(raw_attr):
          setattr(target, attr_name, _wrap_callable(raw_attr))
      wrapped = target
    else:
      wrapped = _wrap_callable(target)
    if skip_before_fixtures:
      return pytest.mark.skipif(True, reason=skip_reason)(wrapped)
    return wrapped

  return _decorator
