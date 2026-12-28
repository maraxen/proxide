"""Fetch AmberTools/antechamber-derived assets that must NOT be vendored in git.

`src/proxide/assets/gaff/dat/ATOMTYPE_GFF2.DEF` is the GAFF2 atom-type rule
grammar antechamber ships. Every other file in that directory comes from
`openmmforcefields` (see `scripts/sync_forcefields.py`'s `FILE_MAPPINGS`,
which only globs `*.dat`/`*.xml`) -- ATOMTYPE_GFF2.DEF does not, and never
did; it is antechamber's own file, sourced directly from
`Amber-MD/AmberClassic` (`dat/antechamber/ATOMTYPE_GFF2.DEF`), which is
GPL-licensed. Unlike the openmmforcefields-sourced assets, this file is
deliberately NOT committed to this (MIT-licensed) repository's git history
-- fetch it here instead, at dev-setup/CI time, verified against a pinned
content digest so a silent upstream change (or a corrupted fetch) is
caught immediately rather than silently shipping a different rule set.

See `.praxia/docs/reference/260821_gaff2-rust-port-lessons.md` (Open Item
#3) for the full rationale and the licensing research this pin is based on.

This mirrors `scripts/validation/gaff2_geostd_sample.py`'s fetch
conventions (pinned ref, User-Agent header, optional GITHUB_TOKEN/GH_TOKEN
auth to avoid the unauthenticated 60 req/hr GitHub rate limit).

Usage:
    uv run python scripts/fetch_amber_assets.py
    uv run python scripts/fetch_amber_assets.py --check   # verify only, no fetch/write

Every CI job that needs the file runs this script (the Rust-only jobs run it
with the runner's own `python3`, so it is standard-library only and needs
Python 3.11+ for `tomllib`).

The upstream repo/ref/path and the pinned sha256 all come from
`src/proxide/assets/gaff/ATOMTYPE_GFF2.pin.toml` -- the single source of
truth this script, `src/proxide/chem/gaff2.py`, and
`crates/proxide-gaff2/src/rules_loader.rs`'s digest test all key off.

Transient download failures (connection errors, timeouts, HTTP 429 and 5xx)
are retried: up to five attempts with waits of 2, 4, 8 and 16 seconds. Other
HTTP errors fail at once. A digest mismatch also fails at once and never
leaves the bad bytes at the destination.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import logging
import os
import sys
import tempfile
import time
import tomllib
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger("fetch_amber_assets")

# Anchor to the repo root via this script's own location, not the CWD --
# this script may be invoked from anywhere (`uv run python
# scripts/fetch_amber_assets.py` from the repo root is the documented usage,
# but nothing enforces that).
_REPO_ROOT = Path(__file__).resolve().parent.parent
_PIN_PATH = _REPO_ROOT / "src" / "proxide" / "assets" / "gaff" / "ATOMTYPE_GFF2.pin.toml"

with _PIN_PATH.open("rb") as _f:
  _PIN = tomllib.load(_f)

_REPO = _PIN["repo"]
_DEFAULT_REF = _PIN["ref"]

# Waits between attempts: five attempts in total, so four waits.
RETRY_DELAYS_S: tuple[float, ...] = (2.0, 4.0, 8.0, 16.0)
# Per-request socket timeout, in seconds.
REQUEST_TIMEOUT_S = 30.0

# Each entry: where the file lives upstream, where it lands locally, and the
# sha256 it must match. Sourced from the pin file above (originally
# verified 2026-08-21 by fetching the real upstream file and diffing it
# byte-for-byte against this repo's then-vendored copy -- they were
# identical -- so this digest is a real confirmed pin, not a guess).
ASSETS = [
  {
    "upstream_path": _PIN["upstream_path"],
    "dest": _REPO_ROOT / "src" / "proxide" / "assets" / "gaff" / "dat" / "ATOMTYPE_GFF2.DEF",
    "sha256": _PIN["sha256"],
  },
]


class DigestMismatchError(RuntimeError):
  """The bytes do not match the pinned sha256."""


def _fetch_once(url: str, timeout: float) -> bytes:
  headers = {"User-Agent": "Mozilla/5.0"}
  token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
  if token:
    headers["Authorization"] = f"Bearer {token}"
  req = urllib.request.Request(url, headers=headers)
  with urllib.request.urlopen(req, timeout=timeout) as response:
    return response.read()


def _digest(data: bytes) -> str:
  return hashlib.sha256(data).hexdigest()


def _is_transient(exc: BaseException) -> bool:
  """True for failures worth another attempt: 429, 5xx, and any connection-level error."""
  # HTTPError is a subclass of URLError, hence of OSError: test it first.
  if isinstance(exc, urllib.error.HTTPError):
    return exc.code == 429 or exc.code >= 500
  return isinstance(exc, OSError | http.client.HTTPException)


def _describe(exc: BaseException) -> str:
  if isinstance(exc, urllib.error.HTTPError):
    return f"HTTP {exc.code} {exc.reason}"
  return f"{type(exc).__name__}: {exc}"


def fetch_bytes(
  url: str,
  *,
  delays: tuple[float, ...] = RETRY_DELAYS_S,
  timeout: float = REQUEST_TIMEOUT_S,
  sleep: Callable[[float], object] = time.sleep,
) -> bytes:
  """GET `url`, retrying transient failures; re-raise the last error when none are left.

  `delays` has one entry per wait, so `len(delays) + 1` attempts in total.
  `sleep` is injectable so tests run without waiting.
  """
  attempts = len(delays) + 1
  for attempt in range(1, attempts + 1):
    try:
      return _fetch_once(url, timeout)
    except (OSError, http.client.HTTPException) as exc:
      if not _is_transient(exc):
        logger.warning(
          "attempt %d/%d failed for %s: %s (not retryable)",
          attempt,
          attempts,
          url,
          _describe(exc),
        )
        raise
      if attempt == attempts:
        logger.warning(
          "attempt %d/%d failed for %s: %s (no attempts left)",
          attempt,
          attempts,
          url,
          _describe(exc),
        )
        raise
      delay = delays[attempt - 1]
      logger.warning(
        "attempt %d/%d failed for %s: %s; retrying in %g s",
        attempt,
        attempts,
        url,
        _describe(exc),
        delay,
      )
      sleep(delay)
  raise AssertionError("unreachable: the loop returns or raises on its last attempt")


def write_verified(dest: Path, data: bytes, sha256: str) -> None:
  """Write `data` to a temp file beside `dest`, verify its digest, then rename it into place.

  On a mismatch the temp file is removed and `dest` is not touched.
  """
  dest.parent.mkdir(parents=True, exist_ok=True)
  fd, tmp_name = tempfile.mkstemp(dir=dest.parent, prefix=f".{dest.name}.", suffix=".tmp")
  tmp = Path(tmp_name)
  try:
    with os.fdopen(fd, "wb") as f:
      f.write(data)
    os.chmod(tmp, 0o644)
    actual = _digest(tmp.read_bytes())
    if actual != sha256:
      raise DigestMismatchError(
        f"DIGEST MISMATCH after fetch: {dest} -- expected {sha256}, got {actual}. "
        "This means AmberTools/antechamber's upstream file changed, or the fetch was "
        "corrupted. If this is a deliberate upstream update: update "
        "ATOMTYPE_GFF2.pin.toml (the single source of truth; ci.yml reads it through "
        "this script), update the embedded_default_def_content_digest_is_pinned test "
        "in crates/proxide-gaff2/src/rules_loader.rs, then re-run the full geostd "
        "parity campaign (scripts/validation/gaff2_rust_parity.py --full) before merging."
      )
    os.replace(tmp, dest)
  except BaseException:
    tmp.unlink(missing_ok=True)
    raise


def install_asset(
  url: str,
  dest: Path,
  sha256: str,
  *,
  delays: tuple[float, ...] = RETRY_DELAYS_S,
  timeout: float = REQUEST_TIMEOUT_S,
  sleep: Callable[[float], object] = time.sleep,
) -> None:
  """Make `dest` hold bytes with digest `sha256`, fetching from `url` only when needed."""
  if dest.exists() and _digest(dest.read_bytes()) == sha256:
    logger.info("already present and verified: %s", dest)
    return
  logger.info("fetching %s -> %s", url, dest)
  data = fetch_bytes(url, delays=delays, timeout=timeout, sleep=sleep)
  write_verified(dest, data, sha256)
  logger.info("wrote %s (%d bytes, digest verified)", dest, len(data))


def main() -> int:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
    "--ref", default=_DEFAULT_REF, help="Amber-MD/AmberClassic commit SHA to fetch from"
  )
  parser.add_argument(
    "--check",
    action="store_true",
    help="verify local files' digests only -- don't fetch or write anything "
    "(for a fast CI gate that confirms the fetch step actually ran)",
  )
  args = parser.parse_args()

  ok = True
  for asset in ASSETS:
    dest: Path = asset["dest"]

    if args.check:
      if not dest.exists():
        logger.error("MISSING: %s -- run without --check to fetch it", dest)
        ok = False
        continue
      actual = _digest(dest.read_bytes())
      if actual != asset["sha256"]:
        logger.error(
          "DIGEST MISMATCH: %s -- expected %s, got %s",
          dest,
          asset["sha256"],
          actual,
        )
        ok = False
      else:
        logger.info("OK: %s", dest)
      continue

    url = f"https://raw.githubusercontent.com/{_REPO}/{args.ref}/{asset['upstream_path']}"
    try:
      install_asset(url, dest, asset["sha256"])
    except DigestMismatchError as exc:
      logger.error("%s", exc)
      return 1
    except (OSError, http.client.HTTPException) as exc:
      logger.error("could not fetch %s: %s", url, _describe(exc))
      return 1

  if not ok:
    return 1
  return 0


if __name__ == "__main__":
  sys.exit(main())
