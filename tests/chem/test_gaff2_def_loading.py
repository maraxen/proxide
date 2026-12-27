"""Tests for ATOMTYPE_GFF2.DEF loading, pinning, and fail-loud error paths.

Deliberately does NOT import rdkit and carries no skip markers: everything
here exercises `gaff2.py`'s pin/path/digest/parse logic, none of which
needs RDKit. Per this repo's SECURITY RULE, the real ATOMTYPE_GFF2.DEF is
never fetched, stubbed, or fabricated here -- every test either points
`PROXIDE_GAFF2_DEF`/`def_path` at a synthetic tmp file, or points it at a
deliberately nonexistent path.
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

import pytest
import yaml

from proxide.chem import gaff2
from proxide.chem.gaff2 import (
    Gaff2DefInvalidError,
    Gaff2DefMissingError,
    load_gaff2_rules,
)

_REPO_ROOT = Path(__file__).parent.parent.parent
_PIN_PATH = _REPO_ROOT / "src" / "proxide" / "assets" / "gaff" / "ATOMTYPE_GFF2.pin.toml"
_WORKFLOWS_DIR = _REPO_ROOT / ".github" / "workflows"
_CI_YML_PATH = _WORKFLOWS_DIR / "ci.yml"

# One syntactically valid ATD row (same grammar as
# tests/test_gaff2_golden.py's TestGaff2Grammar / rules_loader.rs's
# fake_parse_ok fixtures) -- NOT real DEF content, just enough for
# parse_gaff2_rules() to recognize a single rule if it ever got that far.
_ONE_VALID_ATD_LINE = "Definition begin.\nATD c3 * 6 4 *&\nDefinition end.\n"


@pytest.fixture(autouse=True)
def _reset_default_rules_cache():
    """Reset gaff2's module-level default-rules cache before and after each test.

    Without this, one test's successful (or failed-but-cached, which
    should never happen) default load would leak into the next test via
    the module-global `_default_rules`/`_default_wildatom` cache.
    """
    gaff2._default_rules = None
    gaff2._default_wildatom = None
    yield
    gaff2._default_rules = None
    gaff2._default_wildatom = None


def test_missing_default_def_raises_missing_error(tmp_path, monkeypatch) -> None:
    nonexistent = tmp_path / "does-not-exist" / "ATOMTYPE_GFF2.DEF"
    monkeypatch.setenv("PROXIDE_GAFF2_DEF", str(nonexistent))

    with pytest.raises(Gaff2DefMissingError) as excinfo:
        load_gaff2_rules()

    err = excinfo.value
    assert isinstance(err, FileNotFoundError)
    message = str(err)
    assert str(nonexistent) in message
    assert "PROXIDE_GAFF2_DEF" in message
    assert "fetch_amber_assets" in message

    pin = tomllib.loads(_PIN_PATH.read_text())
    assert pin["sha256"] in message


def test_digest_mismatch_on_default_path_raises_invalid_error(tmp_path, monkeypatch) -> None:
    altered = tmp_path / "ATOMTYPE_GFF2.DEF"
    altered.write_text(_ONE_VALID_ATD_LINE)
    monkeypatch.setenv("PROXIDE_GAFF2_DEF", str(altered))

    pin = tomllib.loads(_PIN_PATH.read_text())
    import hashlib

    actual_digest = hashlib.sha256(altered.read_bytes()).hexdigest()
    assert actual_digest != pin["sha256"]  # sanity: our synthetic file really differs

    with pytest.raises(Gaff2DefInvalidError) as excinfo:
        load_gaff2_rules()

    message = str(excinfo.value)
    assert pin["sha256"] in message
    assert actual_digest in message


def test_explicit_empty_def_path_raises_invalid_error(tmp_path) -> None:
    empty = tmp_path / "empty.DEF"
    empty.write_text("")

    with pytest.raises(Gaff2DefInvalidError):
        load_gaff2_rules(def_path=empty)


def test_explicit_missing_def_path_raises_missing_error(tmp_path) -> None:
    missing = tmp_path / "nope.DEF"

    with pytest.raises(Gaff2DefMissingError):
        load_gaff2_rules(def_path=missing)


def test_failure_is_not_cached(tmp_path, monkeypatch) -> None:
    nonexistent = tmp_path / "does-not-exist" / "ATOMTYPE_GFF2.DEF"
    monkeypatch.setenv("PROXIDE_GAFF2_DEF", str(nonexistent))

    with pytest.raises(Gaff2DefMissingError):
        load_gaff2_rules()

    # A raising call must never populate the module cache.
    assert gaff2._default_rules is None
    assert gaff2._default_wildatom is None

    # And a second call must raise again, not silently return an empty ruleset.
    with pytest.raises(Gaff2DefMissingError):
        load_gaff2_rules()

    assert gaff2._default_rules is None
    assert gaff2._default_wildatom is None


def test_pin_file_parses_and_has_required_keys() -> None:
    pin = tomllib.loads(_PIN_PATH.read_text())

    for key in ("repo", "ref", "upstream_path", "url", "sha256", "license_note"):
        assert key in pin, f"pin file missing required key: {key}"
        assert isinstance(pin[key], str) and pin[key], f"pin key {key!r} is empty"

    sha256 = pin["sha256"]
    assert len(sha256) == 64
    assert re.fullmatch(r"[0-9a-f]{64}", sha256), f"sha256 is not 64 lowercase hex chars: {sha256!r}"


_DOWNLOAD_CMD_RE = re.compile(r"\b(curl|wget)\b")
_PROJECT_CMD_RE = re.compile(r"\b(cargo|pytest)\b")
# A uv command that builds the project (and so packages the DEF into the wheel).
_BUILD_CMD_RE = re.compile(r"\buv\s+(sync|pip\s+install)\b")
_NO_INSTALL_PROJECT = "--no-install-project"
_FETCH_LINES = frozenset(
    {"python scripts/fetch_amber_assets.py", "python3 scripts/fetch_amber_assets.py"}
)

# Jobs that run cargo or pytest but deliberately have no fetch step. Each entry
# must name the reason, and the test fails if the named job disappears.
_EXEMPT_JOBS: dict[str, str] = {
    "test-espaloma": (
        "runs only `-m espaloma` tests; tests/chem/test_gaff2_charges.py documents that "
        "these need rdkit + expaloma but not the DEF"
    ),
}

# Every ci.yml job that builds or tests the project. The test asserts this exact
# set, so a new job must be classified here on purpose.
_DEF_CONSUMER_JOBS = frozenset(
    {"tests", "tests-unlocked", "rust-lint-wasm", "rust-tests", "rust-serial-bench", "rust-powerset"}
)


def _run_lines(step) -> list[str]:
    """Non-comment lines of a step's `run` text, stripped."""
    run = str((step or {}).get("run", ""))
    return [ln.strip() for ln in run.splitlines() if ln.strip() and not ln.strip().startswith("#")]


def _is_valid_fetch(step) -> bool:
    """A real fetch: an exact invocation line, with no `if:` and no `continue-on-error`."""
    step = step or {}
    if "if" in step or "continue-on-error" in step:
        return False
    return any(line in _FETCH_LINES for line in _run_lines(step))


def _is_project_command(line: str) -> bool:
    if _PROJECT_CMD_RE.search(line):
        return True
    return bool(_BUILD_CMD_RE.search(line)) and _NO_INSTALL_PROJECT not in line


def _direct_download_problems(name: str, text: str, pinned_sha: str) -> list[str]:
    """Problems with a workflow that fetches the DEF itself, names the upstream, or hardcodes the pin.

    The check runs on each step's whole `run` text, so a backslash-continued curl is
    caught, and so is any ref, not only a 40-character one.
    """
    problems = []
    if pinned_sha in text:
        problems.append(f"{name}: contains the pinned sha256 literal")
    doc = yaml.safe_load(text) or {}
    for job_name, job in (doc.get("jobs") or {}).items():
        for index, step in enumerate((job or {}).get("steps") or []):
            run = str((step or {}).get("run", ""))
            where = f"{name}: job {job_name!r} step {index}"
            if "AmberClassic" in run:
                problems.append(f"{where} names the AmberClassic upstream")
            if _DOWNLOAD_CMD_RE.search(run) and "ATOMTYPE_GFF2" in run:
                problems.append(f"{where} downloads ATOMTYPE_GFF2 directly")
    return problems


def _fetch_order_problems(jobs: dict) -> tuple[list[str], list[str]]:
    """Return (jobs checked, problems): the valid fetch must precede every project command.

    A project command is a cargo or pytest step, or a uv sync or uv pip install that
    builds the project (one without --no-install-project).
    """
    checked: list[str] = []
    problems: list[str] = []
    for job_name, job in jobs.items():
        if job_name in _EXEMPT_JOBS:
            continue
        steps = (job or {}).get("steps") or []
        first_project = next(
            (
                i
                for i, step in enumerate(steps)
                if any(_is_project_command(line) for line in _run_lines(step))
            ),
            None,
        )
        if first_project is None:
            continue
        checked.append(job_name)
        fetch = next((i for i, step in enumerate(steps) if _is_valid_fetch(step)), None)
        if fetch is None:
            problems.append(f"job {job_name!r} builds or tests the project but has no valid fetch step")
        elif fetch >= first_project:
            problems.append(
                f"job {job_name!r} fetches the DEF at step {fetch}, not before the first "
                f"project command at step {first_project}"
            )
    return checked, problems


def test_no_workflow_downloads_the_def_outside_the_fetch_script() -> None:
    """Workflows get the DEF only through scripts/fetch_amber_assets.py.

    The URL and sha256 live only in ATOMTYPE_GFF2.pin.toml, so a workflow must
    not repeat them or curl the file itself.
    """
    workflows = sorted(_WORKFLOWS_DIR.glob("*.yml"))
    # A glob that finds nothing would pass vacuously.
    assert len(workflows) >= 3, f"found only {len(workflows)} workflow files in {_WORKFLOWS_DIR}"
    pinned_sha = tomllib.loads(_PIN_PATH.read_text())["sha256"]
    problems: list[str] = []
    for path in workflows:
        problems += _direct_download_problems(path.name, path.read_text(), pinned_sha)
    assert not problems, "\n".join(problems)


def test_every_ci_job_that_builds_or_tests_the_project_fetches_the_def_first() -> None:
    """In ci.yml, each job that builds or tests the project fetches the DEF before doing so."""
    jobs = yaml.safe_load(_CI_YML_PATH.read_text())["jobs"]
    assert set(_EXEMPT_JOBS) <= set(jobs), f"exempt jobs no longer exist: {set(_EXEMPT_JOBS) - set(jobs)}"
    checked, problems = _fetch_order_problems(jobs)
    # The exact set: zero or a partial set would let the check pass by finding less.
    assert set(checked) == _DEF_CONSUMER_JOBS, f"checked jobs {sorted(checked)} != {sorted(_DEF_CONSUMER_JOBS)}"
    assert not problems, "\n".join(problems)


_FAKE_PIN = "f" * 64
_GOOD_FETCH_JOB = """
jobs:
  job:
    steps:
      - run: python3 scripts/fetch_amber_assets.py
      - run: cargo test
"""

_DOWNLOAD_NEGATIVES = [
    (
        "continued curl from main",
        """
jobs:
  job:
    steps:
      - name: Fetch
        run: |
          mkdir -p src/proxide/assets/gaff/dat
          curl -sSL -o src/proxide/assets/gaff/dat/ATOMTYPE_GFF2.DEF \\
            https://raw.githubusercontent.com/Amber-MD/AmberClassic/20e92d4b44e84cc0ca84bdf7f640eba0c1d1f2ed/dat/antechamber/ATOMTYPE_GFF2.DEF
""",
    ),
    (
        "curl of a non-40-hex ref",
        """
jobs:
  job:
    steps:
      - run: curl -sSL -o x https://raw.githubusercontent.com/some-org/fork/main/ATOMTYPE_GFF2.DEF
""",
    ),
    (
        "AmberClassic named without curl",
        """
jobs:
  job:
    steps:
      - run: echo Amber-MD/AmberClassic
""",
    ),
    (
        "pinned sha256 literal in a comment",
        f"""
# {_FAKE_PIN}
jobs:
  job:
    steps:
      - run: python3 scripts/fetch_amber_assets.py
""",
    ),
]


@pytest.mark.parametrize(("label", "text"), _DOWNLOAD_NEGATIVES, ids=[c[0] for c in _DOWNLOAD_NEGATIVES])
def test_download_guard_reports_negative_controls(label: str, text: str) -> None:
    assert _direct_download_problems("wf.yml", text, _FAKE_PIN), f"not reported: {label}"


def test_download_guard_accepts_a_clean_workflow() -> None:
    assert _direct_download_problems("wf.yml", _GOOD_FETCH_JOB, _FAKE_PIN) == []


_ORDER_NEGATIVES = [
    (
        "commented-out fetch",
        """
jobs:
  job:
    steps:
      - run: |
          # python3 scripts/fetch_amber_assets.py
          cargo test
""",
    ),
    (
        "echoed fetch",
        """
jobs:
  job:
    steps:
      - run: echo python3 scripts/fetch_amber_assets.py
      - run: cargo test
""",
    ),
    (
        "fetch with if: false",
        """
jobs:
  job:
    steps:
      - if: false
        run: python3 scripts/fetch_amber_assets.py
      - run: cargo test
""",
    ),
    (
        "fetch with continue-on-error",
        """
jobs:
  job:
    steps:
      - continue-on-error: true
        run: python3 scripts/fetch_amber_assets.py
      - run: cargo test
""",
    ),
    (
        "fetch --check is not a fetch",
        """
jobs:
  job:
    steps:
      - run: python3 scripts/fetch_amber_assets.py --check
      - run: cargo test
""",
    ),
    (
        "fetch after uv sync that builds the project",
        """
jobs:
  job:
    steps:
      - run: uv sync --locked --no-dev --no-editable
      - run: python3 scripts/fetch_amber_assets.py
      - run: uv run --no-sync pytest
""",
    ),
    (
        "no fetch at all",
        """
jobs:
  job:
    steps:
      - run: cargo test
""",
    ),
]


@pytest.mark.parametrize(("label", "text"), _ORDER_NEGATIVES, ids=[c[0] for c in _ORDER_NEGATIVES])
def test_fetch_order_guard_reports_negative_controls(label: str, text: str) -> None:
    checked, problems = _fetch_order_problems(yaml.safe_load(text)["jobs"])
    assert checked == ["job"], f"job not checked: {label}"
    assert problems, f"not reported: {label}"


def test_fetch_order_guard_accepts_a_correct_job() -> None:
    checked, problems = _fetch_order_problems(yaml.safe_load(_GOOD_FETCH_JOB)["jobs"])
    assert checked == ["job"]
    assert problems == []




# Debt #2361: a malformed ATD line used to vanish silently while the rest of
# the file loaded. Synthetic content only (see module docstring).
_DEF_HEADER = "Defination begin\n------------------\n"


@pytest.mark.parametrize(
    "bad_line",
    [
        "ATD  c3    *   6   4",  # no terminating "&"
        "ATD  c3    *   &",  # fewer than 3 fields
        "ATD  c3    &",  # one token, but not the DU catch-all
        "ATD  bogus *   NOTANUM 4 &",  # atomic number does not parse
    ],
)
def test_malformed_atd_line_is_an_error(tmp_path, bad_line):
    def_path = tmp_path / "bad.DEF"
    def_path.write_text(f"{_DEF_HEADER}ATD  c3 * 6 4 &\n{bad_line}\n")
    with pytest.raises(Gaff2DefInvalidError, match="1 malformed ATD rule line"):
        gaff2.parse_gaff2_rules(def_path)


def test_du_catch_all_is_the_one_deliberate_skip(tmp_path):
    def_path = tmp_path / "du.DEF"
    def_path.write_text(f"{_DEF_HEADER}ATD  c3 * 6 4 &\nATD  DU    &\n")
    rules, _ = gaff2.parse_gaff2_rules(def_path)
    assert [r.atom_type for r in rules] == ["c3"]


# Debt #2363: malformed f8/f9 used to be silently dropped. Now they raise.


@pytest.mark.parametrize(
    "bad_f8",
    [
        "[unclosed",  # f8 with unclosed "["
        "[invalid-token]",  # f8 with non-matching token (invalid-token doesn't match pattern)
        "[2]",  # f8 with bare count (count without word)
    ],
)
def test_malformed_f8_bracket_is_an_error(tmp_path, bad_f8):
    """Test that malformed f8 bracket bodies raise Gaff2DefInvalidError (debt #2363)."""
    def_path = tmp_path / "bad_f8.DEF"
    # Insert f8 before f9 (simulated by putting it as 5th+ field): "ATD c3 * 6 4 * bad_f8"
    def_path.write_text(f"{_DEF_HEADER}ATD  c3 * 6 4 * {bad_f8} &\n")
    with pytest.raises(Gaff2DefInvalidError, match="1 malformed ATD rule line"):
        gaff2.parse_gaff2_rules(def_path)


@pytest.mark.parametrize(
    "bad_f9",
    [
        "(unclosed",  # f9 with unmatched opening "("
        "(N3)extra",  # f9 with trailing text after closing ")"
        "(XX[AR1,junk!])",  # bad token inside a neighbour's [...] (Python/Rust parity)
        "(N3(N3))",  # properly balanced nested pattern (should parse)
    ],
)
def test_malformed_f9_pattern_is_an_error(tmp_path, bad_f9):
    """Test that malformed f9 patterns raise Gaff2DefInvalidError (debt #2363)."""
    def_path = tmp_path / "bad_f9.DEF"
    # Insert f9 after f8: "ATD c3 * 6 4 * * bad_f9"
    def_path.write_text(f"{_DEF_HEADER}ATD  c3 * 6 4 * * {bad_f9} &\n")
    if bad_f9 == "(N3(N3))":
        # This one should actually parse fine
        rules, _ = gaff2.parse_gaff2_rules(def_path)
        assert len(rules) == 1
    else:
        with pytest.raises(Gaff2DefInvalidError, match="1 malformed ATD rule line"):
            gaff2.parse_gaff2_rules(def_path)


def test_text_after_f9_is_malformed(tmp_path):
    """Test that non-parenthesized text after f8 is flagged as malformed (debt #2363)."""
    def_path = tmp_path / "bad_text.DEF"
    # "JUNK" is not a valid f9 pattern (doesn't start with "(" or "*")
    def_path.write_text(f"{_DEF_HEADER}ATD  c3 * 6 4 * * JUNK &\n")
    with pytest.raises(Gaff2DefInvalidError, match="1 malformed ATD rule line"):
        gaff2.parse_gaff2_rules(def_path)
