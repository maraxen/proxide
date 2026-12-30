---
title: proxide Release Checklist
description: Numbered steps for the proxide release procedure (cutting a release to PyPI)
status: final
task_id: 261021_proxide-stable-release-scope
date: '261021'
---

# proxide Release Checklist

Pushing a `v*` tag publishes to PyPI through `publish.yml`. Work through the steps in order.

Versioning rule: `crates.io` stays pre-release. A stable PyPI tag has a final `X.Y.Z` in `pyproject.toml`, while the Cargo workspace carries a pre-release `X.Y.Z-(alpha|beta|rc|dev).N`. `scripts/check_versions.py` (debt #2909, merged in PR #58, commit `627e7a4`) accepts exactly that relation, including `.devN` in pyproject against `-dev.N` in Cargo (`PEP440_RE` in that script).

## Cutting a release

1. Check the version relation: `python scripts/check_versions.py`. It must accept a final pyproject `X.Y.Z` with a Cargo `X.Y.Z-(alpha|beta|rc|dev).N` workspace version.
2. In `CHANGELOG.md`, rename `## [Unreleased]` to `## [<version>] - <YYYY-MM-DD>` and open a fresh empty `## [Unreleased]` above it. Check that every **Changed (behaviour)** entry is intended for this release.
3. Confirm CI is green on `main` for both `ci.yml` and `trajectory_parity.yml`. Do not tag a commit whose CI is still running or red.
4. Dry run: dispatch `publish.yml` with `workflow_dispatch` on the branch of the version PR from step 5 (open that PR first, so the dry run builds the exact versions that will be tagged), never on a tag ref. A tag ref runs the `release` job and publishes. The dry run builds all platform wheels and the sdist and publishes nothing, and it skips `verify-crates`. Confirm the wheel set and the abi3 wheels. The dry run also runs `smoke-wheels` and `smoke-sdist`, which install each artifact in a clean environment on its platform and run `scripts/smoke_wheel.py`. `release` needs both, so a failure there blocks the upload on a real tag.
5. Version PR, before tagging. Set `[project].version` in `pyproject.toml` to the release version (for example `0.1.0`). Set the Cargo workspace version to the chosen pre-release (for example `0.1.0-beta.1`). Bump every workspace path-dependency pin to match. Run `uv lock`, then `python scripts/check_versions.py`. Commit through a PR and merge it.
6. Note the merge commit SHA of the version PR on `main`.
7. Tag the merge commit and push the tag: `git tag v<version> <merge-sha>` then `git push origin v<version>`.
   **WARNING: this push is the irreversible publish.** `publish.yml` triggers on `push: tags: v*`, and its `release` job (environment `pypi`) uploads to PyPI. PyPI does not accept a re-upload of the same version, so push the tag only when the release is final. `publish-crates` runs only when the Cargo workspace version contains a `-` (pre-release). A stable PyPI tag with Cargo `X.Y.Z-beta.N` still publishes those beta crates; the PyPI release job does not depend on it. The push is irreversible unless the `pypi` environment requires a reviewer approval (check repo Settings, then Environments).
8. Optionally publish GitHub Release notes for the tag. This is informational and does not trigger `publish.yml`.
9. Verify the upload on PyPI: the wheel set covers the expected platforms, the wheels are abi3 where declared, and the sdist is present.
10. Smoke test from a clean environment: `pip install proxide==<version>` then `python -c "import proxide"`, and exercise one call from the stable surface (parse a PDB, write it back, read an XTC frame).
11. Bump the version on `main` to the next development version, in a PR. After stable `0.1.0`, set `pyproject.toml` to `0.1.1.dev0` and the Cargo workspace to `0.1.1-dev.0`, bump the path pins to match, run `uv lock`, and run `python scripts/check_versions.py`. After a pre-release tag, bump both to the next pre-release pair and run the same checks. Open a fresh `## [Unreleased]` entry if step 2 did not already.

## Crates held back from crates.io

`proxide-confind`, `proxide-rotlib` and `proxide_fixer` carry `publish = false` because they derive from CC BY-NC-SA 4.0 code (debt #1420). Do not restore them to `publish.yml` until that debt is resolved. `proxide-frag` was reviewed and found independent (`audits/261102_mosaist-derivation-map.md`), so it stays published.

## Release record

0.1.0 shipped on 2026-10-23. `CHANGELOG.md` has `## [0.1.0] - 2026-10-23`. Tag `v0.1.0` is commit `b5305dd` (`release: proxide 0.1.0 (#77)`). `pyproject.toml` on this tree is `0.1.1.dev0`. This document is the release procedure for later cuts.

0.2.0 shipped on 2026-11-04. Tag `v0.2.0` is commit `e466d30` (PR #97). Cargo workspace `0.2.0-alpha.1`. The CGenFF-bearing CHARMM XMLs still ship, by owner decision (spec 261102 D5a, 2026-11-24, superseding D5): no release is yanked on CGenFF grounds, and written clearance from the MacKerell lab is a follow-up that does not block releases (debt #3258).

0.2.1 shipped on 2026-11-13. Tag `v0.2.1` is commit `39aa781` (PR #101); publish run 43451273150 built 4 wheels plus the sdist, passed every smoke job, and also published the crates. Cargo workspace `0.2.1-alpha.1`. It adds `OutputSpec(modified_residue_typing=...)` (PR #99) and repairs the CI clippy gate (PR #100). `main` is `0.2.2.dev0` / `0.2.2-dev.0` afterwards.

0.3.0 shipped on 2026-11-24. Tag `v0.3.0` is commit `2376492` (PR #109); a `workflow_dispatch` dry run (45491701736) passed first, then publish run 45505289813 built 4 wheels plus the sdist, passed every smoke job, published the crates and created the Release. Cargo workspace `0.3.0-alpha.1`. It adds insertion codes, per-atom hetero and configurable, reported PDB/mmCIF writers (PR #103). `main` is `0.3.1.dev0` / `0.3.1-dev.0` afterwards.

0.3.1 shipped on 2026-12-25, a patch cut from `v0.3.0` on branch `release/0.3.1`, not from `main`. Tag `v0.3.1` is commit `98f9ee4`; the dry run (51661192566) passed on `200ffee`, which differs only in the release date, then publish run 51765934367 built 4 wheels plus the sdist, passed every smoke job and published the nine crates. Cargo workspace `0.3.1-alpha.1`. It backports PRs #121, #123, #127, #128 and #131 (force-field loading and improper torsions). `main` is `0.3.2.dev0` / `0.3.2-dev.0` afterwards.

The stable contract is core IO: structure parsing, formatting (Atom37, Atom14, Full), writing (PDB, mmCIF) and XTC trajectory reading. GAFF2, confind, rotlib and CCD/fixer ship as experimental. `crates.io` stays pre-release. Anything not listed as stable is provisional.

#2909, the version agreement check (`scripts/check_versions.py`), is merged (PR #58, `627e7a4`, an ancestor of `origin/main`).

These debts were listed here as gates for the first 0.1.0 release. That release is tagged, so this checklist no longer treats them as gating it: #2911, #2912, #2913, #1930, #2372, #2362, #2366, #2367, #2233, #2252, #909, #1891, #1331.

Resolved and removed from the pre-release list: #2353 and #2355 (already fixed on `main`, 2026-10-21); #2910 (this change); #2914 (publish-crates gating, PR #60 merged); #2915 (PR #57 merged).

Note, carried forward: the residual TestPyPI and trusted-publisher check stays tracked under #2914.

Update the stable and experimental split in the README if it changes. Cut later releases by the steps above.

0.3.2 shipped on 2026-12-30, from `main`. Tag `v0.3.2` is commit `e2b187f` (PR #149). The dry run (52815224995) passed on `cec6147`, which differs only in the changelog, then publish run 52836371630 built 4 wheels plus the sdist, passed every smoke job and published the crates. Cargo workspace `0.3.2-alpha.1`. It corrects force-field charges, torsions, disulfides and OpenMM exports. A fresh install from PyPI passed `scripts/smoke_wheel.py`. `main` is `0.3.3.dev0` / `0.3.3-dev.0` afterwards.
