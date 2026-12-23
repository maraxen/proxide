---
title: 'Sprint 236 plan: correctness fixes, loader patch release, CHARMM spec, ConFind PR 2'
description: Requirements, acceptance commands, assumptions, order and gates for the five tracks of sprint 236.
status: draft
task_id: 261222_proxide-sprint
date: '261223'
---

# Sprint 236 plan

## Goal

Fix the wrong-answer defects found by the review in `.praxia/docs/audits/261223_opus-review-of-sprint-233.md`, get the force-field loader fix to users of proxide 0.3.0, write the spec that lets CHARMM36 load again, and run the ConFind attribution step. Base commit for tracks 1, 2 and 4: `origin/main` at `f54185c`.

## Non-goals

- Implementing CHARMM Lennard-Jones, NBFIX or Urey-Bradley parsing. This sprint writes the spec only (owner ruling 2026-12-23).
- The ConFind v3 comparison run. It waits for bathos 0.24.1.
- Choosing between the HID and HIE tautomers (backlog 2298).
- Glycine rotamers, the licence of the Mosaist-derived crates, and required CI checks.

## Functional requirements

### Track 1: SystemPrep correctness (backlog 7402, one PR)

- FR-1: A pKa printed for a chain terminus never names a side chain. The parser reads the group label of each PROPKA summary row and keeps only rows whose label is the residue's own side-chain group.
- FR-2: When PROPKA ran and printed no side-chain row for a titratable residue, the residue is listed in the report and `is_complete()` is false. The residue keeps the name it had. Titratable means ASP, GLU, HIS, LYS, CYS and TYR; a cysteine already named CYX is exempt. With `detect_disulfides` off, a bonded cysteine is still named CYS and is listed.
- FR-3: Two residues that differ only by insertion code each receive their own pKa.
- FR-4: A non-finite pH is an error before PROPKA is called, whether or not PROPKA is installed.
- FR-5: After a mutation, no hydrogen keeps a position that belonged to moved heavy atoms. Hydrogens on every residue whose heavy atoms the mutation changed are removed and, when `place_hydrogens` is set, placed again. Moved and replaced atoms are listed in `approximate_atoms`.
- FR-6: Mutation repacking treats HID, HIE, HIP, ASH, GLH, LYN, CYM and TYM neighbours as their standard residue, and keeps their names. A CYX neighbour in a disulfide is not moved.
- FR-7: `approximate_atoms` and `protonation_renames` describe only atoms and residue names present in the returned structure.
- FR-8: A PROPKA run leaves no file in the caller's working directory, on success or failure.

### Track 2: force-field loading in Python (backlog 7403, two PRs)

- FR-9: Every name returned by `list_available_force_fields()` resolves to the file it names.
- FR-10: A name with a directory resolves only to that relative path, with or without `.xml`. If no such file exists, the call raises and does not search elsewhere.
- FR-11: A bare name resolves to the file in the assets root when there is one. Otherwise it resolves to the only match in subdirectories, and raises with the list of matches when there are several.
- FR-12: A name never resolves to a directory.
- FR-13: Python receives the missing-charge, missing-nonbonded, missing-bond and missing-angle lists that Rust `MDParameters` holds.
- FR-14: The parser and documentation items of debt 4406 are corrected.

FR-9 to FR-12 are PR 2a and touch only `loader.py`, its tests and `CHANGELOG.md`. FR-13 and FR-14 are PR 2b.

### Track 3: release 0.3.1 (backlog 7406, after PR 2a merges)

- FR-15: A branch cut from tag `v0.3.0` contains the PR 2a loader change, its test, a CHANGELOG entry naming the force fields that loaded the wrong file, and version changes. It contains nothing else.
- FR-16: The owner approves before the tag is pushed. The request states that the push uploads to PyPI, that it also runs the crates.io job because the Cargo version is a pre-release, and what that job will publish.

### Track 4: CHARMM spec (backlog 7404, no code)

- FR-17: A spec covers Lennard-Jones atom and 1-4 values, NBFIX pair overrides, Urey-Bradley terms, CMAP (debt 4369), `<Include>` resolution, how each term reaches Python and `proxide_fixer`, unit conversions with citations, and a per-term energy comparison with OpenMM whose tolerances are fixed before the run.

### Track 5: ConFind PR 2 (backlog 7405, fresh sessions started by the owner)

- FR-18: Tasks 2 and 3 of `.praxia/docs/specs/261222_confind-correctness-parity-v3.md` are carried out as written there, by an operator session and then a separate clean implementer session.

## Acceptance

Test names are new; each must fail on the base commit first, except where marked as a control.

- [FR-1] `cargo test -p proxide_fixer --lib sp236_propka_terminus`
- [FR-2] `cargo test -p proxide_fixer --lib sp236_propka_no_row`
- [FR-3] `cargo test -p proxide_fixer --lib sp236_propka_icode`
- [FR-4] `cargo test -p proxide_fixer --lib sp236_ph_finite`
- [FR-5] `cargo test -p proxide_fixer --lib sp236_mutation_hydrogens`
- [FR-6] `cargo test -p proxide_fixer --lib sp236_mutation_variants`
- [FR-7] `cargo test -p proxide_fixer --lib sp236_report_live`
- [FR-8] `cargo test -p proxide_fixer --lib sp236_propka_no_files`
- [FR-9] `uv run pytest tests/assets/test_forcefields.py -k listed_name_resolves_to_its_file`
- [FR-10] `uv run pytest tests/assets/test_forcefields.py -k directory_mismatch_raises`
- [FR-11] `uv run pytest tests/assets/test_forcefields.py -k bare_name`
- [FR-12] `uv run pytest tests/assets/test_forcefields.py -k never_a_directory`
- [FR-13] `uv run pytest tests/ -k missing_parameter_lists`
- [FR-14] `cargo test -p proxide-core --lib sp236_parser`
- [FR-15] `git diff --stat v0.3.0 release/0.3.1`
- [FR-16] `git ls-remote --tags origin v0.3.1`
- [FR-17] `praxia spec lint .praxia/docs/specs/261223_charmm-nonbonded-terms.md`
- [FR-18] `uv run --no-sync python scripts/validation/check_confind_records.py --record reference-staging`
- [FR-18] `uv run --no-sync python scripts/validation/check_confind_records.py --record attribution-prefix`

FR-16 passes when the command prints nothing until the owner's approval is recorded in backlog 7406. FR-17 also needs a converged adversarial review.

## Test design

- PROPKA tests use output captured from real PROPKA on 1CRN with residue 1 mutated to GLU, ASP and HIS. A fake `propka3` placed on `PATH` replays it, so CI runs the installed-PROPKA branch.
- FR-5 uses 1CRN prepared with hydrogens, then ARG10ALA. No bond may be longer than 2.2 A. The unmutated structure is the control.
- FR-9 checks the resolved path, not a successful load, because some listed files raise on purpose.

## Assumptions

| id | text | load_bearing | status | evidence |
|----|------|--------------|--------|----------|
| A1 | `N+` and `C-` rows share `(chain, res_id)` with the side-chain row and `N+` is printed last. | yes | verified | real `.pka` output on 1CRN; `crates/proxide_fixer/src/propka_wrap.rs:26` |
| A2 | PROPKA prints no side-chain row for ASP1 and HIS1 in the mutated 1CRN. | yes | verified | probe output; the reason is not established |
| A3 | A disulfide cysteine is named CYX before protonation runs, so PROPKA's missing row for it is expected. | yes | verified | `crates/proxide_fixer/src/pipeline.rs:401-439`; true only while `detect_disulfides` is on |
| A4 | `repack()` already strips and replaces hydrogens in a way the mutation step can share. | yes | verified | `crates/proxide_fixer/src/pipeline.rs:524` |
| A5 | `loader.py` is identical at `v0.3.0` and `f54185c`, so the fix applies to both. | yes | verified | `git diff v0.3.0 f54185c` is empty for the file |
| A6 | 36 of the 124 listed names miss their file: 6 reach a directory, 30 reach another file. | yes | verified | review report, defect 1 |
| A7 | At `v0.3.0` the Cargo version is `0.3.0-alpha.1`, so a tag push runs `publish-crates`. | yes | verified | `.github/workflows/publish.yml` `cargo_prerelease` check |
| A8 | `check_versions.py` requires the Cargo version to move with `pyproject.toml`, so 0.3.1 needs Cargo `0.3.1-alpha.N`, and the crates job would publish new crate versions. | yes | verified | `scripts/check_versions.py:8`; release checklist step 5 |
| A9 | The clean-room rules in the v3 spec are complete enough for a fresh session to follow without this conversation. | yes | unverified | reviewed in the adversarial round |

## Order and gates

1. Tracks 1, 2 and 4 start together, each in its own worktree with its own Cargo target directory. Rust builds run one at a time.
2. PR 2a goes first, because Track 3 waits for it.
3. Tracks 1 and 2 both edit `CHANGELOG.md`. The second to merge takes a merge from main.
4. Each PR gets a review that runs the tests, then CI, then the owner's merge decision.
5. The Track 4 spec goes through an adversarial review and then to the owner as a page.
6. Track 5 starts when the owner opens the operator session. It shares no files with the other tracks.

Models: Haiku implements, Sonnet reviews, Opus takes the final audit of Track 1 and the Track 4 spec.

## Prior art

- `SystemPrep::repack()` for hydrogen replacement; `base_residue_name()` in `repack.rs` for variant names.
- `.praxia/docs/reference/261021_release-checklist.md` for the release steps.
- Probe tests from the review, kept outside the repository, are the starting point for the Track 1 tests.

## Risks

- FR-10 and FR-11 make some calls raise that used to return a file. That is a behaviour change in a patch release. The CHANGELOG must say so.
- FR-2 makes more structures report incomplete when PROPKA is installed.
- The CHARMM spec may find that Python has no place to carry NBFIX or Urey-Bradley terms, which would make the next sprint larger.

## Revision log

- 2026-12-23: first draft, before adversarial review.
