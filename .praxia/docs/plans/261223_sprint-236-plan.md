---
title: 'Sprint 236 plan: correctness fixes, loader patch release, CHARMM spec, ConFind PR 2'
description: Requirements, acceptance commands, assumptions, order and gates for the five tracks of sprint 236.
status: active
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

- FR-1: A pKa printed for a chain terminus never names a side chain. The parser reads the group label of each PROPKA summary row and keeps only rows whose label is a side-chain group and matches the residue at that position.
- FR-2: When PROPKA ran and printed no row for a titratable side chain, the residue keeps its name, is listed with its insertion code in a new report field, and counts in `IncompleteCounts`, so `is_complete()` is false. Titratable names are ASP, GLU, HIS, LYS, CYS and TYR. A residue that arrives with a variant name (HID, HIE, HIP, ASH, GLH, LYN, CYM, CYX, TYM) keeps it and is not listed. PROPKA prints 99.99 for a bonded cysteine; that row means bonded, and the residue is never renamed from it.
- FR-3: Every residue gets its own pKa, whatever its chain id, residue number or insertion code. The temporary PDB numbers residues uniquely within one-letter chains and the wrapper maps results back. A structure that does not fit those columns is an error.
- FR-4: A non-finite pH is an error before PROPKA is called, whether or not PROPKA is installed.
- FR-5: After a mutation, hydrogens (except the backbone amide ones) are removed from every residue whose heavy atoms changed, neighbours included. The later hydrogen step places them again when `place_hydrogens` is set. Changed heavy atoms and new hydrogens are listed in `approximate_atoms`. With `place_hydrogens` off, the missing hydrogens make the result incomplete. The same holds for a residue whose final name has no force-field template, such as CYH or TYM in ff14SB: its hydrogens are not placed, and the result is incomplete. Old hydrogen positions are never kept to hide this.
- FR-6: Mutation repacking looks up HID, HIE, HIP, ASH, GLH, LYN, CYM, CYH and TYM neighbours as their standard residue and keeps their names. CYH is added to `base_residue_name()`. A cysteine with a bonded SG partner is not moved, whatever its name.
- FR-7: At the end of `run()`, `approximate_atoms` names only atoms in the returned structure, and `protonation_renames` gives each listed residue's final name and its insertion code.
- FR-8: Each PROPKA run works in its own temporary directory and removes it, so nothing is left in the caller's working directory on success or failure.

### Track 2: force-field loading in Python (backlog 7403, two PRs)

A public function `resolve_force_field_path(name)` in `loader.py` does the lookup, and `load_force_field` calls it. Rules, in order:

- FR-9: An existing file at the given path, absolute or relative to the working directory, is used as is. This is today's documented behaviour. Every name returned by `list_available_force_fields()` resolves to the file it names, unless the working directory holds a file of that name.
- FR-10: Otherwise, a name with a directory is looked up only at that path under the assets folder, as written and then with `.xml` appended to the full name. If there is no such file, the call raises and does not search elsewhere.
- FR-11: Otherwise, a bare name uses the file in the assets root if there is one, or the only match in subdirectories. Several matches raise an error that lists them. 21 shipped bare names, `tip3p` and `charmm36` among them, have several matches and no root file.
- FR-12: A name never resolves to a directory.
- FR-13: Python receives the missing-charge, missing-nonbonded, missing-bond and missing-angle lists that Rust `MDParameters` holds, with equal contents. They are fields of the `Protein` that `parse_structure` returns. The charge and nonbonded lists hold atom indices, and the chain filter in `backend.py` remaps them as it does `unparameterized_atoms`. The bond and angle lists index into `bonds` and `angles`, which the filter drops, so it sets those two lists to None, meaning not known. None is never replaced by an empty list.
- FR-14: The items of debt 4406 are corrected: the geometry-only parser raises on a file with no bonds and angles; the Lennard-Jones and Include errors name the force-field file; `CHANGELOG.md` no longer says other unsupported sections are ignored without an error, and lists the four new `ConFindError` variants of the `proxide-confind` crate (`EmptyRotamerBin`, `InvalidRotamerWeight`, `InconsistentResidueCache`, `InvalidFreedomInput`); `src/proxide/assets/README.md` and `scripts/sync_forcefields.py` no longer recommend files that raise.
- FR-19: The README and `OutputSpec` examples for `force_field` work as printed. `OutputSpec.force_field` opens a literal path, so `"protein.ff14SB.xml"` fails with "No such file" on 0.3.0. The examples pass the result of `resolve_force_field_path()`.

- FR-22: `load_force_field` never invents Lennard-Jones values. It looks an atom up by type, then by class. If neither has an entry, it raises and names the atoms. `get_charge`, `get_lj_params` and `get_gbsa_params` raise for an atom the force field does not hold. It also raises for a file with `<LennardJonesForce>` or `<Include>`: main's Rust parser already does, but the 0.3.0 parser does not, and there the class lookup would return the CHARMM placeholders (sigma 1.0, epsilon 0.0) as real values. Today the backbone N, CA and C of all 28 ff19SB amino-acid templates that use CMAP types get sigma 3.5 and epsilon 0.1, although the file gives real values by class. The Rust path used by `parse_structure` is correct.

FR-9 to FR-12 are PR 2a and touch only `loader.py`, the package's `__init__.py` (to export the new function), `tests/assets/test_forcefields.py` and `CHANGELOG.md`. FR-22 is PR 2c and touches only `loader.py`, the tests and `CHANGELOG.md`. The rest are PR 2b.

### Track 3: release 0.3.1 (backlog 7406, after PR 2a and PR 2c merge)

- FR-15: Branch `release/0.3.1`, cut from tag `v0.3.0`, contains the loader changes and tests of PR 2a and PR 2c, a CHANGELOG entry, and version changes only. The entry names the force fields that loaded the wrong file, the bare names that now raise, the ff19SB correction, and the add-on and CHARMM files that now raise. Versions are `0.3.1` in `pyproject.toml` and `0.3.1-alpha.1` in Cargo, with every path-dependency pin and both lock files moved to match.
- FR-16: The owner approves before the tag is pushed. The request says that the push uploads to PyPI and cannot be undone, and that it also publishes nine crates to crates.io as `0.3.1-alpha.1` with no code change.
- FR-20: Before that request, `ci.yml` and the `publish.yml` dry run pass on the branch, both started by hand because neither runs for a release branch. The tag predates `rust-toolchain.toml`, so these builds use the current stable compiler.
- FR-21: After the release, a PR to main carries the CHANGELOG entry and the release record, and moves main past 0.3.1. Main is `0.3.1.dev0` today, which would sort below the released version.

### Track 4: CHARMM spec (backlog 7404, no code)

- FR-17: A spec says how proxide reads the shipped CHARMM36 files correctly. It covers:
  - Lennard-Jones atom values and the separate 1-4 values, matched by type or by class;
  - `<HarmonicBondForce>` and `<HarmonicAngleForce>`, keyed by class in `charmm36_protein.xml` and by type in `openmm_bundled/charmm36.xml`;
  - the placeholder epsilon of 0 in `<NonbondedForce>`, which must never be read as a real value;
  - `<UseAttributeFromResidue>` charges, and the 1-4 scales of 1.0;
  - `<NBFixPair>` overrides, which name atoms by class in some files and by type in others;
  - Urey-Bradley terms, stored as `<AmoebaUreyBradleyForce>`; `<CMAPTorsionForce>` (debt 4369), which `prepare()` rejects today; `<PeriodicTorsionForce>` terms, by class and by type;
  - harmonic impropers, which are energy terms wherever they are stored: `<CustomTorsionForce>` in `charmm36.xml`, but Python code inside `<Script>` in `charmm36_protein.xml`, `charmm36_nowaters.xml` and `charmm36_2024.xml`. The spec reads them or refuses the file; it never drops them;
  - `<VirtualSite>` in the four- and five-point water files;
  - the three polar files (`charmm_polar_2013`, `_2019`, `_2023`), which are out of scope and refused by name because of `<DrudeForce>`. The 2013 file has no `<LennardJonesForce>`, so today's guard does not catch it;
  - `<Include>` and `<Patches>` sections: read, or refused by name;
  - residue names HSD, HSE and HSP against HID, HIE and HIP;
  - how each term reaches Python and `proxide_fixer`, and unit conversions with citations;
  - a per-term energy comparison with OpenMM, with tolerances fixed before the run.

### Track 5: ConFind PR 2 (backlog 7405, fresh sessions started by the owner)

- FR-18: Tasks 2 and 3 of `.praxia/docs/specs/261222_confind-correctness-parity-v3.md` are carried out as written there, by an operator session and then a separate clean implementer session. Task 2 ends at its own gate, the staging record. The record checker is written in Task 3, so its two commands run only then.

## Acceptance

Test names are new. Each must fail on the base commit first. The `grep` stops a filter that matches no test from passing.

- [FR-1] `cargo test -p proxide_fixer --all-features --lib sp236_propka_terminus 2>&1 | grep -E "ok\. [1-9][0-9]* passed"`
- [FR-2] `cargo test -p proxide_fixer --all-features --lib sp236_propka_no_row 2>&1 | grep -E "ok\. [1-9][0-9]* passed"`
- [FR-3] `cargo test -p proxide_fixer --all-features --lib sp236_propka_identity 2>&1 | grep -E "ok\. [1-9][0-9]* passed"`
- [FR-4] `cargo test -p proxide_fixer --all-features --lib sp236_ph_finite 2>&1 | grep -E "ok\. [1-9][0-9]* passed"`
- [FR-5] `cargo test -p proxide_fixer --all-features --lib sp236_mutation_hydrogens 2>&1 | grep -E "ok\. [1-9][0-9]* passed"`
- [FR-6] `cargo test -p proxide_fixer --all-features --lib sp236_mutation_variants 2>&1 | grep -E "ok\. [1-9][0-9]* passed"`
- [FR-7] `cargo test -p proxide_fixer --all-features --lib sp236_report_live 2>&1 | grep -E "ok\. [1-9][0-9]* passed"`
- [FR-8] `cargo test -p proxide_fixer --all-features --lib sp236_propka_no_files 2>&1 | grep -E "ok\. [1-9][0-9]* passed"`
- [FR-9] `uv run pytest tests/assets/test_forcefields.py -k listed_name_resolves_to_its_file`
- [FR-10] `uv run pytest tests/assets/test_forcefields.py -k directory_mismatch_raises`
- [FR-11] `uv run pytest tests/assets/test_forcefields.py -k bare_name`
- [FR-12] `uv run pytest tests/assets/test_forcefields.py -k never_a_directory`
- [FR-13] `uv run pytest tests/ -k missing_parameter_lists_match_rust`
- [FR-14] `cargo test -p proxide-core --lib sp236_parser 2>&1 | grep -E "ok\. [1-9][0-9]* passed"`
- [FR-14] `uv run pytest tests/assets/test_force_field_docs.py`
- [FR-22] `uv run pytest tests/assets/test_forcefields.py -k no_invented_lennard_jones`
- [FR-19] `uv run pytest tests/ -k readme_force_field_example`
- [FR-15] `git diff --exit-code --name-only v0.3.0 release/0.3.1 -- . ":(exclude)src/proxide/physics/force_fields/loader.py" ":(exclude)src/proxide/physics/force_fields/__init__.py" ":(exclude)tests/assets/test_forcefields.py" ":(exclude)CHANGELOG.md" ":(exclude)pyproject.toml" ":(exclude)uv.lock" ":(exclude)Cargo.toml" ":(exclude)Cargo.lock" ":(exclude)crates/proxide-rotlib-mosaist/Cargo.toml" ":(exclude)crates/proxide-wasm/Cargo.toml"`
- [FR-15] `uv run python scripts/check_versions.py`
- [FR-16] `git ls-remote --exit-code --tags origin v0.3.1`
- [FR-20] `gh run list --commit "$(git rev-parse release/0.3.1)" --json workflowName,conclusion | jq -e '[.[] | select(.conclusion == "success") | .workflowName] | (index("CI") != null) and (index("Publish") != null)'`
- [FR-21] `uv run --with packaging python -c "import tomllib; from packaging.version import Version as V; v = V(tomllib.load(open('pyproject.toml', 'rb'))['project']['version']); assert v.is_devrelease and v > V('0.3.1'), v"`
- [FR-21] `uv run python scripts/check_versions.py`
- [FR-17] `praxia spec lint .praxia/docs/specs/261223_charmm-nonbonded-terms.md`
- [FR-18] `uv run --no-sync python scripts/validation/check_confind_records.py --record reference-staging`
- [FR-18] `uv run --no-sync python scripts/validation/check_confind_records.py --record attribution-prefix`

## Test design

- FR-16 is a gate, not a test. The tag is pushed only after the owner's approval is written in backlog 7406; the command then confirms the tag exists.
- FR-13 is tested on the fields of the parsed `Protein`, once for a whole structure and once with a chain filter that changes the atom indices and leaves the bond and angle lists None.
- FR-14's parser tests check that the Lennard-Jones and Include errors contain the path of the file, and that a file with no bonds and angles raises.
- FR-19's test runs the README example and the `OutputSpec` docstring example in `backend.py`, both read from the files.
- FR-14's docs test checks that `CHANGELOG.md` names the four `ConFindError` variants and lacks the old sentence, and that no file the assets README or `sync_forcefields.py` calls recommended or complete raises when loaded.
- FR-22 compares every ff19SB atom with the value the XML gives for its type or class, read by the test itself. ff14SB, which is correct today, is the control. `amber/phosaa10.xml`, both `GLYCAM_06j-1.xml` copies and `charmm/charmm36_cgenff.xml` must each raise and name atoms.
- FR-17 also needs a converged adversarial review.
- The PROPKA wrapper takes the command to run as an argument inside the crate. Tests pass a stand-in script and never change `PATH`, so the existing tests of the no-PROPKA fallback keep working.
- The stand-in writes its `.pka` file to its working directory, as real PROPKA does, on success and on failure. It replays output captured from PROPKA 3.5.1 on 1CRN with residue 1 mutated to GLU, ASP and HIS. The captured files are committed as fixtures with the command that made them.
- FR-5 uses 1CRN prepared with hydrogens, then ARG10ALA. No bond is longer than 2.2 A, and every residue has all the hydrogens its template names. The unmutated structure is the control. A second case renames a neighbour of the mutation to TYM: its old hydrogens are gone and `is_complete()` is false.
- FR-9 checks the resolved path, not a successful load, because some listed files raise on purpose.
- Existing `sp_fr3_require_complete` tests are updated for the new count in FR-2.

## Assumptions

| id | text | load_bearing | status | evidence |
|----|------|--------------|--------|----------|
| A1 | `N+` and `C-` rows share `(chain, res_id)` with the side-chain row and `N+` is printed last. | yes | verified | PROPKA 3.5.1 run on 1CRN, 2026-12-23; the output becomes the FR-1 fixture |
| A2 | PROPKA prints no side-chain row for ASP1 and HIS1 in the mutated 1CRN. | yes | verified | probe output; the reason is not established |
| A3 | Bonded cysteines are named CYX before protonation runs. With `detect_disulfides` off they stay CYS, and PROPKA prints 99.99 for them. | yes | verified | `crates/proxide_fixer/src/pipeline.rs:406`; PROPKA run on 1CRN |
| A4 | `repack()` already strips and replaces hydrogens. The mutation step does not call it, so the stripping loop must be shared. | yes | verified | `crates/proxide_fixer/src/pipeline.rs:524`; `crates/proxide_fixer/src/mutate.rs:277` |
| A5 | `loader.py` is identical at `v0.3.0` and `f54185c`, so the fix applies to both. | yes | verified | `git diff v0.3.0 f54185c` is empty for the file |
| A6 | 36 of the 124 listed names miss their file: 6 reach a directory, 30 reach another file. | yes | verified | review report, defect 1 |
| A7 | At `v0.3.0` the Cargo version is `0.3.0-alpha.1`, so a tag push runs `publish-crates`. | yes | verified | `.github/workflows/publish.yml` `cargo_prerelease` check |
| A8 | `check_versions.py` requires the Cargo version to move with `pyproject.toml`, so 0.3.1 needs Cargo `0.3.1-alpha.N`, and the crates job would publish new crate versions. | yes | verified | `scripts/check_versions.py:8`; release checklist step 5 |
| A9 | The clean-room rules in the v3 spec are enough for a fresh session. | yes | verified | adversarial round 1 found order, roles and preconditions consistent |
| A10 | Renumbering residues and changing the chain letter does not change PROPKA's pKa values. | yes | verified | three numberings of 1CRN gave equal tables; giving two residues one number changed ASP43 from 3.73 to 3.57 |
| A12 | Seven shipped files that main still accepts load with default-filled Lennard-Jones values in Python. | yes | verified | 73 files loaded with proxide 0.3.0; ff19SB has 84 such atoms, all with real values by class |
| A11 | The loader change applies to `v0.3.0` without other commits from main. | yes | verified | A5; `resolve_force_field_path` is new and self-contained |

## Order and gates

1. Tracks 1, 2 and 4 start together, each in its own worktree with its own Cargo target directory. Rust builds run one at a time.
2. PR 2a goes first, then PR 2c, because Track 3 waits for both.
3. Tracks 1 and 2 both edit `CHANGELOG.md`. The second to merge takes a merge from main.
4. PR 2b and PR 2c wait for PR 2a. PR 2c edits the same files, and FR-19 uses the new function.
5. Each PR gets a review that runs the tests, then CI, then the owner's merge decision.
6. The Track 4 spec goes through an adversarial review and then to the owner as a page.
7. Track 5 starts when the owner opens the operator session. It shares no files with the other tracks.

Models: Haiku implements, Sonnet reviews, Opus takes the final audit of Track 1 and the Track 4 spec.

## Prior art

- `SystemPrep::repack()` for hydrogen replacement; `base_residue_name()` in `repack.rs` for variant names.
- `.praxia/docs/reference/261021_release-checklist.md` for the release steps.
- Probe tests from the review, kept outside the repository, are the starting point for the Track 1 tests.

## Risks

- FR-10 and FR-11 make some calls raise that used to return a file, in a patch release. The file they returned for a bare name depended on directory order. The owner accepted this on 2026-12-23.
- FR-22 makes add-on files raise that load today with invented values: `phosaa10`, the GLYCAM files and `charmm36_cgenff`. They hold atoms with no entry by type or class, so they cannot be used alone. The owner put FR-22 in 0.3.1 on 2026-12-23.
- FR-2 makes more structures report incomplete when PROPKA is installed.
- The CHARMM spec may find that Python has no place to carry NBFIX or Urey-Bradley terms, which would make the next sprint larger.

## Revision log

- 2026-12-23: first draft, before adversarial review.
- 2026-12-23, round 1 (Cursor, grok-4.7-high): REVISE, 20 objections, 6 blocking. Accepted O1 to O13, O15, O16, O18 to O20. O14 accepted in part: `OutputSpec.force_field` opens a literal path, so a listed name fails with an error and never loads a wrong file; FR-19 fixes the examples. O17 solved by passing the command in, not by isolating `PATH`. Added from our own checks: unique renumbering (A10), 99.99 rows, zero-match test filters, FR-20 and FR-21.
- 2026-12-23, round 2 (Cursor, grok-4.7-high; Track 1 and Tracks 2 to 5 reviewed separately): Track 1 ACCEPT, no objections; Tracks 2 to 5 REVISE, 6 major. All 6 accepted after checking the code. Checking the polar-file objection also turned up FR-22, which no reviewer had raised.
- 2026-12-23, round 3 (praxia's `cursor` surface, which now runs Grok Build; same model family): Track 1 REVISE, 1 major; Tracks 2 to 5 REVISE, 2 blocking and 4 major. Six accepted. One rejected: it said `ConFindError` should be `ParseError`, but the four variants are in `crates/proxide-confind/src/error.rs`; the plan now names them.
- 2026-12-23, round 4 (convergence check of the round 3 changes, same surface): ACCEPT, no objections. The reviewers read the code and ran no tests.
- 2026-12-23, owner rulings: FR-22 goes into 0.3.1; ambiguous bare names raise in 0.3.1; tracks 1, 2 and 4 start.
- 2026-12-23, from the PR review: on the 0.3.0 parser, FR-22 alone would load CHARMM files with zero Lennard-Jones energy. FR-22 now includes a guard, and `__init__.py` joins the FR-15 list.
