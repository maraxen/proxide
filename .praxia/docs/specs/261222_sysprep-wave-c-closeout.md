---
title: System prep Wave C closeout
description: SystemPrep::run() parameterizes the structure, runs both input and geometry gates, and returns a PreparedSystem that never shows an unknown value as zero.
status: draft
task_id: 261222_proxide-sprint
date: '261222'
---

# Spec: System prep Wave C closeout

## Goal

A caller runs `SystemPrep::run()` on a real PDB structure and gets back one object, a `PreparedSystem`. It holds the final structure, the force-field parameters and a record of what each step did. A value that proxide does not know is shown as unknown, never as zero. A step the caller asked for either runs or returns an error. This closes backlog #2558 and #5239.

## Non-goals

- Ion parameters. Ions stay unknown in this spec (see decision 1).
- New physical constants, and new bond lengths or angles. Debt 1916 (the 1.540 A CA-CB length) stays as it is.
- Correct ACE/NME capping at chain breaks. A break that needs caps returns an error (see decision 4).
- Merging PDBFixer's solvent box into the structure.
- Better hydrogen coordinates.
- GAFF or GAFF2 parameters for ligands.
- Python bindings for `PreparedSystem`.

## Functional requirements

- FR-1: `SystemPrep::run()` returns a `PreparedSystem`.
  The type is public and lives in the new file `crates/proxide_fixer/src/prepared.rs`. It holds `topology: Topology` (a clone of the final structure; the caller's borrow is still changed in place), `atoms: Vec<AtomParams>` in the same order as the topology, `bonds`, `angles`, `dihedrals`, `impropers`, the list of unmatched proper dihedrals, the 1-4 pairs with their resolved parameters, the nonbonded exceptions, the CMAP torsions, indices and grids, and `report: SystemPrepReport`. No parameter class of `MDParameters` is dropped. A 1-4 parameter is `None` when either atom is unknown. Coordinates are in angstrom. Charges, sigma (nm), epsilon (kJ/mol) and bonded values keep the units `MDParameters` uses. It does not hold an `AtomicSystem` with charge arrays. `proxide-physics` becomes a normal dependency of `proxide_fixer`. Parameterization is not behind a feature. The `amber_ff` feature only selects the integration test.
- FR-2: The fixer converts a `Topology` into a `ProcessedStructure` and refuses input it cannot convert exactly.
  The new file is `crates/proxide_fixer/src/convert.rs`. Atom `i` of the result is atom `i` of the topology in chain, residue, atom order. It returns an error for an empty topology, a non-finite coordinate, two residues with the same (chain id, residue id, insertion code), or two atoms with the same name in one residue. The first of the two residue cases matters because `from_raw` groups by that key and ignores the residue name (`residues.rs:159`). `charges`, `radii`, `sigmas` and `epsilons` are `None`, `ter_before` is all false and `hetero_from_records` is false.
- FR-3: An unknown parameter is stored as `None` and cannot be read as a number.
  `AtomParams` has `charge`, `sigma`, `epsilon` and `gbsa` as separate `Option` fields, plus `molecule_type`. An atom in `MDParameters::unparameterized_atoms` gets `None` in all four. That includes ions, O-only crystal waters, ligands and the element-based Lennard-Jones fallback at `md_params.rs:331`. A real zero, such as TIP3P hydrogen epsilon, is `Some(0.0)`. A bonded term with no force-field entry has `params: None`. `PreparedSystem::is_complete()` is true only when nothing is missing. `PreparedSystem::to_atomic_system()` returns `Err(Incomplete { .. })` with the counts when it is false. `SystemPrepConfig::require_complete` (default false) makes `run()` return the same error.
- FR-4: The physics crate reports every place where it would otherwise leave a silent zero.
  `MDParameters` gains these index lists: atoms with no template charge, no nonbonded entry, or (when the force field has GBSA) no GBSA entry; bonds and angles with no parameters; proper dihedrals that matched no force-field entry; and per residue the template atoms that the residue lacks. A proper dihedral whose matched terms all have k = 0 is not unmatched. A missing improper is normal and is not listed. A second structure atom that claims an already claimed template atom is reported as unparameterized. The terminal template naming rule becomes a public function. Existing numeric outputs do not change for input without such duplicates.
- FR-5: Bonds come from force-field templates, not from interatomic distance.
  Within a residue the bonds are the terminal-aware template's `bonds`, matched by atom name. Consecutive protein residues of one chain get a C-N bond when their CA atoms are within the existing 4.5 A break threshold. Disulfide pairs from `DisulfideSanitizer::detect` get an SG-SG bond only when both residues are named CYX, because `detect` also matches plain CYS. A three-site water gets two O-H bonds. Ions get none. Angles and dihedrals come from `proxide_core::forcefield::Topology::new`. Hydrogen positions from the current placer are crude, so distance-based bonding is not used.
- FR-6: Termini patching and hydrogen placement do not add atoms that are wrong or already there.
  Chain ends are the first and last residues that have N, CA and C atoms, so a trailing water or ion is never treated as a terminus. `detect_breaks` compares only such residues. OXT, H1, H2 and H3 are added only when absent. A proline N-terminus gets H2 and H3 only. Hydrogen placement uses the same terminal template as parameterization (`NALA`, `CALA`), so it does not add `H` beside `H1`. A hydrogen that cannot be placed is recorded in the report, as are residues with no template. `pub mod sanitizers` is compiled in every build.
- FR-7: A step that the caller asked for and that cannot run returns an error.
  The errors are: mutations without a rotamer library; repack without a library; `model_loops` without `seqres`; `detect_disulfides`, `patch_termini`, `cap_breaks` or `assign_protonation` set while its feature is off; `build_solvation_box = true`; and `cap_breaks = true` when a break is found. The defaults of those four flags become `cfg!(feature = ...)`, so `SystemPrepConfig::default()` still works in a build without the features and only an explicit request fails. The box path returns `Ok` today although PDBFixer's output is thrown away (`solvate.rs:598`, `solvate.rs:85`). Cap placement today builds ACE on the upstream residue and puts the NME nitrogen on top of the next residue's nitrogen (`capping_groups.rs:141`, `:287`). The report lists every step as `Ran`, `Disabled` or `NothingToDo`.
- FR-8: `run()` checks the backbone before it patches any terminus.
  The C1 check (`proxide_confind::check_preconditions`) runs after loop modelling and before termini patching, on the converted structure. Any error-severity violation returns `Err` naming the residues. Warnings go into the report. A structure with no protein residue is an error, because the current function returns a clean report for it (`precondition.rs:161`). Violations on ACE, NME and NH2 residues are ignored. `proxide-confind` moves from dev-dependencies to dependencies.
- FR-9: `run()` checks that every protein residue type has CHARMM internal coordinates.
  The C3 check (`validate_and_fill_ic`) runs after solvation and before parameterization, once per residue name, on a throwaway template copy. It does not change coordinates. `SystemPrep::new` takes a required `&CharmmIdeals`, so no default data path is added to library code. rotlib gains a GLY template (N, CA, C, O, with the O entry the other templates already use), a CYX template equal to the CYS one, and a `"GLY"` arm in `map_template_to_charmm_name`. Names are mapped before the check: HID, HIE, HIP to HIS; ASH to ASP; GLH to GLU; LYN to LYS; CYM and CYX to CYS; TYM to TYR. Every report entry carries `checked_as`, the name whose CHARMM values were used, so a borrowed geometry is visible. Proline is reported as `NotApplicable`. A name with no template is reported as `NotChecked`. `validate_and_fill_ic` returns an error for a residue name the CHARMM file does not contain and for a side-chain atom with no bond entry, and `fully_covered()` is false for an empty checked report. Atoms that use the Engh-Huber fallback are listed in the report.
- FR-10: An integration test mutates, solvates and parameterizes two real structures.
  The file is `crates/proxide_fixer/tests/wave_c_integration.rs` with `required-features = ["amber_ff"]`. It uses `ff14SB.xml`, `charmm36_protein.xml` and the committed rotamer library `data/rotlibs/proxide-rotlib-dunbrack2010-ccd.pb.zst`, and fails if any is missing. Both cases set `keep_crystal_waters = true` and `neutralize = true`. Case one is `tests/data/5awl.pdb` with THR 6 mutated to LEU, so CG, CD1 and CD2 must be built: nine waters are kept, two sodium ions are present, protein charges sum to -2 within 0.01, and each kept O-only water is unknown. Case two is `crates/proxide-io/tests/data/1CRN.pdb` with ARG 10 mutated to ALA: three disulfides have SG-SG bonds, one sodium ion is present, and protein charges sum to -1 within 0.01. Both cases check that every protein atom is known, that no residue has a duplicate atom name, that ASP and GLU keep their names (protonation can differ when PROPKA is installed), that ions are unknown, and that `is_complete()` is false.

The step order in `run()` is: 0 mutations, 1 disulfides, 2 loops, 3 backbone check (C1), 4 termini, 5 break caps, 6 protonation, 7 hydrogens, 8 repack, 9 solvation, 10 geometry check (C3), 11 conversion, bonds and parameterization.

## Acceptance

Every command expects an exact test count, so it cannot pass with zero tests. Test names start with the prefix shown. Run one cargo command at a time.

- [FR-1] `cargo test -p proxide_fixer --lib sp_fr1_ 2>&1 | grep -F "test result: ok. 2 passed"`
- [FR-2] `cargo test -p proxide_fixer --lib sp_fr2_ 2>&1 | grep -F "test result: ok. 5 passed"`
- [FR-3] `cargo test -p proxide_fixer --lib sp_fr3_ 2>&1 | grep -F "test result: ok. 5 passed"`
- [FR-4] `cargo test -p proxide-physics --lib sp_fr4_ 2>&1 | grep -F "test result: ok. 6 passed"`
- [FR-5] `cargo test -p proxide_fixer --lib sp_fr5_ 2>&1 | grep -F "test result: ok. 4 passed"`
- [FR-6] `cargo test -p proxide_fixer --lib sp_fr6_ 2>&1 | grep -F "test result: ok. 5 passed"`
- [FR-7] `cargo test -p proxide_fixer --lib sp_fr7_ 2>&1 | grep -F "test result: ok. 5 passed"`
- [FR-7] `cargo test -p proxide_fixer --no-default-features --lib sp_nofeat_ 2>&1 | grep -F "test result: ok. 3 passed"`
- [FR-8] `cargo test -p proxide_fixer --lib sp_fr8_ 2>&1 | grep -F "test result: ok. 4 passed"`
- [FR-9] `cargo test -p proxide-rotlib --lib sp_fr9_ 2>&1 | grep -F "test result: ok. 5 passed"`
- [FR-9] `cargo test -p proxide_fixer --lib sp_c3_ 2>&1 | grep -F "test result: ok. 3 passed"`
- [FR-10] `cargo test -p proxide_fixer --features amber_ff --test wave_c_integration 2>&1 | grep -F "test result: ok. 2 passed"`

## Assumptions

`scripts/loop/adversarial_metrics.py` does not exist in this repository, so no spike could be recorded. One throwaway probe was built outside the repository on 261222. Its results are quoted in A17 and A18.

| id | text | load_bearing | status | evidence |
|----|------|--------------|--------|----------|
| A1 | run() has no parameterization step and returns a report only | yes | verified | read: crates/proxide_fixer/src/pipeline.rs:137 |
| A2 | from_raw groups atoms by chain, residue id and insertion code, without the residue name | yes | verified | read: crates/proxide-core/src/processing/residues.rs:159 |
| A3 | A template atom with no charge becomes charge 0.0 | yes | verified | read: crates/proxide-physics/src/physics/md_params.rs:363 |
| A4 | A bond with no parameters is stored as two zeros | yes | verified | read: crates/proxide-physics/src/physics/md_params.rs:620 |
| A5 | The element fallback sets sigma and epsilon on atoms that stay unparameterized | yes | verified | read: crates/proxide-physics/src/physics/md_params.rs:331 |
| A6 | No dependency of proxide-confind leads back to proxide_fixer, so the new dependency makes no cycle | yes | verified | read: crates/proxide-confind/Cargo.toml:30-37 |
| A7 | The CYS family maps to CHARMM CYS and any unlisted name, GLY included, maps to UNK | yes | verified | read: crates/proxide-rotlib/src/geometry/charmm_ic.rs:117-140 |
| A8 | standard_residue_template has no GLY and no CYX | yes | verified | read: crates/proxide-rotlib/src/geometry/template.rs:107-130 |
| A9 | The CHARMM protein file has a GLY residue and a CYS residue | yes | verified | read: src/proxide/assets/charmm/charmm36_protein.xml:2165; read: src/proxide/assets/charmm/charmm36_protein.xml:2289 |
| A10 | Protonation renames HIS to HIE by default | yes | verified | read: crates/proxide_fixer/src/protonation_state.rs:231 |
| A11 | Termini patching takes the last residue of a chain, water included | yes | verified | read: crates/proxide_fixer/src/sanitizers/capping.rs:61 |
| A12 | 5awl.pdb already has OXT and has waters in the protein chain | yes | verified | read: tests/data/5awl.pdb:447 |
| A13 | ACE and NME atom names from the cap step are CY, OY, CAY, NT, CAT | no | verified | read: crates/proxide_fixer/src/sanitizers/capping_groups.rs:197 |
| A14 | ff14SB has terminal, CYX, GLY, ACE and NME templates | yes | verified | read: src/proxide/assets/amber/ff14SB.xml:266 |
| A15 | The XML parser reads per-atom charges and template bonds | yes | verified | read: crates/proxide-core/src/forcefield/xml_parser.rs:228 |
| A16 | ff14SB plus the fixes above parameterizes every protein atom of 5awl and 1CRN. An inline check found that the heavy atom names of both files match the ff14SB terminal and internal templates | yes | unverified | deferred: hydrogens and the code of Tasks 1 to 4 do not exist yet; FR-10 tests it |
| A17 | 1CRN and 5awl pass the backbone check. An unrecorded probe on today's code gave 0 errors and 0 warnings on both inputs | yes | unverified | deferred: the spike recorder is absent from this repository; FR-10 tests it |
| A18 | Mutation, disulfides and ion placement work on these files. An unrecorded probe mutated 5awl THR 6 and 1CRN ARG 10 to ALA and to LEU: 1CRN kept 3 disulfides and got 1 sodium, 5awl kept 9 waters and got 2 sodium | yes | unverified | deferred: the spike recorder is absent from this repository; FR-10 tests it |
| A19 | Capping and input caps cause no false phi or psi violation on neighbouring residues | no | unverified | |

## Prior art

- `.praxia/docs/specs/260618_system-prep-scope.md`: the system prep epic and Waves A to C.
- `.praxia/docs/specs/260910_proxide-silent-substitution-observability.md`: the rules on silent substitution.
- `crates/proxide-confind/src/precondition.rs`: the C1 check, reused as is.
- `crates/proxide-rotlib/src/geometry/ic_validate.rs`: the C3 check, extended.
- `crates/proxide-physics/src/physics/md_params.rs`: the parameterizer, extended with reports.
- `src/proxide/assets/water/tip3p_standard.xml`: vendored Na and Cl parameters that cite Joung and Cheatham. Not used here.

Queries:
- praxia search over stores: "SystemPrep PreparedSystem wave_c_integration validate_and_fill_ic precondition gate"
- grep for `parameterize_structure`, `validate_and_fill_ic`, `check_preconditions`, `SystemPrep` across `crates/`

## Risks

| Risk | Mitigation |
|------|-----------|
| FR-7 turns calls that returned Ok into errors | There is no production caller outside tests. Name the change in the CHANGELOG. |
| A structure with a chain break now fails under the default config | The error says to set `cap_breaks = false`. The C-N bond is then left out. |
| Repack runs after hydrogen placement, so rebuilt side chains lack hydrogens | FR-4 lists the missing atoms, so `is_complete()` is false. |
| Net charge for ion placement ignores CYM and TYM (`solvate.rs:115`) | `PreparedSystem` reports the summed charge. File a debt item. |
| Template bonds miss a bond in a residue with no template | Its atoms are already unknown. Its peptide bonds are listed with `params: None`. |
| New `MDParameters` fields change Python output | The fields are not exposed to Python. Only the duplicate-claim rule can change `unparameterized_atoms`. |
| The new C1 check rejects structures that ran before | This is the intent. The error names each residue and atom. |
| Parallel tasks start several Rust builds at once | Only one cargo command runs at a time. Edit in parallel, build in turn. |

## Design decisions

- **D1. Unknown values are absent.** Each parameter is an `Option`. A zeroed array with a side list of bad indices lets a caller read the zero by mistake. This replaces the "zeroed sigma and epsilon" wording in #2558.
- **D2. Template bonds.** Bonds follow residue and atom names, so bad hydrogen coordinates cannot create or remove a bond.
- **D3. Required CHARMM ideals.** The caller passes them, so the gate cannot be skipped by leaving an argument out.
- **D4. The geometry check does not move atoms.** No later step reads the filled template, so it works as a coverage gate.
- **D5. Parameterization is always on.** `proxide-physics` is already built through `proxide_rs` (`crates/proxide_rs/Cargo.toml:23`).
- **D6. No new geometry.** GLY has N, CA, C and O and no CB. CYX reuses the CYS template, so it carries the same 1.540 A CA-CB value (debt 1916). The CHARMM `DISU` patch gives sulfur the class `SM`, with CB-SG 1.816 A against 1.818 A for the thiol, and the same CA-CB-SG angle. The check moves no atom, so CYX is checked as CYS and the report says so in `checked_as`. The protonation variants work the same way. `convert.rs:40` accepts GLY and CYX after this change, where it returned an error before.

## Deferred (with triggers)

| Deferred item | Reopen when |
|---|---|
| Correct ACE/NME capping and ff14SB cap atom names | A user needs to prepare a structure with a chain break |
| PDBFixer box merge | A user needs a solvent box |
| Ion parameters | Decision 1 is changed, or a simulation consumer needs ions |
| Hydrogen placement geometry | A consumer uses the hydrogen coordinates for energies |
| Move repack before hydrogen placement | `repack_sidechains` gets a real caller |

## Fixer Tasks

Tasks 1 and 2 can be edited in parallel. Then Task 0, Task 3 and Task 4 run in that order, because they edit the same crate. Task 5 follows Tasks 1 and 4. Task 6 follows Task 5. Rust builds and tests run one at a time.

### What each test prefix must cover

| Prefix | Tests |
|---|---|
| `sp_fr1_` | run returns the final topology; `atoms.len()` equals the atom count. |
| `sp_fr2_` | atom order is kept; empty; non-finite; duplicate residue key; duplicate atom name. |
| `sp_fr3_` | an ion is all `None`; TIP3P H epsilon is `Some(0.0)`; `to_atomic_system` errors when incomplete; `require_complete` errors; 1-4 parameters of an unknown atom are `None` and CMAP terms are carried. |
| `sp_fr4_` | missing charge; missing nonbonded; missing GBSA; missing bond or angle; unmatched proper; duplicate template claim and missing template atom. |
| `sp_fr5_` | template bonds; peptide bond present and absent across a break; disulfide bond, and none between two CYS; water bonds. |
| `sp_fr6_` | trailing water; existing OXT; existing H1; proline N-terminus; no `H` beside `H1` to `H3`. |
| `sp_fr7_` | mutation without library; repack without library; loops without `seqres`; solvent box; break with caps. |
| `sp_nofeat_` | explicit request with disulfide off; with protonation off; with capping off. These replace the two `cfg(not(feature = ...))` tests in `pipeline.rs` that assert `Ok`. |
| `sp_fr8_` | missing CA errors; no protein errors; an input ACE is accepted; a warning is recorded. |
| `sp_fr9_` | GLY template; CYX template; unknown CHARMM name errors; atom with no bond errors; empty report is not covered. |
| `sp_c3_` | HIE maps to HIS; proline is `NotApplicable`; an unknown residue is `NotChecked`. |

### Task 0: fixer dependencies (FR-1)

**Files**: `crates/proxide_fixer/Cargo.toml`, `crates/proxide_fixer/src/lib.rs`, `Cargo.lock`
**Gate**: `cargo test -p proxide_fixer --lib pipeline:: 2>&1 | grep -E "test result: ok\. [1-9][0-9]* passed"`
**Scope estimate**: ~15 LOC

1. Add `proxide-physics` and `proxide-confind` as dependencies.
2. Compile `pub mod sanitizers` in every build.

### Task 1: rotlib geometry gate (FR-9)

**Files**: `crates/proxide-rotlib/src/geometry/template.rs`, `crates/proxide-rotlib/src/geometry/charmm_ic.rs`, `crates/proxide-rotlib/src/geometry/ic_validate.rs`, `crates/proxide-rotlib/src/geometry/mod.rs`
**Gate**: `cargo test -p proxide-rotlib --lib sp_fr9_ 2>&1 | grep -F "test result: ok. 5 passed"`
**Scope estimate**: ~180 LOC

1. Add the GLY and CYX templates and the GLY name arm. Add no CB to GLY.
2. Tighten `validate_and_fill_ic` and `fully_covered` as FR-9 says. Keep proline geometry untouched.
3. Run the existing rotlib tests for `geometry::` too.

### Task 2: physics reporting (FR-4)

**Files**: `crates/proxide-physics/src/physics/md_params.rs`, `crates/proxide-physics/src/lib.rs`
**Gate**: `cargo test -p proxide-physics --lib sp_fr4_ 2>&1 | grep -F "test result: ok. 6 passed"`
**Scope estimate**: ~220 LOC

1. Add the report fields to `MDParameters`, and set them in both constructors.
2. Add the duplicate-claim rule. Extract a public `terminal_template_name(base_name, is_n_term, is_c_term, ff)` that `get_terminal_template_name` and the hydrogen step both call. Do not write a second copy.
3. Run all `md_params` tests.

### Task 3: termini and hydrogen fixes (FR-6)

**Files**: `crates/proxide_fixer/src/sanitizers/capping.rs`, `crates/proxide_fixer/src/sanitizers/hydrogens.rs`, `crates/proxide_fixer/src/sanitizers/mod.rs`
**Gate**: `cargo test -p proxide_fixer --lib sp_fr6_ 2>&1 | grep -F "test result: ok. 5 passed"`
**Scope estimate**: ~200 LOC

1. Select chain ends and breaks among residues with N, CA and C only, and iterate chains by index.
2. Add OXT and H1 to H3 only when absent. Skip H1 for proline.
3. Use the terminal template name in the hydrogen step and record failures in `HydrogenReport`.

### Task 4: conversion and PreparedSystem (FR-1, FR-2, FR-3, FR-5)

**Files**: `crates/proxide_fixer/src/convert.rs`, `crates/proxide_fixer/src/prepared.rs`, `crates/proxide_fixer/src/lib.rs`
**Gate**: `cargo test -p proxide_fixer --lib -- sp_fr2_ sp_fr5_ 2>&1 | grep -F "test result: ok. 9 passed"`
**Scope estimate**: ~450 LOC

1. Declare the two new modules.
2. Write the converter, the template bond builder and the `PreparedSystem` types. Build `PreparedSystem` from a `Topology`, a force field and `ParamOptions`.
3. Keep the water model in `ParamOptions`; the default stays TIP3P.

### Task 5: pipeline wiring (FR-1, FR-7, FR-8, FR-9)

**Files**: `crates/proxide_fixer/src/pipeline.rs`
**Gate**: `cargo test -p proxide_fixer --lib -- sp_fr1_ sp_fr3_ sp_fr7_ sp_fr8_ sp_c3_ 2>&1 | grep -F "test result: ok. 19 passed" && cargo test -p proxide_fixer --no-default-features --lib sp_nofeat_ 2>&1 | grep -F "test result: ok. 3 passed"`
**Scope estimate**: ~350 LOC

1. Add `param_options` and `require_complete` to the config, `&CharmmIdeals` to `new`, and the step statuses and gate results to the report.
2. Add the errors of FR-7, the C1 step, the C3 step with its name map, and the final parameterization.
3. Update the existing pipeline tests: pass ideals, and replace the two feature-off tests. Tests with an empty force field still get `Ok` with unknown values.
4. Name the tests with the `sp_` prefixes listed under Acceptance. All `sp_fr1_` and `sp_fr3_` tests are written here, with the `run()` they need.

### Task 6: end-to-end test (FR-10)

**Files**: `crates/proxide_fixer/tests/wave_c_integration.rs`, `crates/proxide_fixer/Cargo.toml`
**Gate**: `cargo test -p proxide_fixer --features amber_ff --test wave_c_integration 2>&1 | grep -F "test result: ok. 2 passed"`
**Scope estimate**: ~180 LOC

1. Add the `[[test]]` entry with `required-features`.
2. Write the two cases of FR-10. Do not use skip-on-missing-file logic.
3. If a protein atom is unknown, report which one and stop. Do not loosen the assertion.

## Diagram

```mermaid
flowchart TD
  A[Input topology] --> B[Mutate, disulfides, loops, FR-7]
  B --> C[Backbone check, FR-8]
  C --> D[Termini and hydrogens, FR-6]
  D --> E[Solvate, FR-7]
  E --> F[Geometry check, FR-9]
  F --> G[Convert and bond, FR-2 FR-5]
  G --> H[Parameterize and report, FR-4]
  H --> I[PreparedSystem with unknowns, FR-1 FR-3]
  I --> J[End-to-end test, FR-10]
```

## Revision log

- r0: Initial draft.

## Decisions for the owner

The spec is written to the recommended option in each case.

1. What should ions carry?
   - Unknown, listed, no new constant. Recommended.
   - Read Na and Cl from the vendored, cited `tip3p_standard.xml`, in its own commit. This needs a way to combine two force fields.
2. What happens when a requested step cannot run?
   - Return an error. Recommended, because the project rule is to fail loudly.
   - Return `Ok` and mark the step as skipped in the report.
3. What happens when parameters are incomplete?
   - Return `Ok` with explicit unknowns, with `require_complete` as the strict switch. Recommended, because every solvated system has unknown ions under decision 1.
   - Return an error by default.
4. What happens at a chain break when `cap_breaks` is on?
   - Return an error until capping is fixed. Recommended.
   - Fix capping in this wave. This needs cited cap geometry.
   - Keep the current caps and report their atoms as unknown. The NME nitrogen would still sit on another atom.
5. What happens when `build_solvation_box` is on?
   - Return an error. Recommended.
   - Implement the PDBFixer merge in this wave.
6. What happens when the geometry check falls back to Engh-Huber values?
   - List the atoms in the report. Recommended, since no coordinates depend on them.
   - Return an error.
