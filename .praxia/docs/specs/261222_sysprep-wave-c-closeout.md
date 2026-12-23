---
title: System prep Wave C closeout
description: SystemPrep::run() parameterizes the structure, runs both input and geometry gates, and returns a PreparedSystem that never shows an unknown value as zero.
status: draft
task_id: 261222_proxide-sprint
date: '261222'
---

# Spec: System prep Wave C closeout

## Goal

A caller runs `SystemPrep::run()` on a real PDB structure and gets back one object, a `PreparedSystem`. It holds the final structure, the force-field parameters and a record of what each step did. A value that proxide does not know is shown as unknown, never as zero. Anything not supported is either an error or a listed gap. It is never silent.

The work ships as two pull requests.

- PR 1 returns the `PreparedSystem` and wires both gates. It closes #5239. It is about 1,600 lines, tests included (an estimate).
- PR 2 adds the atomic system and wider support. It closes #2558. It is about 400 to 500 lines (an estimate).

## Non-goals

- Ion parameters. Ions stay unknown (see decision 1).
- New physical constants, and new bond lengths or angles. Debt 1916 (the 1.540 A CA-CB length) stays as it is.
- ACE/NME capping at chain breaks, and input that already has caps.
- Force fields with CMAP or GBSA entries.
- Modelling more than one loop in a run.
- New GLY or CYX rotlib templates.
- Merging PDBFixer's solvent box into the structure.
- Better hydrogen coordinates, and rigid-water terms.
- GAFF or GAFF2 parameters for ligands.
- Python bindings for `PreparedSystem`.

## Functional requirements

FR-1 to FR-9 are in PR 1. FR-10 is split between the two. FR-11 is in PR 2.

- FR-1: `SystemPrep::run()` returns a `PreparedSystem`.
  PR 1. The type is public, in the new file `crates/proxide_fixer/src/prepared.rs`. It holds `topology: Topology` (a clone of the final structure; the caller's borrow is still changed in place), `atoms: Vec<AtomParams>` in topology order, `bonds`, `angles`, `dihedrals`, `impropers`, the unmatched proper dihedrals, the 1-4 pairs with their resolved parameters, the nonbonded exceptions, the lists of FR-3, and `report: SystemPrepReport`. `AtomParams` has `atom_type: Option<String>`, `None` for an unknown atom. Each dihedral and improper holds its own list of terms, without the zero padding rows of `MDParameters`. A 1-4 parameter is `None` when either atom is unknown. A force field with CMAP torsions or GBSA entries returns `Err`; ff14SB has neither. Coordinates are in angstrom. Charges, sigma (nm), epsilon (kJ/mol) and bonded values keep the units of `MDParameters`. `proxide-physics` becomes a normal dependency of `proxide_fixer`. Parameterization is not behind a feature.
- FR-2: The fixer converts a `Topology` into a `ProcessedStructure` and refuses input it cannot convert exactly.
  PR 1. The new file is `crates/proxide_fixer/src/convert.rs`. Atom `i` of the result is atom `i` of the topology. It returns an error for an empty topology, a non-finite coordinate, two residues with the same (chain id, residue id, insertion code), or two atoms with the same name in one residue. `from_raw` groups by that residue key and ignores the name (`residues.rs:159`). It also returns an error when the protein residues of a chain are not in increasing (residue id, insertion code) order, the order `from_raw` sorts into. Protein residues that share a chain id but sit in more than one `Chain` entry return an error. Later entries that hold only water, ions or ligands are allowed. The converter sets `is_hetatm` for residues named as water or ion, so they are never classed as protein. The water names become one public constant in proxide-core (today a local array, `residues.rs:213`), used in both places. The ion names are the existing `is_ion` list (`solvate.rs:135`). `charges`, `radii`, `sigmas` and `epsilons` are `None`, `ter_before` is all false and `hetero_from_records` is false.
- FR-3: An unknown parameter is stored as `None`, and `is_complete()` says whether anything is missing.
  PR 1. `AtomParams` has `charge`, `sigma`, `epsilon` as separate `Option` fields, plus `atom_type` and `molecule_type`. An atom is known when charge, sigma and epsilon are `Some`. An atom in `MDParameters::unparameterized_atoms` gets `None` in all of them. That includes ions, O-only crystal waters, ligands and the element-based Lennard-Jones fallback (`md_params.rs:331`). A real zero, such as TIP3P hydrogen epsilon, is `Some(0.0)`. A bonded term with no force-field entry has `params: None`. These also make `is_complete()` false: an omitted peptide bond, a CYX with no partner, a template bond that was not emitted, a non-ion atom with no bond, a missing template atom, and a terminal residue with no terminal template. `is_complete()` covers atoms, bonds, angles, proper dihedrals and template atoms. It does not certify impropers or coordinates. `SystemPrepConfig::require_complete` (default false) makes `run()` return `Err(Incomplete { .. })` with the counts.
- FR-4: The physics crate reports every place where it would otherwise leave a silent zero.
  PR 1. `MDParameters` gains index lists for: atoms with no template charge or no nonbonded entry; bonds and angles with no parameters; proper dihedrals that matched no force-field entry; template atoms that a residue lacks; and terminal residues whose terminal template is absent. A proper dihedral whose matched terms all have k = 0 is not unmatched. A missing improper is not listed here (see FR-3). A second structure atom that claims an already claimed template atom is reported as unparameterized. An exact name match claims a template atom before the `H`/`H1` alias does; today file order decides (`md_params.rs:351-360`). The terminal template naming rule becomes a public function. Numeric outputs do not change for input without such duplicates.
- FR-5: Bonds come from force-field templates, not from interatomic distance.
  PR 1. Within a residue the bonds are the terminal-aware template's `bonds`, matched by atom name. Consecutive protein residues of one chain get a C-N bond when their CA atoms are within the existing 4.5 A threshold. Each such pair that gets no bond is listed in `PreparedSystem.omitted_peptide_bonds` and in the report. Disulfide pairs come from `DisulfideSanitizer::detect()`, not from a new copy, and get an SG-SG bond only when both residues are named CYX. A CYX with no partner is listed. Every template bond not emitted, and every non-ion atom left with no bond, is listed. A three-site water gets two O-H bonds. Water bonds and angles have `params: None` and count as missing; rigid-water support is deferred. Angles and dihedrals come from `proxide_core::forcefield::Topology::new`. Angles, dihedrals and impropers are sorted by atom index before parameterization, because they come out in hash order today.
- FR-6: Termini patching and hydrogen placement do not add atoms that are wrong or already there.
  PR 1. Chain ends are the first and last residues that have N, CA and C atoms. `detect_breaks` compares only such residues. OXT, H1, H2 and H3 are added only when absent. A proline N-terminus gets H2 and H3 only. Before step 4, and also when `patch_termini` is false, `HN` is renamed `H`. On a non-proline N-terminus `H` is then renamed `H1`, only when `H1` is absent. Hydrogen placement uses the same terminal template as parameterization. A hydrogen that cannot be placed is recorded, as are residues with no template. `Disulfide` carries the chain index and insertion code of both residues, and detection, pairing and renaming use them. The report lists every atom added by these two steps as having approximate coordinates. `pub mod sanitizers` is compiled in every build.
- FR-7: A step that the caller asked for and that cannot run returns an error.
  PR 1. The errors are: mutations without a rotamer library; a mutated residue that lacks a side-chain atom of its target type (GLY has none); `repack_sidechains = true`; `model_loops` without `seqres`; `model_loops` with more than one detected loop; `detect_disulfides`, `patch_termini`, `cap_breaks` or `assign_protonation` set while its feature is off; `build_solvation_box = true`; and `cap_breaks = true` when a break is found. The content of `seqres` is not used yet. Errors that follow from the config alone are returned before step 0. After any other `Err` the topology may be partly prepared. The four flag defaults become `cfg!(feature = ...)`, so a default config never fails for a missing feature. A default config does return `Err` on a chain break. `repack_neighbourhood` orders residues by burial count, then chain index, then residue index, and does not move a CYS or CYX whose SG is within 2.5 A of another SG. The report lists every step as `Ran`, `Disabled` or `NothingToDo`.
  PR 2 supports `repack_sidechains = true`. It errors without a library, and when a residue is still incomplete after repacking.
- FR-8: `run()` checks the backbone before it patches any terminus.
  PR 1. The C1 check (`proxide_confind::check_preconditions`) runs after loop modelling and before termini patching, on the converted structure. Any error-severity violation returns `Err` naming the residues. Warnings go into the report. A structure with no protein residue is an error. Input holding an ACE, NME, NHE or NH2 residue returns `Err`. `proxide-confind` moves from dev-dependencies to dependencies.
- FR-9: `run()` checks CHARMM internal coordinates for every protein residue type that has a template, and records the others.
  PR 1. The C3 check (`validate_and_fill_ic`) runs after solvation and before parameterization, once per residue name, on a throwaway template copy. It moves no atom. `SystemPrep::new` takes a required `&CharmmIdeals`. Names are mapped first: HID, HIE, HIP to HIS; ASH to ASP; GLH to GLU; LYN to LYS; CYM and CYX to CYS; TYM to TYR. `map_template_to_charmm_name` gains a `"GLY"` arm. No rotlib template is added. GLY and proline are `NotApplicable`. A name with no template is `NotChecked`. Neither makes `run()` fail. The report has one geometry entry per protein residue name present, and each carries `checked_as`, the CHARMM residue name actually used, so HID, HIE and HIP report `HSD`. `validate_and_fill_ic` returns an error for a residue name the CHARMM file does not contain and for a side-chain atom with no bond entry. `fully_covered()` is false for an empty checked report. Atoms that use the Engh-Huber fallback are listed.
  PR 2 looks up ILE template `CD1` as CHARMM `CD`. Until then ILE CD1 is listed as a fallback.
- FR-10: An integration test prepares real structures.
  The file is `crates/proxide_fixer/tests/wave_c_integration.rs` with `required-features = ["disulfide", "protonation", "capping"]`. All three are defaults, so the CI step `cargo test --workspace` runs it. It uses `ff14SB.xml`, `charmm36_protein.xml` and the committed rotamer library `data/rotlibs/proxide-rotlib-dunbrack2010-ccd.pb.zst`, and fails if any is missing. Every case checks that no residue has a duplicate atom name. Cases that solvate set `keep_crystal_waters = true` and `neutralize = true`.
  Case one (PR 1) is `tests/data/5awl.pdb` with THR 6 mutated to LEU. Nine waters are kept, two sodium ions are present, protein charges sum to -2 within 0.01, every protein atom is known, ASP and GLU keep their names, ions and O-only waters are unknown, and `is_complete()` is false.
  Case three (PR 1) is `crates/proxide-io/tests/data/1CRN.pdb`, not mutated, `solvate: None`. The missing bond, angle, proper, template-atom, omitted-bond and terminal-fallback lists are empty, `is_complete()` is true, three disulfides have SG-SG bonds, and protein charges sum to 0 within 0.01. PR 2 adds that `to_atomic_system()` is `Ok` and each returned charge equals `atoms[i].charge`.
  Case two (PR 2) is 1CRN with ARG 10 mutated to ALA. Three disulfides keep their SG-SG bonds, one sodium ion is present, protein charges sum to -1 within 0.01, and `is_complete()` is false.
- FR-11: `PreparedSystem::to_atomic_system()` returns an atomic system only when nothing is missing.
  PR 2. It returns `Err(Incomplete { .. })` when `is_complete()` is false. It builds on `Topology::to_atomic_system()` (`models.rs:180`) and keeps its residue, chain and unique-chain indices. It adds bonds, angles, proper dihedrals, impropers, charges, sigmas converted from nm to angstrom and epsilons converted from kJ/mol to kcal/mol, using the existing `proxide_units` factors. Coordinates stay in angstrom and `atom_mask` is 1.0. Radii are absent, because a GBSA force field is already an error. #2558 asks for an `atomic_system` field; this is a method that returns `Result`, so say so when closing it.

The step order in `run()` is: config checks, 0 mutations, 1 disulfides, 2 loops, 3 backbone check (C1) and cap rejection, `HN`/`H` renaming, 4 termini, 5 break caps, 6 protonation, 7 hydrogens, 8 repack, 9 solvation, 10 geometry check (C3), 11 conversion, bonds and parameterization.

## Acceptance

Every command expects an exact test count, so it cannot pass with zero tests. Test names start with the prefix shown. Run one cargo command at a time. A test that needs a sanitizer feature carries `#[cfg(feature = ...)]`. If a count changes, change it here in the same commit as the test.

The PR 1 lines come first. The last four lines are the PR 2 counts, which replace the PR 1 counts for the same prefix.

- [FR-1] `cargo test -p proxide_fixer --lib sp_fr1_ 2>&1 | grep -F "test result: ok. 3 passed"`
- [FR-2] `cargo test -p proxide_fixer --lib sp_fr2_ 2>&1 | grep -F "test result: ok. 8 passed"`
- [FR-3] `cargo test -p proxide_fixer --lib sp_fr3_ 2>&1 | grep -F "test result: ok. 10 passed"`
- [FR-4] `cargo test -p proxide-physics --lib sp_fr4_ 2>&1 | grep -F "test result: ok. 7 passed"`
- [FR-5] `cargo test -p proxide_fixer --lib sp_fr5_ 2>&1 | grep -F "test result: ok. 7 passed"`
- [FR-6] `cargo test -p proxide_fixer --lib sp_fr6_ 2>&1 | grep -F "test result: ok. 11 passed"`
- [FR-7] `cargo test -p proxide_fixer --lib sp_fr7_ 2>&1 | grep -F "test result: ok. 12 passed"`
- [FR-7] `cargo test -p proxide_fixer --no-default-features --lib sp_nofeat_ 2>&1 | grep -F "test result: ok. 3 passed"`
- [FR-8] `cargo test -p proxide_fixer --lib sp_fr8_ 2>&1 | grep -F "test result: ok. 4 passed"`
- [FR-9] `cargo test -p proxide-rotlib --lib sp_fr9_ 2>&1 | grep -F "test result: ok. 4 passed"`
- [FR-9] `cargo test -p proxide_fixer --lib sp_c3_ 2>&1 | grep -F "test result: ok. 5 passed"`
- [FR-10] `cargo test -p proxide_fixer --test wave_c_integration 2>&1 | grep -F "test result: ok. 2 passed"`
- [FR-11] `cargo test -p proxide_fixer --lib sp_atomic_ 2>&1 | grep -F "test result: ok. 3 passed"`
- [FR-7] `cargo test -p proxide_fixer --lib sp_fr7_ 2>&1 | grep -F "test result: ok. 18 passed"`
- [FR-9] `cargo test -p proxide-rotlib --lib sp_fr9_ 2>&1 | grep -F "test result: ok. 5 passed"`
- [FR-10] `cargo test -p proxide_fixer --test wave_c_integration 2>&1 | grep -F "test result: ok. 3 passed"`

Both PRs also need each of these to exit 0:

```bash
cargo test -p proxide_fixer
cargo test -p proxide_fixer --no-default-features
cargo test -p proxide-rotlib
cargo test -p proxide-physics
cargo test -p proxide-core
cargo hack check -p proxide_fixer --feature-powerset
cargo fmt --all -- --check
```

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
| A16 | ff14SB plus the fixes above parameterizes every atom of 1CRN and every protein atom of 5awl. Heavy atom names match the templates. The audit read the 1CRN proper torsions and found no gap, and checked bonds and angles only for the CO and S classes. Case three is feasible but not proven | yes | unverified | deferred: hydrogens and the new code do not exist yet; FR-10 tests it. Run it as soon as Task 5 compiles |
| A17 | 1CRN and 5awl pass the backbone check. An unrecorded probe on today's code gave 0 errors and 0 warnings on both inputs | yes | unverified | deferred: the spike recorder is absent from this repository; FR-10 tests it |
| A18 | Mutation, disulfides and ion placement work on these files. An unrecorded probe mutated 5awl THR 6 and 1CRN ARG 10 to ALA and to LEU: 1CRN kept 3 disulfides and got 1 sodium, 5awl kept 9 waters and got 2 sodium | yes | unverified | deferred: the spike recorder is absent from this repository; FR-10 tests it |
| A20 | ff14SB.xml has no GBSA or CMAP entry (a search of the whole file found none) | yes | verified | read: src/proxide/assets/amber/ff14SB.xml:1-6008 |
| A21 | Only dihedral terms with a k above 1e-6 are collected, so padding rows can be removed | yes | verified | read: crates/proxide-physics/src/physics/md_params.rs:661; read: crates/proxide-physics/src/physics/md_params.rs:711 |
| A22 | CharmmIdeals has private fields, so tests build it by loading a file | yes | verified | read: crates/proxide-rotlib/src/geometry/charmm_ic.rs:22-29 |
| A23 | The three sanitizer features are defaults | yes | verified | read: crates/proxide_fixer/Cargo.toml:40 |
| A24 | CI runs the workspace tests with default features | yes | verified | read: .github/workflows/ci.yml:230 |

## Prior art

- `.praxia/docs/specs/260618_system-prep-scope.md`: the system prep epic and Waves A to C.
- `.praxia/docs/specs/260910_proxide-silent-substitution-observability.md`: the rules on silent substitution.
- `crates/proxide-confind/src/precondition.rs`: the C1 check, reused as is.
- `crates/proxide-rotlib/src/geometry/ic_validate.rs`: the C3 check, extended.
- `crates/proxide_fixer/src/models.rs`: `Topology::to_atomic_system()`, which FR-11 builds on.
- `crates/proxide-physics/src/physics/md_params.rs`: the parameterizer, extended with reports.
- `src/proxide/assets/water/tip3p_standard.xml`: vendored Na and Cl parameters that cite Joung and Cheatham. Not used here.

Queries:
- praxia search over stores: "SystemPrep PreparedSystem wave_c_integration validate_and_fill_ic precondition gate"
- grep for `parameterize_structure`, `validate_and_fill_ic`, `check_preconditions`, `SystemPrep` across `crates/`

## Risks

| Risk | Mitigation |
|------|-----------|
| Case three finds a missing term or an unplaced hydrogen | Run it right after Task 5. Report the term and stop. Do not loosen the assertion. |
| PR 1 runs over the sprint | Ask the owner before using the fallback split (decision 7). |
| Strict errors reject common PDB files (caps, breaks under defaults) | No production caller exists outside tests. Give clear messages and a CHANGELOG entry. |
| Exact test counts drift during work | Change the count in the same commit as the test. |
| A structure with a chain break fails under the default config | The error says to set `cap_breaks = false`. The missing bond is then listed. |
| Ion placement ignores CYM and TYM, and ions already present (`solvate.rs:115`) | File a debt. `PreparedSystem` reports the summed charge. |
| New `MDParameters` fields change Python output | The fields are not exposed to Python. Only the duplicate-claim and exact-name rules can change `unparameterized_atoms`. |
| Parallel tasks start several Rust builds at once | Only one cargo command runs at a time. |

## Design decisions

- **D1. Unknown values are absent.** Each parameter is an `Option`, so a caller cannot read a zero by mistake. This replaces the "zeroed sigma and epsilon" wording in #2558.
- **D2. Template bonds.** Bonds follow residue and atom names, so bad hydrogen coordinates cannot create or remove a bond.
- **D3. Required CHARMM ideals.** The caller passes them, so the gate cannot be skipped by leaving an argument out.
- **D4. The geometry check does not move atoms.** No later step reads the filled template, so it is a coverage gate.
- **D5. Parameterization is always on.** `proxide-physics` is already built through `proxide_rs` (`crates/proxide_rs/Cargo.toml:23`).
- **D6. No new geometry and no new templates.** CYX is checked as CYS, and `checked_as` says so. The CHARMM `DISU` patch gives CB-SG 1.816 A against 1.818 A for the thiol, with the same CA-CB-SG angle. GLY has no side chain, so it is `NotApplicable`. The CYS template keeps its 1.540 A CA-CB value (debt 1916).
- **D7. Two pull requests.** PR 1 carries both owner decisions already made: `run()` returns a `PreparedSystem`, and both gates are wired. PR 2 adds what builds on it.

## Deferred (with triggers)

File a debt for each row.

| Deferred item | Reopen when |
|---|---|
| Cap-aware termini and correct ACE/NME/NH2 caps | A user needs a structure with a chain break or caps |
| CMAP support with chain and connectivity checks | A CMAP force field is needed |
| GBSA support | An implicit-solvent consumer needs radii |
| Multi-loop modelling and real use of `seqres` | A user needs loop modelling |
| Terminal templates for ASH, GLH, LYN, CYM | A structure has one at a chain end |
| `net_charge` ignores ions, caps, CYM and TYM | Ion placement is used on such a system |
| Uncited placed geometry (`capping.rs:158-179, 251-254`, `hydrogens.rs:174-184`) | A consumer uses these coordinates |
| Silent zeros still returned to Python (`md_params.rs:363, 620, 633`) | A Python caller reads those values |
| One atom-to-template mapping shared by the bond builder and the parameterizer | The two disagree on a real structure |
| GLY rotlib template | A consumer needs one |
| Improper parity with OpenMM (`md_params.rs:1127-1136`) | Impropers must be certified |
| Rigid-water bonds and angles | A simulation consumer needs complete water |
| Stale hydrogens on repacked neighbours (`repack.rs:706-737`; seen by reading, untested) | Input with hydrogens is repacked |
| Duplicate disulfide pairing in `mutate.rs:77-151` | Either pairing changes |
| PDBFixer box merge | A user needs a solvent box |
| Ion parameters | Decision 1 changes, or a consumer needs ions |

## Fixer Tasks

PR 1 is Tasks 0 to 6, one commit per task. Tasks 1 and 2 can be edited in parallel. Then Tasks 0, 3, 4, 5 and 6 run in that order. PR 2 is Tasks 7 and 8. Rust builds and tests run one at a time.

### What each test prefix must cover

| Prefix | Count | Tests |
|---|---|---|
| `sp_fr1_` | 3 | final topology; atom count; step statuses |
| `sp_fr2_` | 8 | order kept; empty; non-finite; duplicate residue; duplicate atom; residue order; ATOM-record water is solvent; split chain errors |
| `sp_fr3_` | 10 | ion is all `None`; TIP3P H epsilon is `Some(0.0)`; `require_complete` errors; 1-4 of an unknown atom is `None`; `atom_type` carried; no padding rows; CMAP and GBSA force fields error; a single-residue chain lists its uncovered C terminus; unpatched ends without terminal templates are listed |
| `sp_fr4_` | 7 | missing charge; missing nonbonded; missing bond or angle; unmatched proper; duplicate claim and missing template atom; terminal fallback; exact name beats alias |
| `sp_fr5_` | 7 | template bonds and sorted terms; peptide bond present and absent across a break; disulfide bond and none between two CYS; water bonds with `params: None`; unbonded atom or template bond listed; omitted peptide bond listed; unpaired CYX listed |
| `sp_fr6_` | 11 | trailing water; existing OXT; existing H1; proline N-terminus; no `H` beside `H1` to `H3`; `HN`/`H` renaming; insertion-code disulfide; unplaced H recorded; placed atoms listed as approximate |
| `sp_fr7_` | 12 | mutation without library; `repack_sidechains` errors; loops without `seqres`; solvent box; break with caps; failed mutation rebuild; two loops; SG unmoved and order fixed |
| `sp_nofeat_` | 3 | explicit request with disulfide off; with protonation off; with capping off. These replace the two feature-off tests in `pipeline.rs` |
| `sp_fr8_` | 4 | missing CA errors; no protein errors; an input ACE errors; a warning is recorded |
| `sp_fr9_` | 4 | unknown CHARMM name errors; atom with no bond errors; empty report is not covered; GLY maps to GLY |
| `sp_c3_` | 5 | HIE reports `HSD`; GLY and proline are `NotApplicable`; unknown residue is `NotChecked`; ideals lacking a present residue error; one entry per residue name |
| `sp_atomic_` | 3 | PR 2: units converted; `Err` when incomplete; residue and chain indices kept |

The `sp_fr8_` tests and the gate tests of `sp_c3_` call `run()`. `CharmmIdeals` has only a file loader, so the failing-ideals test writes a small FFXML to a temporary directory and loads it. In PR 2 the `repack_sidechains errors` test is replaced by two: repack without a library, and incomplete after repack.

### Task 0: fixer dependencies (FR-1)

**Files**: `crates/proxide_fixer/Cargo.toml`, `crates/proxide_fixer/src/lib.rs`, `Cargo.lock`
**Gate**: `cargo test -p proxide_fixer --no-default-features --lib pipeline:: 2>&1 | grep -E "test result: ok\. [1-9][0-9]* passed" && cargo tree -p proxide_fixer -e normal --depth 1 | grep -cE "proxide-(physics|confind) v" | grep -x 2`
**Scope estimate**: ~15 LOC

1. Add `proxide-physics` and `proxide-confind` as normal dependencies.
2. Compile `pub mod sanitizers` in every build.

### Task 1: rotlib geometry gate (FR-9)

**Files**: `crates/proxide-rotlib/src/geometry/charmm_ic.rs`, `crates/proxide-rotlib/src/geometry/ic_validate.rs`, `crates/proxide-rotlib/src/geometry/mod.rs`
**Gate**: `cargo test -p proxide-rotlib --lib sp_fr9_ 2>&1 | grep -F "test result: ok. 4 passed"`
**Scope estimate**: ~120 LOC

1. Add the `"GLY"` name arm.
2. Tighten `validate_and_fill_ic` and `fully_covered` as FR-9 says. Leave proline geometry alone.
3. Run the existing `geometry::` tests.

### Task 2: physics reporting (FR-4)

**Files**: `crates/proxide-physics/src/physics/md_params.rs`, `crates/proxide-physics/src/lib.rs`, `crates/proxide-core/src/processing/residues.rs`
**Gate**: `cargo test -p proxide-physics --lib sp_fr4_ 2>&1 | grep -F "test result: ok. 7 passed"`
**Scope estimate**: ~230 LOC

1. Add the report fields to `MDParameters`, and set them in both constructors.
2. Add the duplicate-claim and exact-name rules. Extract a public `terminal_template_name(base_name, is_n_term, is_c_term, ff)` that the parameterizer and the hydrogen step both call.
3. Make the solvent name list a public constant in proxide-core.

### Task 3: termini, hydrogen and disulfide fixes (FR-6)

**Files**: `crates/proxide_fixer/src/sanitizers/capping.rs`, `crates/proxide_fixer/src/sanitizers/hydrogens.rs`, `crates/proxide_fixer/src/sanitizers/disulfide.rs`, `crates/proxide_fixer/src/sanitizers/mod.rs`
**Gate**: `cargo test -p proxide_fixer --lib sp_fr6_ 2>&1 | grep -F "test result: ok. 11 passed"`
**Scope estimate**: ~260 LOC

1. Select chain ends and breaks among residues with N, CA and C, and iterate chains by index.
2. Add OXT and H1 to H3 only when absent. Skip H1 for proline. Add the `HN`/`H` renaming.
3. Use the terminal template name in the hydrogen step. Record failures and added atoms.
4. Carry chain index and insertion code in `Disulfide`.

### Task 4: conversion and PreparedSystem (FR-1, FR-2, FR-5)

**Files**: `crates/proxide_fixer/src/convert.rs`, `crates/proxide_fixer/src/prepared.rs`, `crates/proxide_fixer/src/lib.rs`, `crates/proxide_fixer/src/solvate.rs`
**Gate**: `cargo test -p proxide_fixer --lib -- sp_fr2_ sp_fr5_ 2>&1 | grep -F "test result: ok. 15 passed"`
**Scope estimate**: ~500 LOC

1. Declare the two new modules and make `is_ion` visible to the crate.
2. Write the converter, the template bond builder and the `PreparedSystem` types.
3. Keep the water model in `ParamOptions`; the default stays TIP3P.

### Task 5: pipeline wiring (FR-1, FR-3, FR-7, FR-8, FR-9)

**Files**: `crates/proxide_fixer/src/pipeline.rs`, `crates/proxide_fixer/src/repack.rs`
**Gate**: `cargo test -p proxide_fixer --lib -- sp_fr1_ sp_fr3_ sp_fr7_ sp_fr8_ sp_c3_ 2>&1 | grep -F "test result: ok. 34 passed" && cargo test -p proxide_fixer --no-default-features --lib sp_nofeat_ 2>&1 | grep -F "test result: ok. 3 passed"`
**Scope estimate**: ~450 LOC

1. Add `param_options` and `require_complete` to the config, `&CharmmIdeals` to `new`, and statuses, lists and gate results to the report.
2. Add the errors of FR-7, the C1 step, the C3 step and the final parameterization.
3. Fix the repack order and the bonded-SG guard.
4. Update the existing pipeline tests: pass ideals, and replace the two feature-off tests.

### Task 6: end-to-end test and changelog (FR-10)

**Files**: `crates/proxide_fixer/tests/wave_c_integration.rs`, `crates/proxide_fixer/Cargo.toml`, `CHANGELOG.md`
**Gate**: `cargo test -p proxide_fixer --test wave_c_integration 2>&1 | grep -F "test result: ok. 2 passed"`
**Scope estimate**: ~180 LOC

1. Add the `[[test]]` entry with the three required features.
2. Write cases one and three. No skip-on-missing-file logic.
3. Name the new errors in the CHANGELOG, including capped input and chain breaks.
4. If a term or atom is unknown where the case says it is not, report which one and stop.

### Task 7: atomic system, PR 2 (FR-11)

**Files**: `crates/proxide_fixer/src/prepared.rs`, `crates/proxide_fixer/tests/wave_c_integration.rs`
**Gate**: `cargo test -p proxide_fixer --lib sp_atomic_ 2>&1 | grep -F "test result: ok. 3 passed"`
**Scope estimate**: ~180 LOC

1. Write `to_atomic_system()` with the unit conversion.
2. Extend case three.

### Task 8: repack, ILE and case two, PR 2 (FR-7, FR-9, FR-10)

**Files**: `crates/proxide_fixer/src/pipeline.rs`, `crates/proxide_fixer/src/repack.rs`, `crates/proxide-rotlib/src/geometry/ic_validate.rs`, `crates/proxide_fixer/tests/wave_c_integration.rs`, `CHANGELOG.md`
**Gate**: `cargo test -p proxide_fixer --lib sp_fr7_ 2>&1 | grep -F "test result: ok. 18 passed" && cargo test -p proxide-rotlib --lib sp_fr9_ 2>&1 | grep -F "test result: ok. 5 passed" && cargo test -p proxide_fixer --test wave_c_integration 2>&1 | grep -F "test result: ok. 3 passed"`
**Scope estimate**: ~250 LOC

1. Support `repack_sidechains = true`.
2. Add the ILE `CD1` to `CD` lookup.
3. Add case two.

### If PR 1 runs over

Tasks 0, 1, 2 and 3 can ship first as a preparatory PR, gated on `sp_fr9_` 4, `sp_fr4_` 7, `sp_fr6_` 9 and the whole-crate tests. This delays both owner decisions, so it needs the owner's agreement.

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
  I --> K[Atomic system in PR 2, FR-11]
```

## Revision log

- r0: Initial draft.
- r1: Applied the adversarial adjudication. Split into PR 1 and PR 2. Removed new GLY and CYX templates and CMAP carriage. CMAP, GBSA, capped input and repack are errors in PR 1. Added the gap lists behind `is_complete()`, a complete 1CRN case, new test counts and the deferred debts.

## Owner rulings (2026-12-22)

These close the decisions listed below. All seven recommended options are accepted: ions stay unknown; a step that cannot run is an error; incomplete parameters return `Ok` with explicit unknowns and `require_complete` as the strict switch; a chain break with `cap_breaks` on is an error; `build_solvation_box` is an error; Engh-Huber fallbacks are listed in the report; PR 1 stays whole if it overruns.

## Decisions for the owner

All seven are open. The spec assumes the recommended option in each. Decisions 1, 4, 5 and 7 change the size of PR 1. Decisions 2, 3 and 6 do not change it much.

1. What should ions carry? Open. Changes PR 1's size.
   - Unknown, listed, no new constant. Recommended.
   - Read Na and Cl from the vendored, cited `tip3p_standard.xml`, in its own commit. This needs a way to combine two force fields, so PR 1 grows.
2. What happens when a requested step cannot run? Open.
   - Return an error. Recommended, because the project rule is to fail loudly.
   - Return `Ok` and mark the step as skipped.
3. What happens when parameters are incomplete? Open.
   - Return `Ok` with explicit unknowns, with `require_complete` as the strict switch. Recommended, because every solvated system has unknown ions under decision 1.
   - Return an error by default.
4. What happens at a chain break when `cap_breaks` is on? Open. Changes PR 1's size.
   - Return an error until capping is fixed. Recommended.
   - Fix capping now. This needs cited cap geometry, so PR 1 grows.
   - Keep the current caps and report their atoms as unknown. The NME nitrogen would still sit on another atom.
5. What happens when `build_solvation_box` is on? Open. Changes PR 1's size.
   - Return an error. Recommended.
   - Implement the PDBFixer merge now, so PR 1 grows.
6. What happens when the geometry check falls back to Engh-Huber values? Open.
   - List the atoms in the report. Recommended, since no coordinates depend on them.
   - Return an error.
7. What if PR 1 runs over the sprint? Open. Changes PR 1's size.
   - Keep PR 1 whole and let it run into the next sprint. Recommended.
   - Ship Tasks 0, 1, 2 and 3 first. PR 1 gets smaller, but both decisions already made move to a later PR.
- 2026-12-22: sp_fr3_ count 7 to 9 and the combined Task gate 27 to 29. Review of PR #124 found two chain ends that reported complete with nothing listed; each fix added one test (head 17095cc, counts reproduced by the reviewer).
- 2026-12-22: PR 2 sp_fr7_ count 9 to 13 (Task 8 gate and FR-7). Review of PR #125 found repack failing on protonation-variant names under default settings; the fix added tests (head fddd764, counts reproduced by the reviewer). The combined PR 1 filter reads 34 at that head; its PR 1 gate stays 29.
- 2026-12-23: Opus audit of PRs #124 and #125 found three blocking issues (pH ignored without PROPKA, mutation renaming unrelated cysteines, no disulfide re-detection after repack). Fixes: #124 head 73e80e4 (sp_fr3_ 10, sp_fr6_ 10, sp_fr7_ 12; combined PR 1 filter 34), #125 head 4015e3e (sp_fr7_ 18, sp_atomic_ 4). Counts reproduced by the fixer and by CI; delta reviews passed.
- 2026-12-23: sp_fr6_ gates corrected from 10 to 11. Commit 73e80e4 added the non-finite pH test after the previous entry's counts were taken, so that entry's "sp_fr6_ 10" is one short. Counted from the test names on main f54185c.
