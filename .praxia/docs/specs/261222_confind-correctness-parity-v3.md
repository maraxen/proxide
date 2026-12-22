---
title: confind correctness fixes and parity v3
description: Make confind fail on missing rotamer data, settle the glycine-position gap, attribute the v2 parity failure, and pre-register a v3 comparison.
status: draft
task_id: 261222_proxide-sprint
date: '261222'
---

# Spec: confind correctness fixes and parity v3

## Goal

`confind` stops reporting a number when it has no rotamer data to compute it from. The project owner learns why parity v2 failed, and gets a v3 comparison whose inputs, bounds and controls are fixed before it runs. This covers debts 3225, 3223, 3227 and 3255. It is written for the owner, the implementers, and the parity-paper session that will cite the result.

One early finding shapes the plan. At native glycine positions proxide places no rotamers, but the reference program does. On 1CRN the reference gives glycine residues a freedom of up to 0.923 and contact degrees of up to 0.170. These equal the v2 worst freedom delta (0.923) and the largest reference-only pair (0.170). proxide's code gives 0 in both places. This is a strong lead, not yet a measured attribution.

## Non-goals

- Debt 1916, the CA-CB bond length. CB geometry does not move during this work.
- Any claim that proxide is independent of Mosaist. A parity run shows behaviour only.
- Any edit to the v1 or v2 parity sidecars, their scripts, or their `[outcomes]`.
- Loosening any bound that v2 set.
- Adding dihedral output to the `confind` binary.

## Functional requirements

- FR-1: `confind` stops with an error when the rotamer data for a residue is missing or inconsistent.
  In `cache_residue`, each of the 18 amino acids must give at least one rotamer. Zero rotamers for one amino acid returns a new `ConFindError` naming the residue and the amino acid. A pooled count of zero is not enough, because it misses one empty bin among 18. A negative or non-finite rotamer weight is also an error, as is a library mass that is not positive. `ResidueCache::crowdedness` returns `Result<f64, ConFindError>`. It errors on `n_library == 0`, on `n_surviving > n_library` and on `omega_i > omega_lib`, and it has no clamp. These are exact comparisons, with no epsilon. `compute_freedom` also returns a `Result`. It errors on `n_library == 0`, on `n_surviving > n_library` and on more contested rotamers than survivors, replacing the zero return, the `saturating_sub` and the clamp (`freedom.rs:28`, `:32`, `:51`). A residue whose rotamers are all pruned still gives crowdedness 1, which is a real value. The consumers are `ConFind::crowdedness` (`confind.rs:414`), `ConFind::freedom` and `bin/confind.rs:66`. The binary exits non-zero and writes no output file. Its output format does not change. Both masses must also be finite. Until FR-2 lands, `ResidueCache` carries an explicit two-value state, `Rotamers` or `NativeGlycine`, set from the residue name in `evaluate_candidates`. For `NativeGlycine`, `crowdedness` returns `Ok(0.0)` and `ConFind::freedom` returns `0.0` before any count check or kernel call. Every other state goes through the checks. Sections 2.4, 2.5 and 3.8.2 of the 261102 spec are amended, because they require the zero convention.
- FR-2: `confind` builds the full 18-amino-acid rotamer set at native glycine positions, if the owner accepts decision O1.
  The contact degree is defined without knowing the sequence (261102 spec §2.1), so the native residue name should not decide which rotamers exist. The exclusion of GLY in §2.2 is about glycine as a candidate amino acid. Section 3.3 does require the current zero behaviour, so this is a spec change as well as a code change. It changes physics, so it goes in its own commit with a literature citation. If the citation cannot be confirmed, stop and ask the owner. After this change no position has an empty set on purpose, and the glycine branch from FR-1 is removed. ALA is not special-cased; the committed library has an ALA entry. PRO positions already get the full set.
- FR-3: A tracked script reports, for every residue and contact pair, how far each program combination differs.
  It runs three cells on 1CRN, 1UBQ and f2c006r13 in the v2 parity arm. Cell R is the reference program with its own library. Cell PM is proxide with that library converted by `parse_master`. Cell PD is proxide with the committed Dunbrack library. PM minus R isolates implementation, including converter loss. PD minus PM isolates the library. The reverse direction (the reference reading the Dunbrack library) is not available: no tool in this repository writes `rotlib.bin`. So the split is one-sided, and the report says so. Each residue row carries structure, residue id, amino acid, GLY and PRO flags, phi, psi, the three values and both differences. A residue with `|PD - R|` above 0.25 (freedom or crowdedness) or 0.1 (contact) is labelled `implementation`, `library`, `both` or `neither`. A part counts when its own absolute difference exceeds the same threshold. The committed `.praxia/docs/audits/261222_confind-3227-attribution.md` groups every labelled residue by amino-acid type, including `library` and `neither`, and gives each group a disposition: fixed, documented as by design, or open with a new debt.
- FR-4: The attribution run classifies every reference-only contact pair before anyone reads reference source.
  Classes, applied in this order, are: CA-CA distance above `d_cut`; touches a glycine; touches a proline; proxide computed exactly zero; other. proxide prints a pair only when its degree exceeds `--cdcut`, so a missing pair can be a computed zero rather than a skipped pair. The script computes CA-CA distance from the PDB. It runs once at the commit before FR-2 and once after. `bth` binds a sidecar by script name, so there are two thin entry scripts, `confind_attribution_prefix.py` and `confind_attribution_postfix.py`, each with its own committed sidecar and `[outcomes]`. The pre-fix hypothesis is that, with the library held fixed, every freedom difference above 0.25 is at a glycine. The post-fix hypothesis is that no residue is labelled `implementation` or `both` and no reference-only pair exceeds 0.05.
- FR-5: A separate analyst explains any difference that survives FR-2, and the implementer sees behaviour only.
  This step runs only if a reference-only pair above 0.05, or a residue labelled `implementation` or `both`, remains. The dirty analyst is a fresh session that may read Mosaist source and both codebases. It writes a sealed record with file:line in both codebases, stored outside the repository, and a behaviour report. The report may contain observable input and output behaviour, which residues are eligible, which atoms a distance is measured between, thresholds and whether they are inclusive, treatment of chain ends and gaps, a small input that shows the behaviour with its black-box output, and literature citations. It may not contain code, pseudocode, names of functions, variables, types or files from Mosaist, line numbers, control flow, data structures, source comments, or file format details. A checker who is neither the analyst nor the implementer, and who may see the source, passes or rejects the report without quoting rejected text. Only a passed report reaches the clean implementer. The clean implementer is a fresh session that reads the report, the 261102 spec and black-box outputs. It never opens the sealed record. A numeric constant seen only in the report needs a citation or an owner decision before it enters code. Each cause is then fixed, with a test that reproduces one 1CRN pair, or documented as by design. The committed result is `.praxia/docs/audits/261222_confind-3223-cause.md`: the clean report, the checker's verdict and name, and the decision. If nothing survives FR-2, the same file says so and cites the two attribution runs. This changes debt 3223's acceptance, which asks for file:line in both codebases (decision O2).
- FR-6: Parity v3 is a new script and sidecar, committed and pushed before any v3 run.
  The files are `scripts/validation/confind_blackbox_parity_v3.py` and `confind_blackbox_parity_v3.bth.toml`. The v3 script may import helpers from `confind_blackbox_parity.py` but does not edit it, because v2 loads it. Run it with `bth run -- uv run --no-sync python ...`, never `uv run bth`. Check the recorded `outcome` with `bth sql`, not the exit code. Outcomes are `pass`, `marginal` and `fail`, mutually exclusive and exhaustive. The `fail` condition wraps the gate in `COALESCE(..., false)`, so a missing metric cannot leave no outcome matched. A test feeds a result with a missing metric through bathos's own outcome evaluator, not a Python copy. Two arms are gated (decision O4): the fixed-library arm (PM) and the shipped-library arm (PD). Per-arm pass flags are reported.
- FR-7: v3 pins both programs by commit and file hash and refuses to run on a mismatch.
  The sidecar records the reference commit, binary sha256, compiler, flags and machine, and both library sha256 values. It records the proxide commit, which must be pushed, and the `confind` and `parse_master` binary sha256. Today the reference checkout is at `450816a7aaf593642f7dd9cdd95eaf5c0aaf72e9` with two uncommitted entries. The binary `testConFind` hashes to `93f942d4232c4b37630c74ccb05706f88a275e6c4aaced8d4e6296eb35330f14` and reports GCC 13.3.0 (Ubuntu 13.3.0-6ubuntu2~24.04.1). Its build flags and source commit are not established. `rotlib.bin` hashes to `edabc73f9a9e9536fa0665fcf3820dbf22b05e646271e7c0a70b3d68b7f3a0da`. The committed Dunbrack library hashes to `a923b1c046a3bf361bb43c10c7e7a04cb4ddd650da1a971b0e7e1bac9fb4eaa9`. The machine is an AMD Ryzen AI 9 HX 370 under WSL2. Under decision O3, a dirty-side operator (never a clean implementer) rebuilds the reference from a clean clone at that commit, compares it with the old binary on 1CRN, and commits `.praxia/docs/audits/261222_confind-reference-build.md` with commit, compiler, flags, machine and binary hash. The FR-5 checker reads that record before it is committed. The converted library is CC-BY-NC-SA: it is made in the run's scratch directory and never committed.
- FR-8: v3 lists every planned input and setting as graded or excluded with a reason, and counts a crash or missing value as a failure.
  Graded and seen before: 1CRN, 1UBQ (`ubiquitin_1ubq_A.pdb`), f2c006r13, and `chain_break.pdb` (chain-break check only). Graded and unseen per repository records: `lysozyme_1lyz_A`, `myoglobin_1mbn_A`, `triosephosphate_1ypi_A`, `hemoglobin_beta_2dhb_B`, `tests/data/5awl.pdb`, and `f2c008r18`, `f2c016r5_H32`, `f2c020r4_H62`, `f2c025r15_H60`. The last four are siblings of a tuned input and are labelled so. A two-chain input uses the multichain bounds. Nobody runs either program on the unseen inputs before the sidecar commit. Excluded: `tests/data/1uao.pdb` (2484 atoms for 10 residues, apparently several models, and model handling is not specified); `lysozyme_6lyz_A` (near-duplicate of 1lyz); `small.pdb` and `1DC7.pdb` (from the Mosaist test files, used to tune the earlier port). Graded settings: the v2 parity arm, the default arm, the factorial arms and the `--dclash` sweep, with `--cdcut 0.0 --incut 0.0` and reference flags `--pp --omg`. Excluded settings: `--freedommode single-threshold`, `--scope` subsets, `--sel`, and non-default `--dcont`, `--dcut`, `--taulo`, `--tauhi` (no reference equivalent has been established), and `--threads` (covered by a cargo determinism test). Each program call is its own process with a 900 s timeout. A failure is recorded and the run continues. The gate requires `n_units_ok = n_units_planned`. Finished units are reused only when input, binary, library and flag hashes match, and reuse is recorded. No missing value is replaced by a number. The inputs and unit counts are:

  | Input | Path | History | Chains | sha256 |
  |---|---|---|---|---|
  | 1CRN | `crates/proxide-io/tests/data/1CRN.pdb` | seen | single | `42199a30a0701864a2a5cc76cd7f35cc544cd0e65fbcf63e03c166543249b811` |
  | 1UBQ | `crates/proxide-tmalign/tests/data/ubiquitin_1ubq_A.pdb` | seen | single | `9838d48f5fa2c2da9eaeed0c304b2c76a023115841dbe0bc196ca501c5b4021c` |
  | f2c006r13 | `tests/validation/fixtures/tfr1/structures/f2c006r13.pdb` | seen | two | `35b33d416edc6b6991765a6b74082c9d1593a2cce68b42c4412e9b89d0a10ab9` |
  | 1LYZ | `crates/proxide-tmalign/tests/data/lysozyme_1lyz_A.pdb` | unseen | single | `e5c4b40b035aaddc9da007699ba3733332205a3ce047ddd31a30367b5e42c30e` |
  | 1MBN | `crates/proxide-tmalign/tests/data/myoglobin_1mbn_A.pdb` | unseen | single | `436eafc2d208a73771231ac861bcbc1a5d70bc03f06dfec749604b75f4f8f29c` |
  | 1YPI | `crates/proxide-tmalign/tests/data/triosephosphate_1ypi_A.pdb` | unseen | single | `c4d347ca8e645f2a78bbe8d2055b3eafbad7b1f875b82f34560fc5db7725d60a` |
  | 2DHB-B | `crates/proxide-tmalign/tests/data/hemoglobin_beta_2dhb_B.pdb` | unseen | single | `b912259b99ddbaf8fceb0c324017777d874cca8be18c86d4feffc06d15dfaa35` |
  | 5AWL | `tests/data/5awl.pdb` | unseen | single | `a7ca2d14d01d297397be01bacbc81ea343faa36b7b34ca564a5174c6b6fc2ccb` |
  | f2c008r18 | `tests/validation/fixtures/tfr1/structures/f2c008r18.pdb` | unseen sibling | two | `cc6c71cbd338809d5def07d78e9a609b418e422852cafad714c0b76dfea0e001` |
  | f2c016r5 | `tests/validation/fixtures/tfr1/structures/f2c016r5_H32.pdb` | unseen sibling | two | `816fd52830793b5b600dacc831ba0ab6fc455911032fa0dd4f9e9820680cc073` |
  | f2c020r4 | `tests/validation/fixtures/tfr1/structures/f2c020r4_H62.pdb` | unseen sibling | two | `0802ec32057fa83af2302a9b03fbaf087a45b34e8edd375524a64bfbb4a0e1b2` |
  | f2c025r15 | `tests/validation/fixtures/tfr1/structures/f2c025r15_H60.pdb` | unseen sibling | two | `c6004dd2bf964c98f30880e4513c44c1ec38d8acd6875b13c1afa2c1de78d5fd` |
  | chain_break | `crates/proxide_fixer/tests/data/chain_break.pdb` | seen | check only | `0c26cd14bd94de94b28fc9f1a4388074f8a15af889e1f061c3f534fbd1694249` |

  | Arm | Structures | Reference runs | proxide runs |
  |---|---|---|---|
  | parity, PM and PD | the 12 parity structures | 12 | 24 |
  | default, PM and PD | 1CRN, 1UBQ | 0 (reuses parity) | 4 |
  | factorial, PD only | 1CRN, 1UBQ | 0 | 4 |
  | `--dclash` sweep, PD only | 1CRN | 0 | 8 |
  | chain break, default flags, PD only | chain_break | 1 | 1 |
  | broken variants, PM only | 1CRN | 0 | 2 |

  `n_units_planned` is 56: 13 reference runs and 43 proxide runs. `tests/data/1crn.pdb` differs from the 1CRN file above and is excluded. The v2 input directory no longer exists, so which 1CRN file v2 read is not established.
- FR-9: v3 bounds are fixed before the run, are never looser than v2's, and compare omega with a wrap-aware difference.
  Single-chain inputs use v2's 1CRN bounds and two-chain inputs use v2's multichain bounds, tight and marginal. Before the sidecar is committed, the reference is run five times on the three seen structures by `confind_reference_repeat.py` with its own committed sidecar, and the largest run-to-run difference per metric is recorded. The stated basis is: v2's bounds, set with v1 medians in view, not loosened; plus the measured repeat variation. If variation exceeds a bound's size, stop and ask the owner. The omega term is `max |wrap(a - b)| <= 0.01` degrees, where wrap maps to [-180, 180). It replaces both the sign product (`confind_blackbox_parity.py:926`) and the unwrapped maximum (`:924`). The repeat step checks the reference's printed omega precision; if it has fewer than three decimals, amend the tolerance before the commit. Skipped 999 values are counted and `n_omega_compared >= 1` is required. A negated omega table must fail the same term. This term tests the reference and the harness only; proxide's omega is pinned by `test_1crn_dihedral_reference.rs`.
- FR-10: v3 requires two deliberately broken proxide variants to fail a named term.
  Variant one is the current binary run with `--dcont 3.3`; its 1CRN median contact delta must exceed the tight bound. Variant two is the binary built from the commit before FR-2, a real past defect; its 1CRN maximum freedom delta must exceed the marginal bound. Both use the fixed library. Before the sidecar commit, variant one is calibrated on 1CRN, a seen input. If 3.3 does not exceed the bound, choose a value that does and record both the value and the trial. If O1(a) is not taken, variant two does not exist; it is replaced by `--dclash 3.5`, required to push the 1CRN median crowdedness delta past the marginal bound, calibrated the same way. Each is an invariant: if a variant passes, the outcome is `fail`. The report also says whether the real binary passes the same term, because a control is uninformative when both fail it.
- FR-11: The v3 record states what came before it and what it cannot show.
  The sidecar lists these prior comparisons. v1: `a7977b62` (error), `051f9ced`, `c2ebd50b` and `ea7e91ff` (pass). v2: `7a79724a` and `ec9a9a76` (fail, both on a dirty tree). Before the clean room, the port was compared on `small.pdb` and `1DC7.pdb`. It names 1CRN, 1UBQ, f2c006r13 and `chain_break.pdb` as seen, and the attribution runs of FR-3 as further looks. It carries this sentence: "The 261102 separation was done by writing the specification from literature and public Rust signatures (spec 261102 §1.1); 11 report files in `.praxia/subagent_outputs` dated 2026-11-02 to 11-04 mention the clean room, no session transcript from those days was found, and the separation is described, not enforced." The sidecar lists the 11 file names. What was searched: this project's Claude Code log folder, whose oldest transcript is dated 2026-11-23; and files under `~/.gemini` dated 11-01 to 11-05, none of which names the 261102 spec or task. Other places were not searched. It states that parity shows behaviour and makes no independence claim. It states that bathos 0.23.1 ran it. bathos 0.24.1 is unreleased. Its source checkout holds two commits past 0.24.0 (a same-repository in-house reference fix and a performance change). v3 uses a plain `[outcomes]` sidecar with an external reference binary, so nothing here depends on 0.24.1.

## Acceptance

- [FR-1] `cargo test -p proxide-confind --test test_empty_library`
- [FR-2] `cargo test -p proxide-confind --test test_glycine_positions`
- [FR-3] `uv run --no-sync pytest tests/validation/test_confind_attribution.py -k cells`
- [FR-3] `uv run --no-sync python scripts/validation/check_confind_records.py --record attribution-prefix && test -f .praxia/docs/audits/261222_confind-3227-attribution.md`
- [FR-4] `uv run --no-sync pytest tests/validation/test_confind_attribution.py -k pairs`
- [FR-4] `uv run --no-sync python scripts/validation/check_confind_records.py --record attribution-postfix`
- [FR-5] `test -f .praxia/docs/audits/261222_confind-3223-cause.md`
- [FR-6] `git diff --exit-code origin/main -- scripts/validation/confind_blackbox_parity.py scripts/validation/confind_blackbox_parity.bth.toml scripts/validation/confind_blackbox_parity_v2.py scripts/validation/confind_blackbox_parity_v2.bth.toml && uv run --no-sync pytest tests/validation/test_confind_blackbox_parity_v3.py -k outcomes`
- [FR-6] `uv run --no-sync python scripts/validation/check_confind_records.py --record parity-v3`
- [FR-7] `test -f .praxia/docs/audits/261222_confind-reference-build.md`
- [FR-7] `uv run --no-sync pytest tests/validation/test_confind_blackbox_parity_v3.py -k pins`
- [FR-8] `uv run --no-sync pytest tests/validation/test_confind_blackbox_parity_v3.py -k inputs`
- [FR-9] `uv run --no-sync pytest tests/validation/test_confind_blackbox_parity_v3.py -k "bounds or omega"`
- [FR-9] `uv run --no-sync python scripts/validation/check_confind_records.py --record reference-repeat`
- [FR-10] `uv run --no-sync pytest tests/validation/test_confind_blackbox_parity_v3.py -k broken`
- [FR-11] `uv run --no-sync pytest tests/validation/test_confind_blackbox_parity_v3.py -k disclosures`

`check_confind_records.py` reads the bathos record. It passes only if the outcome was evaluated (`pass`, `marginal` or `fail`, never `unknown` or `error`), the tree was clean, and the sidecar commit is older than the run. A v3 `fail` still counts as a completed run. Tracked runs are made from a clean detached checkout.

## Assumptions

| id | text | load_bearing | status | evidence |
|----|------|--------------|--------|----------|
| A1 | The committed Dunbrack library has all 18 amino acids proxide sums over, and every backbone bin holds at least one rotamer with a finite, non-negative probability and a positive sum. | yes | verified | spike: S1 |
| A2 | The reference program places sidechain rotamers at native glycine positions: on 1CRN it reports non-zero freedom and non-zero contact degrees for glycine residues. | yes | verified | spike: S2 |
| A3 | proxide loads the reference library after conversion with parse_master and runs to completion on 1CRN. | yes | verified | spike: S3 |
| A4 | proxide gives a native glycine an empty rotamer set. | yes | verified | read: crates/proxide-confind/src/cache.rs:233 |
| A5 | proxide prints a contact only when its degree exceeds the cutoff, so a missing pair may be a computed zero. | yes | verified | read: crates/proxide-confind/src/parallel.rs:196 |
| A6 | The 261102 spec currently requires zero sidechain atoms and zero crowdedness for a glycine residue. | yes | verified | read: .praxia/docs/specs/261102_clean-room-functional-specification-proxide-confind-proxide-rotlib-and-proxide_fixer.md:532 |
| A7 | The published contact-degree definition is independent of native residue identity, including at glycine positions. | yes | unverified | deferred: the papers were not read in this session; the FR-2 implementer or owner must confirm the citation before the commit |
| A8 | The converted library keeps probabilities and coordinates faithfully enough that PM minus R mostly reflects implementation. | yes | unverified | deferred: the clean side cannot read the reference format; FR-3 reports converter loss as part of implementation and the FR-5 analyst can check it |
| A9 | Glycine positions explain most of the v2 freedom tails and many reference-only pairs; on 1CRN they can explain at most 37 of 50. | no | unverified | |
| A10 | Repeated reference runs give identical output. | yes | unverified | deferred: measured by the FR-9 repeat run before the sidecar commit |
| A11 | The existing omega check uses a sign product and an unwrapped difference. | yes | verified | read: scripts/validation/confind_blackbox_parity.py:924-926 |
| A12 | The reference binary can be rebuilt from its checkout with recorded flags. | no | unverified | |

The three spikes live in `.praxia/spikes/261222_confind-correctness-parity-v3/`. They are exploratory and no number from them may be cited as a result. S2 ran on `crates/proxide-io/tests/data/1CRN.pdb`. S3 checked exit status and line counts only, and compared no values.

## Prior art

- `scripts/validation/confind_blackbox_parity.py`: the v1 and v2 harness, with stamped reuse.
- `scripts/validation/confind_blackbox_parity_v2.bth.toml`: the failed pre-registration; its bounds are v3's ceilings.
- `crates/proxide-rotlib-mosaist/src/bin/parse_master.rs`: converts `rotlib.bin` to protobuf. Clean agents run it and do not edit or study it.
- `crates/proxide-confind/tests/test_1crn_dihedral_reference.rs`: the proxide-side omega check.
- `.praxia/docs/specs/261102_clean-room-functional-specification-proxide-confind-proxide-rotlib-and-proxide_fixer.md`: the clean specification.

Queries:
- `git ls-files | grep -iE 'confind|parity'`
- `praxia search "crowdedness library surv lib dihedral omega"` over stores
- `bth sql` over runs whose command mentions confind

## Risks

| Risk | Mitigation |
|------|-----------|
| FR-2 changes every contact, crowdedness, freedom and interference value near glycines, and downstream users see new numbers | Own commit, changelog note, citation; revert that one commit to roll back |
| FR-1 changes public signatures (`crowdedness`, `compute_freedom`) | All callers are in this workspace; build with `--all-targets`; note it in the changelog |
| FR-2 is adopted only to match the reference | It needs a literature basis (A7); without one, stop at O1 |
| Clean-room contamination through the analyst report or shared disk | Fresh sessions, a separate checker, sealed record outside the repo; described, not enforced |
| v3 still fails after the fixes | Report it as failed; no bound changes; any change is a new pre-registered version |
| v3 cost on larger structures is unknown | Time f2c006r13 once first; if the total passes 10 minutes, move to titanix with the same pins |
| An error now fires on some user library | The error names residue and amino acid; the committed library has no empty bin (S1) |
| Converted library output leaks into the repo | Made only in scratch; never staged |

## Design decisions

- **D1. Raise in `cache_residue`.** The error fires where the data is first known to be missing, as the project rules require. The checks in `crowdedness` and `compute_freedom` guard caches built by hand.
- **D2. Attribution before reading source.** A clean-side black-box run is cheap and may remove most of the question.
- **D3. A new harness file for v3.** Editing the shared v2 module would change what v2 means.
- **D4. Two broken variants.** A synthetic one shows the gate can see a parameter change; a historical one shows it can see a real defect.
- **D5. Both libraries gated.** Gating only the fixed library would narrow the claim v2 made.

## Deferred (with triggers)

| Deferred item | Reopen when |
|---|---|
| CA-CB length (debt 1916) | v3 has a recorded outcome |
| A writer for `rotlib.bin` so the reference can read the Dunbrack library | PM and PD differences remain unexplained and the owner wants a two-sided split |
| Enforced separation with bathos clean-room read-deny | The owner picks it under O5 |
| Dihedral output from `confind` | A parity claim about omega is wanted |

## Fixer Tasks

The owner answers O1 to O4 before the first attribution run, so the gated library is not chosen after seeing which passes. Order is task 1, task 2 (pre-fix run), task 3, task 2 (post-fix run and audit), the FR-5 step, then task 4. Only one Rust build runs at a time. No agent in tasks 1 to 4 opens Mosaist source, `proxide-rotlib-mosaist` source, any divergence notes, or `/tmp/mosaist_scratch`. Cargo runs are narrow (`-p`), and attribution and parity runs never exceed the limits in Risks. Spec `.praxia/docs/specs/261102_...` is edited by tasks 1 and 3 only, one after the other.

### Task 1: Typed errors for missing rotamer data (FR-1)

**Files**: `crates/proxide-confind/src/cache.rs`, `crates/proxide-confind/src/freedom.rs`, `crates/proxide-confind/src/confind.rs`, `crates/proxide-confind/src/error.rs`, `crates/proxide-confind/tests/test_empty_library.rs`, `crates/proxide-confind/tests/test_freedom.rs`, `crates/proxide-confind/tests/test_options.rs`, `crates/proxide-confind/tests/test_options_kernel.rs`, `.praxia/docs/specs/261102_clean-room-functional-specification-proxide-confind-proxide-rotlib-and-proxide_fixer.md`
**Gate**: `cargo test -p proxide-confind && cargo build -p proxide-confind --all-targets`
**Scope estimate**: ~200

1. Write failing tests: one empty amino-acid bin, `n_surviving > n_library`, `omega_i > omega_lib`, a NaN weight, and a fully pruned residue that still gives 1.
2. Add the error variants and the checks. Remove both clamps and the `saturating_sub`.
3. Update the tests that assert the zero convention (`test_freedom.rs:39`, the unit test in `freedom.rs`). At `test_options_kernel.rs:253`, assert `Ok(0.0)` for residue name GLY and an error for any other name with no candidates.
4. Amend the spec sections and commit.

### Task 2: Attribution script and two pre-registered runs (FR-3, FR-4)

**Files**: `scripts/validation/confind_attribution.py`, `scripts/validation/confind_attribution_prefix.py`, `scripts/validation/confind_attribution_prefix.bth.toml`, `scripts/validation/confind_attribution_postfix.py`, `scripts/validation/confind_attribution_postfix.bth.toml`, `scripts/validation/check_confind_records.py`, `tests/validation/test_confind_attribution.py`, `.praxia/docs/audits/261222_confind-3227-attribution.md`
**Gate**: `uv run --no-sync pytest tests/validation/test_confind_attribution.py`
**Scope estimate**: ~350

1. Take every binary, library, input and output location as an argument or environment variable, with no default.
2. Test the labelling and pair classes on synthetic tables, including one that must be `neither`.
3. Commit both entry scripts and sidecars. Run the pre-fix pair at the commit after task 1 (numbers unchanged from today) and record the run id.
4. After task 3, run the post-fix pair, record the run id and write the attribution audit.

### Task 3: Full rotamer set at glycine positions (FR-2)

**Files**: `crates/proxide-confind/src/cache.rs`, `crates/proxide-confind/tests/test_glycine_positions.rs`, `crates/proxide-confind/tests/test_options_kernel.rs`, `crates/proxide-confind/README.md`, `.praxia/docs/specs/261102_clean-room-functional-specification-proxide-confind-proxide-rotlib-and-proxide_fixer.md`
**Gate**: `cargo test -p proxide-confind`
**Scope estimate**: ~80

1. Start only after the owner answers O1 and the citation is confirmed, and after the pre-fix run of task 2.
2. Test that a glycine and an alanine at the same backbone give the same library count and the same crowdedness on a synthetic helix.
3. Remove the `NativeGlycine` state, make `test_options_kernel.rs:253` expect an error for every name, update `README.md:79` and spec §3.3, and commit alone.

### Task 4: Parity v3 script, sidecar and run (FR-6, FR-7, FR-8, FR-9, FR-10, FR-11)

**Files**: `scripts/validation/confind_blackbox_parity_v3.py`, `scripts/validation/confind_blackbox_parity_v3.bth.toml`, `scripts/validation/confind_reference_repeat.py`, `scripts/validation/confind_reference_repeat.bth.toml`, `tests/validation/test_confind_blackbox_parity_v3.py`, `.praxia/docs/audits/261222_confind-reference-build.md`
**Gate**: `uv run --no-sync pytest tests/validation/test_confind_blackbox_parity_v3.py tests/validation/test_confind_blackbox_parity_harness.py`
**Scope estimate**: ~600

1. Start after the FR-5 record exists.
2. Write the harness. Test the outcome partition with a missing metric, a crashed unit and each broken variant.
3. Have the dirty-side operator rebuild the reference and write its record. Then run the reference repeat measurement, calibrate variant one, and fill in the basis text.
4. Push the proxide commit, build binaries, record hashes, commit and push the sidecar.
5. Run once through `bth`, then check `outcome` with `bth sql`.

## Diagram

```mermaid
flowchart TD
  A[Error on missing rotamer data, FR-1] --> B[Attribution run before the glycine fix, FR-3 FR-4]
  B --> C[Full rotamers at glycine positions, FR-2]
  C --> D[Attribution run after the fix, FR-3 FR-4]
  D --> E{Anything left?}
  E -->|yes| F[Analyst report, checked, then clean fix, FR-5]
  E -->|no| G[Record that nothing is left, FR-5]
  F --> H[Commit v3 pins, inputs, bounds and controls, FR-6 FR-7 FR-8 FR-9 FR-10 FR-11]
  G --> H
  H --> I[One tracked v3 run]
```

## Revision log

- r0: Initial draft.

## Decisions for the owner

- **O1. Glycine positions.** (a) Recommended: place the full 18-amino-acid set, after the citation is confirmed. (b) Keep zero and document it as by design; v3 will very likely fail on freedom. (c) Print "not applicable" for glycine; this changes the output format and still differs from the reference.
- **O2. Where file:line for debt 3223 goes.** (a) Recommended: only in the sealed record outside the repo, with a behaviour-only report committed. (b) Both codebases' file:line in the repo; this exposes the clean side. Please also name the directory for the sealed record.
- **O3. Reference binary.** (a) Recommended: rebuild from a clean clone with recorded flags and compare with the old binary. (b) Pin the existing binary by hash and state that flags and source commit are unknown.
- **O4. Which library v3 gates.** (a) Recommended: both. (b) Fixed library only, which narrows the claim. (c) Shipped library only, which again mixes library and implementation.
- **O5. Separation enforcement for FR-5.** (a) Recommended: fresh sessions and a checker, marked described, not enforced. (b) Install bathos 0.24.0 and use its clean-room read-deny policy; its fit has not been tested here.

### What changes if O1 is not (a)

- **(b), or the A7 citation fails.** Task 3 is skipped and `NativeGlycine` stays, documented. The post-fix attribution run is skipped. Broken variant two becomes `--dclash 3.5` (FR-10). Glycine rows stay graded, and GLY and non-GLY strata are reported. Expect `fail`.
- **(c).** Task 3 is replaced by printing `NA` for glycine values in `bin/confind.rs`, and the v3 parser counts `NA` as missing. The gate then fails unless the owner excludes glycine rows, which narrows the claim. Variant two changes as in (b).
