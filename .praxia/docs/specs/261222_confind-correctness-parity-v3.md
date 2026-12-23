---
title: confind correctness fixes and parity v3
description: Make confind fail on missing rotamer data, find why parity v2 failed, and freeze the v3 comparison before that answer is seen.
status: draft
task_id: 261222_proxide-sprint
date: '261222'
---

# Spec: confind correctness fixes and parity v3

## Goal

`confind` stops reporting a number when it has no rotamer data to compute it from. The project owner learns why parity v2 failed. The v3 comparison is frozen before that answer is seen. This covers debts 3225, 3223, 3227 and 3255.

Parity v2 failed on more than one thing. Debt 3227 records these results beyond the outer bounds:

- p95 freedom delta: 0.604 (1CRN), 0.713 (1UBQ), 0.387 (f2c006r13), against 0.25.
- Maximum freedom delta: 0.923 (1CRN), 0.924 (1UBQ), against 0.50.
- On f2c006r13 only: p95 crowdedness 0.343 (bound 0.25), maximum crowdedness 0.834 (bound 0.70), and a one-sided contact degree of 0.891 (bound 0.50).

One lead explains part of this. At native glycine positions proxide places no rotamers, and the reference program does. On 1CRN the reference gives glycine a freedom of up to 0.923 and contact degrees of up to 0.170. These match the 1CRN worst freedom delta and the largest 1CRN reference-only pair. Nothing yet links glycine to the f2c006r13 results.

This sprint delivers the error fix (PR1) and the attribution run with the frozen v3 design (PR2). The glycine change (PR3) is conditional. Reading reference source (PR4) and running v3 (PR5) are next sprint.

## Non-goals

- Debt 1916, the CA-CB bond length. CB geometry does not move during this work.
- Any claim that proxide is independent of Mosaist. A parity run shows behaviour only.
- Any edit to the v1 or v2 parity sidecars, their scripts, or their `[outcomes]`.
- Loosening any bound that v2 set.
- Adding dihedral output to the `confind` binary.

## Functional requirements

- FR-1: `confind` stops with an error when the rotamer data for a residue is missing or inconsistent.
  - In `cache_residue`, each of the 18 amino acids must give at least one rotamer. Otherwise a new `ConFindError` names the residue and the amino acid. A pooled count would miss one empty bin among 18.
  - `evaluate_candidates` returns `Result<ResidueCache, ConFindError>`. It rejects a negative or non-finite rotamer weight.
  - `ResidueCache::crowdedness` returns `Result<f64, ConFindError>`. It errors on `n_library == 0`, on `n_surviving > n_library`, on `omega_i > omega_lib`, and on a mass that is not finite or a library mass that is not positive. The comparisons are exact and there is no clamp.
  - `compute_freedom` returns a `Result`. It errors on `n_library == 0`, on `n_surviving > n_library` and on more contested rotamers than survivors. The zero return, the `saturating_sub` and the clamp go (`freedom.rs:28`, `:32`, `:51`).
  - A residue whose rotamers are all pruned still gives crowdedness 1.
  - Until FR-2 lands, `ResidueCache` has a two-value state, `Rotamers` or `NativeGlycine`. Only the deliberate empty glycine branch in `cache_residue` sets `NativeGlycine`. `evaluate_candidates` never sets it from a residue name. For that state `crowdedness` returns `Ok(0.0)` and `ConFind::freedom` returns `0.0` before any check.
  - `bin/confind.rs:66` passes the error on. The binary exits non-zero and writes no output file. Its output format does not change.
  - Amend the 261102 spec at lines 189, 191, 217, 414, 532, 538, 630, 643, 662 and 718, and add the new variants to its error taxonomy.
- FR-2: `confind` builds the full 18-amino-acid rotamer set at native glycine positions, if the owner picks 1(a) and the citation record passes.
  - The citation is a committed record, `.praxia/docs/research/261222_confind-glycine-citation.md`. It gives paper, page or equation, and a verbatim quote, separately for contact degree and for freedom. Someone other than the implementer checks it. If either quote is missing, FR-2 does not land. An owner-chosen convention does not replace it.
  - The 261102 spec supports a sequence-independent contact degree (§2.1) and requires the current zero (line 532). Neither is the literature, and neither covers freedom.
  - The same record checks the author initial. `cache.rs:6`, `parallel.rs:6` and `freedom.rs:4` say "Zheng, W.". The adjudicator's search gave the first author as Fan Zheng (PMC5446159); nobody has read the passage.
  - The change goes in its own commit. It removes the `NativeGlycine` state. ALA is not special-cased, and PRO positions already get the full set.
- FR-3: A tracked script reports how far each program combination differs, for every residue and contact pair.
  - It runs three cells on 1CRN, 1UBQ and f2c006r13 with the v2 parity flags. R is the reference program with its own library. PM is proxide with that library converted by `parse_master`. PD is proxide with the committed Dunbrack library. R runs twice per structure.
  - PM minus R measures implementation plus converter loss. PD minus PM measures the change of library file, which includes the same loss. Neither isolates one cause. No tool here writes `rotlib.bin`, so the reference cannot read the Dunbrack library.
  - The residue table has one row per structure and residue: id, amino acid, GLY and PRO flags, phi, psi, and freedom and crowdedness from R, PM and PD.
  - The pair table has one row per pair present in any cell: ids, amino acids, CA-CA distance and the three degrees. An absent value is recorded as absent and never filled.
  - A reference-only pair has an R degree above 0 while PM is absent or prints 0.000000. A proxide-only pair is the reverse. Absent and printed zero are separate classes.
  - A row or pair is listed when `|PM-R|`, `|PD-PM|` or `|PD-R|` exceeds 0.25 (freedom, crowdedness) or 0.1 (contact), computed only where both values exist. It is labelled `implementation` when only the first of `|PM-R|` and `|PD-PM|` exceeds, `library` when only the second does, `both` when both do, and `neither` when only `|PD-R|` does.
  - The audit, `.praxia/docs/audits/261222_confind-3227-attribution.md`, groups listed rows by amino-acid type. It gives every listed row and every reference-only and proxide-only pair (R against PM) a disposition: fixed, by design (the owner approves each group), or open with a debt.
- FR-4: The attribution run tests three hypotheses before anyone reads reference source.
  - Attribution runs proxide with `--cdcut -1`, so every pair it evaluates is printed. Pair sets are compared by value, not by presence.
  - Each reference-only pair gets the first class that fits: CA-CA distance above `d_cut`; touches a glycine; touches a proline; PM printed 0.000000; other.
  - Before the glycine fix, H1 to H3 are tested on each of the three structures. H1, no non-glycine residue has `|PM-R|` freedom above 0.25. H2, the same for crowdedness. H3, every reference-only pair with R degree above 0.05 touches a glycine. G is run-wide: at least one glycine residue across the three structures has `|PM-R|` freedom above 0.25. Each of the four is reported separately, with per-structure counts.
  - Outcomes are exclusive. `incomplete` (the residual outcome, NULL counts as true): a cell is missing for a structure; residue rows differ from the residues in the PDB; proxide pairs differ from the pairs within `d_cut` computed from the PDB; or the two R runs are missing or differ after sorting lines. `fail`: complete, and H1, H2, H3 or G is false. `pass`: complete, and all four are true.
  - Spike S2 already makes G nearly certain on 1CRN. The untested part is what happens at non-glycine residues.
  - After the glycine fix the hypothesis is: no residue is labelled `implementation` or `both`, and no reference-only pair has R degree above 0.05. Completeness is the same.
  - `bth` binds a sidecar by script name. So there are two entry scripts, each with its own committed sidecar.
  - The record states whether the bathos history ties reference hash `93f942d4...` to the v2 run. No such tie has been found in the repository.
- FR-5: A separate analyst explains what survives the glycine fix, and the implementer sees behaviour only. Next sprint.
  - It runs if any residue or pair is labelled `implementation` or `both`, or any reference-only or proxide-only pair (R against PM) has degree above 0.05. A library-only difference needs no source reading.
  - The dirty analyst is a fresh session that may read Mosaist source and both codebases. It writes a sealed record with file:line in both, outside the repository, and a behaviour report.
  - The report may contain: observable input and output behaviour; which residues are eligible; which atoms a distance is measured between; thresholds and whether they are inclusive; treatment of chain ends and gaps; a small input with its black-box output; literature citations. It may not contain code, pseudocode, Mosaist names of any kind, line numbers, control flow, data structures, comments or file format details.
  - A checker who is neither analyst nor implementer, and may see the source, passes or rejects the report without quoting rejected text.
  - Analyst and checker write only to the sealed directory. Their prompts override the default report instruction: `agent_result` omits `report`, and the summary and hand-back carry only a path and a verdict. A rejected report is never copied out. The orchestrator relays only the path of a passed report and opens nothing else.
  - The clean implementer is a fresh session that reads the passed report, the 261102 spec and black-box outputs. A constant seen only in the report needs a citation or an owner decision.
  - Each fix has a test on synthetic input or a committed public-domain structure. The test asserts the reported behaviour, fails before the fix, and embeds no number from the reference program. "By design" needs owner approval.
  - The result is `.praxia/docs/audits/261222_confind-3223-cause.md`: the clean report, the checker's verdict and name, and a disposition for every residual. This changes debt 3223's acceptance (decision 4).
- FR-6: Parity v3 is a new script and sidecar whose design is frozen before the attribution run.
  - The text of FR-6 to FR-11 and the FR-5 reporting rules are committed and pushed before the pre-fix run.
  - A later change to an input, term, bound, library or control is a dated amendment. It gives the reason, says which results had been seen, and has owner approval. The v3 sidecar lists every amendment.
  - The files are `scripts/validation/confind_blackbox_parity_v3.py` and `confind_blackbox_parity_v3.bth.toml`. The script may import helpers from `confind_blackbox_parity.py` and does not edit it.
  - Run with `bth run -- uv run --no-sync python ...`. Check the recorded `outcome` with `bth sql`.
  - Outcomes `pass`, `marginal` and `fail` are exclusive and exhaustive. The `fail` condition wraps the gate in `COALESCE(..., false)`. A test feeds a missing metric through bathos's own evaluator.
  - Both libraries are gated, PM and PD (decision 3). Per-arm pass flags are reported.
- FR-7: Both programs are pinned by file hash, and a mismatch refuses the run.
  - For attribution the existing reference binary is used (decision 2): `testConFind`, sha256 `93f942d4232c4b37630c74ccb05706f88a275e6c4aaced8d4e6296eb35330f14`, GCC 13.3.0. Its build flags and source commit are recorded as unknown. The checkout is at `450816a7aaf593642f7dd9cdd95eaf5c0aaf72e9` with two uncommitted entries, which does not prove what built it.
  - `rotlib.bin` hashes to `edabc73f9a9e9536fa0665fcf3820dbf22b05e646271e7c0a70b3d68b7f3a0da`. The Dunbrack library hashes to `a923b1c046a3bf361bb43c10c7e7a04cb4ddd650da1a971b0e7e1bac9fb4eaa9`. The machine is an AMD Ryzen AI 9 HX 370 under WSL2.
  - A dirty-side operator builds and runs `parse_master`. The operator stages the reference binary, its library and the converted library in a directory outside the reference checkout, and records the hashes. Clean agents execute binaries but do not build or run `parse_master` or decode the converted file. The operator is not a clean implementer later.
  - Before the first run, the operator counts bins in the converted library and prints only missing amino acids, bins checked and bad bins. Any bad bin stops PR2. No bin is filled.
  - The converted library is CC-BY-NC-SA and is never committed.
  - v3 requires a rebuild first. The reference is rebuilt from a clean clone with recorded flags. Old and new binaries run on 1CRN with identical flags, and all contact, crowdedness, freedom and dihedral lines must be identical after sorting. A difference stops for the owner, and attribution is rerun. A dirty-side reviewer who is neither operator nor implementer checks the record.
  - The v3 sidecar also records the pushed proxide commit, the `confind` and `parse_master` hashes, and the broken-variant binary's hash and source commit.
- FR-8: v3 lists every planned input and setting, and counts a crash or missing value as a failure.
  - Seen before: 1CRN, 1UBQ, f2c006r13 and `chain_break.pdb`. Unseen per repository records: 1LYZ, 1MBN, 1YPI, 2DHB chain B, 5AWL and four `f2c*` files. Those four are siblings of a tuned input. A two-chain input uses the multichain bounds.
  - Nobody runs either program on an unseen input before the v3 sidecar commit, not even to check parsing.
  - `chain_break.pdb` runs and both values are reported, but it is not gated (FR-11).
  - Excluded: `tests/data/1uao.pdb` (2484 atoms for 10 residues, apparently several models); `lysozyme_6lyz_A` (near-duplicate of 1LYZ); `small.pdb` and `1DC7.pdb` (Mosaist test files used to tune the earlier port); `tests/data/1crn.pdb` (differs from the 1CRN file below).
  - Graded settings: the v2 parity arm, the default arm, the factorial arms and the `--dclash` sweep, with `--cdcut 0.0 --incut 0.0` and reference flags `--pp --omg`.
  - Excluded settings: `--freedommode single-threshold`, `--scope` subsets, `--sel`, and non-default `--dcont`, `--dcut`, `--taulo`, `--tauhi` (no reference equivalent is established), and `--threads` (covered by a cargo test).
  - Each program call is its own process with a 900 s timeout. A failed call, or an exception while comparing one structure and arm, is recorded as a failed unit with its message, and a result file is still written. The gate requires `n_units_ok = n_units_planned`.
  - Finished units are reused only when input, binary, library and flag hashes match, and reuse is recorded. No missing value is replaced by a number.

  The inputs and unit counts are:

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
  | chain_break | `crates/proxide_fixer/tests/data/chain_break.pdb` | seen | reported only | `0c26cd14bd94de94b28fc9f1a4388074f8a15af889e1f061c3f534fbd1694249` |

  | Arm | Structures | Reference runs | proxide runs |
  |---|---|---|---|
  | parity, PM and PD | the 12 parity structures | 12 | 24 |
  | default, PM and PD | 1CRN, 1UBQ | 0 (reuses parity) | 4 |
  | factorial, PD only | 1CRN, 1UBQ | 0 | 4 |
  | `--dclash` sweep, PD only | 1CRN | 0 | 8 |
  | chain break, default flags, PD only | chain_break | 1 | 1 |
  | broken variants, converted library | 1CRN | 0 | 2 |

  `n_units_planned` is 56: 13 reference runs and 43 proxide runs. The chain-break units must run but their values are not gated. The v2 input directory no longer exists, so which 1CRN file v2 read is not established.

- FR-9: Every v3 bound equals the v2 number, and omega is compared with a wrap-aware difference.
  - Terms are evaluated per structure and per arm (PM, PD), never pooled. Values below are median / p95 / max. Where two maxima are given, they are single-chain, then two-chain.

    | Metric | Tight | Marginal |
    |---|---|---|
    | contact | 1e-4 / 0.05 / 0.25, 0.35 | 2e-4 / 0.1 / 0.4, 0.5 |
    | largest one-sided degree | 0.25, 0.35 | 0.4, 0.5 |
    | crowdedness | 0.035 / 0.15 / 0.35, 0.5 | 0.06 / 0.25 / 0.5, 0.7 |
    | freedom | 0.05 / 0.15 / 0.35, 0.5 | 0.1 / 0.25 / 0.5, 0.7 |

  - Default arm (1CRN and 1UBQ, PM and PD): median contact 1e-4 tight and 2e-4 marginal; median freedom 0.05 and 0.1; crowdedness reported, not gated.
  - Invariants: `arm_header_mismatch_count = 0` with `n_headers_checked = 43`; cbclash monotonicity violations 0 for 1CRN and 1UBQ, count and weighted; crowdmode contact and freedom maximum micro-difference at most 1 for 1CRN and 1UBQ, all-residues and ala-only; `crowdmode_effect_residues >= 1`, `endpoint_violations = 0` and `endpoint_n_eligible >= 1` for both; dclash monotonicity violations 0; `cbclash_effect_max_over_sweep >= 1`; the omega term; `n_units_ok = n_units_planned`.
  - The header check also compares `dcont`. Today it covers cbclash, crowdmode and dclash only.
  - Counts: residue metrics need `n_compared` equal to the residues in the PDB. proxide-against-proxide contact comparisons need identical key sets and at least one pair. Reference-against-proxide contact comparisons need `n_common >= 1`, report the counts and keep the one-sided gate.
  - `endpoint_n_eligible` may depend on the glycine zeros. PR3, or PR5 if PR3 is dropped, reports it on 1CRN and 1UBQ from proxide output alone. If either is 0, stop for the owner before the sidecar commit.
  - Omega is gated on 1CRN only, as in v2: `max |wrap(a - b)| <= 0.01` degrees, with wrap onto [-180, 180). `n_omega_compared` equals the number of residues with a same-chain predecessor, and the 999 count is recorded. A negated omega table must fail the term. Other structures are reported, not gated. This tests the reference and the harness only.
  - Before the sidecar commit, the rebuilt reference runs five times on the three seen structures under its own committed sidecar. Outputs must be identical after sorting lines. A difference, or fewer than three printed omega decimals, stops for the owner. The repeat run never changes a bound.
- FR-10: Two deliberately broken proxide variants must each fail a named term.
  - Variant one is the current binary with a larger `--dcont`. It must push the 1CRN median contact delta past the marginal bound, 2e-4. On 1CRN, before the sidecar commit, try 3.3, 3.5 and 4.0 in that order and take the first that works. Record every trial. If none works, stop for the owner.
  - Variant two is the binary from before FR-2, a real past defect. It must push the 1CRN maximum freedom delta past the marginal bound. It is built from a pushed, tagged commit. Its result is largely predictable from spike S2.
  - Without FR-2, variant two is the current binary with a larger `--dclash`, tried at 3.5, 4.0 and 4.5. It must push the 1CRN median crowdedness delta past 0.06. These trials run on 1CRN before the sidecar commit and every one is recorded. If none works, stop for the owner.
  - Both use the converted library. Both are sensitivity checks: if a variant passes its term, the outcome is `fail`. The record also reports the real binary on the same term.
- FR-11: The v3 record states what came before it and what it cannot show.
  - Prior comparisons: v1 `a7977b62` (error), `051f9ced`, `c2ebd50b`, `ea7e91ff` (pass); v2 `7a79724a`, `ec9a9a76` (fail, dirty tree). Before the clean room the port was compared on `small.pdb` and `1DC7.pdb`.
  - Later looks: spikes S2 (reference on 1CRN) and S3 (`parse_master` and proxide run from the clean side), and the attribution runs.
  - The chain-break term is removed from the gate. It tested a GLY2-SER3 pair on which proxide reports 0 because glycine has no rotamers, so it could not fail on proxide. FR-2 would probably have made it fail. `coords.rs::chain_break_causes_dihedrals_to_be_none` tests segmentation. The v2 harness comment at lines 939-945 credits segmentation for that zero; note this on debt 1904 and do not edit the file.
  - The record carries this sentence: "The 261102 separation was done by writing the specification from literature and public Rust signatures (spec 261102 §1.1); 11 report files in `.praxia/subagent_outputs` dated 2026-11-02 to 11-04 mention the clean room, no session transcript from those days was found, and the separation is described, not enforced." It lists the 11 file names. Searched: this project's Claude Code log folder (oldest transcript 2026-11-23) and `~/.gemini` files dated 11-01 to 11-05, none naming the 261102 spec or task. Other places were not searched.
  - It makes no independence claim. bathos 0.23.1 is installed. 0.24.1 is unreleased, holds two commits past 0.24.0, and nothing here depends on it.

## Acceptance

- [FR-1] `cargo test -p proxide-confind --test test_empty_library`
- [FR-1] `cargo test -p proxide-confind && cargo build -p proxide-confind --all-targets`
- [FR-2] `cargo test -p proxide-confind --test test_glycine_positions  # conditional`
- [FR-3] `uv run --no-sync pytest tests/validation/test_confind_attribution.py -k cells`
- [FR-3] `uv run --no-sync python scripts/validation/check_confind_records.py --record attribution-audit`
- [FR-4] `uv run --no-sync pytest tests/validation/test_confind_attribution.py -k "pairs or outcomes"`
- [FR-4] `uv run --no-sync python scripts/validation/check_confind_records.py --record attribution-prefix`
- [FR-4] `uv run --no-sync python scripts/validation/check_confind_records.py --record attribution-postfix  # conditional`
- [FR-5] `uv run --no-sync python scripts/validation/check_confind_records.py --record cause`
- [FR-6] `git diff --exit-code origin/main -- scripts/validation/confind_blackbox_parity.py scripts/validation/confind_blackbox_parity.bth.toml scripts/validation/confind_blackbox_parity_v2.py scripts/validation/confind_blackbox_parity_v2.bth.toml && uv run --no-sync pytest tests/validation/test_confind_blackbox_parity_v3.py -k outcomes`
- [FR-6] `uv run --no-sync python scripts/validation/check_confind_records.py --record parity-v3`
- [FR-7] `uv run --no-sync python scripts/validation/check_confind_records.py --record reference-staging`
- [FR-7] `uv run --no-sync python scripts/validation/check_confind_records.py --record reference-build`
- [FR-7] `uv run --no-sync pytest tests/validation/test_confind_blackbox_parity_v3.py -k pins`
- [FR-8] `uv run --no-sync pytest tests/validation/test_confind_blackbox_parity_v3.py -k inputs`
- [FR-9] `uv run --no-sync pytest tests/validation/test_confind_blackbox_parity_v3.py -k "bounds or omega"`
- [FR-9] `uv run --no-sync python scripts/validation/check_confind_records.py --record reference-repeat`
- [FR-10] `uv run --no-sync pytest tests/validation/test_confind_blackbox_parity_v3.py -k broken`
- [FR-11] `uv run --no-sync pytest tests/validation/test_confind_blackbox_parity_v3.py -k disclosures`

The two lines marked `conditional` apply only if the owner picks 1(a) and the citation record passes. Otherwise the audit is written from the pre-fix run alone.

Run only the lines of the PR in hand. Later lines are expected to fail until their PR.

| PR | Acceptance lines |
|---|---|
| PR1 | both FR-1 lines |
| PR2 | FR-3 `-k cells`; FR-4 `-k "pairs or outcomes"`; `attribution-prefix`; `reference-staging` |
| PR3 | FR-2; `attribution-postfix`; `attribution-audit` (at PR2 instead if PR3 is dropped) |
| PR4 | `cause` |
| PR5 | every other FR-6 to FR-11 line, including `reference-build` |

Runs are disclosed in these documents. Attribution runs go in the 3227 attribution audit. The `reference-repeat` and `parity-v3` runs go in `.praxia/docs/audits/261222_confind-parity-v3-runs.md`. Each lists run ids, reruns with reasons, and hashes.

For a tracked run, `check_confind_records.py` lists every bathos run of that sidecar. It passes only if those runs match the ones disclosed in the audit (reruns with reasons), the outcome was evaluated, the tree was clean, the sidecar hash and proxide commit match, and the sidecar commit is older than the run. An attribution record must be `pass` or `fail`, never `incomplete`. A v3 `fail` is a completed run. For audit documents it checks the required fields and that no listed row lacks a disposition. The `cause` record passes only if the checker's verdict is pass, the checker is neither analyst nor implementer and every residual has a disposition, or the residual count computed from the latest attribution record is 0.

## Assumptions

| id | text | load_bearing | status | evidence |
|----|------|--------------|--------|----------|
| A1 | The committed Dunbrack library has all 18 amino acids proxide sums over, and every backbone bin holds at least one rotamer with a finite, non-negative probability and a positive sum. | yes | verified | spike: S1 |
| A2 | The reference program places sidechain rotamers at native glycine positions: on 1CRN it reports non-zero freedom and non-zero contact degrees for glycine residues. | yes | verified | spike: S2 |
| A3 | proxide loads the reference library after conversion with parse_master and runs to completion on 1CRN. | yes | verified | spike: S3 |
| A4 | proxide gives a native glycine an empty rotamer set. | yes | verified | read: crates/proxide-confind/src/cache.rs:233 |
| A5 | proxide prints a contact only when its degree exceeds the cutoff, so a missing pair may be a computed zero. | yes | verified | read: crates/proxide-confind/src/parallel.rs:196 |
| A6 | The 261102 spec currently requires zero sidechain atoms and zero crowdedness for a glycine residue. | yes | verified | read: .praxia/docs/specs/261102_clean-room-functional-specification-proxide-confind-proxide-rotlib-and-proxide_fixer.md:532 |
| A7 | The published contact-degree definition is independent of native residue identity, including at glycine positions. | yes | unverified | deferred: the passages have not been read; FR-2 does not land without the checked record |
| A8 | The converted library keeps probabilities and coordinates faithfully enough that PM minus R mostly reflects implementation. | yes | unverified | deferred: the clean side cannot read the reference format; FR-3 counts converter loss as part of PM minus R |
| A9 | Glycine positions explain most of the v2 freedom tails and many reference-only pairs. | yes | unverified | deferred: this is what hypotheses H1, H2, H3 and G test |
| A10 | Repeated reference runs give identical output. | yes | unverified | deferred: checked by the two R runs in attribution and the five-run repeat before v3 |
| A11 | The existing omega check uses a sign product and an unwrapped difference. | yes | verified | read: scripts/validation/confind_blackbox_parity.py:924-926 |
| A12 | The reference binary can be rebuilt from its checkout with recorded flags. | no | unverified | |
| A13 | The library converted by parse_master has, for all 18 amino acids, at least one rotamer with a finite non-negative probability and a positive sum in every backbone bin. | yes | unverified | deferred: the operator counts it before the first PR2 run; bad bins stop PR2 |
| A14 | A negative cdcut makes proxide print every pair it evaluates. | yes | verified | read: crates/proxide-confind/src/bin/confind.rs:339; read: crates/proxide-confind/src/parallel.rs:196 |
| A15 | The endpoint invariant still has an eligible residue once glycine zeros are gone. | yes | unverified | deferred: needs the FR-2 binary; reported by PR3 or PR5 before the sidecar commit |

The three spikes live in `.praxia/spikes/261222_confind-correctness-parity-v3/`. They are exploratory, and no number from them may be cited as a result. S2 ran on `crates/proxide-io/tests/data/1CRN.pdb`. S3 compared no values.

## Prior art

- `scripts/validation/confind_blackbox_parity.py`: the v1 and v2 harness, with stamped reuse.
- `scripts/validation/confind_blackbox_parity_v2.bth.toml`: the failed pre-registration.
- `crates/proxide-rotlib-mosaist/src/bin/parse_master.rs`: converts `rotlib.bin` to protobuf. Only the dirty-side operator builds and runs it.
- `crates/proxide-confind/tests/test_1crn_dihedral_reference.rs`: the proxide-side omega check.
- `.praxia/docs/specs/261102_clean-room-functional-specification-proxide-confind-proxide-rotlib-and-proxide_fixer.md`: the clean specification.

Queries:
- `git ls-files | grep -iE 'confind|parity'`
- `praxia search "crowdedness library surv lib dihedral omega"` over stores
- `bth sql` over runs whose command mentions confind

## Risks

| Risk | Mitigation |
|------|-----------|
| v3 terms get shaped by attribution results | Design frozen and pushed first; dated amendments only |
| Glycine does not explain the two-chain tails | Separate hypotheses; every listed row gets a disposition |
| The citation does not cover freedom | PR3 slips; the zero stays and is documented |
| The rebuilt reference differs from the pinned one | Stop and rerun attribution before v3 |
| The converted library has empty bins | Count before PR2; no bin is filled |
| FR-2 changes values near glycines for downstream users | Own commit and changelog note; revert that commit to roll back |
| FR-1 changes public signatures | All callers are in this workspace; build with `--all-targets`; changelog note |
| Clean-room contamination through a report or shared disk | Operator staging, fresh sessions, a checker, sealed directory; described, not enforced |
| v3 still fails | Report it as failed; no bound changes |
| Cost on larger structures is unknown | S2's reference run on 1CRN took 41 s; the operator times the seen structures; above 10 minutes total, move to titanix with the same pins |
| Converted library leaks into the repository | It lives only in the staging directory; never staged in git |

## Design decisions

- **D1. Raise in `cache_residue`.** The error fires where the data is first known to be missing.
- **D2. Attribution before reading source.** A black-box run is cheap and may remove most of the question.
- **D3. A new harness file for v3.** Editing the v2 module would change what v2 means.
- **D4. Freeze the design now, build it later.** Nobody can then fit the gate to the attribution numbers.
- **D5. Pin the existing binary for attribution.** The question is why v2 failed, and a rebuild might not reproduce what v2 ran.

## Deferred (with triggers)

| Deferred item | Reopen when |
|---|---|
| CA-CB length (debt 1916) | v3 has a recorded outcome |
| FR-5 and its fixes (PR4) | Next sprint, after the latest attribution record |
| v3 harness, rebuild and run (PR5) | PR4 is settled |
| New debt: v3 pre-registration and run, including the chain-break removal | PR4 is recorded |
| New debt: glycine reports 0 without rotamers | 1(a) is not taken or the citation fails; reopen when a citation is found |
| New debt: converter or library defect | The bin count finds bad bins |
| New debts for listed rows still open after PR3 | PR3 closes with open rows |
| A writer for `rotlib.bin` | The library split stays unexplained and the owner wants two sides |
| Enforced separation with bathos read-deny | The owner picks it in decision 5 |

## Fixer Tasks

Decisions 1 to 3 are needed before Task 2. Task 1 needs none. Only one Rust build runs at a time. No clean agent opens Mosaist source, `proxide-rotlib-mosaist` source, any divergence notes or `/tmp/mosaist_scratch`.

Debts close as follows. 3225 closes with PR1. 3227 closes with PR3 only if no row is open; without PR3, only if the owner approves glycine as by design. 3223 stays open to PR4, and its re-check lands with PR5. 3255 stays open to PR5.

### Task 1: PR1, typed errors for missing rotamer data (FR-1)

**Files**: `crates/proxide-confind/src/cache.rs`, `crates/proxide-confind/src/freedom.rs`, `crates/proxide-confind/src/confind.rs`, `crates/proxide-confind/src/error.rs`, `crates/proxide-confind/tests/test_empty_library.rs`, `crates/proxide-confind/tests/test_freedom.rs`, `crates/proxide-confind/tests/test_options.rs`, `crates/proxide-confind/tests/test_options_kernel.rs`, `.praxia/docs/specs/261102_clean-room-functional-specification-proxide-confind-proxide-rotlib-and-proxide_fixer.md`
**Gate**: `cargo test -p proxide-confind && cargo build -p proxide-confind --all-targets`
**Scope estimate**: ~220

1. Write tests that fail on the parent commit: one empty amino-acid bin, `n_surviving > n_library`, `omega_i > omega_lib`, a NaN weight. Keep a fully pruned residue giving 1.
2. Add the error variants and checks. Remove both clamps and the `saturating_sub`.
3. `test_options_kernel.rs:253` uses residue name LEU, so it now expects an error. Test the glycine zero through `cache_residue`. Update `test_freedom.rs:39` and the unit test in `freedom.rs`.
4. Amend the 261102 spec and commit.

### Task 2: PR2 first half, operator staging (FR-7)

**Files**: `scripts/validation/confind_library_count.py`, `.praxia/docs/audits/261222_confind-reference-build.md`
**Gate**: the staging record lists three hashes and the count reports no bad bin
**Scope estimate**: ~80

1. Start only after this spec, with the FR-6 to FR-11 text, is committed and pushed. No program runs before that, timing runs included.
2. A dirty-side operator does this task and no clean implementation later.
3. Build and run `parse_master`, stage the three files outside the reference checkout, and record hashes.
4. Count bins in the converted library. Stop on any bad bin.
5. Time the three seen structures. Record reference flags and source commit as unknown.
6. Check whether the bathos history ties hash `93f942d4...` to the v2 run, and record the answer.

### Task 3: PR2 second half, frozen design, attribution tooling and pre-fix run (FR-3, FR-4, FR-6)

**Files**: `scripts/validation/confind_attribution.py`, `scripts/validation/confind_attribution_prefix.py`, `scripts/validation/confind_attribution_prefix.bth.toml`, `scripts/validation/check_confind_records.py`, `tests/validation/test_confind_attribution.py`, `.praxia/docs/audits/261222_confind-3227-attribution.md`
**Gate**: `uv run --no-sync pytest tests/validation/test_confind_attribution.py`, then the `reference-staging` and `attribution-prefix` records
**Scope estimate**: ~400

1. Take every location as an argument or environment variable, with no default.
2. Test the labels, pair classes and the three outcomes on synthetic tables, including a `neither` row and an incomplete table.
3. Test that attribution refuses to run on a hash mismatch.
4. Commit and push the sidecar. Tag and push the commit before FR-2, because variant two is built from it. Run from a clean detached checkout.
5. Always create the attribution audit with a run section: run ids, reruns with reasons, and hashes. PR3 fills in the dispositions, or this task does if PR3 is dropped.

### Task 4: PR3 precondition, the glycine citation record (FR-2)

**Files**: `.praxia/docs/research/261222_confind-glycine-citation.md`
**Gate**: both quotes, for contact degree and for freedom, are present with their locations and a checker's verdict
**Scope estimate**: ~40

1. A research agent writes the record. A separate reviewer agent checks it. Neither implements PR3.
2. Check the author initial. If either quote is missing, say so and skip Task 5.

### Task 5: PR3, full rotamers at glycine and the post-fix run (FR-2, FR-3, FR-4)

**Files**: `crates/proxide-confind/src/cache.rs`, `crates/proxide-confind/tests/test_glycine_positions.rs`, `crates/proxide-confind/tests/test_options_kernel.rs`, `crates/proxide-confind/README.md`, `.praxia/docs/specs/261102_clean-room-functional-specification-proxide-confind-proxide-rotlib-and-proxide_fixer.md`, `scripts/validation/confind_attribution_postfix.py`, `scripts/validation/confind_attribution_postfix.bth.toml`
**Gate**: `cargo test -p proxide-confind` and the `attribution-postfix` record
**Scope estimate**: ~150

1. Start only with 1(a), a checked citation record and the pre-fix record. Otherwise skip the task.
2. Add a test that fails on PR2's commit: glycine and alanine at the same backbone give equal library counts and crowdedness.
3. Remove `NativeGlycine`, update `README.md:79` and spec §3.3, and commit the change alone.
4. Report `endpoint_n_eligible` on 1CRN and 1UBQ from proxide output.
5. Run the post-fix pair and finish the audit.

### Task 6: PR4, analyst report and clean fixes (FR-5), next sprint

**Files**: `.praxia/docs/audits/261222_confind-3223-cause.md`
**Gate**: `cargo test -p proxide-confind` and the `cause` record, then rerun attribution
**Scope estimate**: unknown until the report passes

1. Run only if the FR-5 trigger holds.
2. Dispatch analyst, then checker, under the reporting rules.
3. List the source files to change from the passed report before dispatching the clean implementer.

### Task 7: PR5, rebuild, v3 harness, sidecar and run (FR-6, FR-7, FR-8, FR-9, FR-10, FR-11), next sprint

**Files**: `scripts/validation/confind_blackbox_parity_v3.py`, `scripts/validation/confind_blackbox_parity_v3.bth.toml`, `scripts/validation/confind_reference_repeat.py`, `scripts/validation/confind_reference_repeat.bth.toml`, `scripts/validation/check_confind_records.py`, `tests/validation/test_confind_blackbox_parity_v3.py`, `.praxia/docs/audits/261222_confind-reference-build.md`, `.praxia/docs/audits/261222_confind-parity-v3-runs.md`
**Gate**: `uv run --no-sync pytest tests/validation/test_confind_blackbox_parity_v3.py tests/validation/test_confind_blackbox_parity_harness.py` and the `parity-v3` record
**Scope estimate**: ~600

1. Operator rebuilds the reference and compares old and new on 1CRN.
2. Write the harness to the frozen text. Test a missing metric, a crashed unit, a comparison exception and each broken variant.
3. Run the repeat measurement and the variant calibration.
4. Push the proxide commit, build `confind`, take the operator's hashes, commit and push the sidecar.
5. Run once through `bth`, then check `outcome` with `bth sql`.

## Diagram

```mermaid
flowchart TD
  A[Error on missing rotamer data, FR-1] --> B[Freeze v3 design and stage reference files, FR-6 FR-7]
  B --> C[Attribution run before glycine fix, FR-3 FR-4]
  C --> D{Owner picked full set and citation passed?}
  D -->|yes| E[Glycine rotamers and second run, FR-2 FR-4]
  D -->|no| F[Audit from first run, FR-3]
  E --> G[Analyst, checker, clean fix if needed, FR-5]
  F --> G
  G --> H[Rebuild, inputs, bounds, controls, record, FR-7 FR-8 FR-9 FR-10 FR-11]
  H --> I[One tracked v3 run, FR-6]
```

## Revision log

- r0: Initial draft.
- r1: Applied the adversarial adjudication (rulings C1 to C17, new points N1 to N5).
  - N1: v3 design frozen before attribution; dated amendments after.
  - N2, N3: Goal now names the two-chain failures; three hypotheses plus a glycine term; a refuted term is `fail`.
  - N4, N5: endpoint count checked before v3; `NativeGlycine` set only in `cache_residue`.
  - C1: chain-break value reported, not gated. C2: bounds equal v2's; repeat runs must be identical.
  - C3 to C6: labels, pair sets, converter wording and bin count, outcomes and the full term list.
  - C7, C8: operator staging, analyst reporting rules, fix tests.
  - C9: existing binary pinned for attribution; rebuild before v3.
  - C10: split into PR1 to PR5. C11: two-part citation record.
  - C12 to C16: conditional acceptance, record checker, control ladder, crash handling, spec lines.
  - C17: prior looks disclosed; "fixed library only" removed as an option.
- Amendments to the frozen v3 design: none.

## Owner rulings (2026-12-22)

These close decisions 1 to 3 below. Decision 1: option (a), all 18 side chains at glycine, only if a published text supports it and a second reader checks the quote. Decision 2: option (a), use the existing compiled reference identified by hash, rebuild before v3. Decision 3: option (a), freeze the v3 rules now, judge both rotamer libraries, report the chain-gap check without judging it. Decisions 4 and 5 are still open (next sprint). The v3 comparison run waits for bathos 0.24.1 to be released, coordinated with the bathos session.

Glycine citation outcome (2026-12-22, later the same day): the condition on decision 1 is not met, so PR 3 (the glycine change) is on hold. Two passages were checked verbatim by a second reader: contact degree places "all possible rotamers (of all natural amino acids) at both positions" (doi 10.1002/pro.4280, section 4.1), and the residue freedom definition "considers all possible rotamers of all natural amino acids at a given position and its surroundings" (doi 10.1073/pnas.1908723117, SI section S2.1.1). Neither says what happens at a native glycine or proline. The owner ruled this not enough; revisit with the v3 attribution run, which measures whether glycine explains the disagreement.

Sprint scope change (2026-12-22, owner ruling "Move to next sprint"): sprint 233 delivers PR1 only. PR2 (operator staging, attribution tooling, pre-fix run) moves to next sprint with PR4 and PR5. This replaces the "This sprint delivers" sentence under Goal. Debts 3223, 3227 and 3255 stay open.

## Decisions for the owner

Background in two lines. `confind` scores how residues in a protein can touch. Our version and the original program disagreed in the last comparison, and these choices set what we do next.

**Decision 1, open, needed before the next investigation run: what should our program do at glycine?** Glycine is the amino acid with no side chain. The measure asks what side chains could fit at each position, whatever is there now. We place none at glycine positions; the original program does. You would be choosing after seeing this on one test protein, and the record will say so.

- (a) Recommended: try all 18 side chains at glycine, but only if someone finds the published text that supports it and a second person checks the quote.
- (b) Keep reporting zero, call it intentional, and file a follow-up item. The next comparison will very likely fail.
- (c) Report "not applicable" instead of zero. This changes the output format and needs extra work not planned here.

**Decision 2, open, needed before the next investigation run: which copy of the original program do we use to find the cause?** We have a compiled copy. We do not know which source version or build settings made it.

- (a) Recommended: use the existing copy now, identified by its fingerprint, and rebuild it cleanly before the next formal comparison. If the two differ, the investigation is repeated.
- (b) Rebuild first. The history is cleaner, but it costs more now and may not behave like the copy that was used last time.
- (c) Never rebuild, and say in the final report that its origin is unknown.

**Decision 3, open, needed before the next investigation run: do you approve fixing the rules of the next comparison now?** The test proteins, pass limits and controls are written here before the cause is known. Later changes would need your dated approval. One old check, on a protein with a gap in its chain, can only pass today because of the glycine behaviour.

- (a) Recommended: approve; judge both rotamer libraries (the lists of side-chain shapes: the original's, and the one we ship); report the gap check without judging it.
- (b) Approve with both libraries, but keep the gap check as pass or fail. After the glycine change it would probably fail for a reason unrelated to the gap.

Approving also approves one fallback control used only if glycine is left unchanged: we deliberately mis-set a clash distance (3.5, then 4.0, then 4.5) until the typical crowding difference exceeds 0.06, to show the comparison can fail.

**Decision 4, open, needed only before next sprint: where may exact source locations of the original program be written down?** An old task asks for them for both programs. Writing them in our repository would show them to the people who must not see the original code.

- (a) Recommended: only in a sealed folder outside the repository, with a description of behaviour in the repository. Please name the folder. The old task's completion rule changes to match.
- (b) Write both in the repository.

**Decision 5, open, needed only before next sprint: how strictly is the person reading the original code kept apart from the person writing ours?**

- (a) Recommended: separate fresh sessions plus a third checker, and say openly that this relies on instructions, not on a technical block.
- (b) Also install a newer version of the experiment tool that can block file reads. We have not tested that it fits.
