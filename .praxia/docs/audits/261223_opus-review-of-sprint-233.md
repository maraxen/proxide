---
title: Opus 5.6 review of sprint 233 work done after 8 PM EST on 2026-12-22
description: Review of the Sonnet-authored work merged in PRs 119 to 125, with four defects reproduced in proxide_fixer, one in the released force-field loader, and the next sprint.
status: complete
task_id: 261222_proxide-sprint
date: '261223'
---

# Opus 5.6 review of sprint 233, 2026-12-22 8 PM EST onward

Reviewed at main `f54185c`. Nothing needs to be reverted. Five defects were reproduced by running the merged code or the released package. Two come from work in this window; three are older and are now covered by the sprint's `is_complete()` result or were filed too low.

## Scope and provenance

- The session ran on Claude Sonnet 5.6 until 9:07 PM EST and on Claude Sonnet 5.5 from 9:08 PM EST (session transcript). Most of the code in PRs 120 to 125 was written on Sonnet 5.6. Debt 4390 said all of it was Sonnet 5.5.
- Four Opus audits ran at 12:29 AM EST on the PR heads of that time. Four later code commits had no Opus review until now: `a60dad6`, `bbc3cd1`, `73e80e4`, `646d80f`.
- Read in full for this review: those four commits, the merged `mutate.rs`, `protonation_state.rs`, `prepared.rs`, `propka_wrap.rs`, the non-test part of `pipeline.rs` and most of `repack.rs`, the hand edits in all seven merge commits, and the tracker entries made in the window.
- The seven merge commits hand-edit `CHANGELOG.md` only, and no entry was lost.

## Defects

| # | Severity | Origin | Defect |
|---|---|---|---|
| 1 | P1 | older, in released 0.3.0 | `load_force_field` drops the directory from the name it is given |
| 2 | P1 | older, now certified by `is_complete()` | PROPKA's chain-terminus rows overwrite a side-chain pKa |
| 3 | P2 | older, measured in the 12:29 AM audit but left at P3 | Mutating a structure that has hydrogens leaves neighbours with stale ones |
| 4 | P2 | `73e80e4`, Sonnet 5.5 | A non-finite pH is accepted when PROPKA is installed |
| 5 | P3 | `646d80f`, Sonnet 5.5 | A removed HG stays listed in `approximate_atoms` |

**1. Wrong force-field file.** `src/proxide/physics/force_fields/loader.py:345` looks up `path.name` only. `list_available_force_fields()` returns names with directories. Of its 124 names, 36 do not reach the file they name: 6 resolve to a directory and 30 resolve to a different file with different content. Example, proxide 0.3.0 from PyPI: `openmm_bundled/amber14/protein.ff14SB.xml` returns 96 bonds, 209 propers and 36 impropers, which is the root file; the named file has 90, 202 and 29. `no_such_dir/protein.ff14SB.xml` also loads. The effect on energies was not measured. (Ledger A2.)

**2. PROPKA rows collide.** `propka_wrap.rs` keys the table by `(chain, res_id)` and does not skip the `N+` and `C-` rows. `N+` is printed last, so it replaces the first residue's own value. With real PROPKA at pH 7.4 on 1CRN with residue 1 mutated:

| Residue 1 | PROPKA side-chain row | `N+` row | Name assigned | `is_complete()` |
|---|---|---|---|---|
| GLU | 4.36 | 8.13 | GLH (wrong) | false |
| ASP | none | 7.87 | ASH | false |
| HIS | none | 7.87 | HIP, charge +1 | **true** |
| LYS | 10.33 | 7.75 | LYS | true |

The same mutations at residue 2 give the expected names. PROPKA printed no side-chain row for ASP1 or HIS1; the reason was not established. Skipping the terminus rows is therefore not enough: a titratable residue with no row of its own must be an error or a listed gap. The table key and the temporary PDB also drop insertion codes (by reading). The parser's only fixture is invented and CI has no PROPKA, so no test could see this.

**3. Stale hydrogens after a mutation.** Prepared 1CRN, then ARG10ALA: 9 bonds longer than 2.2 A, the worst 3.73 A (PHE13 CE2-HE2). `is_complete()` is true and `to_atomic_system()` succeeds. The same mutation on input without hydrogens gives none, and neither does the unmutated control. `repack()` already strips and replaces hydrogens and can be reused.

**4. Non-finite pH.** The guard is in the "PROPKA not installed" branch only. With PROPKA on PATH, pH NaN and +inf rename both tyrosines to TYM (reported incomplete); -inf renames GLU23 and ASP43 and reports complete. Check the pH before PROPKA is called.

**5. Ghost atom.** After repack finds a new disulfide, CYS40 HG is removed from the structure but stays in `report.approximate_atoms`.

Also seen: each PROPKA run leaves a `.pka` file in the caller's working directory (18 after the probe runs).

## Checked and found correct

- The disulfide re-detection after repack, and the change that stops a mutation renaming unrelated cysteines.
- A CYX with no partner is listed in `unpaired_cyx` and makes the result incomplete (by reading `prepared.rs`). Debt 4394 says this case is "unreported"; that is wrong.
- The debts closed in the window (4034, 4335, 3225, 4385) match what the Opus audits verified.

## Errors in last night's records

- The Wave C spec gave 10 `sp_fr6_` tests; there are 11. Corrected with this report.
- The final report said the follow-up reviews read the code without running it. The reviewer of PR 125 did run tests.
- Debt 4394 put fifteen or more findings into one P3 item, including defects 1 and 3.

## Not checked

- PRs 120 to 123 were not re-read line by line; the Opus audits of 12:29 AM are relied on.
- Modeller, OpenMM energy comparison, and the Python test suite beyond CI.
- The probes were run in scratch and are not committed. They become the failing tests of the fix PR.

## Next sprint

Owner rulings, 2026-12-23: the two fix tracks plus a CHARMM spec; ConFind PR 2 included, in fresh sessions; the loader fix ships as 0.3.1 patched from the v0.3.0 tag; tracker changes applied.

| Track | Item | Debts | Ends with |
|---|---|---|---|
| 1. SystemPrep correctness | #7402 | 4403, 4404, 4380, 4388, 4405 | one PR |
| 2. Force-field loading in Python | #7403 | 4402, 4375, 4406 | two PRs, loader fix first and alone |
| 3. Release 0.3.1 | #7406 | 4402 | a branch ready to tag; the owner approves the publish |
| 4. CHARMM terms | #7404 | 4338 | a reviewed spec, no code |
| 5. ConFind PR 2 | #7405 | 3227, 3223 | staging record and attribution record |

Tracks 1, 2, 4 and 5 can run at the same time. Track 3 waits for the loader fix. Tracks 1 and 2 both edit `CHANGELOG.md`, so the second to merge needs a merge from main. Acceptance criteria are in the backlog items.

### Start prompts for track 5

Start each in a new top-level session. Do not resume or fork the session that wrote this report.

**Operator:**

> You are the reference-side operator for proxide ConFind PR 2, task_id 261222_proxide-sprint, backlog #7405. Read `.praxia/docs/specs/261222_confind-correctness-parity-v3.md` and do Task 2 only. Check first that the spec is committed and pushed. Work on a new branch and open a draft PR with the staging record. Stop and ask me if any rotamer bin is bad. You must never do clean implementation work afterwards, and nothing you learn from the reference program beyond what Task 2 asks for may go into the repository.

**Clean implementer, after the staging record is merged:**

> You are the clean-side implementer for proxide ConFind PR 2, task_id 261222_proxide-sprint, backlog #7405. Read `.praxia/docs/specs/261222_confind-correctness-parity-v3.md` and do Task 3 only. Never open Mosaist source, `proxide-rotlib-mosaist` source, any file with "divergence-notes" in its name, or `/tmp/mosaist_scratch`. You may run the staged reference binary by its recorded hash, but never build it. The sidecar must be committed and pushed before the run. The v3 comparison is not part of this task.

If either session needs the cluster, submit below the parity paper's priority.
