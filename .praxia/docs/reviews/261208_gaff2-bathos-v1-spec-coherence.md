---
title: Adversarial Spec Coherence Review — GAFF2 Parity under Bathos 1.0.0 and Agentic Parity Paper
date: '261208'
task_id: 261208_sprint-gaff2-bathos-parity-paper
status: converged_near_ready
---

# Adversarial Spec Coherence Review: `261208_gaff2-bathos-v1-parity-record`

## Summary Verdict

- **Final Challenger Verdict (Round 4):** `near_ready` (`0` blocking objections, `1` minor non-blocking warning `R4-W1`, immediately incorporated into `r3`).
- **Deterministic Spec Lint & Evidence Verification:** `praxia spec lint`, `praxia spec lint --check-evidence` (`L4` against `/home/marielle/projects/proxide/.praxia/evidence.jsonl`), and `praxia spec extract` all pass with `0` blocking findings, `0` warnings, `unparsed: []`, and `missing_sections: []`.
- **Prerequisite `bathos` Feature Filed:** [`bathos #7113`](file:///home/marielle/projects/bathos) — *Support StringArray in sealed_dump.v1 and per-input dump member lookup in `_evaluate_per_input_manifest`*.

---

## Participants & Provenance

- **Spec Under Review:** [261208_gaff2-bathos-v1-parity-record.md](file:///home/marielle/projects/proxide/.claude/worktrees/261208-gaff2-bathos-parity/.praxia/docs/specs/261208_gaff2-bathos-v1-parity-record.md) (`r0` -> `r1` -> `r2` -> `r3`)
- **Spikes (`holds`, `resolved` in `evidence.jsonl`):**
  - `S3` (`evidence:proxide:01M9C76TWV8J6Z8RWCWHVHBWRK`)
  - `S9` (`evidence:proxide:01M9C78PDCHFSRZN0TEHNB67FE`)
  - `S10` (`evidence:proxide:01M9C79F45GBJ7QDNJTZYE92N9`)
  - `S11` (`evidence:proxide:01M9C7AFHYWRW0SVAC4ZFA7M76`)
- **Agents:**
  - `spec-challenger`: `597977c7-6233-483e-8c50-1251fde3962f` (Rounds 1, 2, 3, 4)
  - `spec-defender`: `7013976b-1780-4d98-b248-fb70daa8a093` (Round 1)
  - `oracle`: `1b385cfa-8644-47e5-9d6a-2486458a8cee` (Round 1 adjudication)

---

## Owner Decisions Ratified (OD1–OD5 + Epic §3.3 Update)

| ID | Topic | Ratified Choice | Implementation Adjustment |
|----|-------|-----------------|---------------------------|
| **OD1** | `bathos 0.20.0` `StringArray` + `per_input` `sealed_dump` blocker (`C2`) | Split Track C: execute `gaff2_parm_dat` in C1 on `0.20.0`; gate `gaff2_typing` + chained `gaff2_rust` in C2 behind `bathos #7113` + `#6987` (`WP05c`); gate `readiness` + `WP43` in C3 behind Ring 4 `#6844`. | `bathos #7113` filed (`P1`); Track C cleanly partitioned into Tasks 3, 4, 5. |
| **OD2** | GPL `ATOMTYPE_GFF2.DEF` policy (`tests/test_gaff2.py:22-24`, `C9`, `R2-C2`) | Keep strict human-only/CI fetch policy (`agents never fetch or stub ATOMTYPE_GFF2.DEF`). | Track C1 uses MIT `crates/proxide_py` (`gaff2_parm_dat` needs no DEF); `crates/proxide_py_gpl` + full DEF `pytest` run only in CI or after owner pre-stages `ATOMTYPE_GFF2.DEF`. |
| **OD3** | `prior_runs`, `ParmEd` provenance, & submission bar (`C5`, `R2-C1`) | Non-empty `prior_runs` on all 3 records (`retrospective`); `owner_stated` `1e-6` preprint-only with Track C3 Route V Q13 upgrade. **Updated by `R2-C1`:** PyPI `ParmEd` distributes `.tar.gz` sdist only (no `.whl`), which Epic §3.3:584-594 forbids for release form -> switched `ParmEd` to `upstream_live` commit form (`ParmEd/ParmEd` clean checkout, `--no-editable`). | Spec `D3` documents the sdist->commit-form Epic §3.3 resolution; `R3-W1` adds `verify_checkout_commit()["dirty"] is False` guard. |
| **OD4** | Unified Python 3.13/3.14 parity env & Rust target (`C8`, `R2-C3`, `R3-W2`) | Unified Python 3.13/3.14 parity venv with pinned `bathos == bth 0.20.0` (avoiding `#6928 Check 2` `CAPABILITY_SKEW`); validate `crates/proxide_py_gpl` (`proxide._proxider.assign_gaff_atom_types`) in Track C2 via `package`-scope Python wrappers. | Online Py3.13/3.14 solve check with fallback to Py3.13; added `_gaff2_parmdat_validation.py` and `_gaff2_rust_validation.py` + `[[tool.ty.overrides]]`. |
| **OD5** | `agentic-parity-paper` `#7109` & `WP60` (`C10`) | Open clean `agentic-parity-paper` branch in Track B solely to add a standalone `proxide GAFF2 (#7109)` Prong-1 planning row in `§11.2`, keeping `WP60` line 3516 untouched and citing zero badges until Track C grades. | Track B edits §11.2 planning table only; `WP43` (`--write-table`) stays in Track C3. |

---

## Round-by-Round Convergence Ledger

### Round 1 (`r0` -> `r1`): 14 Objections (`C1–C11` blocking, `C12–C14` warning)
- **Dismissed:** `spec-defender` and `oracle` dismissed Challenger's `C14` request to add `rdkit`/`parmed` to `[environment].frameworks` (`DECLARABLE_FRAMEWORKS` is strictly `{"jax","torch","numpy","other","none"}`).
- **Upheld & Resolved in `r1`:** `L4` evidence ledger (`S3`, `S9`–`S11`), Track C split + `bathos #7113`, exact `bth parity` CLI flags (`grade <decl>`, `report build`, `export --out`, `capture-ref-env --python --cwd`), Wave 1 -> Wave 2 `chained_record` sequencing, honest `prior_runs` + Q13 Route V plan, manual `registry` + `AxisBounds` + `input_shapes`, closed `JUDGEMENT_STEPS`, `package`-scope wrapper, human-only DEF policy, standalone `#7109` row preserving `WP60`, deterministic `MASS_REFERENCE` pytest fix, `contradiction`/`omission` discrepancy taxonomy + independent `.mol2` decode, and `[[shared_stage]]` / `STANDARD_POOL_CRITICAL_1_0_0`.

### Round 2 (`r1` -> `r2`): 5 New Objections (`R2-C1`–`R2-C3` blocking, `R2-W1`–`R2-W2` warning)
- **`R2-C1`:** PyPI `ParmEd` publishes `.tar.gz` only -> switched to `upstream_live` commit form per Epic §3.3:584-594.
- **`R2-C2`:** `crates/proxide_py_gpl` embeds `ATOMTYPE_GFF2.DEF` at compile time (`rules_loader.rs:54-55`) -> moved `proxide_py_gpl` to Track C2 and separated non-DEF vs owner-staged/CI DEF pytest gates in FR-2/Task 1.
- **`R2-C3`:** Added `package`-scope `src/proxide/chem/_gaff2_parmdat_validation.py` (`np.ndarray` table extractor for `G06`/`G25`), explicit `witnesses` + `ref_env_blob_sha256`, and online Py3.13/3.14 parity env pre-flight with Py3.13 fallback.
- **`R2-W1` / `R2-W2`:** Specified `--surface`, `--alias-map`, `--axes` for `G09` and split Task 4 (C2) from Task 5 (C3).

### Round 3 (`r2` -> `r3`): 5 Precision API/CLI Objections (`R3-C1`–`R3-C3` blocking, `R3-W1`–`R3-W2` warning)
- **`R3-C1`:** Removed nonexistent `dataset_sha256=` kwarg from `write_cell_evidence` (`evidence.py:225-245`); specified single-element `input_sha256={"ours": [gaff_dat_sha256], "reference": [gaff_dat_sha256]}` (`grader_registry.py:756-771`).
- **`R3-C2`:** Specified exact `bth registry extract/build/drift` flags/configs (`registry/cli.py:225-425`) ordered after `<parmed_checkout>` in Track C1.
- **`R3-C3`:** Mandated explicit `--parity-store` (`<scratch_store>` vs `<live_store>`) across all store-touching CLI commands (`store.py:4-9`, `#6976`).
- **`R3-W1` / `R3-W2`:** Added `--no-editable` `ParmEd` install + clean-checkout check (`ref_witness.py:182-224`, `G07`) and `[[tool.ty.overrides]]` entry for `_gaff2_rust_validation.py`.

### Round 4 (`r3` verification): `near_ready` (`0` blocking, `1` warning `R4-W1`)
- **`R4-W1` (applied immediately in `r3`):** Clarified flat top-level `verify_git = false` key in `*_manual.toml` (`drift.py:258-261`) and passing existing `<WT>` as `<checkout>` in Track C2.

---

## Reconciled Sprint Artifacts
- Converged Spec: [261208_gaff2-bathos-v1-parity-record.md](file:///home/marielle/projects/proxide/.claude/worktrees/261208-gaff2-bathos-parity/.praxia/docs/specs/261208_gaff2-bathos-v1-parity-record.md)
- Sprint 164 Plan TOML: [261208_sprint-gaff2-bathos-parity-paper.toml](file:///home/marielle/projects/proxide/.praxia/sprint_plans/261208_sprint-gaff2-bathos-parity-paper.toml)
- Reconciled Backlog Items: `proxide` `#7110`, `#7111`, `#7112`; `agentic-parity-paper` `#7109`; prerequisite `bathos` `#7113`.
