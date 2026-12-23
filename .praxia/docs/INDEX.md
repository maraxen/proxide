# proxide Internal Docs

Superseded and archived docs: [HISTORY.md](HISTORY.md).

## Daily

## Handoffs
- [260601_confind-fullprot-distogram](handoffs/260601_confind-fullprot-distogram.md) — Full-protein CB distogram parity test in confind: 1DC7 (all 20 AAs, 124 res); revert 2ZTA rotlib distogram
- [260601_confind-parity-merge](handoffs/260601_confind-parity-merge.md) — confind parity tests merged to main; 48/36 pass/ignored; deferred: constrained_contacts + 1DC7 GLY/PRO parity
- [260601_proxconfind3-close](handoffs/260601_proxconfind3-close.md) — proxconfind3 session close: constrained-contacts + 1DC7 GLY/PRO parity tests; 52/36 pass/ignored; main at ac8776e
- [260601_rotlib-fixture-expansion](handoffs/260601_rotlib-fixture-expansion.md) — Expand rotlib parity test fixtures: GLY/PRO coverage, real backbone diversity, distogram tests beyond small.pdb

## Plans
- [261223_sprint-236-plan](plans/261223_sprint-236-plan.md) — Requirements, acceptance commands, assumptions, order and gates for the five tracks of sprint 236.
- [260616_cargo-publish-new-crates](plans/260616_cargo-publish-new-crates.md)
- [260602_rotlib-confind-actions](plans/260602_rotlib-confind-actions.md) — Implementation plan for post-NLM-synthesis code and doc actions in proxide-rotlib and proxide-confind
- [260529_rotlib_impl_plan](plans/260529_rotlib_impl_plan.md)
- [260417_comprehensive-deployment-plan](plans/260417_comprehensive-deployment-plan.md)
- [260416_deployment-plan](plans/260416_deployment-plan.md)
- [260416_phase2-plan](plans/260416_phase2-plan.md)

## Specs
- [261222_confind-correctness-parity-v3](specs/261222_confind-correctness-parity-v3.md) — Make confind fail on missing rotamer data, find why parity v2 failed, and freeze the v3 comparison before that answer is seen.
- [261222_proxide-idea-001-should-openmm-style-for](specs/261222_proxide-idea-001-should-openmm-style-for.md)
- [261222_sysprep-wave-c-closeout](specs/261222_sysprep-wave-c-closeout.md) — SystemPrep::run() parameterizes the structure, runs both input and geometry gates, and returns a PreparedSystem that never shows an unknown value as zero.
- [261208_gaff2-bathos-v1-parity-record](specs/261208_gaff2-bathos-v1-parity-record.md) — Converged coherence specification aligning proxide Sprint 164 GAFF2 atom-typing, parm.dat/FFXML, and Rust parity with built and planned bathos and agentic-parity-paper standards.
- [261123_pdb-writer-icode-hetero](specs/261123_pdb-writer-icode-hetero.md) — Debt #3583 rescoped: extend main's write_pdb/write_mmcif/write_npz with insertion codes and a per-atom hetero flag, behind per-call options, with an additive *_reported WriteReport (counts, coded findings, sha256), phase-boundary telemetry and an opt-in provenance sidecar; ports the archived aminx 095a49e0 PDB tests as acceptance tests
- [261102_clean-room-functional-specification-proxide-confind-proxide-rotlib-and-proxide_fixer](specs/261102_clean-room-functional-specification-proxide-confind-proxide-rotlib-and-proxide_fixer.md) — Clean-room behavioral specification for proxide-confind, proxide-rotlib, and proxide_fixer under MIT license, covering mathematical formulas with citations, a typed configuration section (Cβ clash policy, crowdedness mode, freedom mode, scope, cutoffs), Option<f64> dihedrals (#1897), IUPAC omega (#1903), chain semantics (#1904), fixer repack tests (#1891), and CCD parser fallbacks (#1933).
- [261102_design-utilities-placement](specs/261102_design-utilities-placement.md) — Engineering specification for Slice 1 and Slice 2 design-screening utilities in proxide: proxide.seqqc and proxide.geometry.contacts (contact analysis, Shrake-Rupley SASA, self-association screening, and alignment overlap), with exact API signatures, batching contracts, selftest gates, and bathos parity verification across 4 runs
- [261102_proxide-stable-hardening-and-cisternal](specs/261102_proxide-stable-hardening-and-cisternal.md) — Deeper audit and remaining work after 0.1.0: licensing, sdist, stable-surface gaps, cisternal skill and plugin, provenance and telemetry, unified CLI and MCP
- [261001_proxide-config-file](specs/261001_proxide-config-file.md) — One resolver (explicit > PROXIDE_* env > [tool.proxide] > ~/.config/proxide/config.toml > default) for threads, XTC offsets dir, fetch cache/mirrors, tool paths and dev fixtures; science parameters and secrets deliberately excluded
- [260910_proxide-silent-substitution-observability](specs/260910_proxide-silent-substitution-observability.md) — Canonical diagnostics channel, connected telemetry, provenance/parity attestation, and a chemical-space coverage gate — built by generalising mechanisms proxide already has
- [260821_rust-port-skill-draft](specs/260821_rust-port-skill-draft.md) — Proposal for a reusable skill covering Python→Rust ports of validated algorithmic code, distilled from the GAFF2 atom-typer port (260821)
- [260729_proxide-tmalign-phases-2-5](specs/260729_proxide-tmalign-phases-2-5.md) — Remaining seeds, parity harness, orx-parallel, PyO3 bindings, bathos benchmark for the TM-align port
- [260630_proxide-jaccard](specs/260630_proxide-jaccard.md) — proxide-jaccard crate — pairwise Jaccard distance matrices over scaled-MinHash genome sketches, parallelized with orx-parallel
- [260618_system-prep-scope](specs/260618_system-prep-scope.md) — #977 EPIC RESEARCH: full system-prep audit — 12-component inventory (present/partial/missing), reference-tool matrix, MIT licensing survey, prioritized child DAG (C1–C13)
- [260605_browser-wasm-parallel](specs/260605_browser-wasm-parallel.md) — Browser WASM parallelism: orx-parallel + wasm-bindgen-rayon + proxide-parallel-rt; 6 open risks; awaiting oracle critique
- [260604_rotlib-ic-geometry-schema](specs/260604_rotlib-ic-geometry-schema.md) — Unified residue_geometry.proto (IcRecord build-tree schema, multi-source) + CHARMM36 RTF/CCD importers + parse_master dev tool (#987, #988); supersedes #976
- [260604_rotlib-multi-source-arch](specs/260604_rotlib-multi-source-arch.md)
- [260603_charmm-ic-sourcing](specs/260603_charmm-ic-sourcing.md) — Implementation spec — source rotamer template internal coordinates from bundled CHARMM36 FFXML (all residues) to match MASTER rotlib.bin geometry and reduce confind load_pb drift
- [260602_design-the-proxide-master-crate-backbone](specs/260602_design-the-proxide-master-crate-backbone.md)
- [260602_dunbrack-rotlib-protobuf-cis-pro](specs/260602_dunbrack-rotlib-protobuf-cis-pro.md) — Dunbrack 2010 → protobuf+zstd rotamer library; adds cis-PRO (CPR); MIT-code/ODC-BY-data; geometry engine (proline-first)
- [260602_proxide-master-spec](specs/260602_proxide-master-spec.md)
- [260529_rotlib_testplan](specs/260529_rotlib_testplan.md) — Test plan for proxide-rotlib — 55 unit + 4 integration tests across 6 modules

## Manifests

## Actuation Surfaces

## Audits
- [261223_opus-review-of-sprint-233](audits/261223_opus-review-of-sprint-233.md) — Review of the Sonnet-authored work merged in PRs 119 to 125, with four defects reproduced in proxide_fixer, one in the released force-field loader, and the next sprint.
- [261103_crates-io-versions](audits/data/261103_crates-io-versions.jsonl)
- [261102_mosaist-derivation-map](audits/261102_mosaist-derivation-map.md) — Module-level map of which proxide code derives from Mosaist, adapts it, or is independent, with what was verified against source and published crates.
- [260824_ligand-reference-frame-final-review](audits/260824_ligand-reference-frame-final-review.md) — Final review verdict and disposition for the 10-task proxide-ligand-frame implementation plan (branch feat/ligand-reference-frame-spec)
- [260820_gaff2-parity-verdict](audits/260820_gaff2-parity-verdict.md) — Phase 5 graded verdict (PARITY, as of the PR

## Research
- [261124_ff-parameter-original-terms](research/261124_ff-parameter-original-terms.md) — Debt #3599 findings (Tinker licence for AMOEBA, no stated GLYCAM terms) and the status of the MacKerell clearance request (debt #3258)
- [260922_optional-dep-test-preflight](research/260922_optional-dep-test-preflight.md) — Assessment of optional-dependency-gated test execution when rdkit, mdtraj, h5py, and tables are installed at uv.lock versions on Python 3.11
- [260729_tm-align-phase-2-algorithm-map](research/260729_tm-align-phase-2-algorithm-map.md) — Line-referenced map of USalign's 5 seeding strategies, get_score_fast, DP_iter/NWDP_TM/TMscore8_search, and final multi-TM output
- [260630_arrow-ipc-prototype](research/260630_arrow-ipc-prototype.md) — proxide-jaccard — Arrow IPC + sorted accession index prototype, measured against the real corpus; planus vs flatbuffers vs Arrow IPC tradeoff analysis
- [260603_branch-torsion-offset-diagnostic](research/260603_branch-torsion-offset-diagnostic.md) — #869 diagnostic: measure branch atom torsion offsets in MASTER rotlib.bin; hypothesis = failing residues (GLU/PHE/ASP/LEU/VAL/MET) have offset != template constant; pass = confines error source; fail = error from bond angles or CB placement
- [260603_master-rotlib-cartesian-derivation](research/260603_master-rotlib-cartesian-derivation.md) — Backlog
- [260602_dunbrack-geometry-synthesis](research/260602_dunbrack-geometry-synthesis.jsonl)
- [260602_rotlib-notebook-plan](research/260602_rotlib-notebook-plan.md) — NotebookLM research notebook plan for rotamer library and confind — sources, prompts, and expected outputs to ground project direction

## Decisions
- [260827_alphex-runtime-dependency-d4-superseded](decisions/260827_alphex-runtime-dependency-d4-superseded.md) — alphex promoted from dev-only to runtime dependency in proxide, superseding decision D4 for this repo specifically
- [260818_gaff2-parity-verdict-policy](decisions/260818_gaff2-parity-verdict-policy.md) — Verdict policy and tolerances for bathos-literature-parity validation of GAFF2 atom typing implementation
- [260623_coords_to_chi_path](decisions/260623_coords_to_chi_path.md) — ADR: pure-Python coords→χ + chi_to_coords chosen; PyO3/Rust deferred (B4 #2654)
- [260602_contact-threshold-adr](decisions/260602_contact-threshold-adr.md) — Architecture decision record for CONTACT_THRESHOLD in proxide-confind — const vs. public arg with cited default

## Preregistration

## Reference
- [261021_release-checklist](reference/261021_release-checklist.md) — Numbered steps for the proxide release procedure (cutting a release to PyPI)
- [260821_gaff2-rust-port-lessons](reference/260821_gaff2-rust-port-lessons.md) — Phase-by-phase record of the Python→Rust port of the GAFF2 DEF-grammar atom typer (crates/proxide-gaff2), including per-module adversarial-verify verdicts and the 100%-exact-reproduction regression gate

## Roadmaps

## Archive

## Misc
- [260630_jaccard-output-format-debt](misc/260630_jaccard-output-format-debt.md) — Tech debt — proxide-jaccard's dense symmetric .npy output is an MVP choice; revisit for memory/IO efficiency once matrix sizes and JAX consumption patterns are known
- [260623_gaff2-typing-debt](misc/260623_gaff2-typing-debt.md) — Tech debt — deeper audit of GAFF2 atom typing + parity CI tests against AmberTools/OpenFF reference
- [260417_oracle-critique-01-1](misc/260417_oracle-critique-01-1.md)
- [260417_oracle-critique-01](misc/260417_oracle-critique-01.md)
- [260417_oracle-critique-02](misc/260417_oracle-critique-02.md)
- [260417_oracle-critique-03](misc/260417_oracle-critique-03.md)
- [260417_untitled-1](misc/260417_untitled-1.md)
- [260417_untitled-2](misc/260417_untitled-2.md)
- [260417_untitled-3](misc/260417_untitled-3.md)
- [260417_untitled](misc/260417_untitled.md)

## Superpowers
> Skill outputs live in `.praxia/docs/superpowers/plans/` and `.praxia/docs/superpowers/specs/.
- [plans](superpowers/plans/) — brainstorming + writing-plans outputs
- [specs](superpowers/specs/) — specification outputs

