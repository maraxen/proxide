---
session_id: "7ed2ee65"
topic: "proxide idea-001: should OpenMM-style forcefield FFXML be converted to a lossless compressed protobuf (.pb.zst), and if not, what instead? Options only, no code."
task_type: "architectural"
winner: "H+A: Do not build protobuf now. Keep plain XML canonical and shipped; first make the parser handle or loudly refuse everything it currently drops."
created_at: "2026-12-22T21:07:03.773893+00:00"
---

# Brainstorm: proxide idea-001: should OpenMM-style forcefield FFXML be converted to a lossless compressed protobuf (.pb.zst), and if not, what instead? Options only, no code.

## Problem Frame
[ASSUMPTION] Frame. Fixed: upstream FFXML is the source of truth and keeps arriving from OpenMM/CHARMM/Amber; no term may be dropped or rounded in any stored derivative; unknown elements must stay visible; third-party users may pass XML paths to OpenMM. Negotiable: what ships in the wheel, whether a derived cache exists, schema design, parser scope, and whether to do anything at all. That is my frame; confirmed.

## Idea Pool
- [ai] A. Status quo: ship plain XML, do nothing
- [ai] B. Deduplicate assets only (110 unique of 124; charmm36_nowaters near-duplicate of charmm36_2024), XML stays
- [ai] C. Ship .xml.zst as the packaged form of the canonical XML (byte-identical on decompress), loader reads both
- [ai] D. Derived .pb.zst cache of today's ForceField structs, built on first load, off by default
- [ai] E. Typed protobuf schema (one unified, decimal strings preserved, unknown elements carried as generic nodes), replacing XML in the wheel
- [ai] F. Generic XML-tree protobuf (element/attribute/text nodes, string table), schema-agnostic and lossless
- [ai] G. In-process memoisation of the parsed force field keyed by content sha256
- [ai] H. Complete the parser first (handle or loudly refuse Include, Patches, UreyBradley, NBFIX, CustomTorsion), then revisit any binary format
- [ai] I. Optional downloadable asset pack: wheel ships protein/water core, rest fetched with sha256 pins
- [user] [ASSUMPTION] Two factions. Faction 1, "change the container, not the format" (A, B, C, G): XML stays canonical; bytes are recoverable exactly; benefit is mostly installed size (75 MB to about 3.4 MB for C; wheel download only about 5.3 to 3.4 MB since wheels already deflate) and no schema to maintain. Faction 2, "a binary schema" (D, E, F): could cut XML tokenising time, but not the Python dict construction (341 of 877 ms proxy), and D/E are only as complete as the parser, which silently drops whole force terms. H is a prerequisite either side may need; I changes distribution instead.
- [user] [ASSUMPTION] Both factions are steelmanned and I have no further novel approaches. Strongest case for binary: a complete typed schema would give validation at build time and faster repeated loads in MD and rotlib pipelines, and rotlib already has a protobuf+zstd pipeline to share. Strongest case for container-only: zero new information loss, one small reader change. I am done generating; move to convergence.

## Decision Log
- [ACCEPT] H+A: keep plain XML canonical and shipped, no protobuf now; first make the parser handle or loudly refuse what it drops: Lossless by construction. The measured defect is in parsing, not storage: CHARMM36 Urey-Bradley, NBFIX and 188 CustomTorsion impropers are silently dropped and 12 files load as empty. No stated size or speed requirement (assumption).
- [DEFER] C: ship .xml.zst: Runner-up. Byte-identical recovery; installed 75.2 MB -> about 3.4 MB, but wheel download only about 5.3 -> 3.4 MB. Costs: loader.py rglob/listing, Rust File::open, charmm_ic.rs path, licence TSV paths (unverified), external OpenMM users of asset paths. Adopt if installed size becomes a requirement.
- [DEFER] D: derived .pb.zst cache of ForceField, off by default: Only if repeated load time becomes a requirement and H is done. Today's structs are f32 and incomplete, so a cache would freeze the loss; Python dict construction (about 341 of 877 ms by pickle proxy) stays. Needs content-sha key plus parser version, atomic writes, no default location.
- [REJECT] E: typed lossless protobuf replacing XML: Schema must track many element families (30 distinct top-level tags seen), Patches and embedded scripts; large maintenance, round-trip risk, and no measured gain over C on size. The rotlib pipeline is a precedent for tooling, not a reason.
- [REJECT] F: generic XML-tree protobuf: Can be lossless at the tree level (not byte-identical: comments, whitespace, attribute order need care) but is XML in another syntax; consumers still need typed interpretation. Size and speed gain unmeasured.
- [DEFER] B: deduplicate assets: Cheap (5.75 MB raw exact duplicates plus one ~17 MB near-duplicate) but removing paths can break name lookups and variants carry different metadata; separate hygiene item.
- [DEFER] G: in-process memoisation; I: downloadable asset pack: G helps only repeated loads in one process (no evidence that happens). I adds network and integrity machinery for a roughly 5 MB wheel cost; not justified.

## Measurements

*Added by hand after finalize (the generator left these sections empty). Unregistered scratch runs, 2026-12-22, for this decision only. Do not cite as findings. Installed `_proxider.abi3.so` (built Nov 2 12:04) is older than the last forcefield commit (Nov 2 12:21), so the current source may behave differently. `OMP_NUM_THREADS=2`.*

| Directory under `src/proxide/assets` (direct files) | Files | Raw MB | deflate-9 MB | zstd-19 MB |
|---|---|---|---|---|
| openmm_bundled | 35 | 34.77 | 2.25 | 1.37 |
| charmm | 6 | 19.94 | 1.21 | 0.70 |
| amber | 18 | 7.47 | 0.40 | 0.26 |
| gaff/ffxml | 8 | 5.46 | 0.86 | 0.63 |
| openmm_bundled/amber14 | 14 | 4.88 | 0.22 | 0.12 |
| all others | 43 | 2.71 | 0.34 | 0.28 |
| **total** | **124** | **75.22** | **5.28** | **3.35** |

zstd-3 total: 5.00 MB. Unique by sha256: 110 files, 69.48 MB raw, 3.07 MB zstd-19. Compressed sizes are per-file sums; no wheel was built.

| File | Raw MB | `load_forcefield` median ms | `pickle.loads` of the result ms | zstd-19 kB |
|---|---|---|---|---|
| openmm_bundled/charmm36_2024.xml | 16.9 | 877 | 341 | 535 |
| charmm/charmm36_nowaters.xml | 16.9 | 955 | not run | not run |
| openmm_bundled/charmm36.xml | 5.9 | 332 | 99 | not run |
| amber/GLYCAM_06j-1.xml | 3.4 | 159 | 47 | 40 |
| protein.ff19SB.xml | 0.4 | not run (`load_force_field`: 91) | 4 | 61 |

- `load_forcefield` time includes building Python dicts. `pickle.loads` is only a rough proxy for that part; the split was not profiled.
- 124 files: 119 load, 5 fail (amoeba2009, amoeba2013, amoeba2018, iamoeba: AmoebaVdwForce unsupported; pdbNames.xml is not a forcefield).
- 12 of the 119 load with every count zero: charmm/charmm36.xml, amber14-all, amber19-all, 3 amoeba `_gk` files, 5 openmm_bundled/implicit files, water/opc_standard.
- Silently dropped (`_ => {}` in `crates/proxide-core/src/forcefield/xml_parser.rs`): among others Include, Patches, AmoebaUreyBradleyForce, LennardJonesForce, CustomTorsionForce, DrudeForce, scripts. charmm36_2024.xml holds 2392 Urey-Bradley terms and 116 NBFixPair; charmm36.xml holds 188 CustomTorsion impropers. `loader.py` (line 299) sets Urey-Bradley params to empty.

## Assumptions

- The owner has no stated size or load-speed requirement. Every "user" answer in this session was written by the agent.
- Per-file deflate-9 approximates what a wheel does today.
- Numbers narrow to f32 in today's structs, so a cache of them is not lossless (read in `forcefield/types.rs`).
- Consumers that read asset paths (external OpenMM use) exist in principle; none was searched for outside this repo.

## TBDs

| TBD | Effect |
|---|---|
| Does the owner need a smaller install or faster loading? | Size reopens C; speed reopens D after H |
| Does a rebuilt extension behave the same? | Re-measure before acting |
| Do any current workflows depend on the dropped terms (CHARMM36 Urey-Bradley, NBFIX, impropers)? | Sets the priority of H; possible physics defect, not filed |
| Full list of path consumers that `.xml.zst` would break | Needed before adopting C |
| Would refuse-by-default break `crates/proxide-rotlib/src/geometry/charmm_ic.rs`, which loads a CHARMM36 file through the same parser? (not checked) | Check before implementing criterion 1 |

## Pre-mortem Record
**User:** [ASSUMPTION] Pre-mortem: "fix the parser first" grew into an open-ended OpenMM reimplementation and stalled, so the silent drops stayed. Or loud refusal was switched on and broke users who load charmm36.xml for the terms that do work. Or the install size became a real complaint meanwhile. Mitigations: scope the first step to refusal/reporting of unhandled elements (not full support), give an explicit opt-out that names what is dropped, implement terms one at a time with citations, and reopen C when an installed-size requirement is stated.
**AI:** _not recorded_

## Acceptance Criteria
*Proposed by the agent, not reviewed by the owner.*

- [ ] **Given** an FFXML with a top-level element the parser does not handle (metadata such as `Info` on an explicit ignore list excepted), **when** loaded with default settings, **then** loading fails with an error naming every such element.
- [ ] **Given** an explicit opt-out, **when** the same file is loaded, **then** the result lists the dropped elements.
- [ ] **Given** `openmm_bundled/charmm36.xml`, **when** loaded, **then** Urey-Bradley, NBFIX and CustomTorsion terms are represented with counts equal to the XML, or the load reports them as dropped.
- [ ] **Given** `amber14-all.xml` (Include only), **when** loaded, **then** it is resolved or refused, never returned with all counts zero.
- [ ] **Given** this decision, **then** no protobuf schema is added and XML assets stay byte-unchanged.
