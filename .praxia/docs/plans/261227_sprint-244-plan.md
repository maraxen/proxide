---
title: 'Sprint 244 plan: structure-preparation correctness and the 0.3.2 release'
description: Requirements, acceptance checks, assumptions and order for the disulfide, histidine, term-order, index and force-field fixes, and the switch-off of hydrogen placement, that go into proxide 0.3.2.
status: draft
task_id: 261226_proxide-correctness-sprint
date: '261227'
---

# Sprint 244 plan

## Goal

Make a structure parsed by proxide chemically right before it is parameterized: real disulfides, sensible histidines, no silently wrong hydrogens, and no force-field content dropped without a word. Then release 0.3.2 from main. Base commit: `origin/main` at `109ebf6`.

## Owner rulings

- 2026-12-26: scope is the correctness fixes (4448, 4449, 4469, 4511, 4512, 4513, 4530). CHARMM (4338) waits. 0.3.2 is released from main; publishing needs its own approval.
- 2026-12-27: `load_rust` defaults to `add_hydrogens=False`. The clear-cut fixes start before this plan is approved.
- 2026-12-27: one combined hydrogen placer. This replaces an earlier ruling of the same day to reuse the SystemPrep placer, which was made on a wrong claim that its geometry was sound.
- 2026-12-27 (after the plan review): 0.3.2 ships without the placer. `add_hydrogens` is off by default, and `True` raises an error that points to OpenMM. The placer follows in 0.3.3.
- 2026-12-27: when the placer exists, ligands and ions keep their input atoms and are listed with a warning; water is always handled; an unknown residue inside a protein or nucleic acid chain raises. In a cut side chain every hydrogen with a defined position is placed and the others are listed with a warning.
- 2026-12-27: GLYCAM and Lipid21 are refused unless the user opts in.

## Non-goals

- CHARMM Lennard-Jones, NBFIX, Urey-Bradley and Drude support.
- Placing hydrogens (0.3.3, separate spec).
- Implementing the 1-4 scaling scripts of GLYCAM and Lipid21.
- pKa prediction in `parse_structure`. The pH rules stay as they are.
- Running the Python `<Script>` sections of OpenMM force-field files.
- ConFind (backlog 7405), which waits for a session opened by the owner.

## Evidence

All measured on 2026-12-26 and 2026-12-27 with throwaway probes; none of these numbers is a citable result.

| Finding | How |
|---|---|
| Both SG of every disulfide are typed as free thiols; 24 of 24 histidines become HIE | proxide 0.3.1, ff14SB, five `tests/validation/fixtures/tfr1` structures without hydrogens |
| Cause: nm cutoffs (0.25, 0.35, 0.4) on angstrom coordinates | read in `crates/proxide_rs/src/processing/protonation.rs` |
| `add_hydrogens=True` adds 1579 of the 2156 hydrogens OpenMM adds, and none on CA | 0.3.1, `f2c008r18.pdb` |
| Where it does place one with a fixed position, the median distance from OpenMM is 0.04 A (95th percentile 0.96 A) | same |
| SystemPrep places 2123 hydrogens; 795 are within 1.5 A of a second heavy atom (OpenMM: 1), and HA is a median 1.79 A off | `HydrogenSanitizer` at 109ebf6, same file |

## Track 1: clear-cut fixes (backlog 7463, four PRs, started)

- FR-1 (4449): two cysteines whose SG atoms are within 2.5 A become CYX. Another sulfur, such as SD of MET, does not count.
- FR-2 (4540): the histidine hydrogen-bond rule works in angstrom.
- FR-3 (4512): two parses of one file give identical arrays. Values and parameters do not change, only order.
- FR-4 (4511): joining structures shifts every field that holds indices, or sets it to None.
- FR-5 (4530): the Amber asset download retries temporary failures; URL and checksum live in one file.

## Track 2: switch the broken hydrogen placement off (backlog 7464, first part)

The placer itself is specified in `.praxia/docs/specs/261227_hydrogen-placer.md` and is not part of 0.3.2. Debts 4448 and 4544 stay open.

- FR-6: `parse_structure` with `add_hydrogens=True` raises before any file is read. The message says that placement is wrong in released versions, that OpenMM's `Modeller.addHydrogens` does it, and to pass `add_hydrogens=False`. This holds for every caller, the CLI option included.
- FR-7: `load_rust` defaults to `add_hydrogens=False`. Docstring, README, `docs/` and changelog agree.
- FR-8: `create_protein_dataset` (`src/proxide/ops/dataset.py`, line 176) no longer turns hydrogens on for electrostatics or van der Waals features. Before changing it, establish what those features contain for a file without hydrogens. If they would be computed from an incomplete atom set without any signal, the dataset warns and names the file.
- FR-9: `load_mdtraj` and `load_mdcath` add hydrogens with another library (`hydride`). They are not changed.
- FR-10: SystemPrep has the same class of error (debt 4544) and records its hydrogens in `approximate_atoms`. It is a Rust-only crate with no Python binding. Its documentation says that the positions are not usable for simulation; its code does not change in 0.3.2.
- FR-11: the Rust placement function and its unit tests stay until the placer replaces them. Python tests that pass `True` are listed in the PR, and each is either changed to expect the error or moved to a file that has its hydrogens. None is deleted without saying why.

Acceptance:

- AC-1: every public Python entry point that takes `add_hydrogens` is called with `True` in a test, and either raises the FR-6 error or is one of the two in FR-9.
- AC-2: `load_rust(path)` on a file without hydrogens returns the input atoms only.

## Track 3: force-field fidelity (backlog 7465, two PRs)

- FR-12 (4469): the template index of each atom comes from matching residue bonds and elements to the template, as OpenMM does, not from atom names alone. Names still decide which template is used. If the match fails (missing atom, extra inferred bond), the present name lookup is used and the residue is listed in the result; it is not silent.
- FR-13 (4513): every direct child of `<ForceField>` that proxide does not read raises an error that names the element and the file. `Info` is allowed.
- FR-14: inside residues, `<VirtualSite>` (4 and 5-site waters) and, in `<NonbondedForce>`, `<UseAttributeFromResidue>` (ff14SB itself) keep loading as today. An audit of all shipped files lists every other ignored nested element and attribute; each is read, refused, or written down as harmless with a reason.
- FR-15 (4513): `Script` and `InitializationScript` raise with a message that says what the file's script changes. For GLYCAM_06j-1 (two copies) and Lipid21 (two copies) that is the 1-4 scaling. The five implicit-solvent files hold only a script. `swm4ndp.xml` (`DrudeForce`) and `charmm36_cgenff.xml` (`Patches`) have no script and fall under FR-13.
- FR-16: `allow_unread_elements`, default false, on the force-field loader and on `OutputSpec`, loads such a file anyway. The loaded force field and the parsed structure list the unread elements in `unread_force_field_elements`. `LennardJonesForce` and `Include` stay refused with the option on. A merged load (several files) reports the elements of each file.
- FR-17: when a file has several problems, the message names all of them, so that check order does not decide what the user sees.

Acceptance:

- AC-3: for shuffled 1UBQ and a triosephosphate isomerase structure added as a fixture, OpenMM reads the same shuffled file, and each improper term agrees by atom name within 1e-3 kJ/mol. `tests/validation/test_improper_parity.py` (lines 240 to 257) pins the present order dependence and is replaced. That test blames OpenMM's cache of type signatures, so template indexing alone may not be enough: measure first.
- AC-4: a test loads every shipped XML file and compares the outcome with a checked-in table of loads and refusals. Tests to update: `tests/assets/test_forcefields.py` (372 to 386, 424 to 434), `test_load_all_forcefields.py`, `crates/proxide-core/tests/shipped_forcefield_xml.rs`, and the script-only test in `xml_parser.rs` (1082 to 1093).
- AC-5: ff14SB, ff19SB and the 3, 4 and 5-site water files load as before, with identical parameters.

## Track 4: release 0.3.2 (backlog 7466)

- FR-18: the version, changelog and README are updated, and the README examples run as printed against the built wheel. The changelog lists the behaviour changes: disulfides, histidines, the new default, the refusal of `add_hydrogens=True`, refused files, and the export's refusals from sprint 236.
- FR-19: the wheel passes the smoke test and a check from a clean environment. Publishing waits for the owner.

## Assumptions

- A1 (verified, read): `determine_protonation_states` runs on every parse, so track 1 changes residue names (CYS to CYX, HIS to HID) for users who never load a force field.
- A2 (verified, searched): in the sibling checkouts, `aminx` forwards `add_hydrogens` only when its caller gives it, and one of its tests passes `True` on an MSE structure; that test will fail with 0.3.2 and its owner is told before the release. Five prolix scripts pass `True` or are named for it: `simulate_explicit_rust.py`, `diagnose_fire_nan.py`, `debug_proxide_torsions.py`, `debug_proxide_params.py`, and one that uses its own loader.
- A3 (unverified): no user of `create_protein_dataset` relies on the added hydrogens. FR-8 checks what the features contain.
- A4 (verified by the review, read): nothing in `src/` loads GLYCAM or Lipid21 by default.
- A5 (unverified): graph matching costs little on a protein of 10,000 atoms. Measure it in track 3.

## Order

1. Track 1 PRs, in any order.
2. Track 2 after track 1's disulfide PR.
3. Track 3 after track 1's term-order PR, since both touch the same arrays. Its two PRs are independent.
4. Track 4 last.
5. The placer spec is revised and reviewed again before any of its code is written.

Haiku implements, Sonnet reviews, Opus audits. Every merge is the owner's decision.

## Revision log

- 2026-12-27: first draft.
- 2026-12-27: adversarial review by a Sonnet spec-challenger (dispatch `dsp_2fc7efd5d180b420`), verdict not ready, 21 objections. The owner then moved the placer to 0.3.3. Track 2 is now only the switch-off; the placer has its own spec, which answers objections 1 to 17. Track 3 is rewritten for objections 18 to 21. Requirement and acceptance ids are renumbered.
