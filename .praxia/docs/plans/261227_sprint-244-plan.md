---
title: 'Sprint 244 plan: structure-preparation correctness and the 0.3.2 release'
description: Requirements, acceptance checks, assumptions and order for the hydrogen, disulfide, histidine, term-order and force-field fixes that go into proxide 0.3.2.
status: draft
task_id: 261226_proxide-correctness-sprint
date: '261227'
---

# Sprint 244 plan

## Goal

Make a structure parsed by proxide chemically right before it is parameterized: real disulfides, sensible histidines, all hydrogens present, named and in the right place. Then release 0.3.2 from main. Base commit: `origin/main` at `109ebf6`.

## Owner rulings

- 2026-12-26: scope is the correctness fixes (4448, 4449, 4469, 4511, 4512, 4513, 4530). CHARMM (4338) waits. 0.3.2 is released from main; publishing needs its own approval.
- 2026-12-27: `load_rust` defaults to `add_hydrogens=False`. The clear-cut fixes start before this plan is approved.
- 2026-12-27: one combined hydrogen placer. This replaces an earlier ruling of the same day to reuse the SystemPrep placer, which was made on a wrong claim that its geometry was sound.

## Non-goals

- CHARMM Lennard-Jones, NBFIX, Urey-Bradley and Drude support.
- Matching OpenMM's energy-minimised hydrogen positions for rotatable groups.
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

## Track 2: one hydrogen placer (backlog 7464, debts 4448 and 4544)

- FR-6: One function decides which hydrogens are missing and where they go. `add_hydrogens` in `parse_structure` (first and later models) and SystemPrep both call it. The two old placement routines are removed.
- FR-7: The list of hydrogens (name and parent atom) comes from the force-field template when `force_field` is given, with the same terminal-template choice as the parameterizer. Otherwise it comes from OpenMM's `hydrogens.xml`, using the residue variant already chosen (CYX, HID, HIE, HIP, ASH, GLH, LYN) and the `terminal` rules.
- FR-8: Hydrogens in the input are never moved, renamed, removed or duplicated. A complete structure comes back unchanged. Names that are known aliases count as present (for example H1 for H on a first residue, HB1/HB2 numbering, and deuterium). Two readings of an existing name that cannot be told apart raise an error naming the residue.
- FR-9: A residue with heavy atoms and no template raises an error that names chain, number, insertion code and residue. Exempt: monatomic ions, which have no hydrogens. Water has a template. Selenomethionine (MSE) uses the MET list, because its hydrogens and their parents are the same; other modified residues raise. `aminx` parses an MSE structure with `add_hydrogens=True` (`tests/io/test_modified_residue_typing.py`) and must keep working.
- FR-10: A missing parent atom, or too few bonded atoms to define a position, raises an error that names the hydrogen. Nothing is skipped silently. SystemPrep keeps its present behaviour of recording these in `unplaced_hydrogens`, so that `is_complete()` is false.
- FR-11: Positions depend only on the parent, the atoms bonded to it, and for rotatable groups the atoms one bond further. The residue's atom order has no effect. Bonds come from the template, plus the peptide bond to the previous residue for the amide H.
- FR-12: Cases that must be covered: one H on a parent with three heavy neighbours (HA, HB of VAL, ILE and THR, HG of LEU); two H with two neighbours (CH2, GLY CA); one H on a planar parent with two neighbours (amide H, aromatic CH, histidine NH); planar NH2 (ASN, GLN, ARG, nucleobases); CH3 and NH3; OH and SH; water.
- FR-13: Bond lengths and angles come from the force field when one is given, otherwise from one cited table. No uncited constants. New or changed constants go in their own commit with the source.
- FR-14: For a rotatable group the torsion is staggered with respect to the next bond. For OH and SH the torsion with the least overlap is chosen. `relax_hydrogens` keeps working on the result and moves no heavy atom.
- FR-15: `load_rust` defaults to `add_hydrogens=False`. Its docstring, the README, `docs/` and the changelog say so. Every caller in `src/` that needs hydrogens asks for them.
- FR-23: In a multi-model file, residue variants (CYX, HID, HIE, HIP and so on) are chosen on the first model and used for all of them, so that every model has the same atoms.
- FR-16: The placer writes no debug file. `/tmp/oxidize_debug.log` is gone. A fragment library that fails to load is an error, if the library is still used.

Acceptance, on at least five real structures (the tfr1 set, 1CRN and 1UBQ, with and without their hydrogens; 1CRN and 1UBQ need a fixture or a download step that CI already has):

- AC-1: with ff14SB, the set of (residue, atom name) equals OpenMM `Modeller.addHydrogens` after giving OpenMM the same variants. `unparameterized_atoms` is empty and the net charge is an integer within 1e-3.
- AC-2: for hydrogens with a fixed position, the distance to OpenMM's position is at most 0.2 A for 95% and 0.4 A for all. These limits are proposed, not measured. OpenMM minimises its positions, so if a correct geometry misses them, report the distribution and ask; do not loosen them silently.
- AC-3: no added hydrogen is within 1.5 A of a heavy atom other than its parent, except where OpenMM has the same contact. No two hydrogens are closer than 1.2 A, with the same exception.
- AC-4: chirality test: HA is on the correct side for L residues, and for one D residue.
- AC-5: shuffling the atoms of every residue gives the same positions.
- AC-6: parsing a structure that already has all hydrogens with `add_hydrogens=True` returns the same atoms and coordinates.
- AC-7: a removed parent atom and an unknown residue each raise the named error.

## Track 3: force-field fidelity (backlog 7465, two PRs)

- FR-17 (4469): the template index of each atom comes from matching residue bonds and elements to the template as OpenMM does, not from atom names alone. Shuffled TIM and 1UBQ give the same improper terms as OpenMM 8 to 1e-3 kJ/mol. Names still decide which template is used.
- FR-18 (4513): a force-field element that proxide does not read raises an error that names the element and the file. `Info` is allowed.
- FR-19 (4513): `Script` and `InitializationScript` also raise, with a message that says what the file changes. Shipped files affected: GLYCAM_06j-1 (two copies) and Lipid21 (two copies), whose scripts change 1-4 scaling that proxide now gets wrong silently; five implicit-solvent files that hold only a script; `charmm36_cgenff.xml` (`Patches`); the three AMOEBA GK files; `charmm_polar_2013.xml`; `swm4ndp.xml`.
- FR-20: an explicit option loads such a file anyway and records the unread elements in the result, so that a user who only needs its other terms is not blocked.

## Track 4: release 0.3.2 (backlog 7466)

- FR-21: the version, changelog and README are updated, and the README examples run as printed against the built wheel. The changelog lists the behaviour changes: disulfides, histidines, the new default, refused files, and the export's refusals from sprint 236.
- FR-22: the wheel passes the smoke test and a check from a clean environment. Publishing waits for the owner.

## Assumptions

- A1 (verified, read): `proxide_fixer` depends on `proxide_rs`, and `proxide_py` does not depend on `proxide_fixer`. The shared placer therefore lives in `proxide_rs` or lower.
- A2 (verified, listed): `hydrogens.xml` covers the 20 amino acids and their variants, ACE, NME, NH2, FOR, AIB, ORN, PCA, UNK, the RNA and DNA nucleotides and HOH. It does not cover MSE or ligands.
- A3 (verified, read): `determine_protonation_states` runs before hydrogens are added in the first model.
- A4 (verified, read): later models of a multi-model file go through the same protonation and hydrogen steps (`crates/proxide_py/src/py_parsers.rs`, about line 950). They must end with the same atoms as the first model, or parsing fails, so a disulfide or histidine choice that differs between models is a new way to fail. FR-23 covers it.
- A5 (unverified): the fragment library has no entry for a parent with three heavy neighbours because the caller always passes `stereo = 0`. It explains the missing HA. Check before deciding whether to keep the library.
- A6 (partly verified, searched): the prolix, aminx and naurmalade checkouts pass `add_hydrogens` explicitly or use other loaders in the lines found; `aminx` forwards the key in `io/parsing/dispatch.py`, whose own default was not read. Two prolix debug scripts and `simulate_explicit_rust.py` ask for `True` and are affected by the bug.
- A7 (unverified): `ProcessedStructure` and the fixer's `Topology` can share one placer through a small adapter.

## Order

1. Track 1 PRs, in any order. The disulfide PR merges before track 2 is tested, because AC-1 depends on its variants.
2. Track 2: check A4 to A7, then tests for AC-1 to AC-7, then the code.
3. Track 3 after track 1's term-order PR, since both touch the same arrays.
4. Track 4 last.

Haiku implements, Sonnet reviews, Opus audits. Every merge is the owner's decision.

## Revision log

- 2026-12-27: first draft.
