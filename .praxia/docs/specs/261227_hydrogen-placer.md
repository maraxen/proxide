---
title: 'One hydrogen placer for parse_structure and SystemPrep'
description: Which hydrogens proxide adds, where it puts them, what it refuses or lists, and how the result is checked against OpenMM. Planned for 0.3.3.
status: draft
task_id: 261226_proxide-correctness-sprint
date: '261227'
---

# One hydrogen placer

## Goal

Replace two wrong placement routines with one that is right. `add_hydrogens` in `parse_structure` misses about a quarter of the hydrogens (all HA among them). `HydrogenSanitizer` in SystemPrep places 37% of its hydrogens within 1.5 A of a second heavy atom. Measurements: `.praxia/docs/plans/261227_sprint-244-plan.md`.

## Owner rulings (2026-12-27)

- One placer, used by both. Names and counts come from templates, positions from the atoms bonded to the parent. The fragment library is kept where it works. Accepted only if positions agree with OpenMM on real structures.
- Ligands and ions keep their input atoms and are listed with a warning. Water is always handled. An unknown residue inside a protein or nucleic acid chain raises.
- In a cut residue, every hydrogen with a defined position is placed; the others are listed with a warning.

## Which hydrogens

- FR-1: One function in `proxide_rs` or lower decides what is missing and where it goes. `parse_structure`, `HydrogenSanitizer` and the H1 to H3 of `CappingSanitizer` all call it. The old routines are removed.
- FR-2: The list of hydrogens and parents comes from the force-field template when one is given, otherwise from OpenMM's `hydrogens.xml`. Terminal templates include the nucleic acid ones (DA5, DA3, A5, A3), which the parameterizer's present N and C prefixes do not find.
- FR-3: Every name in `SOLVENT_RESIDUE_NAMES` uses the two-hydrogen water list, with or without a force field, because `protein.ff14SB.xml` has no HOH template.
- FR-4: Input hydrogens decide the variant when they fit exactly one: LYS with only two HZ is LYN, ASP with HD2 is ASH, HIS as today. Input hydrogens that fit no variant raise an error that names the residue and the atoms. A disulfide cysteine with HG is one such case in `parse_structure`; SystemPrep keeps its own step that removes that HG first.
- FR-5: Input hydrogens are never moved, renamed or removed. Aliases that count as present are one checked-in table, generated from OpenMM's `pdbNames.xml` (caps such as NME included). A test checks that every template hydrogen of every covered residue is in it. A lone hydrogen on a CH2 is identified by the side it is on, not by its name. With `altloc="all"` hydrogens are not added; the call raises.
- FR-6: Variants without a `hydrogens.xml` entry have a stated base: CYM is CYS without HG; HSD, HSE and HSP are HID, HIE and HIP; MSE is MET with SE in the place of SD. D residues with their own codes raise until a template exists.
- FR-7: Caps: ACE, NME, NH2 and FOR come from `hydrogens.xml`. A residue bonded to a cap is not terminal, whatever record type the cap has.
- FR-8: Two residues are linked when the distance from C to N (or O3' to P) is that of a bond by the parser's own bond inference and no TER record separates them. Order in number or insertion code plays no part. A residue with no link before it is terminal only at the start of its chain or after a TER. After a gap, the amide H has no defined position and is listed.

## Where they go

- FR-9: Except for the choice in FR-12, a position uses only the parent, the atoms bonded to it, and where needed the atoms one bond further: the plane of an NH2, and the torsion of CH3, NH3+, OH and SH. Bonds come from the template, so atom order in the file has no effect.
- FR-10: If any heavy neighbour that the template gives the parent is absent, or the neighbours are collinear so that no position is defined, the hydrogen is not placed and is listed.
- FR-11: Covered cases: one H on a parent with three heavy neighbours; two H with two neighbours; one H on a planar parent; planar NH2; CH3 and NH3+; OH and SH; water.
- FR-12: CH3 and NH3+ are staggered. OH of TYR, ASH and GLH lies in the plane of its group. For other OH and SH, atoms within 3.5 A of the oxygen or sulfur (a proposal) choose among the staggered positions by least overlap; ties go to the lowest torsion angle. A lone water has a fixed orientation and the angle of its model.
- FR-13: Prochiral names (HB2 and HB3, HA2 and HA3 and the like) follow IUPAC, and HD21, HE21, HH11 and the like follow the PDB cis and trans rule.
- FR-14: Bond lengths and angles come from the force field when given, otherwise from one cited table. New or changed constants are a separate commit with the source.
- FR-15: Relaxation turns only added hydrogens, and only on CH3, NH3+, OH and SH. It moves no heavy atom, no input hydrogen and no planar NH2.

## Results and models

- FR-16: `parse_structure` returns the hydrogens it did not place, as residue and name, and the residues left without hydrogens. Either list being non-empty warns once per file.
- FR-17: SystemPrep records an unknown residue instead of raising. `is_complete()` reads `unplaced_hydrogens`, which it does not today. Added hydrogens stay in `approximate_atoms`.
- FR-18: In a file with several models, variants are chosen on model 1, keyed by chain, number and insertion code. A later model whose residues or input hydrogens contradict model 1 raises. Only Atom37 stacks models and it has no hydrogen slots, so this is tested on the placer's output. Contradict means: a residue key is missing or added, its name differs, or its input hydrogens fit another variant under FR-4.
- FR-20: Atom37 and Atom14 output has heavy-atom slots only. As today, added hydrogens appear there only in the per-atom parameter lists, and the documentation says so. `coord_format=Full` returns their coordinates.
- FR-19: No debug file is written. A fragment library that fails to load is an error, if it is still used.

## Acceptance

Fixtures and what each is compared with. OpenMM needs a template for every residue, so ff14SB alone cannot serve all of them.

| Fixture | Reference | Checked |
|---|---|---|
| five tfr1 structures, 1CRN (`crates/proxide-io/tests/data`) | `Modeller.addHydrogens` with ff14SB | AC-1 to AC-3, AC-5 |
| 1UBQ with its 58 waters | the same with ff14SB and TIP3P | AC-1 to AC-3 |
| caps, descending insertion codes | the same with ff14SB | AC-1 to AC-3 |
| DNA duplex | the same with the OL15 DNA file | AC-1 names only; the parameterizer does not find DA5 and DA3 yet |
| ligand, gap, cut side chain | none; expected lists written by hand from the template | the listed hydrogens, and AC-3 |
| ALA with D geometry | mirror image of the L residue | AC-4 |
| a neutron or NMR structure with complete hydrogens, to be chosen and added first | its own hydrogens | AC-4, AC-6 |

OpenMM gets the same variants and a fixed random seed. It starts from random directions and minimises for at most 50 steps, so its own spread over ten seeds is measured first.

- AC-1: the set of (residue, hydrogen, parent) equals OpenMM's after mapping the N-terminal H to H1, except for listed hydrogens. For the tfr1 structures, 1CRN and the caps, `unparameterized_atoms` is empty and the net charge is whole within 1e-3.
- AC-2: for hydrogens that do not turn freely (all but CH3, NH3+, OH, SH and water), and with equivalent hydrogens on one parent matched by the best permutation, the distance to OpenMM is at most 0.2 A for 95% and 0.4 A for all. Both limits are proposals. They are fixed after OpenMM's spread is measured and before the placer is run, and are not changed afterwards.
- AC-3: no added hydrogen is within 1.5 A of a heavy atom other than its parent, and no two hydrogens are closer than 1.2 A, except where OpenMM has the same contact.
- AC-4: names under FR-13 are checked by signed volume and torsion against a structure with deposited hydrogens, not against OpenMM, which does not fix them. HA is on the correct side for L residues and for the D fixture.
- AC-5: shuffling the atoms of every residue changes no position.
- AC-6: a structure that has all its hydrogens comes back unchanged.
- AC-8: OH and SH: no staggered position with less overlap exists for the placed one, checked by an independent function in the test.
- AC-7: each refusal and each listing above has a test that names the residue and atom.

## Assumptions

- A1 (verified, read): `proxide_fixer` depends on `proxide_rs`; `proxide_py` does not depend on `proxide_fixer`.
- A2 (verified, listed): `hydrogens.xml` covers the 20 amino acids and their variants, ACE, NME, NH2, FOR, AIB, ORN, PCA, UNK, the nucleotides and HOH, and not MSE or ligands.
- A3 (unverified): why the fragment library misses CA. `stereo = 0` is hardcoded and tied neighbours are sorted by atom index (`hydrogens.rs` lines 169 and 186), so passing the right value would not be enough for AC-5. If direct geometry covers every FR-11 case, propose dropping the library and ask the owner.
- A4 (unverified): `ProcessedStructure` and the fixer's `Topology` can share one placer through a small adapter.
- A5 (known limit): a cysteine or histidine bound to a metal is treated as if free, as OpenMM does. It is documented, not solved.
- A6 (verified by the review, read): the MSE test in `aminx` places atoms on a line, where most positions are undefined. Under FR-10 it gets listed hydrogens and a warning, not an error.

## Revision log

- 2026-12-27: split from the sprint 244 plan, answering objections 1 to 17 of its review (dispatch `dsp_2fc7efd5d180b420`).
- 2026-12-27: second review round, not ready. Changed: a reference per fixture, a fixture with its own hydrogens, the alias source, Atom37 output, and the meaning of a contradiction between models. To be reviewed again before any code.
