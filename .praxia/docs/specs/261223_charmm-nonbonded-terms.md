---
title: CHARMM36 nonbonded and bonded terms
description: How proxide reads the shipped CHARMM36 files without dropping a term, which files stay refused, how each term reaches Python, and how the result is compared with OpenMM.
status: active
task_id: 261222_proxide-sprint
date: '261223'
---

# Spec: CHARMM36 nonbonded and bonded terms

## Goal

A caller passes a CHARMM36 XML file to `parse_structure` and gets every energy term that OpenMM 8.4.0 would build from that file for the same atoms. A file, residue or term that proxide cannot handle raises an error that names it. Nothing is filled with a default.

This spec implements no code. It covers backlog 7404 (plan FR-17).

References to `forcefield.py` and `amoebaforces.py` below are files of openmm **8.4.0.post2** (`openmm.version.full_version` = `8.4.0.dev-4768436`), the version `uv.lock` pins. The 21 CHARMM files under `openmm_bundled/` are byte-identical to that package's `app/data` copies.

A file is **CHARMM-format** when it has a top-level `<LennardJonesForce>`, or when it is an `<Include>` wrapper whose targets are all CHARMM-format. Every new rule applies only to CHARMM-format files, except the two refusals in FR-1 that name other files. Amber and GAFF behaviour does not change.

## Non-goals

- Drude polarizable force fields and virtual sites.
- `load_force_field()` (the Python `FullForceField` loader) and `proxide_fixer` `SystemPrep` with CHARMM. Both refuse by name (decisions 3 and 4).
- Passing more than one force-field file at a time. `<Include>` is the only merge.
- Cutoff, PME, switching, dispersion correction, constraints and rigid water. These are simulation settings, not force-field terms.
- Implicit solvent for CHARMM.
- Certifying nucleic acids, lipids or carbohydrates. The large files hold them and the same rules apply, but no test compares them.
- D-amino acids. No shipped CHARMM file has a template for one (FR-11).
- Changing how Amber files are matched or parameterized.

## Functional requirements

### Which files load

- FR-1: Every shipped CHARMM file either loads or is refused by name.

After the work, 15 of the 27 load and 12 are refused. The refusal is a new `ParseError::UnsupportedSection { file, section }`, raised at parse time, and its message contains the file path and the section name.

| File (under `src/proxide/assets/`) | Result | Reason |
|---|---|---|
| `charmm/charmm36_protein.xml` | loads | class-keyed; impropers in `<Script>` |
| `charmm/charmm36_nowaters.xml` | loads | class-keyed; impropers in `<Script>` |
| `charmm/charmm36.xml` | loads | `<Include>` of the two files `charmm36_nowaters.xml` and `waters_ions_default.xml` |
| `charmm/waters_ions_default.xml` | loads | water and ions |
| `charmm/waters_ions_tip3p_pme_b.xml` | loads | water and ions |
| `openmm_bundled/charmm36.xml` | loads | type-keyed; impropers in `<CustomTorsionForce>` |
| `openmm_bundled/charmm36_2024.xml` | loads | class-keyed; impropers in `<Script>` |
| `openmm_bundled/charmm36/{water,spce,tip3p-pme-b,tip3p-pme-f}.xml` (4) | loads | three-site water and ions |
| `openmm_bundled/charmm36_2024/{water,spce,tip3p-pme-b,tip3p-pme-f}.xml` (4) | loads | three-site water and ions |
| `openmm_bundled/charmm36/{tip4p2005,tip4pew,tip5p,tip5pew}.xml` (4) | refused: `VirtualSite` | four- and five-point water |
| `openmm_bundled/charmm36_2024/{tip4p2005,tip4pew,tip5p,tip5pew}.xml` (4) | refused: `VirtualSite` | four- and five-point water |
| `openmm_bundled/charmm_polar_{2013,2019,2023}.xml` (3) | refused: `DrudeForce` | polarizable. 2013 has no `<LennardJonesForce>`, so today's guard misses it |
| `charmm/charmm36_cgenff.xml` | refused: `Patches` | residue and patch topology with no `<AtomTypes>` and no forces |

Refusal rules, checked in this order on the parsed document, before anything is returned:

1. Any file with `<DrudeForce>` is refused. This also refuses `openmm_bundled/swm4ndp.xml`, which loads today with its Drude term dropped (decision 6).
2. A CHARMM-format file with a `<VirtualSite>` is refused. Amber files with virtual sites are unchanged.
3. A file with `<Patches>` that is not CHARMM-format is refused. `charmm36_cgenff.xml` is the only such shipped file.
4. In a CHARMM-format file, any element or attribute outside the table below is refused. The contents of `<Info>` are ignored. A number that does not parse is an error, not a skipped entry.

| Element | Attributes | Child elements |
|---|---|---|
| `ForceField` (the root) | | `Info` and the elements below |
| `AtomTypes` / `Type` | `name`, `class`, `element`, `mass` | |
| `Residues` / `Residue` | `name`, `override` | `Atom`(`name`, `type`, `charge`), `Bond`(`atomName1`, `atomName2`), `ExternalBond`(`atomName`), `AllowPatch`(`name`) |
| `Patches` / `Patch` | `name`, `residues` | `AddAtom` and `ChangeAtom`(`name`, `type`, `charge`), `RemoveAtom`(`name`), `AddBond` and `RemoveBond`(`atomName1`, `atomName2`), `AddExternalBond` and `RemoveExternalBond`(`atomName`), `ApplyToResidue`(`name`) |
| `HarmonicBondForce` / `Bond` | `type1-2`, `class1-2`, `length`, `k` | |
| `HarmonicAngleForce` / `Angle` | `type1-3`, `class1-3`, `angle`, `k` | |
| `AmoebaUreyBradleyForce` / `UreyBradley` | `type1-3`, `class1-3`, `d`, `k` | |
| `PeriodicTorsionForce` / `Proper`, `Improper` | `ordering`, `type1-4`, `class1-4`, `periodicityN`, `phaseN`, `kN` | |
| `CustomTorsionForce` | `energy`, `ordering` | `PerTorsionParameter`(`name`), `Improper`(`type1-4`, `class1-4`, `k`, `theta0`) |
| `CMAPTorsionForce` | | `Map`, `Torsion`(`map`, `type1-5`, `class1-5`) |
| `NonbondedForce` | `coulomb14scale`, `lj14scale`, `useDispersionCorrection` | `UseAttributeFromResidue`(`name`), `Atom`(`type`, `class`, `sigma`, `epsilon`) |
| `LennardJonesForce` | `lj14scale`, `useDispersionCorrection` | `Atom`(`type`, `class`, `sigma`, `epsilon`, `sigma14`, `epsilon14`), `NBFixPair`(`type1-2`, `class1-2`, `sigma`, `epsilon`) |
| `Include` | `file` | |
| `Script`, `InitializationScript` | | |

`useDispersionCorrection` is accepted and ignored: it is a simulation setting (Non-goals). `override` and `AddExternalBond` follow OpenMM and are listed although the loading files do not use them.
5. `<Script>` and `<InitializationScript>` are never executed. Each is accepted only when its SHA-256 is in a checked-in list. The hashed bytes are the UTF-8 bytes of the element text after XML parsing: entity references such as `&lt;` and `&gt;` resolved, line ends normalized to `\n`, and all leading and trailing whitespace kept. Hashing the raw file text does not match. The accepted values are:

| Element | SHA-256 | Where |
|---|---|---|
| `Script` | `64705293d089a2562354df112d99825212eeafc3a2a94b090ebbae13677d13ec` | `charmm36_protein.xml` |
| `Script` | `dc73c8d12f0f488019b7f1930aa7c19349fa3d971cead0ad6b878848af68b771` | `charmm36_nowaters.xml`, `charmm36_2024.xml` |
| `InitializationScript` | `d38f234ece4e87a63b0cd625e8b3c9347b73168cff8a5d29a062f7f131447ec6` | 9 shipped files (version check) |
| `InitializationScript` | `dc31474e2889cbe2d5d92be64cf4492d2139a98607f57b9e9f2dfd83a372d115` | 9 shipped files (version check) |

Any other text is refused.

- FR-2: `<Include>` is resolved for CHARMM-format files.

Each target path is taken relative to the including file's directory, as `forcefield.py:275` does. A missing target, a cycle, or a target that is not CHARMM-format is an error. Sections merge in load order. Two atom types or two residue templates with the same name and different content are an error. Different 1-4 scales are an error. Two different `InitializationScript` version strings are an error, which is what OpenMM's script does. A non-CHARMM `<Include>` still returns `UnsupportedInclude`.

### Reading the terms

- FR-3: Every parameter records whether each atom selector is a type or a class.

`charmm36_protein.xml` and `charmm36_2024.xml` are keyed by class, `openmm_bundled/charmm36.xml` by type, and each atom of a class-keyed file has its own type (1,972 types in 93 classes in the protein file). A selector is `Type(name)`, `Class(name)` or wildcard (empty string). Both on one position is an error. This applies to bonds, angles, Urey-Bradley, torsions, impropers, CMAP, Lennard-Jones and NBFIX. A selector stands for a set of atom types: a `type` for itself, a `class` for every loaded type of that class, and an empty `type=""` or `class=""` for all loaded types. A definition is **wildcard** when any of its selectors is the set of all loaded types; OpenMM compares the sets by value, so a class that holds every type also counts. A selector that names a type or class no loaded file defines makes the whole row match nothing (`forcefield.py:567-606`); the parser counts such rows and keeps the count. A row that lacks a selector is an error. Water files have NBFIX rows for protein classes, so loading a water file alone has inert rows.

- FR-4: Bonds, angles and proper torsions match the way OpenMM matches them.

**Terms to parameterize**, from the bond graph, with each neighbor list in ascending atom index (`forcefield.py:1317-1368`): every bond; every angle, a path `i-j-k` stored with `i < k`; every proper torsion, a path `i-j-k-l` of four different atoms, listed once and stored in the direction with `i < l`.

**Bonds and angles.** A definition matches when its selectors match the atoms in the listed order or in reverse order. One definition is used and definitions are never merged. For angles it is the first match in document order. For bonds OpenMM walks a Python set of row numbers, whose order is not specified. No shipped CHARMM-format file has two bond or two angle rows for the same selectors, so at most one matches. proxide raises if two bond rows match with different values, which can only happen with a user file.

**Proper torsions.** A definition matches the atom types `(t1, t2, t3, t4)` when its four selectors accept them forward, `1-2-3-4`, or reversed, `4-3-2-1`. The file may store only one direction: the class row `C-CT1-NH1-C` also serves `C-NH1-CT1-C`. Among the matches, one that is not wildcard beats a wildcard one. Within the same group OpenMM takes the first it meets while walking a set (`forcefield.py:2400-2420`), so "first" has no fixed meaning. In the shipped files at most one non-wildcard and at most one wildcard row can match any torsion (all wildcard rows have the form `X-b-c-X` and none overlap). proxide collects every match, keeps the non-wildcard group if it is not empty, else the wildcard group, and raises if that group holds rows with different terms. Today `lookup_proper` merges every match.

All `periodicityN`/`phaseN`/`kN` sets of the chosen definition are used, and a set with `k = 0` adds nothing. A bond, angle or torsion with a zero force constant counts as defined.

- FR-5: Lennard-Jones values come only from `<LennardJonesForce>`.

Entries apply in document order to every type their selector names, and a later entry wins (`forcefield.py:968`). `sigma14` and `epsilon14` are optional and independent. A used atom type with no entry is an error. In all CHARMM-format shipped files every `<NonbondedForce>` atom has `sigma="1.0" epsilon="0.0"`. These are placeholders: they are never stored, and a CHARMM-format file with a non-zero epsilon there is refused, because OpenMM would add both interactions.

- FR-6: Charges and 1-4 scales are read as written.

`<UseAttributeFromResidue name="charge"/>` means the charge comes from the residue template atom after patching. A template atom with no charge is an error. `coulomb14scale` and `lj14scale` are required attributes in a CHARMM-format file (both are `1.0` in the shipped files). Today the parser falls back to the Amber values 0.833333 and 0.5.

- FR-7: NBFIX pairs override the combining rule, including for 1-4 pairs.

`<NBFixPair>` gives `sigma` and `epsilon` for a pair of types, by class or by type. It applies in either order. Two rows that match one pair of types are an error, even when their values agree (`forcefield.py:2752-2759`). A pair with no row uses `sigma = (sigma_i + sigma_j) / 2` and `epsilon = sqrt(epsilon_i * epsilon_j)`.

**Which pairs interact.** Let `d` be the number of bonds on the shortest path between two atoms. `d = 1` or `2`: no nonbonded interaction. `d = 3`: a 1-4 pair, listed once, even when a ring also gives a longer path. Otherwise, including no path: full interaction. A 1-4 pair takes its Lennard-Jones values from the NBFIX row if there is one; else from the two atoms' `sigma14`/`epsilon14`, each falling back to that atom's `sigma`/`epsilon` separately, combined by the rule above; and its epsilon is multiplied by the `<LennardJonesForce>` `lj14scale`. Its Coulomb term is `coulomb14scale * q_i * q_j` (`forcefield.py:2715-2718`, `2885-2920`).

- FR-8: Urey-Bradley terms are read from `<AmoebaUreyBradleyForce>`.

For each angle `i-j-k`, the first row in document order whose three names equal the atoms' classes, or types for a `type` row, forward or reversed, is used (`amoebaforces.py:154-198`). There are no wildcards in this section. Class rows and type rows are searched separately and each can add a term; the shipped files use one kind per file. The shipped files repeat some rows with the same values; rows that repeat with different values are an error. The term acts between `i` and `k` (`amoebaforces.py:1394-1422`), and a row with `k = 0` adds nothing. The file value gives `E = k (r - d)^2`; OpenMM adds a harmonic bond with `2k`. proxide stores `k_stored = 2k`, so the convention is `E = k_stored/2 (r - d)^2`, the same as `bond_params`. The harmonic bond energy and the Urey-Bradley energy stay in separate arrays.

- FR-9: CMAP terms are matched over every chain of five bonded atoms.

A chain is five atoms formed by extending a proper torsion by one bonded atom at either end, not doubling back onto its neighbor. There is one term per chain, counted once whichever way round it is found. A definition matches a chain in the direction in which its five selectors accept the atoms; the term's atoms are stored in that direction, so that the first angle is atoms 1-4 and the second atoms 2-5 of the definition. A non-wildcard definition beats a wildcard one, then document order. A chain that matches in both directions is an error. OpenMM (`forcefield.py:2585-2628`) keeps the enumeration direction instead and can emit a chain twice when residues are not numbered along the chain; proxide does not copy that, and the two agree for residues in chain order. A `<Map>` must have exactly `n*n` numbers that all parse. The axis order is OpenMM's: element `i + n*j` is the energy at first torsion `i*2π/n`, second torsion `j*2π/n` (docstring of `CMAPTorsionForce.addMap`). proxide passes the flat array through unchanged, so `cmap_energy_grids[m, j, i]` is that value. Today `md_params` compares the middle three positions with atom types only, so every CMAP term of a class-keyed file would be lost without an error. That is fixed in the CHARMM path. ff19SB stays on the current code.

- FR-10: Impropers are read from all three places, with their own energy forms and atom orders.

Forms (a) and (b) share one rule (`_matchImproper`, `forcefield.py:2065-2160`).

**Candidates.** For every atom with three or more bonded neighbors, and every combination of three of them taken in ascending index: `(c, n1, n2, n3)`.

**Matching one candidate.** Walk the section's `<Improper>` rows in document order. A row's first selector is the centre and must accept `c`. Try the orders of `(n1, n2, n3)` in `itertools.permutations` order, `123, 132, 213, 231, 312, 321`, and take the first whose atoms are accepted by selectors 2, 3 and 4; call them `p2, p3, p4`. A later non-wildcard row that matches replaces the current choice. A wildcard row is taken only while nothing has matched. So the result is the last matching non-wildcard row, or else the first matching wildcard row. A candidate gets at most one term.

**Atom order stored on the term.** The `ordering` attribute of the section, else `default` for `<PeriodicTorsionForce>` and `charmm` for `<CustomTorsionForce>`. No shipped CHARMM file sets it.

- `charmm` with a non-wildcard row: `(c, p2, p3, p4)`.
- `default`, and `charmm` with a wildcard row: start with `a1 = p2`, `a2 = p3`. If they are the same element and `a1` has the higher index, swap them. Else if `a1` is not carbon and `a2` either is carbon or is heavier, swap them. Store `(a1, a2, c, p4)`.

Any other `ordering` value is refused.

**Cache, form (a) only.** OpenMM remembers, for each tuple of the four atom types in candidate order, which positions of the candidate filled the stored term (or that nothing matched), and reuses those positions for every later candidate with the same types without applying the swaps again (`forcefield.py:2446-2475`). proxide does the same, over candidates in ascending `c`.

(a) `<PeriodicTorsionForce><Improper>`: periodic. A set with `k = 0` adds nothing.

(b) `<CustomTorsionForce>`: accepted only with energy `k*(theta-theta0)^2` and per-torsion parameters `k`, `theta0`; any other expression is refused. Every match is kept.

(c) `<Script>`: the dict literals (`residue_impropers`, `patch_impropers`, `delete_impropers`, `residue_order`, `patch_order`, `periodic_improper_types`, `harmonic_improper_types`) are read by a literal-only parser (strings, numbers, tuples, dicts, `None`). The algorithm is reproduced in Rust exactly as follows.

1. **Names, residue with a matched template** (stages 1 and 2 of FR-11): split the template name on `-`. The first part is the residue name. Every later part is a patch name, cut at its last `_` (`rsplit('_', 1)`), so `NTER_0` gives `NTER` and `CTER_2` gives `CTER`. The atom names are the matched template atom names.
2. **Names, residue matched by a multi-residue patch.** OpenMM records no template for it, so the script reads the atom type names. Each type is cut at its last `-`: the suffix is the atom name and the prefix is added to the residue and patch name set. A disulfide cysteine gets `{CYS, DISU}`, names such as `N`, `CA`, `C`, `HN`, and `1SG`/`1CB` or `2SG`/`2CB` for the patched atoms, so the `CYS` impropers still apply. OpenMM skips a residue with a type that has no `-`; proxide raises instead.
3. Atom names must be unique within a residue, else an error.
4. The improper list of a residue is built from its names that have entries: `residue_impropers` in `residue_order`, then for each patch in `patch_order` first remove `delete_impropers`, then add `patch_impropers`. A duplicate tuple is not added twice.
5. Each entry is `(offset, atom name)` four times. `offset` counts residues in topology order, across chain boundaries. An improper is skipped when `residue index + offset` is outside the topology, when the name is absent from that residue, or when neither the first nor the fourth atom is bonded to the other three. The bond test is what drops terms across a chain break. Which atom a name denotes comes from the data, for example `PRO` uses `CD` where other residues use `HN`.
6. Lookup by the four atom classes: no wildcard first, then `None` wildcards in increasing number, in `itertools.combinations` order within one number, with no reversed lookup. Exactly one of the periodic and harmonic tables must match, else an error. These are the script's tables and lookup, not the `<Improper>` rule above.

Periodic matches `(periodicity, phase, k)` join the periodic impropers. Harmonic matches `((k, theta0),)` use `E = k * min(dθ, 2π - dθ)^2`, `dθ = |θ - θ0|`.

This specification was tested by a throwaway re-implementation of FR-11 and FR-10(c) in Python that does not call OpenMM's matcher or script (unrecorded, not evidence for any claim; it is the model for the Task 2 and Task 3 tests). On 1CRN and 1UBQ with `charmm36_protein.xml`, each in the original atom order and five shuffled orders, it gave the same template name, atom assignment, type and charge for every atom as OpenMM, and the same harmonic impropers in the same order with the same parameters (111 and 212). It did not cover HSE, HSP or CYM, periodic impropers, several chains or `charmm36_2024.xml`. Forms (a) and (b) were tested separately (assumptions A19 and A20).

Harmonic impropers are stored as `[theta0, k]` with `E = k * wrap(θ - θ0)^2`. For (b), OpenMM does not wrap. The two forms differ only when `θ0 = π`, which is 2 of 188 entries in `openmm_bundled/charmm36.xml` (decision 5). The existing `lookup_improper` is not used for CHARMM; its centre-atom position differs from OpenMM's (recorded in the comment above the function in `md_params.rs`).

### Matching residues

- FR-11: Residue templates are matched by element and bond graph, with patches applied.

`<Patches>` are read, not refused. The protein files have no `NALA`-style terminal templates, so without patches no chain end can be parameterized. proxide reproduces the OpenMM procedure below. It was read in `forcefield.py` and in `wrappers/python/openmm/app/internal/compiled.pyx` of the openmm `8.4.0` tag (file SHA-256 `c9679c4c697aecd76b7a751e6c57d5175f2376ec4af1bfa9909e64d623589cfb`; the tag's `forcefield.py` is identical to the installed 8.4.0.post2 one).

**Patched templates.** A patched template keeps the base atoms in order, minus `RemoveAtom`; appends `AddAtom` in order; and replaces `ChangeAtom` atoms in place. Its bonds are the base bonds in order, leaving out those that name a removed atom or appear in `RemoveBond`, followed by the patch's `AddBond` rows. Its external bonds are a count per atom: start from the template's `ExternalBond` rows; drop every external bond of an atom named by `RemoveExternalBond`; add one for each `AddExternalBond` row, and one for the local atom of an `AddBond` row whose other end is in the other residue (multi-residue patches). A combination that leaves an external bond on a removed atom, adds an atom name that exists, or changes or bonds one that does not, is discarded. Candidate matching uses these patched counts. `NTER_0` and `PROP_0` drop the external bond on `N`, `CTER_2` and `CT2_1` the one on `C`; without that no chain end matches. Its name is `<template>-<patch>`, repeated for each patch (`THR-NTER_0`). A patch is allowed on a residue by the residue's `AllowPatch` or the patch's `ApplyToResidue`.

**Search order.** A residue is matched in three stages and stops at the first stage with a match: (1) unpatched templates, in load order; (2) single-residue patch combinations, base templates in load order and, for each, the recursion of `_generatePatchedSingleResidueTemplates` over its patches in patch load order (apply patch `i`, recurse without it, then with it; a patch is skipped when it adds, changes or removes an atom that an earlier patch in the combination already did); (3) multi-residue patches (only `DISU`, two residues, in the shipped files), as below. When one stage gives several matches they must give identical type and parameters to every atom, else the error lists them (`forcefield.py:1009-1060`). The first match in this order is used. Its name matters, because the script takes impropers from it.

**Stage 3** (`forcefield.py:1649-1810`). The cluster candidates are the pairs of bonded residues that both stayed unmatched, each pair ordered by residue index. Each patch position has a candidate list: for every template that allows the patch there, the unpatched template followed by its stage-2 patched versions. The search loops over position-1 candidates outermost, then position-2 candidates, then the unmatched pairs, then the two residue orders (lower index at position 1 first). A choice matches a pair when each residue matches its patched template and every bond the patch adds between them exists in the input. The first match wins and consumes the pair. So the lower-index cysteine takes position 1 only when both use the same template; with one interior and one N-terminal cysteine, the unpatched `CYS` comes first in both lists and the interior one takes position 1, whichever its index. The script sees these position names. In all three protein files the `1:` and `2:` `ChangeAtom` rows of `DISU` give equal class, Lennard-Jones values and charge to each atom, so swapping positions is not an ambiguity. proxide takes the first match in the same loop order, with candidates in template load order, and raises if another choice gives any atom a different class, Lennard-Jones value or charge, or if a residue falls in two matched pairs.

**Atom assignment** (`matchResidueToTemplate`). Let residue atoms be numbered 0 to n-1 in input order, and let each atom's neighbor list be in ascending input index.

1. A template atom is a candidate for a residue atom when element, number of intra-residue bonds and number of external bonds all agree. Candidates are in template atom order.
2. Residue atoms are visited in a fixed order. When no atom is waiting, take the unvisited atom with the fewest candidates, lowest index on a tie. After visiting an atom, its unvisited neighbors wait in a priority queue keyed by (number of candidates, index), and the queue is served first.
3. Backtracking search in that order. For each atom, the options are the neighbors, in template bond order, of the template atom already given to its first earlier-visited neighbor; with no earlier neighbor, its candidate list. An option is taken when it is unused, is a candidate, and every earlier-visited neighbor is bonded to it in the template. The first complete assignment wins.

So the assignment among equivalent atoms (Arg `HH11`/`HH12`, `OT1`/`OT2`) depends on the input atom order. proxide must apply the rule to its own parsed atom order, which is the order OpenMM sees for the same file.

A template atom whose type has no `element` (`DUM` in three loading files) is never a candidate, unlike OpenMM, where it matches any element. No element is guessed. Such files load; a residue that only such a template could match raises and names the type. Patched templates are generated only for element compositions present in the input.

On the shipped files an L residue has one match: a throwaway probe assigned every residue of 1CRN and 1UBQ to the L template (cysteines in disulfides through the `DISU` patch). No shipped CHARMM file has a D-amino-acid template; the residue names that start with `D` are lipids and small molecules. Graph matching also ignores chirality, so a D residue would get the L template and the L CMAP, as in OpenMM. proxide raises when an input residue name is the component code of a D-amino acid (decision 8).

Intra-residue bonds are the matched template's. Bonds between residues, including disulfides, come from the inferred topology. A wrong inferred bond makes a residue fail to match, which is an error.

Atom names are not used to match. So `H`/`HN`, `CD1`/`CD`, `OXT`/`OT1`, `H1`/`HT1` and the `HB2`/`HB3` versus `HB1`/`HB2` numbering do not matter. Output atom names stay as the input gave them.

Residue names are checked, not used to choose. `HSD`/`HID`, `HSE`/`HIE` and `HSP`/`HIP` each name one tautomer, and `HIS` accepts any of the three. `ASH`, `GLH`, `LYN`, `CYM` and `CYX` name the protonated, deprotonated or bonded form. If the hydrogens and bonds give a different form than the name says, that is an error. proxide never renames.

- FR-12: A CHARMM parameterization is complete or it is an error.

There is no element-based Lennard-Jones fallback, no built-in water catalogue and no zero fill. These each raise an error that names the atoms: a residue, water or ion with no matching template; a bond, angle or proper torsion with no definition; a missing charge or Lennard-Jones value. This holds whatever `strict_parameterization` says (decision 2). Water and ions are matched against the document's own templates, so a protein-only file with water in the input raises. A `water_model` other than the default raises. An angle with no Urey-Bradley, CMAP or improper definition is normal and adds nothing.

### Carrying the terms

- FR-13: Python receives every term, and can tell "none apply" from "not carried".

`MDParameters` gains the arrays below plus `required_terms`, the set of term kinds that a correct energy needs from beyond the Amber set: `nbfix`, `lj14_override`, `urey_bradley`, `cmap`, `harmonic_impropers`. A kind is listed only when at least one instance applies to this structure.

| `Protein` field | Shape | Content |
|---|---|---|
| `sigmas`, `epsilons`, `charges` | (N,) | per atom, without NBFIX |
| `lj_type_index` (new) | (N,) | index of the atom's LJ type |
| `nbfix_type_pairs` (new) | (M, 2) | LJ type indices, both present in the structure |
| `nbfix_params` (new) | (M, 2) | `[sigma, epsilon]` |
| `pairs_14`, `exception_14_params` | (P, 2), (P, 3) | `[chargeProd, sigma, epsilon]`, final values: FR-7 applied and both 1-4 scales already multiplied in |
| `coulomb14scale`, `lj14scale` | float | the file's values (`1.0` in the shipped files); not to be applied to `exception_14_params` again |
| `md_coordinates` (new) | (N, 3) | the parameterized atoms, in the order every index array uses, in Å |
| `urey_bradley_bonds`, `urey_bradley_params` | (U, 2), (U, 2) | `[d, k]`, `k` as in FR-8 |
| `cmap_torsions`, `cmap_indices`, `cmap_energy_grids` | (C, 5), (C,), (maps, n, n) | FR-9 |
| `impropers`, `improper_params` | existing | periodic impropers only |
| `harmonic_impropers`, `harmonic_improper_params` (new) | (H, 4), (H, 2) | `[theta0, k]` |
| `required_terms` (new, static) | tuple of str | see above |

For CHARMM input every array is present, with length zero when nothing applies. `None` means not carried. Today `py_parsers.rs` omits empty arrays and never writes `coulomb14scale` or `lj14scale`.

Every field in the table is set on the `Protein` for every `coord_format`. Today `Protein.from_rust_dict` copies `pairs_14` and `exception_14_params` only in its flat (`Full`) branch, not in the default `Atom37`/`Atom14` branch. All index arrays refer to the parsed atom list, which includes hydrogens. In `Atom37` and `Atom14` the `coordinates` slots do not follow that list, which is why `md_coordinates` exists. With several models, the arrays and `md_coordinates` describe the model that was parameterized.

Unit conversions happen once, at the `py_parsers.rs` boundary, with the `proxide-units` factors: 1 nm = 10 Å (NIST SP 811 Appendix B.8: ångström = 1.0 E-10 m) and 1 thermochemical calorie = 4.184 J (same appendix: 4.184 E+00). Lengths and sigma multiply by 10. Energies, epsilon, torsion and improper `k` and CMAP grids divide by 4.184. Bond and Urey-Bradley `k` divide by 418.4. Angle `k` divides by 4.184. Harmonic improper `k` divides by 4.184 (per rad²). Angles and phases stay in radians. Each factor gets a named constant with this citation.

- FR-14: A caller states which extra terms it can use, or gets an error.

`OutputSpec` gains `supported_terms: list[str]`, empty by default. When `required_terms` is not a subset of it, `parse_structure` raises and names the missing kinds. This protects consumers outside this repository that read `sigmas` and `epsilons` and would skip a new field. `prolix` reads `urey_bradley_bonds` and `cmap_torsions` but has no NBFIX or harmonic-improper field (decision 1). A consumer that cannot use NBFIX pairs must not declare `nbfix`; it then gets the error, never Lorentz-Berthelot values in place of the override.

Inside the repository, every consumer of a parameter or MD array found by searching `src/proxide` and `crates/*/src` has one behaviour for a structure with non-empty `required_terms`:

| Consumer | Behaviour | Why |
|---|---|---|
| `py_parsers.rs` MD output | carries | FR-13 |
| `py_parsers.rs` `compute_electrostatics` | carries | uses charges only |
| `py_parsers.rs` `compute_vdw` | raises when `nbfix` is required | uses per-atom sigma and epsilon |
| `py_forcefield.rs` `load_forcefield` | carries | returns the raw sections (FR-15) |
| `proxide_fixer` `check_force_field`, `SystemPrep`, `PreparedSystem::to_atomic_system`, hydrogen sanitizer | raises | refused at `check_force_field` (FR-15) |
| `proxide-gaff` `gaff_generator.rs` | raises | FR-15 |
| `loader.py` `load_force_field` | raises | FR-15 |
| `containers.py` `Protein.from_rust_dict` | carries | every `coord_format` |
| `containers.py` `Protein.to_openmm_system` | raises | it has no code for NBFIX or harmonic impropers. Sprint 236 Track 2b (plan FR-23) rewrites it for Amber terms first; its CMAP support does not lift this refusal |
| `io/parsing/backend.py` chain filter | raises | it rebuilds the `Protein` without the index arrays |
| `ops/transforms.py` `truncate_protein`, `concatenate_proteins_for_inter_mode`, `pad_and_collate_proteins` (and `ops/dataset.py`, which calls them) | raises | index arrays would go stale or be joined without offsets |
| `physics/features.py` `compute_vdw_node_features` | raises when `nbfix` is required | per-atom Lennard-Jones only |
| `physics/features.py` electrostatic features (single and batch) | carries | charges only |
| `ops/transforms.py` RBF precompute (`project_to_mpnn_batch`) | carries | it adds feature fields; its physics features come from the file without a force field |
| `io/writing.py` `write_npz` | raises | writes charges, sigmas and epsilons and no other term |
| `tools.py` convert | raises | it declares no `supported_terms`, so the parse raises |
| `io/streaming/array_record.py` reader | raises on a record with `required_terms` | there is no in-repo writer |

`AtomicSystem.to_openmm_system`, `project_to_openmm_system` and `AtomicSystem.merge_with` take an `AtomicSystem`, which has no NBFIX, Urey-Bradley or harmonic-improper field, so they cannot test for them. No library path puts CHARMM values into one: the only conversions from a parsed `Protein` are the two `Protein.to_openmm_*` methods (the topology one reads no parameter), and `_convert_rust_dict_to_system` in `backend.py`, which has no caller and is deleted in Task 4. The `AtomicSystem` exporter also applies π/180 to angles already in radians (debt 4428).

Not affected, because they never hold force-field values: `write_pdb`, `write_mmcif`, `parameterize_molecule`, `Molecule` and the CLI `parameterize` command (GAFF typing, no `ForceField`), the element-default fill in `io/parsing/utils.py`, `assign_template_hydrogens` (Amber path only), and `proxide-rotlib` (bonded geometry only).

- FR-15: Rust consumers that cannot carry the terms refuse a CHARMM force field.

`proxide_fixer` `check_force_field` returns `UnsupportedForceField` naming the term kinds, so `SystemPrep` and `PreparedSystem::to_atomic_system()` never see them. This spec therefore does not carry CMAP in `proxide_fixer`: debt 4369 stays open. Lifting the refusal needs `PreparedSystem` fields for the LJ type index, the NBFIX table, Urey-Bradley terms, CMAP torsions and grids, harmonic impropers and `required_terms`. `load_force_field()` in `loader.py` raises and tells the caller to use `parse_structure`. `proxide-gaff` refuses a CHARMM `ForceField` passed to it. Each refusal is an error that says CHARMM. `parse_bonded_geometry_only_xml` keeps working on `charmm36_protein.xml`, which `proxide-rotlib` uses. The Rust `_proxider.load_forcefield` binding returns every raw section, so no section is absent from `ForceFieldData`; its `nonbonded_params` carry the Lennard-Jones values, never the placeholders.

No intermediate state on `main` may load a CHARMM file whose terms are not all applied. The public parser keeps raising for CHARMM until the last task.

### Proving it

- FR-16: A pre-registered bathos run compares proxide with OpenMM term by term.

Script `scripts/validation/charmm_openmm_energy_parity.py` with a committed `.bth.toml` holding `[outcomes]`. It is not run as part of this spec.

Fixtures are committed PDB files with explicit hydrogens, written once by a committed generator using openmm 8.4.0.post2, with their SHA-256 in the sidecar. Both sides read the same file.

| System | Fixture | Force fields | What it exercises |
|---|---|---|---|
| S1 | 1CRN | `charmm36_protein.xml`, `openmm_bundled/charmm36.xml`, `charmm36_2024.xml` | N and C patches, three disulfides, Pro, Gly, CMAP, NBFIX (Arg NC2 with carboxylate OC) |
| S2 | 1UBQ, three copies with His as HSD, HSE, HSP | same three | the His forms, Lys, Met, both acid groups |
| S3 | 5awl with TIP3 water, sodium and chloride | `charmm/charmm36.xml` | `<Include>`, water and ions, water-file NBFIX |

The S3 generator computes, with the reference system, the Lennard-Jones energy of every non-excluded pair and rejects a fixture in which any pair exceeds 50 kJ/mol. A distance floor cannot be used, because hydrogen pairs sit closer than 0.2 nm in correct structures. The generator also computes the reference Lennard-Jones energy with and without the water-file NBFIX rows and rejects a fixture whose shift is 0.1 kJ/mol or less. A throwaway probe measured -0.082 kJ/mol for two sodium ions 0.3 nm from carboxylate oxygens, on a fixture that also had clashes, so the ions must be placed closer or added. If no clash-free placement passes 0.1, the system is redesigned before the sidecar is committed.

The proxide side parses each fixture with exactly:

```python
OutputSpec(
    parameterize_md=True,
    force_field=str(absolute_path),
    coord_format=CoordFormat.Full,
    add_hydrogens=False,
    infer_bonds=False,
    remove_solvent=False,
    supported_terms=["nbfix", "lj14_override", "urey_bradley", "cmap", "harmonic_impropers"],
)
```

`unit_system` is left at its default, `Amber`. The script also parses with the default `coord_format` and requires every FR-13 field to equal the `Full` one, `md_coordinates` included.

The proxide side must not use `Protein.to_openmm_system` or `AtomicSystem.to_openmm_system`: the first exports no bonded force (debt 4429) and the second applies π/180 to radians (debt 4428). The script builds its own `System`. `Protein.bonds` lists every bond of the matched graph, including any with a zero force constant. The script builds the shortest bond distance `d` from those bonds alone, not from `Protein.angles`: the 1-2 pairs are the bonds, and the 1-3 pairs are the two ends of every path of two bonds. Every pair with `d = 1` or `2` is excluded from both the Coulomb and the Lennard-Jones forces. Every pair with `d = 3` is excluded from the pairwise Lennard-Jones force and appears as a Coulomb exception and a 1-4 Lennard-Jones bond only through its `pairs_14` row. The script fails if `pairs_14` is not exactly the set of `d = 3` pairs. The 1-4 interactions are built only from `pairs_14` and `exception_14_params` rows (Coulomb from `chargeProd`, Lennard-Jones from the row's sigma and epsilon), never recomputed from per-atom values. Coordinates come from `md_coordinates`.

The reference side is `ForceField(path).createSystem(topology, nonbondedMethod=NoCutoff, constraints=None, rigidWater=False, removeCMMotion=False)` on the Reference platform, where `path` is the same absolute path string given to the proxide `OutputSpec` as `force_field`, and `topology` is the one `PDBFile` reads from the same fixture file that proxide parses. The run records the SHA-256 of each fixture and of each force-field file it loads, including included files, and fails if a fixture's differs from the sidecar's. The proxide `System` has one OpenMM force per term, built from the `Protein` arrays, converted back with the FR-13 constants, with the same settings.

Checks, in this order. A failure stops the system's comparison.

1. Term counts and atom tuples, leaving out terms with a zero force constant on both sides, are equal for bonds, angles, Urey-Bradley, proper torsions, periodic impropers, harmonic impropers, CMAP and 1-4 pairs, up to the reversal that leaves each term unchanged.
2. Per atom, charge, sigma and epsilon differ by at most `1e-5` relative (absolute `1e-7` when the reference is zero). Every NBFIX pair and its values match. Every `exception_14_params` row matches the reference's 1-4 `chargeProd` (`NonbondedForce` exception) and sigma and epsilon (`LennardJones14` bond) for the same pair, to the same tolerance, and neither side has a pair the other lacks. `coulomb14scale` and `lj14scale` equal the file's.
3. Per term and system, `|E_proxide - E_openmm| <= 0.01 kJ/mol` for: bond, Urey-Bradley, angle, periodic torsion (proper and periodic improper together), harmonic improper, CMAP, Lennard-Jones without 1-4, Lennard-Jones 1-4, Coulomb.

Urey-Bradley and bonds share `HarmonicBondForce` in OpenMM. The script splits them by building the reference twice, with and without the `<AmoebaUreyBradleyForce>` section.

The tolerance is fixed here. Both sides run in double precision on the Reference platform, so the expected difference is the float32 storage of proxide's parameters and coordinates. A throwaway probe on S1 with OpenMM on both sides (unrecorded, not evidence for any claim) rounded all parameters, then all coordinates, to float32 and moved each term by less than `0.001 kJ/mol`. `0.01` leaves about a factor of ten for the larger systems and the unit round trip, and is several hundred times smaller than the smallest dropped-term effect the probe saw on S1 (NBFIX, 4.5 kJ/mol).

Controls, each of which must fail check 3 for the run to pass. The script removes one term from the proxide-built system and records the energy shift. The S1 controls run with `charmm36_protein.xml`, and the S3 control with `charmm/charmm36.xml`:

| Control | System | Probe shift, kJ/mol (unrecorded) |
|---|---|---|
| NBFIX left out | S1 | -4.5 |
| `sigma14`/`epsilon14` ignored | S1 | +1511 |
| Urey-Bradley left out | S1 | -33 |
| CMAP left out | S1 | -45 |
| harmonic impropers left out | S1 | -17.5 |
| water-file NBFIX left out | S3 | -0.082 on a clashing fixture; the generator requires more than 0.1 |

Outcomes: `pass` needs checks 1 to 3 on every system and force field and all six controls failing. Any other result is `fail`. A control that does not fail makes the run invalid. No system exercises a periodic improper (the script's periodic table is for non-protein classes), and no claim covers it.

- FR-17: Each task's tests fail on the base commit and pass after it.

Every new test name starts with `ffterm_` (Rust) or contains `ffterm_` (Python file and test names). No existing name in `crates/`, `src/`, `tests/` or `scripts/` contains it. Parser tests use the shipped files and small synthetic documents. Each refusal has a test that asserts the section name in the message. The type-keyed and class-keyed paths each have a test. `tests/assets/test_load_all_forcefields.py` and `crates/proxide-core/tests/shipped_forcefield_xml.rs` gain the `DrudeForce` rows in task 1 and the rest of the FR-1 table in task 5.

The public parser accepts CHARMM only from Task 5, so tests that go through `parse_structure` with a CHARMM file belong to Task 5. Task 4 tests its Python guards with a hand-built `Protein` that has `required_terms`.

## Acceptance

Each command fails today: the filter matches no test or the file does not exist. The `grep` requires at least one passed test, and `pipefail` keeps a pytest failure from being hidden.

- [FR-1] `bash -o pipefail -c 'uv run pytest tests/assets/test_ffterm_load_table.py 2>&1 | grep -E "[1-9][0-9]* passed"'`
- [FR-2] `cargo test -p proxide-core --lib ffterm_include 2>&1 | grep -E "ok\. [1-9][0-9]* passed"`
- [FR-3] `cargo test -p proxide-core --lib ffterm_selector 2>&1 | grep -E "ok\. [1-9][0-9]* passed"`
- [FR-4] `cargo test -p proxide-physics --lib ffterm_bonded 2>&1 | grep -E "ok\. [1-9][0-9]* passed"`
- [FR-5] `cargo test -p proxide-core --lib ffterm_lj 2>&1 | grep -E "ok\. [1-9][0-9]* passed"`
- [FR-6] `cargo test -p proxide-core --lib ffterm_charge_scale 2>&1 | grep -E "ok\. [1-9][0-9]* passed"`
- [FR-7] `cargo test -p proxide-physics --lib ffterm_nbfix 2>&1 | grep -E "ok\. [1-9][0-9]* passed"`
- [FR-8] `cargo test -p proxide-physics --lib ffterm_urey_bradley 2>&1 | grep -E "ok\. [1-9][0-9]* passed"`
- [FR-9] `cargo test -p proxide-physics --lib ffterm_cmap 2>&1 | grep -E "ok\. [1-9][0-9]* passed"`
- [FR-10] `cargo test -p proxide-physics --lib ffterm_improper 2>&1 | grep -E "ok\. [1-9][0-9]* passed"`
- [FR-11] `cargo test -p proxide-core --lib ffterm_match 2>&1 | grep -E "ok\. [1-9][0-9]* passed"`
- [FR-12] `cargo test -p proxide-physics --lib ffterm_strict 2>&1 | grep -E "ok\. [1-9][0-9]* passed"`
- [FR-13] `bash -o pipefail -c 'uv run pytest tests/io/test_ffterm_carriage.py 2>&1 | grep -E "[1-9][0-9]* passed"'`
- [FR-14] `bash -o pipefail -c 'uv run pytest tests/io/test_ffterm_consumer_guards.py 2>&1 | grep -E "[1-9][0-9]* passed"'`
- [FR-15] `cargo test -p proxide_fixer --lib ffterm_refused 2>&1 | grep -E "ok\. [1-9][0-9]* passed"`
- [FR-15] `cargo test -p proxide-gaff --lib ffterm_refused 2>&1 | grep -E "ok\. [1-9][0-9]* passed"`
- [FR-15] `bash -o pipefail -c 'uv run pytest tests/physics/test_ffterm_loader.py 2>&1 | grep -E "[1-9][0-9]* passed"'`
- [FR-16] `bth run scripts/validation/charmm_openmm_energy_parity.py`
- [FR-17] `bash -o pipefail -c 'uv run pytest tests/ -k ffterm_ 2>&1 | grep -E "[1-9][0-9]* passed"'`

The FR-16 command is judged by the run record: `outcome` is `pass` and its paths resolve. The exit code is not enough. `test_ffterm_loader.py` checks that `load_force_field()` raises for CHARMM and that `load_forcefield` `nonbonded_params` carry the `<LennardJonesForce>` sigma and epsilon.

## Assumptions

| id | text | load_bearing | status | evidence |
|----|------|--------------|--------|----------|
| A1 | OpenMM 8.4.0.post2 loads and builds 1CRN with all four protein files | yes | verified | throwaway probe on 261223: `uv run --no-project --with openmm==8.4.0.post2`, `addHydrogens` then `createSystem`, 642 atoms each |
| A2 | The 21 `openmm_bundled/` CHARMM files equal the openmm 8.4.0.post2 data files | yes | verified | `cmp` of each against `openmm/app/data` |
| A3 | The three scripts with impropers have the same code and differ only in their dict literals | yes | verified | Python `ast` split of the three texts; code hash equal |
| A4 | Every NonbondedForce atom in the CHARMM-format files is sigma 1.0, epsilon 0.0 | yes | verified | XML scan of the 24 shipped files with `<LennardJonesForce>` |
| A5 | `charmm36_nowaters.xml` and `waters_ions_default.xml` share no atom type, residue or patch name | yes | verified | set intersection of the names is empty |
| A6 | proxide refuses all these files today at `<LennardJonesForce>`, except polar 2013 and cgenff | yes | verified | read: tests/assets/test_load_all_forcefields.py:25-55 |
| A7 | The current CMAP matcher compares three positions with atom types only | yes | verified | read: crates/proxide-physics/src/physics/md_params.rs:920-945 |
| A8 | The current parser stores type and class in one field and bond lookup uses class | yes | verified | read: crates/proxide-core/src/forcefield/xml_parser.rs `get_attr_either`; md_params.rs `lookup_bond` |
| A9 | The current water path uses a built-in AMBER-convention catalogue | yes | verified | read: crates/proxide-physics/src/physics/water.rs:44-90 |
| A10 | `prolix` uses `0.5*k*(r-d)^2` for Urey-Bradley with rows `[d, k]` | yes | verified | read: prolix src/prolix/physics/bonded.py `make_bond_energy_fn`, system.py:151-156 |
| A11 | `prolix` reads the CMAP grid with the same axis order as FR-9 | yes | unverified | not read; the grid is passed through unchanged, as for ff19SB today |
| A12 | proxide's inferred bonds are right for the three fixtures | yes | unverified | FR-16 check 1 tests it |
| A13 | Every bond, angle and proper torsion of 1CRN and 1UBQ has a definition in `charmm36_protein.xml` and `openmm_bundled/charmm36.xml`, so strict mode does not raise | yes | verified | throwaway probe on 261223 listing undefined terms against OpenMM's generators: 0 of 652 bonds, 1183 angles, 1747 propers (1CRN); 0 of 1237, 2257, 3293 (1UBQ) |
| A18 | The same holds for `charmm36_2024.xml` and for S3 | yes | unverified | not probed; task 3 tests it |
| A14 | OpenMM's assignment among symmetry-equivalent atoms and the script's name recovery can be reproduced as written in FR-11 and FR-10(c) | yes | verified | read: openmm `compiled.pyx` `matchResidueToTemplate`; throwaway re-implementation matched OpenMM on 1CRN and 1UBQ, six atom orders each (limits listed in FR-10) |
| A19 | The assignment and the improper rule give OpenMM's terms for form (b) on `openmm_bundled/charmm36.xml` | yes | verified | throwaway re-implementation: 104 (1CRN) and 193 (1UBQ) harmonic impropers identical in order, atoms and parameters, four atom orders each |
| A20 | The improper rule, with wildcards, both orderings and the cache, matches OpenMM | yes | verified | throwaway fuzz: 1,500 random small systems, 4,788 terms, periodic and custom forms, no mismatch; the shipped periodic `<Improper>` rows apply to no protein |
| A21 | The written bond, angle, Urey-Bradley, proper and CMAP rules give OpenMM's atoms and parameters, and the 1-4 and exclusion rules give its pair sets | yes | verified | same re-implementation on 1CRN and 1UBQ with `openmm_bundled/charmm36.xml` and `charmm36_protein.xml`, four atom orders each (shuffled within residues): no mismatch; not covered: 1-4 parameter values, NBFIX, several chains, water, ions |
| A15 | OpenMM's Urey-Bradley lookup takes the first matching row in document order. Its bond lookup also stops at the first match, but walks a set, so the order is not defined (FR-4) | no | verified | read: openmm amoebaforces.py:196-199; forcefield.py `HarmonicBondGenerator.createForce` |
| A22 | A disulfide between an N-terminal and an interior cysteine gets the positions FR-11 stage 3 states | yes | verified | throwaway probe, 1CRN residues 3-46, `charmm36_protein.xml` and `openmm_bundled/charmm36.xml`: the lower-index terminal cysteine gets position 2, as in OpenMM; not covered: a C-terminal or doubly terminal disulfide |
| A16 | The 2024 file can be matched in seconds by generating only needed patched templates | no | unverified | OpenMM took about 139 s on this box (unrecorded); task 2 profiles it |
| A17 | `charmm/charmm36.xml` loads in OpenMM with both includes | yes | unverified | A5 only; the fixture generator for S3 tests it |

## Prior art

- `.praxia/docs/specs/260910_proxide-silent-substitution-observability.md`: the rules on silent substitution.
- `.praxia/docs/specs/261222_sysprep-wave-c-closeout.md`: completeness reporting and the CMAP and GBSA refusals in `proxide_fixer`.
- openmm 8.4.0.post2 `app/forcefield.py`: the reference reader for every section here.
- `crates/proxide-core/tests/shipped_forcefield_xml.rs` and `tests/assets/test_load_all_forcefields.py`: the pinned list of files that raise.

Queries:
- grep for `parse_forcefield_xml`, `parameterize_structure`, `LennardJones`, `urey_bradley`, `cmap` across `crates/`, `src/`, `tests/`
- grep for `urey_bradley`, `load_force_field` across prolix `src/` and `scripts/`

## Risks

| Risk | Mitigation |
|------|-----------|
| Graph matching is the largest and least known part | It is its own task with its own tests, before any energy work |
| Strict mode rejects real inputs: O-only crystal waters, missing hydrogens, ligands | The error names the atoms; the caller filters solvent or adds hydrogens |
| An inferred bond is wrong in a clashing structure | The residue fails to match and raises; it is never parameterized wrongly |
| The 16 MB files make parsing or matching slow | Profile on the 2024 file in task 2 before task 3 starts |
| `prolix` ignores NBFIX or harmonic impropers | `supported_terms` raises until prolix declares them |
| Tasks collide with plan PR 2b and PR 2c in `loader.py` and `backend.py` | Task 4 starts after both merge |

## Design decisions

- **D1. Match by graph, not by name.** It is what OpenMM does, and it removes a hand-written alias table that could swap two atoms with no error.
- **D2. Read the script's data, never run it.** The hash gate means a changed script is refused instead of half understood.
- **D3. NBFIX as a type table.** Per-atom sigma and epsilon cannot express a pair override. A type index plus override rows is small and works for any consumer that builds a pair matrix.
- **D4. Separate arrays for Urey-Bradley and harmonic impropers.** Folding them into bonds or periodic torsions would change what those fields mean to existing readers.
- **D5. CHARMM code path beside the Amber one.** `parameterize_structure` dispatches on the file format, so Amber results cannot move.
- **D6. A separate `md_coordinates` array.** `Atom37` and `Atom14` slots cannot index all parsed atoms, and changing their layout would break their readers.

## Deferred (with triggers)

| Deferred item | Reopen when |
|---|---|
| Virtual sites (4- and 5-point water) | A consumer needs TIP4P or TIP5P with CHARMM |
| Drude force fields | A consumer asks for polarizable CHARMM |
| `FullForceField` for CHARMM | A caller needs parameters without a structure |
| CHARMM in `SystemPrep` | System prep with CHARMM is requested |
| Several force-field files per call | A protein file and a separate water file must be combined |
| Non-CHARMM shipped files with `<Script>` or `<VirtualSite>` that load with the section ignored (for example GLYCAM, lipid21, OPC) | Tracked as debt 4430; fix before those files are relied on |
| `AtomicSystem.to_openmm_system` applies π/180 to angles already in radians | Tracked as debt 4428 |
| `Protein.to_openmm_system` exports no bonded force | Tracked as debt 4429 |

## Fixer Tasks

One PR each, in order. Every task runs one cargo command at a time.

### Task 1: parser and data model (FR-1 to FR-6, FR-10 reading)

Files: `crates/proxide-core/src/forcefield/{types.rs,xml_parser.rs,mod.rs}`, new `crates/proxide-core/src/forcefield/{charmm.rs,script_literals.rs}`. Adds selectors, LJ, NBFIX, Urey-Bradley, custom torsions, script tables, strict CMAP grids, `<Include>`, refusals. Tests: `ffterm_include`, `ffterm_selector`, `ffterm_lj`, `ffterm_charge_scale` in the new modules. The new reader is a separate public function, `parse_charmm_forcefield_xml`, that later tasks and their tests call and no user-facing path reaches until Task 5; `parse_forcefield_xml` still raises for CHARMM files. The Drude refusal goes live here, with its rows in both pinned file lists. The CHARMM refusals go live in Task 5.

### Task 2: patches and template matching (FR-11)

Files: new `crates/proxide-core/src/forcefield/{patches.rs,matching.rs}`. Implements the FR-11 order and assignment as written, with `ffterm_match` tests for Arg, Asn, Asp, `OT1`/`OT2`, a disulfide and shuffled input order. Records load and match time on `charmm36_2024.xml`.

### Task 3: parameterization (FR-4, FR-7, FR-8, FR-9, FR-10, FR-12)

Files: new `crates/proxide-physics/src/physics/charmm_params.rs`, `md_params.rs` (dispatch and new `MDParameters` fields). Tests: `ffterm_bonded`, `ffterm_nbfix`, `ffterm_urey_bradley`, `ffterm_cmap`, `ffterm_improper`, `ffterm_strict`.

### Task 4: carriage and guards (FR-13, FR-14, FR-15)

Files: `crates/proxide_py/src/{py_parsers.rs,py_forcefield.rs,bindings/spec.rs}`, `crates/proxide-core/src/spec.rs`, `crates/proxide-units/src/constants.rs`, `crates/proxide_fixer/src/prepared.rs`, `crates/proxide-gaff/src/gaff_generator.rs`, `src/proxide/core/containers.py`, `src/proxide/io/{writing.py,parsing/backend.py,streaming/array_record.py}`, `src/proxide/physics/{features.py,force_fields/loader.py}`, `src/proxide/ops/transforms.py`, `tests/io/test_ffterm_consumer_guards.py`, and `ffterm_refused` tests in `proxide_fixer` and `proxide-gaff`.

### Task 5: comparison and switch-on (FR-1, FR-16, FR-17)

Files: `scripts/validation/charmm_openmm_energy_parity.py` and its `.bth.toml`, the fixtures and generator, `xml_parser.rs` (public entry accepts CHARMM), `tests/assets/test_load_all_forcefields.py`, `crates/proxide-core/tests/shipped_forcefield_xml.rs`, `tests/assets/test_ffterm_load_table.py`, `tests/io/test_ffterm_carriage.py` (parses with the default `coord_format` and asserts every FR-13 field, both scales `1.0`, and equality with the FR-16 `OutputSpec`), `tests/physics/test_ffterm_loader.py`, `CHANGELOG.md`, `src/proxide/assets/README.md`. The sidecar is committed before the run. The PR merges only on a `pass` record.

## Revision log

- 2026-12-23: first draft, before adversarial review.
- 2026-12-23: adversarial round 2, 5 objections: 5 accepted. FR-11 external bonds, FR-4 proper direction and precedence, FR-10 improper enumeration, FR-16 exclusion source and identical inputs. Also written out: selector sets and wildcards, bond, angle, Urey-Bradley, CMAP, combining and 1-4 rules. Corrected from round 1: bonds are not matched in document order by OpenMM, and A19 is now verified.
- 2026-12-23: adversarial round 1, 13 objections: 11 accepted, 2 partly accepted, 0 rejected. Partly: B-O3, all named consumers are now in the FR-14 table, but the RBF precompute does not copy the Protein's sigmas or epsilons (it re-reads the file, `py_parsers.rs` `project_to_mpnn_batch`), so it carries. Partly: B-O7, `AtomicSystem` exporters get no new guard because `AtomicSystem` has no field to test and no library path puts CHARMM values into one. Also found while checking: index arrays do not index `Atom37` coordinates (`md_coordinates`), and the chain filter must raise rather than drop arrays.

- 2026-12-23: adversarial round 3: ACCEPT, no objections; the matching rules were compared with OpenMM's source by reading. Final audit (Opus 5.6): accepted. Two notes corrected: A15, and the `to_openmm_system` row now points to Track 2b.

## Decisions for the owner

**Ruled 2026-12-23: the owner accepted all eight recommendations below.** They are requirements now.

1. **Opt-in for extra terms (FR-14).** Recommendation: yes, `supported_terms`, empty by default. Without it a consumer outside this repository silently skips NBFIX. The cost is one argument for CHARMM callers. Inside the repository, chain selection, truncation, padding, concatenation and `write_npz` then raise for CHARMM structures until they are taught the new arrays.
2. **CHARMM is always strict (FR-12).** Recommendation: yes. A partial mode would need a way to say "unknown" for every array. The cost: 1CRN-like inputs with O-only waters must be filtered first.
3. **`load_force_field()` refuses CHARMM.** Recommendation: yes. It is keyed by residue and atom name and cannot hold patched residues or pair overrides.
4. **`SystemPrep` refuses CHARMM for now.** Recommendation: yes. It builds bonds and terminal names the Amber way, which is a separate change.
5. **Harmonic impropers with θ0 = π (FR-10).** Recommendation: wrap the angle difference in all cases. The alternative copies OpenMM's unwrapped `<CustomTorsionForce>`, which gives a large energy for a near-planar angle just past -π. It affects 2 of 188 entries of one file. Both use type `CAP`, which in that file appears only in pyridine-like residues such as `PYR1` and `3CAP`, in no amino acid and in no patch.
6. **Refuse `swm4ndp.xml` (FR-1 rule 1).** Recommendation: yes. It loads today with its Drude term dropped. It is not a CHARMM file, so this is a visible change outside CHARMM.
7. **Uncertified molecule classes.** Nucleic acids, lipids and carbohydrates in the large files follow the same rules but no run compares them. Recommendation: allow them and say so in the docs; the alternative is a residue allow list that must be kept by hand.
8. **D-amino acids with CHARMM.** Recommendation: refuse by residue name. Graph matching cannot see chirality, and the L CMAP on a D residue is wrong. Coordinates named as L but D in shape are not detected. Supporting D residues needs mirrored CMAP grids and a validation of its own.
