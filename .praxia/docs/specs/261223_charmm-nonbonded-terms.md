---
title: CHARMM36 nonbonded and bonded terms
description: How proxide reads the shipped CHARMM36 files without dropping a term, which files stay refused, how each term reaches Python, and how the result is compared with OpenMM.
status: draft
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
5. `<Script>` and `<InitializationScript>` are never executed. Each is accepted only when the SHA-256 of its text is in a checked-in list. The two `Script` hashes are `64705293d089a2562354df112d99825212eeafc3a2a94b090ebbae13677d13ec` (protein) and `dc73c8d12f0f488019b7f1930aa7c19349fa3d971cead0ad6b878848af68b771` (nowaters and 2024). The `InitializationScript` texts are the version checks, with two distinct hashes (prefixes `d38f234ece4e` and `dc31474e2889`). Any other text is refused.

- FR-2: `<Include>` is resolved for CHARMM-format files.

Each target path is taken relative to the including file's directory, as `forcefield.py:275` does. A missing target, a cycle, or a target that is not CHARMM-format is an error. Sections merge in load order. Two atom types or two residue templates with the same name and different content are an error. Different 1-4 scales are an error. Two different `InitializationScript` version strings are an error, which is what OpenMM's script does. A non-CHARMM `<Include>` still returns `UnsupportedInclude`.

### Reading the terms

- FR-3: Every parameter records whether each atom selector is a type or a class.

`charmm36_protein.xml` and `charmm36_2024.xml` are keyed by class, `openmm_bundled/charmm36.xml` by type, and each atom of a class-keyed file has its own type (1,972 types in 93 classes in the protein file). A selector is `Type(name)`, `Class(name)` or wildcard (empty string). Both on one position is an error. This applies to bonds, angles, Urey-Bradley, torsions, impropers, CMAP, Lennard-Jones and NBFIX. A selector that names a type or class no loaded file defines matches nothing, as `forcefield.py:567` does; the parser counts these and keeps the count. Water files have NBFIX rows for protein classes, so loading a water file alone has inert rows.

- FR-4: Bonds, angles and proper torsions match the way OpenMM matches them.

`<HarmonicBondForce>` and `<HarmonicAngleForce>` use the first definition in document order that matches, in either direction, by the recorded selector kind. For a proper torsion, the first matching definition with no wildcard wins; with none, the first with a wildcard (`forcefield.py:2413`). Definitions are never merged. Today `lookup_proper` returns every match and merges their terms. All `periodicityN`/`phaseN`/`kN` sets of the chosen definition are used, and a set with `k = 0` adds nothing.

- FR-5: Lennard-Jones values come only from `<LennardJonesForce>`.

Entries apply in document order to every type their selector names, and a later entry wins (`forcefield.py:968`). `sigma14` and `epsilon14` are optional and independent. A used atom type with no entry is an error. In all CHARMM-format shipped files every `<NonbondedForce>` atom has `sigma="1.0" epsilon="0.0"`. These are placeholders: they are never stored, and a CHARMM-format file with a non-zero epsilon there is refused, because OpenMM would add both interactions.

- FR-6: Charges and 1-4 scales are read as written.

`<UseAttributeFromResidue name="charge"/>` means the charge comes from the residue template atom after patching. A template atom with no charge is an error. `coulomb14scale` and `lj14scale` are required attributes in a CHARMM-format file (both are `1.0` in the shipped files). Today the parser falls back to the Amber values 0.833333 and 0.5.

- FR-7: NBFIX pairs override the combining rule, including for 1-4 pairs.

`<NBFixPair>` gives `sigma` and `epsilon` for a pair of types, by class or by type. It applies in either order. Two rows that match one pair of types are an error (`forcefield.py:2752`). For a 1-4 pair the order of precedence is NBFIX, then `sigma14`/`epsilon14` (Lorentz-Berthelot), then `sigma`/`epsilon` (`forcefield.py:2903-2915`). The 1-4 Coulomb term is `coulomb14scale * q_i * q_j` and is not affected.

- FR-8: Urey-Bradley terms are read from `<AmoebaUreyBradleyForce>`.

The first definition that matches an angle `i-j-k` in either direction is used (`amoebaforces.py:196-198`), and the term acts between `i` and `k` (`amoebaforces.py:1394-1422`). The file value gives `E = k (r - d)^2`; OpenMM adds a harmonic bond with `2k`. proxide stores `k_stored = 2k`, so the convention is `E = k_stored/2 (r - d)^2`, the same as `bond_params`. The harmonic bond energy and the Urey-Bradley energy stay in separate arrays.

- FR-9: CMAP terms are matched over every chain of five bonded atoms.

Five atoms match a definition forwards or backwards, specific before wildcard, as in `forcefield.py:2550-2628`. A `<Map>` must have exactly `n*n` numbers that all parse. The axis order is OpenMM's: element `i + n*j` is the energy at first torsion `i*2π/n`, second torsion `j*2π/n` (docstring of `CMAPTorsionForce.addMap`). proxide passes the flat array through unchanged, so `cmap_energy_grids[m, j, i]` is that value. Today `md_params` compares the middle three positions with atom types only, so every CMAP term of a class-keyed file would be lost without an error. That is fixed in the CHARMM path. ff19SB stays on the current code.

- FR-10: Impropers are read from all three places, with their own energy forms and atom orders.

(a) `<PeriodicTorsionForce><Improper>`: periodic, matched by `_matchImproper` (`forcefield.py:2065`) with the element's `ordering` attribute, else OpenMM's default for this force, `default`. No shipped CHARMM file sets `ordering`.

(b) `<CustomTorsionForce>`: accepted only with energy `k*(theta-theta0)^2` and per-torsion parameters `k`, `theta0`; any other expression is refused. Matched with the element's `ordering` attribute, else OpenMM's default for this force, `charmm` (`forcefield.py:3087`).

(c) `<Script>`: the dict literals are read by a literal-only parser (strings, numbers, tuples, dicts, `None`). The script's algorithm is reproduced in Rust: residue and patch names come from the matched template name; improper lists are ordered by `residue_order` and `patch_order`; `delete_impropers` is applied; atoms are found by template atom name at residue offsets -1, 0 and +1; an improper is skipped when an atom is missing or neither end atom is bonded to the other three; the lookup by class tries no wildcard first, then `None` wildcards in increasing number, in `itertools.combinations` order within one number, with no reversed lookup; exactly one of the periodic and harmonic tables must match, else an error. Periodic matches join the periodic impropers. Harmonic matches use `E = k * min(dθ, 2π - dθ)^2`, `dθ = |θ - θ0|`.

Harmonic impropers are stored as `[theta0, k]` with `E = k * wrap(θ - θ0)^2`. For (b), OpenMM does not wrap. The two forms differ only when `θ0 = π`, which is 2 of 188 entries in `openmm_bundled/charmm36.xml` (decision 5). The existing `lookup_improper` is not used for CHARMM; its centre-atom position differs from OpenMM's (recorded in the comment above the function in `md_params.rs`).

### Matching residues

- FR-11: Residue templates are matched by element and bond graph, with patches applied.

`<Patches>` are read, not refused. The protein files have no `NALA`-style terminal templates, so without patches no chain end can be parameterized. Matching follows OpenMM: a residue matches a template when elements, internal bonds and external bond count agree. Single-residue patch combinations allowed by `AllowPatch` or `ApplyToResidue` are generated, then multi-residue patches such as `DISU` (`forcefield.py:845`, `1615`, `1752`). Patched templates are generated only for element compositions present in the input. When several templates match, they must give identical parameters to every atom, else the error lists them (`forcefield.py:1009-1060`). Among symmetry-equivalent atoms the assignment must be the one OpenMM makes, because Script impropers refer to atoms by template name.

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
| `pairs_14`, `exception_14_params` | (P, 2), (P, 3) | `[chargeProd, sigma, epsilon]` resolved per FR-7 |
| `urey_bradley_bonds`, `urey_bradley_params` | (U, 2), (U, 2) | `[d, k]`, `k` as in FR-8 |
| `cmap_torsions`, `cmap_indices`, `cmap_energy_grids` | (C, 5), (C,), (maps, n, n) | FR-9 |
| `impropers`, `improper_params` | existing | periodic impropers only |
| `harmonic_impropers`, `harmonic_improper_params` (new) | (H, 4), (H, 2) | `[theta0, k]` |
| `required_terms` (new, static) | tuple of str | see above |

For CHARMM input every array is present, with length zero when nothing applies. `None` means not carried. Today `py_parsers.rs` omits empty arrays.

Unit conversions happen once, at the `py_parsers.rs` boundary, with the `proxide-units` factors: 1 nm = 10 Å (NIST SP 811 Appendix B.8: ångström = 1.0 E-10 m) and 1 thermochemical calorie = 4.184 J (same appendix: 4.184 E+00). Lengths and sigma multiply by 10. Energies, epsilon, torsion and improper `k` and CMAP grids divide by 4.184. Bond and Urey-Bradley `k` divide by 418.4. Angle `k` divides by 4.184. Harmonic improper `k` divides by 4.184 (per rad²). Angles and phases stay in radians. Each factor gets a named constant with this citation.

- FR-14: A caller states which extra terms it can use, or gets an error.

`OutputSpec` gains `supported_terms: list[str]`, empty by default. When `required_terms` is not a subset of it, `parse_structure` raises and names the missing kinds. This protects consumers outside this repository that read `sigmas` and `epsilons` and would skip a new field. `prolix` reads `urey_bradley_bonds` and `cmap_torsions` but has no NBFIX or harmonic-improper field (decision 1). A consumer that cannot use NBFIX pairs must not declare `nbfix`; it then gets the error, never Lorentz-Berthelot values in place of the override.

Inside the repository:

- `Protein.to_openmm_system`, and any other conversion from a `Protein` to an `AtomicSystem`, raises when `required_terms` is not empty. `AtomicSystem` has no field for these terms, so the check is made before the conversion.
- `_convert_rust_dict_to_system` in `io/parsing/backend.py` builds an `AtomicSystem` from a parse result and has no caller in `src/`. Task 4 deletes it, or makes it raise if a caller is found.
- The Lennard-Jones features in `physics/features.py` raise when `nbfix` is required.
- The chain filter in `io/parsing/backend.py` slices `lj_type_index`, keeps the NBFIX table and `required_terms`, and sets the bonded term arrays to `None`, as it does for bonds.
- The padding and slicing transforms in `ops/transforms.py` raise when `required_terms` is not empty.

- FR-15: Rust consumers that cannot carry the terms refuse a CHARMM force field.

`proxide_fixer` `check_force_field` returns `UnsupportedForceField` naming the term kinds, so `SystemPrep` and `PreparedSystem::to_atomic_system()` never see them. This spec therefore does not carry CMAP in `proxide_fixer`: debt 4369 stays open. Lifting the refusal needs `PreparedSystem` fields for the LJ type index, the NBFIX table, Urey-Bradley terms, CMAP torsions and grids, harmonic impropers and `required_terms`. `load_force_field()` in `loader.py` raises and tells the caller to use `parse_structure`. `proxide-gaff` refuses a CHARMM `ForceField` passed to it. `parse_bonded_geometry_only_xml` keeps working on `charmm36_protein.xml`, which `proxide-rotlib` uses. The Rust `_proxider.load_forcefield` binding returns every raw section, so no section is absent from `ForceFieldData`; its `nonbonded_params` carry the Lennard-Jones values, never the placeholders.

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

The reference side is `ForceField(file).createSystem(..., nonbondedMethod=NoCutoff, constraints=None, rigidWater=False, removeCMMotion=False)` on the Reference platform. The proxide side builds one OpenMM force per term from the `Protein` arrays, converting back with the FR-13 constants, and uses the same settings.

Checks, in this order. A failure stops the system's comparison.

1. Term counts and atom tuples are equal for bonds, angles, Urey-Bradley, proper torsions, periodic impropers, harmonic impropers, CMAP and 1-4 pairs, up to the reversal that leaves each term unchanged.
2. Per atom, charge, sigma and epsilon differ by at most `1e-5` relative (absolute `1e-7` when the reference is zero). Every NBFIX pair and its values match.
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

Parser tests use the shipped files and small synthetic documents. Each refusal has a test that asserts the section name in the message. The type-keyed and class-keyed paths each have a test. `tests/assets/test_load_all_forcefields.py` and `crates/proxide-core/tests/shipped_forcefield_xml.rs` gain the `DrudeForce` rows in task 1 and the rest of the FR-1 table in task 5.

## Acceptance

Test names are new. The `grep` stops a filter that matches no test from passing.

- [FR-1] `uv run pytest tests/assets/test_load_all_forcefields.py`
- [FR-2] `cargo test -p proxide-core --lib charmm_include 2>&1 | grep -E "ok\. [1-9][0-9]* passed"`
- [FR-3] `cargo test -p proxide-core --lib charmm_selector 2>&1 | grep -E "ok\. [1-9][0-9]* passed"`
- [FR-4] `cargo test -p proxide-physics --lib charmm_bonded 2>&1 | grep -E "ok\. [1-9][0-9]* passed"`
- [FR-5] `cargo test -p proxide-core --lib charmm_lj 2>&1 | grep -E "ok\. [1-9][0-9]* passed"`
- [FR-6] `cargo test -p proxide-core --lib charmm_charge_scale 2>&1 | grep -E "ok\. [1-9][0-9]* passed"`
- [FR-7] `cargo test -p proxide-physics --lib charmm_nbfix 2>&1 | grep -E "ok\. [1-9][0-9]* passed"`
- [FR-8] `cargo test -p proxide-physics --lib charmm_urey_bradley 2>&1 | grep -E "ok\. [1-9][0-9]* passed"`
- [FR-9] `cargo test -p proxide-physics --lib charmm_cmap 2>&1 | grep -E "ok\. [1-9][0-9]* passed"`
- [FR-10] `cargo test -p proxide-physics --lib charmm_improper 2>&1 | grep -E "ok\. [1-9][0-9]* passed"`
- [FR-11] `cargo test -p proxide-core --lib charmm_match 2>&1 | grep -E "ok\. [1-9][0-9]* passed"`
- [FR-12] `cargo test -p proxide-physics --lib charmm_strict 2>&1 | grep -E "ok\. [1-9][0-9]* passed"`
- [FR-13] `uv run pytest tests/ -k charmm_terms_reach_protein`
- [FR-14] `uv run pytest tests/ -k charmm_supported_terms`
- [FR-15] `cargo test -p proxide_fixer --lib charmm_refused 2>&1 | grep -E "ok\. [1-9][0-9]* passed"`
- [FR-16] `bth run scripts/validation/charmm_openmm_energy_parity.py`
- [FR-17] `uv run pytest tests/ -k charmm`

The FR-16 command is judged by the run record: `outcome` is `pass` and its paths resolve. The exit code is not enough.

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
| A14 | OpenMM's assignment among symmetry-equivalent atoms can be reproduced from `compiled.pyx` | yes | unverified | the source was not read; task 2 reads it and tests Asp, Arg, Asn impropers |
| A15 | OpenMM's Urey-Bradley and bond lookups take the first matching row | no | verified | read: openmm amoebaforces.py:196-199; forcefield.py `HarmonicBondGenerator.createForce` stops at the first match |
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

## Deferred (with triggers)

| Deferred item | Reopen when |
|---|---|
| Virtual sites (4- and 5-point water) | A consumer needs TIP4P or TIP5P with CHARMM |
| Drude force fields | A consumer asks for polarizable CHARMM |
| `FullForceField` for CHARMM | A caller needs parameters without a structure |
| CHARMM in `SystemPrep` | System prep with CHARMM is requested |
| Several force-field files per call | A protein file and a separate water file must be combined |
| Non-CHARMM shipped files with `<Script>` or `<VirtualSite>` that load with the section ignored (for example GLYCAM, lipid21, OPC) | File a debt now; fix before those files are relied on |
| `projector.py` multiplies angle values by π/180 although the parser gives radians (seen by reading, untested) | File a debt now |

## Fixer Tasks

One PR each, in order. Every task runs one cargo command at a time.

### Task 1: parser and data model (FR-1 to FR-6, FR-10 reading)

Files: `crates/proxide-core/src/forcefield/{types.rs,xml_parser.rs,mod.rs}`, new `crates/proxide-core/src/forcefield/{charmm.rs,script_literals.rs}`. Adds selectors, LJ, NBFIX, Urey-Bradley, custom torsions, script tables, strict CMAP grids, `<Include>`, refusals. The new reader is a crate-public entry; `parse_forcefield_xml` still raises for CHARMM files. The Drude refusal goes live here, with its rows in both pinned file lists. The CHARMM refusals go live in Task 5.

### Task 2: patches and template matching (FR-11)

Files: new `crates/proxide-core/src/forcefield/{patches.rs,matching.rs}`. Reads OpenMM `compiled.pyx` for the assignment order. Records load and match time on `charmm36_2024.xml`.

### Task 3: parameterization (FR-4, FR-7, FR-8, FR-9, FR-10, FR-12)

Files: new `crates/proxide-physics/src/physics/charmm_params.rs`, `md_params.rs` (dispatch and new `MDParameters` fields).

### Task 4: carriage and guards (FR-13, FR-14, FR-15)

Files: `crates/proxide_py/src/{py_parsers.rs,py_forcefield.rs,bindings/spec.rs}`, `crates/proxide-core/src/spec.rs`, `crates/proxide-units/src/constants.rs`, `crates/proxide_fixer/src/prepared.rs`, `crates/proxide-gaff/src/gaff_generator.rs`, `src/proxide/core/{containers.py,projector.py}`, `src/proxide/io/parsing/backend.py`, `src/proxide/physics/{features.py,force_fields/loader.py}`, `src/proxide/ops/transforms.py`.

### Task 5: comparison and switch-on (FR-1, FR-16, FR-17)

Files: `scripts/validation/charmm_openmm_energy_parity.py` and its `.bth.toml`, the fixtures and generator, `xml_parser.rs` (public entry accepts CHARMM), `tests/assets/test_load_all_forcefields.py`, `crates/proxide-core/tests/shipped_forcefield_xml.rs`, `CHANGELOG.md`, `src/proxide/assets/README.md`. The sidecar is committed before the run. The PR merges only on a `pass` record.

## Revision log

- 2026-12-23: first draft, before adversarial review.

## Decisions for the owner

1. **Opt-in for extra terms (FR-14).** Recommendation: yes, `supported_terms`, empty by default. Without it a consumer outside this repository silently skips NBFIX. The cost is one argument for CHARMM callers.
2. **CHARMM is always strict (FR-12).** Recommendation: yes. A partial mode would need a way to say "unknown" for every array. The cost: 1CRN-like inputs with O-only waters must be filtered first.
3. **`load_force_field()` refuses CHARMM.** Recommendation: yes. It is keyed by residue and atom name and cannot hold patched residues or pair overrides.
4. **`SystemPrep` refuses CHARMM for now.** Recommendation: yes. It builds bonds and terminal names the Amber way, which is a separate change.
5. **Harmonic impropers with θ0 = π (FR-10).** Recommendation: wrap the angle difference in all cases. The alternative copies OpenMM's unwrapped `<CustomTorsionForce>`, which gives a large energy for a near-planar angle just past -π. It affects 2 of 188 entries of one file. Both use type `CAP`, which in that file appears only in pyridine-like residues such as `PYR1` and `3CAP`, in no amino acid and in no patch.
6. **Refuse `swm4ndp.xml` (FR-1 rule 1).** Recommendation: yes. It loads today with its Drude term dropped. It is not a CHARMM file, so this is a visible change outside CHARMM.
7. **Uncertified molecule classes.** Nucleic acids, lipids and carbohydrates in the large files follow the same rules but no run compares them. Recommendation: allow them and say so in the docs; the alternative is a residue allow list that must be kept by hand.
8. **D-amino acids with CHARMM.** Recommendation: refuse by residue name. Graph matching cannot see chirality, and the L CMAP on a D residue is wrong. Coordinates named as L but D in shape are not detected. Supporting D residues needs mirrored CMAP grids and a validation of its own.
