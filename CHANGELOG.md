# Changelog

All notable changes to proxide are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Entries marked
**Changed (behaviour)** alter parsed or written output for input the previous
release accepted.

PyPI wheels are built with the `full` and `xtc` feature sets. The GPL-2.0-or-later
GAFF2 engine (`gaff2-engine`) and the `ligand-frame` feature are not in the wheels;
they exist only in source builds that opt in.

## [Unreleased]

### Added
- `project_to_mpnn_batch` accepts `modified_residue_typing` (`"parent_residue"`, the default, or `"unknown"`). It previously always typed MSE as MET, even for callers who asked `parse_structure` for `"unknown"`.
- Rust: `parse_bonded_geometry_only_xml` and `BondedGeometry` read bonded geometry, including from CHARMM files: residue names, atom classes and harmonic bonds and angles. Charges and nonbonded parameters are not accessible. `proxide-rotlib` uses it.
- `proxide_fixer` (not yet published): `SystemPrep::run()` returns a `PreparedSystem` with the final structure, per-atom parameters, template bonds, angles, dihedrals, impropers, 1-4 pairs, the lists of everything that is missing, and a per-step report. A value proxide does not know is `None`, never zero. `is_complete()` says whether anything is missing, and `require_complete` turns that into an error.
- `proxide-physics`: `MDParameters` lists atoms with no template charge or nonbonded entry, bonds and angles with no parameters, unmatched proper dihedrals, missing template atoms and chain ends that no terminal template covers. `terminal_template_name` is public.
- `proxide_fixer`: `PreparedSystem::to_atomic_system()` returns an `AtomicSystem` with bonds, angles, dihedrals, impropers, charges, sigma (angstrom) and epsilon (kcal/mol), or `Incomplete` when anything is missing.
- `proxide_fixer`: `repack_sidechains = true` rebuilds incomplete side chains from the rotamer library and places their hydrogens again. Protonation and disulfide variant names (HIE, CYX and the others) use the standard residue's rotamers, and a bonded SG is not moved. It is an error without a library, or when a side chain is still incomplete afterwards.
- `Protein` carries the four parameter gap lists from the parameterizer (`missing_charge_atoms`, `missing_nonbonded_atoms`, `missing_bond_params`, `missing_angle_params`). `None` means unknown; an empty list means that nothing is missing.

### Fixed
- `load_force_field` now loads the file the name says. Before, 59 of the 124 listed names could load a directory or a same-named file from another folder, mostly names under `openmm_bundled/` and `amber/`, and which file you got could differ between checkouts: if you loaded one by such a name, check your results. A bare name shared by several files (`DNA.OL15`, `DNA.OL21`, `DNA.bsc1`, `GLYCAM_06j-1`, `RNA.OL3`, `charmm36`, `lipid17`, `opc`, `opc3`, `protein.ff15ipq`, `spce`, `tip3p`, `tip3p-pme-b`, `tip3p-pme-f`, `tip3pfb`, `tip4p2005`, `tip4pew`, `tip4pfb`, `tip5p`, `tip5pew`, `water`) now raises and lists them; pass the path under the assets folder, e.g. `openmm_bundled/amber19/tip3p`. A name with a folder is looked up only under the assets folder, and never resolves to a directory.
- `load_force_field` no longer invents Lennard-Jones values: an atom with no entry by type or class raises. `protein.ff19SB` and its copies `amber/protein.ff19SB` and `openmm_bundled/amber19/protein.ff19SB` now load the sigma and epsilon the file gives for 84 atoms each, not 3.5 and 0.1. `amber/phosaa10`, `amber/GLYCAM_06j-1`, `openmm_bundled/amber14/GLYCAM_06j-1` and `charmm/charmm36_cgenff` now raise. `get_charge`, `get_lj_params` and `get_gbsa_params` raise for an atom the force field does not hold. Files with `<LennardJonesForce>` or `<Include>` raise, because their parameters are not read.
- The `oxidize.pyi` stubs for `parse_pdb` and `parse_mmcif` declare `altloc="all"`, the default the extension has. Runtime behaviour is unchanged.
- `proxide_fixer` no longer adds duplicate OXT or N-terminal hydrogens, gives proline H2 and H3 only, ignores trailing waters when choosing chain ends, distinguishes insertion codes in disulfide pairing, and leaves a bonded SG in place when repacking.
- `SystemPrep::run()` repack: a side chain whose rebuilt SG lands within 2.5 Å of another cysteine's SG now has that pair renamed to CYX, as step 1 does, before hydrogens are placed. Before, both stayed CYS with no bond and the result still reported complete. Skipped when `detect_disulfides` is false.
- `Protein.to_openmm_system()` returned a system with one force and zero energy: it wrote atom masses and nothing else. It now writes bonds, angles, torsions with impropers, nonbonded terms (charges, Lennard-Jones, exclusions, 1-4 pairs) and CMAP. On ubiquitin (1UBQ), bonds, angles, nonbonded (with and without a 1.0 nm reaction-field cutoff) and CMAP energies and forces match OpenMM's `ForceField` for ff14SB and ff19SB. Proper torsions match. Torsions with impropers match too, energy and forces (FR-25, debt 4378; see the improper matching entry below). The atom-order caveat in `docs/source/improper_torsions.rst` applies here too. Implicit solvent is not exported. Protein has no box field, so its export is never periodic.
- Reaction-field dielectric: the export set 78.5. OpenMM's default is 78.3, which `createSystem` keeps, so the export now uses it. Cutoff energies were off by about 0.15 kJ/mol on 1UBQ before.
- `AtomicSystem.to_openmm_system()` read angles and torsion phases as degrees, although proxide stores radians, so angle and torsion energies were wrong. It also raised for a pair that was both a 1-3 and a 1-4 pair, or reached by two torsions, because OpenMM refuses a second exception for the same pair. A 1-2 or 1-3 pair now wins over 1-4, and a pair is written once.
- `proxide_fixer` PROPKA: an `N+` or `C-` row no longer sets a side chain's pKa. Each residue takes the pKa printed for its own position, whatever its chain id, number or insertion code. A titratable side chain with no PROPKA row keeps its name, is listed in `SystemPrepReport::unassigned_titratable` and makes the result incomplete. A cysteine that repack then bonds is renamed CYX and is no longer listed. Waters PROPKA ignores (HOH, H2O) are not written to its input. A non-finite pH is refused before PROPKA runs. Each PROPKA run works in its own temporary directory, which is removed on success and on failure.
- `proxide_fixer` mutation: after a mutation, the hydrogens of every residue whose heavy atoms changed are removed and placed again when `place_hydrogens` is set. A residue with no force-field template (CYH or TYM in ff14SB) is left without them, so the result is incomplete. The neighbourhood repack uses the standard residue's rotamers for HID, HIE, HIP, ASH, GLH, LYN, CYM, CYH and TYM and keeps their names. A cysteine with a bonded SG is not moved, whatever its name. A mutation to proline removes the backbone amide hydrogen.
- `proxide_fixer`: `approximate_atoms` lists only atoms in the returned structure, and `protonation_renames` gives each renamed residue's final name.
- The README and the `parse_structure` docstring examples for `force_field` run as printed. `OutputSpec.force_field` opens a literal path, so the examples pass `str(resolve_force_field_path(...))`, and the README reads `protein.sigmas`.

### Changed (behaviour)
- `proxide-confind` reports an error instead of a number when rotamer data is missing or inconsistent. An amino acid with no rotamer in a residue's backbone bin, a negative or non-finite rotamer weight, and inconsistent counts or masses are errors; `confind` then exits non-zero and writes no output file. `evaluate_candidates`, `ResidueCache::crowdedness` and `compute_freedom` now return `Result`, and `ResidueCache` has a new `state` field. Native glycine still reports crowdedness 0 and freedom 0. The four new `ConFindError` variants are `EmptyRotamerBin`, `InvalidRotamerWeight`, `InconsistentResidueCache` and `InvalidFreedomInput`.
- The force-field XML parser (`load_forcefield`, `load_force_field`, `parse_forcefield_xml`, `OutputSpec.force_field`) now raises for files with `<Include>` and for documents where nothing was parsed, instead of returning success. Urey-Bradley terms are not read. The `<Include>` and `<LennardJonesForce>` errors name the force-field file. `parse_bonded_geometry_only_xml` raises for a file with no bonds and no angles.
  - A file with `<Include>` raises an error naming the included files. Includes are not resolved. Shipped files affected: `charmm/charmm36.xml`, `water/opc_standard.xml`, `openmm_bundled/amber14-all.xml` and `openmm_bundled/amber19-all.xml`.
  - A document that yields no supported parameters or templates raises. Shipped files affected: `openmm_bundled/amoeba{2009,2013,2018}_gk.xml` and `openmm_bundled/implicit/{gbn,gbn2,hct,obc1,obc2}.xml`.
- A force-field file with a `<LennardJonesForce>` block now raises. proxide does not read that block, so these files loaded with zero Lennard-Jones epsilon on every atom. 24 shipped files are affected: the CHARMM36 protein, full and water/ion files and `charmm_polar_2019.xml` and `charmm_polar_2023.xml`.
- Rust: `ParseError` has four new variants, `UnsupportedInclude`, `EmptyForceField`, `UnsupportedLennardJonesForce` and `NoBondedGeometry`.
- `Protein.to_openmm_system()` refuses a structure with missing template atoms (FR-26, debt 4450). The parser already knew which template atoms each residue lacks; the list now reaches Python as `Protein.missing_template_atoms` (`(residue index, atom name)` pairs). A non-empty list raises, naming the first five atoms (residue name, number and chain where the layout keeps them, otherwise a 0-based residue index) and the total. Before, a heavy-atom-only 1UBQ (no hydrogens, `add_hydrogens=False`) exported with no error, a net charge of about -76 e, and every atom reported as parameterized. `None` (the Protein was not parameterized by proxide, or was read from an older file or an npz) is refused too: the export does not assume that nothing is missing. Re-parse with `parameterize_md=True` to get the list. Concatenation keeps the list, with residue indices offset; if any part is unknown, the whole list is unknown. Truncation keeps it for the Atom37 and Atom14 layouts. For a Full (per-atom) structure truncation makes it unknown, and the export refuses that. Stacking into a batch and `write_npz` leave it unknown.
- `Protein.to_openmm_system()` raises `ValueError` when the Protein has no force-field parameters, when `unparameterized_atoms` is not empty, when it holds Urey-Bradley terms or virtual sites, when `pairs_14` is missing or `pairs_14` and `exception_14_params` are not both present (a Protein never derives 1-4 pairs), or when `coulomb14scale` or `lj14scale` is passed (the 1-4 rows are already scaled). Calls that used to return a zero-energy system now stop. Parse with `parameterize_md=True` and a force field, and with every atom parameterized.
- `AtomicSystem.to_openmm_system()` and `project_to_openmm_system()` take `nonbonded_cutoff` (nm) and no other keyword: an unknown keyword raises `TypeError`. Bonds, angles or torsions with no parameters, and charges, sigmas or epsilons given only in part, raise `ValueError`. An all-zero angle row (the parser's missing marker) raises; `theta0 = 0` with k > 0 and a linear angle stored as float32 pi are accepted. CMAP data raises: AtomicSystem has no CMAP export. A torsion term with k = 0 adds no energy; an all-zero torsion row is skipped. A system with none of the three nonbonded arrays has no `NonbondedForce`. With `box_vectors` the method is CutoffPeriodic and the box is set; without one it is NoCutoff, or CutoffNonPeriodic when `nonbonded_cutoff` is given. Padding atoms in `atom_mask`, and non-finite values, raise.
- `AtomicSystem` takes its 1-4 pairs from the bond graph (pairs three bonds apart) and the ends of its proper dihedrals, and scales them by the arguments. Before, only dihedral ends were scaled, and a 1-4 pair without a dihedral entry interacted at full, unscaled strength. Its 1-3 pairs now come from the bond graph as well as the angle list: a chain with no angles had full-strength 1-3 interactions, and a five-ring wrote its 1-3 pairs as 1-4 exceptions.
- `Protein.to_openmm_system()` and `AtomicSystem.to_openmm_system()` raise when a bond row is zero (the parser's missing marker, also refused for a length of 0 or less), and `AtomicSystem` raises when an angle row is all zero or theta is outside [0, pi].
- Known gaps, not fixed here: (1) **water is refused:** the O-H bond rows are zero, so any structure with water (including 5awl's 12 waters) raises. (2) **disulfides named CYS are refused:** the SG atoms are typed SH and the S-S bonds have zero rows, so stock 1CRN raises; renaming the pair to CYX exports it. (3) proxide's own added hydrogens are not parameterized: see the bullet above on hydrogens (debt 4448).
- A chain-filtered Full Protein cannot be exported: the chain filter drops the topology, so `pairs_14` is missing and the export refuses it. Export from the unfiltered structure.
- Structures with hydrogens added by proxide can now fail to export (debt 4448). `OutputSpec` defaults `add_hydrogens` to False; the parse function at `src/proxide/io/parsing/backend.py` defaults it to True. With `add_hydrogens=True`, proxide duplicates existing hydrogens and places too few when they are missing; some added hydrogens have no force-field parameters (1uao: 43 atoms on GLY, THR, PRO and others; 5awl: 7 on TYR), and `Protein.to_openmm_system()` refuses them. Place hydrogens with the force field (OpenMM's `Modeller.addHydrogens`) and parse with `add_hydrogens=False`.
- **Changed (behaviour)**: impropers in parameterized systems match OpenMM's `PeriodicTorsionGenerator` for the same force-field file (FR-25, debt 4378). Before, `parse_structure` missed most backbone carbonyl impropers that OpenMM creates, because the outer atoms were matched greedily, and it stored the centre at index 1 where OpenMM uses index 2. Each quad now also follows the file's `ordering`. Energies and forces change for every structure parameterized with one of the 45 shipped files that declare impropers in `<PeriodicTorsionForce>` and load today: 37 with `ordering="amber"` and 8 with none (`default`). Two paths produce parameterized systems: `parse_structure` with `parameterize_md`, and `proxide_fixer`'s `SystemPrep`, whose prepared system takes the same impropers. Both change. The topology-only output is unchanged. This entry does not claim a change for files without residue templates, such as the GAFF files: they were not run through this path.
  - **Atom order (`amber`)**: proxide takes an atom's template index from its name. OpenMM maps atoms to template positions with its own residue matcher. So with `amber` ordering, when a file lists interchangeable atoms in an order other than the template's (ARG NH1/NH2 hydrogens, PHE and TYR ring atoms, LEU and VAL methyls, methylene hydrogens), the written order of some impropers differs from OpenMM's, and so do their energies and forces. Files in template order match. Measured on yeast triosephosphate isomerase (1YPI chain A, hydrogens rebuilt) with `protein.ff14SB.xml`, exchanging the HH11 and HH12 lines of the first ARG gives OpenMM 16 terms missing and 16 extra, an energy difference of 0.034 kJ/mol and a maximum force difference of 22.5 kJ/mol/nm. This is a deliberate choice, not a fix: the name is the stable identity. Proxide's own impropers depend on file order too: the same exchange changes proxide's named impropers on 1UBQ with `protein.ff14SB.xml`, because the type-signature cache reuses the positions of whichever candidate with a given type signature comes first, and that depends on atom order (`test_arg_hydrogen_file_order_changes_proxide_impropers_through_the_cache`). Proxide's result is not independent of atom order.
  - Solvent is left out of the improper neighbour lists. Bond inference runs over the whole system, so a water O next to a backbone carbonyl C was bonded to it, and under `amber` that failed the whole parse. Water now takes part in no improper.
  - A parameterized system with no impropers returns `impropers` of shape (0, 4) and `improper_params` of shape (0, 0, 3). It used to return the topology-only list, whose `(i, j, k, l)` has the centre at index 1, a different meaning from the parameterized `(a, b, centre, c)` with the centre at index 2.
  - A residue `<Atom>` with an empty `type` is a parse error (`ParseError::InvalidValue`) naming the residue and atom. Before, its impropers were skipped without a message.
  - New errors. `ParseError::UnsupportedImproperOrdering` for any `ordering` value other than `default`, `amber` or no attribute, which names the value, also on a self-closing `<PeriodicTorsionForce/>`. `ParamError::Improper(ImproperError::UnknownElementMass)` when the `default` ordering needs the mass of an element that is not tabulated. `ParamError::Improper(ImproperError::MissingResidueOrTemplate)` when the `amber` ordering reaches an atom with no residue or template index, such as a ligand or ion atom. Parameterization stops with these; nothing is substituted.
  - Rust: `ImproperTorsionParam` has a new field `ordering: ImproperOrdering`. Code that builds the struct must set it.

### Changed
- **Changed (behaviour)**: `proxide_fixer` `SystemPrepReport::protonation_renames` holds `(chain, res_id, insertion_code, name)`, not `(chain, res_id, name)`. `IncompleteCounts` has a new `unassigned_titratable` count. A NaN or infinite pH is `ProtonationStateError::NonFinitePh`, not `PhNeedsPropka`.
- **Changed (behaviour)**: `proxide_fixer` backbone and geometry gates now run inside `SystemPrep::run()`. `SystemPrep::new` requires `&CharmmIdeals`.
- **Changed (behaviour)**: a requested step that cannot run is now an error instead of a warning: mutations without a rotamer library; a mutated residue left without its side chain; `model_loops` without `seqres` or with more than one loop; a sanitizer flag whose feature is not compiled in; `build_solvation_box`; and a force field with CMAP torsions or GBSA entries.
- **Changed (behaviour)**: with PROPKA3 installed, `ProtonationStateError::TempPdb` refuses a structure that the PDB written for PROPKA cannot hold: a residue name over 3 characters, an atom name over 4, a coordinate that does not fit 8 columns, more than 9999 written residues or 62 written chains. Without PROPKA3 at pH 7.4 that structure is accepted, as before. Waters PROPKA ignores do not count toward the limits. Occupancy and B-factor are written as 1.00 and 0.00: PROPKA does not use them for pKa values, so they cannot cause a refusal.
- **Changed (behaviour)**: `ProtonationStateSanitizer` and `SystemPrep` return `ProtonationStateError::PhNeedsPropka` when PROPKA3 is not installed and the requested `ph` is not 7.4. The rule-based fallback only implements pH 7.4; before, any `ph` passed and produced the same names. `SystemPrepReport` now records `used_propka` (`None` if the step did not run) and `protonation_renames`.
- **Changed (behaviour)**: `proxide_fixer::mutate::Mutator::apply` no longer renames every unpaired CYM, CYH or CYX in the structure to CYS. It renames to CYX any pair it finds by SG-SG distance, and resets to CYS only a CYX whose disulfide partner was the mutated residue and which is no longer bonded. Every cysteine rename is listed in the new `MutationReport::cysteine_renames`.
- **Changed (behaviour)**: input that carries terminal caps (ACE, NME, NHE, NH2) is an error, as is a structure with no protein residue or with a missing backbone atom.
- **Changed (behaviour)**: a chain break is an error under the default config, because capping a break is not supported yet. Set `cap_breaks = false`; the missing peptide bond is then listed.
- **Changed (behaviour)**: `proxide-physics` parameterization gives a template atom to the exact atom name before the `H`/`H1` alias, and reports a second atom claiming it as unparameterized. Output for input without such duplicates is unchanged.
- **Changed (behaviour)**: `proxide-rotlib` `validate_and_fill_ic` takes the isoleucine `CD1` geometry from CHARMM `CD` instead of the Engh-Huber fallback.
- **Changed (behaviour)**: `proxide-rotlib` `validate_and_fill_ic` errors on a residue name the CHARMM file does not contain or a side-chain atom with no bond entry, and `fully_covered()` is false for an empty report.

## [0.3.0] - 2026-11-24

A minor release because the default output of a stable writer changes (Full-layout HETATM records; see **Changed (behaviour)**). The Cargo workspace is `0.3.0-alpha.1` (crates.io stays pre-release).

### Added
- `Protein.insertion_codes` and `Protein.hetero`. Parsed structures carry PDB insertion codes (column 27, mmCIF `pdbx_PDB_ins_code`): one code per residue in the Atom37/Atom14 layouts, one per atom in the Full layout. A blank code is `" "`. `Protein.hetero` is a per-atom bool array, set only in the Full layout and only when the file has record types (PDB, PQR, and mmCIF with a `group_PDB` column). It is `None` otherwise, for example for parm7. Both fields survive the parse cache, `write_npz` (keys `insertion_codes` and `hetero`, present only when set; read back with the experimental `proxide.io.fixtures.load_npz_icode_fields`), truncate, pad, stack, inter-mode concatenation and the Atom37/Atom14 chain filter. Where an operation cannot carry the per-atom Full fields (truncate, pad and concatenation of a Full structure, and `hetero` in stacked batches), they become `None` with a `UserWarning`.
- `write_pdb` and `write_mmcif` take keyword-only options. An unknown value raises `ValueError` that names the accepted values, before any file is written.
  - `record_type`: `"source"` (default) or `"residue_table"`.
  - `insertion_codes`: `"write"` (default) or `"blank"`.
  - `provenance`: `"none"` (default) or `"sidecar"`.
- `write_pdb` writes insertion codes in column 27. `write_mmcif` writes them in a `pdbx_PDB_ins_code` column after `label_seq_id`, with `?` for blank rows, but only when at least one written code is non-blank. Codes must be one ASCII character, else `ValueError`. Atom37/Atom14 codes apply to every atom of their residue.
- Experimental: `proxide.io.writing.write_pdb_reported` and `write_mmcif_reported`. Each returns a `WriteReport` with:
  - the path and the sha256 of the bytes written;
  - atom, HETATM and insertion-code counts;
  - the effective options;
  - `WriteFinding`s with stable codes, listed in `proxide.io.write_codes`: `PROX-WRITE-HETERO-IGNORED`, `PROX-WRITE-HETERO-UNKNOWN`, `PROX-WRITE-ICODE-BLANKED`, `PROX-WRITE-ICODE-UNKNOWN` and `PROX-WRITE-ALIAS-ATOMS-MISSING`.

  Warning-severity findings warn with the caller's line as the location, from all four writers. Info findings never warn.
- Experimental: `provenance="sidecar"` writes `<path>.prov.toml` after the output. It holds the schema `proxide-write-prov/0`, the proxide version and install kind, the output path and sha256, the input source, the options, the counts and the finding codes. The source commit is recorded as `"unknown"` unless the install carries PEP 610 VCS info. If the sidecar write fails, the `OSError` propagates and the output file stays.
- Each `write_pdb`/`write_mmcif` call logs one INFO record on the `proxide.io.writing` logger. proxide installs no handler, so nothing is printed unless the caller configures `logging`.

### Changed
- **Changed (behaviour)**: in the Full layout, `write_pdb` and `write_mmcif` write HETATM (and mmCIF `group_PDB` HETATM) for every atom whose parsed `hetero` flag is set. That covers parsed ligands, ions and waters, which were written as ATOM unless their residue name was in the built-in HETATM table. A residue in that table is never downgraded to ATOM. Atom37/Atom14 record types are unchanged. For a structure without insertion codes, Atom37/Atom14 output is byte-identical to 0.2.1, and `record_type="residue_table"` restores the 0.2.1 bytes for Full output. For example, in the Full output of PDB 5AWL, only the record type of its 12 waters changes. A structure with insertion codes also differs in PDB column 27, which 0.2.1 always left blank; `insertion_codes="blank"` leaves it blank again.
- **Changed (behaviour)**: `write_mmcif` output gains the `pdbx_PDB_ins_code` column when the structure has insertion codes. Without it, residues such as 52, 52A and 52B were written with the same identifiers and merged on re-read. Output for structures without insertion codes is byte-identical to 0.2.1. The mmCIF writer emits `label_seq_id` and no `auth_seq_id`, so the insertion-code round trip is checked through proxide's own reader only; interoperation with external mmCIF readers is not claimed.
- New warnings, only under non-default options: `insertion_codes="blank"` warns when it blanks a non-blank code, and `record_type="residue_table"` warns when it writes ATOM for an atom whose `hetero` flag is set. Writes with default options emit neither.
- `write_pdb` and `write_mmcif` now encode the text once as UTF-8 with `"\n"` line endings and write the bytes. This is byte-identical to the previous text-mode write wherever text mode wrote `"\n"` (that is, everywhere except Windows, which previously wrote `"\r\n"`).

### Removed
- The bundled force field `openmm_bundled/amber19/protein.ff19ipq.xml`. OpenMM removed it as an incomplete, abandoned force field (openmm/openmm#5143), and `scripts/sync_forcefields.py` now skips it, so a sync against an older OpenMM does not bring it back. Code that loads this file by path from `proxide.assets` will no longer find it; use `amber19/protein.ff19SB.xml`, or take ff19ipq from an OpenMM release that still ships it.

### Fixed
- Full-layout output of parsed structures wrote ligands, ions and waters as ATOM (see **Changed (behaviour)** above).
- `concatenate_proteins_for_inter_mode` raised on any parsed protein, because its string fields (`chain_ids`, `residue_names`) went through a numeric tree map. Residue names and insertion codes are now concatenated in order. `chain_ids` is rebuilt to match the remapped `chain_index`. Per-atom string fields, which have no concatenation rule, become `None` with a `UserWarning`.
- `write_mmcif` writes a value containing `'` (for example the PDB insertion code `'`) as a double-quoted CIF token instead of raising.

## [0.2.1] - 2026-11-12

### Added
- `OutputSpec(modified_residue_typing=...)`: how a modified residue that is chemically a standard residue (MSE, selenomethionine) is typed in the model-facing arrays. `"parent_residue"` (the default, unchanged) types MSE as MET with SE in the SD slot. `"unknown"` types it with the unknown residue index and places no selenium in the SD slot, which is the pre-0.2.0 result and what the reference LigandMPNN parser does, for consumers that must match that parser exactly. `res_name` keeps `"MSE"` either way, so writers still emit HETATM MSE. An unrecognised value raises `ValueError` at construction or assignment. The option is part of the parse-cache key. Known costs of `"unknown"`, both the pre-0.2.0 behaviour: with Atom14 the residue has no layout, so its atoms are not placed (the existing "no atom14 layout" warning fires); with Atom37 the selenium atom is not placed, so `write_pdb`/`write_mmcif` now warn that the written `MSE` record is missing `SE` instead of writing it silently.
- `load_rust` (the `load_structure` path that `create_protein_dataset(parse_kwargs=...)` uses) takes `modified_residue_typing` as an explicit keyword. Before, its `**kwargs` documented "passed to `OutputSpec`" but only `remove_solvent` was read, so any other option was dropped silently; its docstring now says so.

### Changed
- **Changed (behaviour)**: after hydrogens are added, the topology rebuild classifies residues with the same `ResidueClassificationConfig` as the first pass. It used the default config, so a non-default `naming_convention` was dropped on that second pass; output for such inputs combined with `add_hydrogens` may differ from 0.2.0. Not measured on a CHARMM/AMBER-named structure. `rebuild_topology` is `pub` and now takes the config as a third argument.

### Fixed
- `rebuild_topology` (run after hydrogens are added) now takes the `ResidueClassificationConfig` the structure was first classified with. It re-classified with the default config, which would have re-typed residues chosen by the spec (the new MSE option) and also dropped a non-default `naming_convention`. Callers outside this repo that call `proxide_core::processing::residues::rebuild_topology` must pass a config.

## [0.2.0] - 2026-11-04

### Added
- `proxide-geometry`: `dihedral_angle_iupac`, `dihedral_angle_iupac_f64`, `compute_backbone_dihedrals_iupac` and `compute_backbone_dihedrals_iupac_f64` return the right-handed IUPAC (MDTraj) torsion. For example, an α-helix gives phi ≈ −60°.

### Deprecated
- `proxide-geometry`: `dihedral_angle`, `dihedral_angle_f64`, `compute_backbone_dihedrals` and `compute_backbone_dihedrals_f64` return the negated IUPAC angle. They still do, and now warn; use the `_iupac` functions instead.

### Changed
- **Changed (behaviour)**: ligand-frame torsions (`LigandFrameCoordinates.torsions`, source builds with `ligand-frame` only) use the IUPAC sign. Before, they returned the negated angle, so every value changes sign. Torsions cached from earlier builds are mirror images of new output and must not be mixed with it.
- **Changed (behaviour)**: with a blank element column (PDB), an absent `type_symbol` (mmCIF), or in PQR, an atom name that does not determine an element raises `PROX-IO-MALFORMED-RECORD` instead of being typed as carbon. This covers names such as `QZ`, `D1`, `EPW` and `AU`. Fill the element column to parse them.
- **Changed (behaviour)**: `assign_masses` raises `ValueError` for such a name instead of returning carbon's mass. (experimental)
- **Changed (behaviour)**: `assign_mbondi2_radii_with_provenance` and `assign_obc2_scaling_factors_with_provenance` give such a name the recorded fallback (`ParameterSource::Fallback`) instead of carbon's tabulated value. (experimental)
- Source builds with the GPL-2.0-or-later engines (`gaff2-engine`, `ligand-frame`) now use a separate manifest: `maturin develop --release -m crates/proxide_py_gpl/Cargo.toml --features ligand-frame`. `crates/proxide_py`, which the wheels and sdist are built from, no longer declares these features, so `--features ligand-frame` against it is an error.
- `proxide-confind`, `proxide-rotlib` and `proxide_fixer` are no longer published to crates.io. They derive from, or depend on code derived from, CC BY-NC-SA 4.0 code (Mosaist), which is unresolved, and now carry a `NOTICE`. None of them is in the PyPI wheels or sdist. `proxide-frag` was reviewed, found independent of Mosaist, and is still published.

### Fixed
- The sdist installs. The 0.1.0 sdist could not build: maturin left out the GPL crates, as intended, but the packaged manifest still named `proxide-gaff2` as an optional path dependency, and Cargo cannot resolve a path dependency whose manifest is missing.

### Removed
- Intel macOS wheels are no longer built. The required `grain` dependency has no build for that platform, so the 0.1.0 wheel could not be installed there.

## [0.1.0] - 2026-10-23

### Added
- `write_pdb` and `write_mmcif` accept Atom14 `Protein` objects; atom slot names come from the per-residue Atom14 table.
- `Protein.atom_chain_ids` carries per-atom chain IDs; `Protein.n_models` reports the size of a model stack.
- `Protein.b_factors` and `Protein.occupancies` carry the source per-atom values (`None` when the source has none) through every format, the cache, truncation, padding, stacking and `write_npz`.
- `Protein.residue_names` keeps each residue's source name (for example `MSE`) alongside the model `aatype`.
- `fetch_rcsb` and `fetch_afdb` honour `PROXIDE_HTTP_TIMEOUT_SECS` and `PROXIDE_HTTP_CONNECT_TIMEOUT_SECS`; `PROXIDE_RCSB_BASE_URL` overrides the download host (for tests).
- `measure_chi` accepts an optional `atom_mask`; with it, an atom is missing exactly when its mask is 0.
- `proxide.__experimental__` lists the top-level exports outside the stable core IO set; the README Stability section names the stable groups. No names were removed.
- `proxide` exports `write_pdb`, `write_mmcif`, `write_npz`, `Protein` and `UnitSystem` at top level; `proxide.io` exports the three writers.
- `parse_mmcif`, `parse_structure`, `load_rust` and `project_to_mpnn_batch` accept `numbering` (`"auth"` or `"label"`).

### Changed
- **Changed (behaviour)**: Full-format output carries per-atom elements, residue names and chains; Python no longer infers elements.
- **Changed (behaviour)**: the Atom14 formatter looks up its layout by residue type (`res_type`). Alias residues (HSD, HSE, HSP, ASH, GLH, LYN, CYX, CYM) are placed instead of emitted empty; residues with no Atom14 layout (for example ligands) raise a `UserWarning` naming them (`unplaced_residues`).
- **Changed (behaviour)**: `write_pdb` and `write_mmcif` write no invented values and reject non-finite coordinates. `write_pdb` also raises on column overflow; `write_mmcif` rejects values that cannot be written as CIF tokens.
- **Changed (behaviour)**: MOL2 `MOLECULE` lines are counted raw, so a blank name line no longer shifts the charge-type line.
- **Changed (behaviour)**: chain IDs are resolved or reported unknown, never defaulted to `"A"`; failed chain filters raise.
- **Changed (behaviour)**: the PQR parser rejects multi-model files. Multi-model Atom37 parses return a model-stacked `Protein`; other formats keep model 1 and warn with the model count.
- **Changed (behaviour)**: the PQR and mmCIF readers raise when a residue reappears after its chain has moved on.
- **Changed (behaviour)**: unknown molecule partial charges are `None`, never a zero fill.
- **Changed (behaviour)**: `parameterize_molecule` omits the `charges` key when no charges exist, omits each bonded key whose term list is empty, and returns `unparameterized_terms` and `unparameterized_atoms`. It used to return fabricated per-term values and an all-zero `charges` array.
- **Changed (behaviour)**: `project_to_openmm_system` and `to_openmm_system` raise `ValueError` when atoms carry no element symbols, instead of treating every atom as carbon. Atom37 and Atom14 Proteins carry no per-atom elements, so these projections raise for them.
- **Changed (behaviour)**: `parameterize_gaff_with_rdkit` and `build_gaff2_ffxml` raise `Gaff2ParameterMissingError` for a missing bond, angle, mass, van der Waals or torsion term. `missing_torsions="omit"` opts out of the torsion case, with a warning. (experimental)
- **Changed (behaviour)**: GAFF2 enumerates every angle and torsion; van der Waals, mass and type stand-ins are removed. (experimental)
- **Changed (behaviour)**: the `gaff-2.2.20.dat` loader reads AMBER `parm.dat` fixed-width fields, so GAFF2 angles, torsion periodicities and impropers differ from earlier releases (720 previously dropped angle types and all impropers now load). (experimental)
- **Changed (behaviour)**: a later AMBER `DIHE` redefinition replaces the earlier one instead of summing.
- **Changed (behaviour)**: element symbols are normalised at parse time. A filled PDB element column or mmCIF `type_symbol` is trimmed, title-cased and checked against the 118 IUPAC symbols plus D, T and X; an unknown symbol raises `PROX-IO-MALFORMED-RECORD`. Sign-last mmCIF charge suffixes (`Fe2+`) are stripped. Writers emit upper-case elements right-justified in PDB columns 77-78.
- **Changed (behaviour)**: `write_pdb` and `write_mmcif` write the source occupancy and B-factor, and blank columns (PDB) or `?` (mmCIF) when they are unknown. They used to write `1.00` and `0.00` for every atom.
- **Changed (behaviour)**: selenomethionine (MSE) is typed as MET (`aatype` 12) with SE in the SD slot in Atom14 and Atom37 (it was UNK and empty in Atom14; Atom37 dropped SE). `write_pdb` and `write_mmcif` restore `HETATM MSE` with atom `SE` from `residue_names`; proteins without `residue_names` are written as MET/SD.
- **Changed (behaviour)**: `fetch_afdb` and `proxide fetch afdb` default to AlphaFold DB model version 6; version 4 is no longer served.
- **Changed (behaviour)**: stacking proteins where only some carry `b_factors`/`occupancies` warns once and drops those fields for the batch.
- Coordinates where `atom_mask` is 0 are 0.0 and carry no meaning; use `atom_mask`, not NaN tests, to find missing atoms. Frame validation and `measure_chi` now follow this.
- **Changed (behaviour)**: the GAFF2 DEF parser rejects malformed `f8`/`f9` bodies, malformed `ATD` rule lines and an explicit DEF with zero parseable rules, instead of dropping them. (experimental)
- **Changed (behaviour)**: mmCIF chains and residues use author numbering (`auth_asym_id`, `auth_seq_id`) by default; `numbering="label"` restores label numbering. The parse cache is keyed by numbering. With auth numbering, a file whose author numbering revisits a residue after its chain has moved on now raises.
- **Changed (behaviour)**: altloc resolution keys atoms on model, chain, residue number, insertion code and atom name, so insertion-coded residues (`17` and `17A`) are no longer merged in mmCIF or PDB input.
- **Changed (behaviour)**: `compute_pairwise_displacements` raises `ValueError` for inputs that are not 2-D (N, D) with matching D. (experimental)
- The jax-md dependency is removed; free-space displacement and distance are plain `jax.numpy` with identical values and gradients. flax is declared directly.
- `alphex` requires 0.1.0 or later, its first stable release.
- Python 3.12+ installs get jax 0.11 with flax 0.12.10 or later; Python 3.11 stays on jax 0.10.

### Fixed
- The parse cache no longer serves a model-selected parse, and cache hits return chain IDs instead of `None`.
- Chains not in sorted file order were written with the other chain's letter.
- `load_rust(chain_id=...)` remaps `chain_index` onto the filtered chain vocabulary (kept in file order), so a single-chain parse no longer writes chain `"A"`.
- Model-stack consumers count one structure or refuse, instead of miscounting.
- The confind CLI propagates crowdedness and freedom errors instead of dropping residues. (experimental)
- The format cache is keyed on file content (path, length, content hash and output options), so a file rewritten at the same path is re-parsed instead of served stale; the key and the parse use the same read.
- `fetch_rcsb` no longer hangs: the Python bindings released the GIL too late, deadlocking the HTTP client's logging thread. Downloads are atomic (temp file + rename), a truncated or empty cached file is re-downloaded, the format fallback runs only on HTTP 404, and requests send a `User-Agent`.
- Element masses for upper-case element columns (`CL`, `ZN`) no longer fall back to carbon.
- Altloc resolution of structures with serial numbers above 99999 no longer fails under auth numbering, and HETATM records, insertion codes and models survive it.

## [0.1.0a17] - 2026-09-29

### Added
- AMBER parm7 topology reader; `parse_amber_trajectory` reads topology plus XTC frames, and returns one `Protein` per requested frame.
- Per-atom GB parameter provenance is exposed to Python.
- `unparameterized_atoms`, `strict_parameterization` and `water_model` expose which atoms fell back to a stand-in and let callers refuse such output.
- rotlib includes a synthetic ALA rotamer entry. (experimental)
- confind computes backbone dihedrals with Mosaist semantics, with configurable chain-break and legacy missing-atom policies. (experimental)

### Changed
- **Changed (behaviour)**: the PDB reader is fail-loud. Malformed records raise instead of being dropped, including non-ASCII lines, too-short ATOM or HETATM records, non-decimal serial or residue numbers, non-finite occupancy or B-factor, and residue reappearance. Blank occupancy and B-factor take documented defaults.
- **Changed (behaviour)**: the mmCIF reader is fail-loud. A non-loop `_atom_site`, an unterminated quote, and an `_atom_site` loop repeated in a second `data_` block raise. Unquoted `?` and `.` are unknown and inapplicable placeholders; a quoted `?` or `.` is a literal value. The misread of the `_atom_sites` and `_atom_site_anisotrop` prefixes is fixed.
- **Changed (behaviour)**: the PQR reader is fail-loud; malformed records raise instead of being dropped.
- **Changed (behaviour)**: `infer_element` strips a leading digit from atom names before inference, and the PDB, mmCIF and PQR readers infer two-letter elements (Cl, Na) instead of truncating to the first letter.
- **Changed (behaviour)**: solvent atoms are parameterized instead of silently zeroed.
- **Changed (behaviour)**: the 1-4 pair list excludes solvent and out-of-range indices.
- **Changed (behaviour)**: mbondi2 radii come from a provenance-carrying table, and every fallback is tagged.
- **Changed (behaviour)**: silicon resolves as Si, not sulfur.
- **Changed (behaviour)**: fixer element inference goes through `infer_element`. (experimental)
- **Changed (behaviour)**: the GAFF2 partial-charge method is explicit, validated and recorded; there is no silent fallback and no zero fill. (experimental)
- **Changed (behaviour)**: a missing, altered or empty `ATOMTYPE_GFF2.DEF` raises `Gaff2DefMissingError` or `Gaff2DefInvalidError` instead of silently loading an empty ruleset. (experimental)
- **Changed (behaviour)**: stub Python bindings that returned empty results are removed (`run_confind`, `search_fragments` and the rotlib stubs). Code that called them will now fail with an import or attribute error.
- confind propagates rotamer-library errors instead of dropping amino acids. (experimental)
- The fixer and confind PDB loaders read through the fail-loud reader. (experimental)

### Fixed
- Out-of-range topology indices return an error instead of panicking in `md_params`.
- rotlib no longer applies a spurious ALA chi1 dihedral. (experimental)

## [0.1.0a16] - 2026-08-27

### Added
- `tm_align` and `tm_scores_fixed_correspondence` are exported from `proxide.tmalign`; `pairwise_tm_scores` is available in Rust only.
- `read_xtc_ca_distogram` computes a C-alpha distogram with the minimum-image convention.
- XTC readers expose `frame_count` and `n_atoms`.
- `build_ligand_reference_frame`, `canonicalize_ligand_topology` and `extract_ligand_frame_coordinates` (experimental; source builds with `--features ligand-frame` only, not in the PyPI wheel).
- GAFF2 Rust engine (DEF-grammar typer, `proxide-gaff2`) with real H-atom typing and AR1-AR5 aromaticity (experimental; built only with `--features gaff2-engine`, not in the PyPI wheel).
- Ensemble completion of partially observed structures from a donor ensemble (Rust).

### Changed
- **Changed (behaviour)**: `assign_gaff_atom_types` is cut over to the validated GAFF2 engine (breaking). This applies only to builds with `--features gaff2-engine`, which is GPL-2.0-or-later and not in the PyPI wheels.
- **Changed (behaviour)**: `write_pdb` and `write_mmcif` reject batched `Protein` input instead of writing corrupted output.
- **Changed (behaviour)**: chain letters resolve through `chain_index`, not a flat atom-slot index.
- **Changed (behaviour)**: RDKit no longer fabricates implicit hydrogens on explicit-H structures.
- The `gaff2` Rust crate is licensed GPL-2.0-or-later, with NOTICE and LICENSE files.
- Alphabet tables in `io/mappings.py` and `chem/conversion.py` come from `alphex`, now a runtime dependency.
- `jax` is pinned below 0.11 until flax supports it.
- `ATOMTYPE_GFF2.DEF` is fetched at build time instead of being vendored.
- The XTC offset-cache version is bumped; existing caches are rebuilt.

### Fixed
- `_stack_padded_proteins` no longer corrupts batched `chain_ids`.
- DCD unit cells decode to `[a, b, c, alpha, beta, gamma]` correctly.
- XTC scanning tolerates EOF in the metadata region; a truncated trailing frame is handled.
- `read_frames_parallel` filters `atom_indices` inside its workers.
- Parsing loads JAX lazily, so fixtures work in torch-only environments.
- `FoldCompDatabase` is cfg-gated behind the `foldcomp` feature.
- GAFF2 typing fixes: ring alternation, `atadjust` reseeding, fused-ring lone-pair donors, DEF `cp`/`ca` mistyping. (experimental)

## [0.1.0a15] - 2026-07-22

### Added
- XTC offset `.npz` sidecars written by MDAnalysis can be imported.

## [0.1.0a14] - 2026-07-22

### Added
- Lazy and parallel XTC readers are exposed to Python.
- Lazy and parallel XTC readers expose `times` and `total_frames_on_disk`.

## [0.1.0a13] - 2026-07-22

### Added
- Random-access XTC reading through the molly offset API.
- `radius_of_gyration`, `weighted_radius_of_gyration` and `kabsch_rmsd` are exposed to Python (Rust `proxide-geometry`). `weighted_radius_of_gyration` propagates NaN for NaN weights instead of returning 0.0.

## [0.1.0a12] - 2026-07-07

### Added
- `read_fasta`, `read_newick` and `jaccard_distance_matrix` are exposed to Python.
- `proxide-jaccard` crate: pairwise Jaccard and containment distance matrices with Parquet pushdown (Rust).

## [0.1.0a11] - 2026-07-06

### Fixed
- Wheel builds vendor `protoc`, which `proxide-rotlib` needs at build time.
