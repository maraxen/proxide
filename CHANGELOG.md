# Changelog

All notable changes to proxide are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Entries marked
**Changed (behaviour)** alter parsed or written output for input the previous
release accepted.

PyPI wheels are built with the `full` and `xtc` feature sets. The GPL-2.0-or-later
GAFF2 engine (`gaff2-engine`) and the `ligand-frame` feature are not in the wheels;
they exist only in source builds that opt in.

## [Unreleased]

### Changed (behaviour)

- Bond and angle entries of a force field are matched as OpenMM matches them: an entry that names
  an atom by `type` matches the atom's type, and one that names it by `class` matches its class.
  Before, every entry was compared with the atom's class, so a type-keyed bond or angle (such as
  `protein.ff14SB.xml` under `amber14/`) never matched and had no parameters. An atom that names
  both a type and a class is now refused, with the file, the element and both values. An
  empty type or class in a `<Bond>` or `<Angle>` is refused too; OpenMM reads it as a wildcard,
  and 0.3.2 loaded it but never matched it. The first matching entry is used. Torsions are
  unchanged.
- Lennard-Jones entries are resolved once, in `proxide-core`: a type matches the atom's type, a
  class its class, and the last matching entry in document order decides, as for charges. The
  parameter loader uses the same resolution.
- `CHARMM IC` (`proxide-rotlib`) refuses a bond or angle keyed by type, and names the entry.
- **With `parameterize_md=True`, bonds follow the residue templates, not distances alone** (debt
  4681). This affects the bonds, angles, dihedrals and 1-4 pairs of strained structures. False bonds
  from close contacts are gone, and a stretched bond
  inside a residue is kept if the template names both atoms.
  - A residue whose distance bonds fit its template keeps them. Any other residue gets the
    template's bonds, by atom name, and is listed in `unmatched_template_residues` with the reason.
    When equivalent atoms have swapped names (CD1 and CD2 of PHE), the residue still fits: it keeps
    its real bonds and is not listed. OpenMM bonds such atoms by name.
  - Consecutive residues of a chain are linked when C to N is under 2.01 Å, or O3' to P under
    2.4 Å (gemmi's limits). A chain gap stays open and both residues are listed, as before.
    OpenMM links them at any distance.
  - Disulfides follow OpenMM's rule: CYS or CYX without HG, SG to SG under 3.0 Å, one per SG.
  - No other bond is made between two residues with templates. The closing bond of a cyclic
    peptide and sidechain crosslinks, which distances used to find, are no longer made. Both
    residues are listed, with the two atoms.
  - Atoms the template does not name, residues without a template, ligands and ions keep distance
    bonds. Water is bonded only inside its own molecule.
- **Strict mode refuses missing bond and angle parameters.** With `parameterize_md=True` and
  `strict_parameterization=True`, a bond or angle with no force-field entry now raises
  `ValueError`, as a missing charge or Lennard-Jones value does. Bonds and angles inside water
  molecules are listed but not refused, because water parameters come from the water model.
  Without strict mode they are all listed in `missing_bond_params` and `missing_angle_params`, as
  before.
- **Water takes the force field file's own water parameters when the file has a water template.**
  Before, HETATM water got the built-in TIP3P model (or the `water_model` you set), even when the
  file defined another water, so a file with SPC/E or TIP4P-Ew gave TIP3P without saying so. Now
  it takes the file's values. ATOM-record water already took them when its residue name was the
  name of the template, and a complete one still gets the same values; now it takes them under
  every water name. A partial ATOM-record water (some of its atoms missing or extra) used to get
  values for the atoms that matched; it is now unparameterized as a whole. The water
  template is found by its shape, not its name: one O, two H and otherwise only massless sites. It
  serves the residue names HOH, WAT, TIP3, SOL, DOD, D2O and HDO. Its charges, Lennard-Jones
  values, atom types and classes are used. This affects structures with water parameterized
  against one of the 25 loadable water files under `src/proxide/assets` (for example
  `amber14/tip3p.xml`, `amber19/spce.xml`, `water/tip4pew_standard.xml`).
  - To keep the built-in water, parameterize against a file with no water template, such as
    `protein.ff14SB.xml`. Its HETATM water still gets the built-in model, as before.
  - `water_model` now defaults to `None` (it was `"TIP3P"`). `None` means the file's template when
    it has one, and TIP3P otherwise. Setting `water_model` while the file has a water template and
    the structure has water raises, and the message names both. Remove one of them.
  - An unknown `water_model` name raises when the structure has water. Before, it only logged a
    warning.
  - A water template with a site proxide cannot identify raises when the structure has water: its
    atom type is not in the file, or it has mass and no element. Before, HETATM water silently got
    the built-in TIP3P values, in strict mode too. A residue template with a water name (such as
    HOH) that is not one O, two H and massless sites raises in the same way. No shipped
    force field that loads has either. A template with another name, such as SPCE, and a missing or
    extra H cannot be told from another molecule, so it does not count as water.
  - Two water templates in one file that differ in a site's name, atom type or charge raise when
    the structure has water. Two that do not differ are not a conflict. No shipped file has two.
  - A water template with a site that has mass but no element besides its O and two H
    (`swm4ndp.xml`'s OD) raises when the structure has water. That file already
    refuses to load by default.
  - A water whose atoms do not fit its template (for example three atoms against the four sites of
    TIP4P-Ew) is listed in `unparameterized_atoms`. Strict mode raises. No other model is used
    for it.
  - ATOM-record water with a water template is parameterized from it. Without one, it is handled as
    before.
  - A massless site never gets a bond. Strict mode still lists water bonds and angles without
    parameters, and does not refuse them.
  - A site is massless only when its element is absent or is `EP` (parm7's extra point). Any other
    element, including `NA` in a water, is a real atom: the water is listed in
    `unparameterized_atoms` and the atom gets no massless-site values. The built-in TIP4P-Ew
    model uses the same rule.
  - Structure files with massless sites cannot be read at present. PDB, mmCIF and PQR refuse an
    atom named `M` (or `EP`, `EPW`) with no element: "unknown element symbol". So a structure
    file with a four- or five-site water, such as one from `amber19/opc.xml` or `tip4pew.xml`,
    gives unparameterized water (its atoms do not fit the template's sites) and it is listed in
    `unparameterized_atoms`. Complete four-site water is checked against OpenMM in Rust unit tests
    built in memory. Formats tested: PDB, mmCIF, PQR. parm7 and mdtraj were not tested.
- The Python force-field data gains parallel `kinds` fields on the bond and angle parameters
  (`"type"` or `"class"` for each atom of each entry). The existing fields and tuple lengths do
  not change. A `BondPotentialParams` or `AnglePotentialParams` built without `kinds` is not equal
  to a loaded one.
- **GBSA entries match an atom by its type only, and an atom with no entry has no radius** (debt
  4436). A `<GBSAOBCForce>` entry that names a class no longer applies to the atoms of that class:
  give it one entry per type. When some atom has no entry for its type, `Protein.radii` and
  `Protein.gbsa_scales` are None for the whole structure, where that atom had 0.0 before, and
  `Protein.missing_gbsa_atoms` lists the atoms. Water counts: the built-in TIP3P water has no GBSA
  entry, so it is listed. Strict parameterization and `Protein.to_openmm_system` raise on that
  list. With a file that has no GBSA entries, the list is empty and neither raises.
  `to_openmm_system` also raises when the list is None (unknown), as for the other lists.
- `load_force_field` gives None for `radii_by_id` and `scales_by_id` when the file has no GBSA
  entries, or not one for every template atom; it gave arrays with 0.0 before. `get_gbsa_params`
  raises then.
- **A GBSA charge that disagrees with the force field is refused at load** (debt 4601). A `charge`
  on a `<GBSAOBCForce><Atom>` must equal, as a number, the charge that proxide uses for its type:
  the `<NonbondedForce>` charge, or the residue template's where `<NonbondedForce>` gives none.
  The error names the types and the file. An entry with no `charge` loads as before, as do the
  four shipped files under `implicit/`.

### Added

- `Protein.residue_file_rank`: for each returned residue, its position in the file, from 0, among all
  residues of the first selected model. Waters, ligands and ions count, and the rank is never
  renumbered, so it has gaps after a selection. The returned order does not change. The rank is
  None when the source has no file order, and when proteins are joined. Its value on a stack of
  models is the first selected model's. Padded slots hold -1.
- `CACHE_SCHEMA` in the format cache: an entry written before the rank existed is never reused.
- `scripts/validation/md_param_baseline.py` and `tests/data/md_param_baseline_v0.3.2.npz`: the MD
  parameters of three named structures with `protein.ff14SB.xml` and `protein.ff19SB.xml`,
  recorded at the 0.3.2 tag and compared bit for bit by a test.
- `tests/data/ac1/` and `scripts/validation/make_ac1_structures.py`: well-formed structures with all hydrogens (1CRN with its disulfides, HID, HIE and HIP copies of 1UBQ). A test checks that their bonds and angles equal OpenMM's for `amber14` ff14SB and ff15ipq. Strained lysozyme 1LYZ is checked as well.

## [0.3.2] - 2026-12-30

This release corrects force-field values and OpenMM exports that were wrong without an error, and turns more unknown values into errors. Calls that used to return a wrong result can now raise.

**Parse again and recompute if you used 0.3.1 or earlier with any of these:**

- **amber99sb or amber03:** every atom had a charge of zero. So did other force fields that keep charges in `<NonbondedForce>`.
- **amber03:** proper torsion energies were too high. A custom force field with overlapping `<Proper>` entries can change too.
- **Hydrogens added by proxide** (`add_hydrogens=True`, and `load_rust` by default) to PDB, mmCIF or PQR input: some were duplicated and some were missing.
- **Disulfides named CYS:** they were parameterized as free cysteines.
- **Files with atoms out of template order, or hydrogens with other names than the template's:** some impropers, charges and atom types can change.
- **`to_openmm_system()`:** on `Protein` every energy was zero; on `AtomicSystem` angle and torsion energies were wrong, and some 1-3 and 1-4 pairs interacted at the wrong strength.
- **Structures that were joined or cropped:** bonds, charges and names could belong to other atoms.

### Fixed
- **Changed (behaviour)**: charges given on the `<Atom>` entries of `<NonbondedForce>` are used (debt 4563). Before, proxide read charges only from the residue templates, so force fields that keep them on the entries, among them the bundled amber99sb and amber03, gave every atom a charge of zero. **Recompute anything made with them.** Force fields with charges in the templates, such as ff14SB and ff19SB, are unchanged.
  - The last entry that matches an atom's type or class decides, as in OpenMM. With `<UseAttributeFromResidue name="charge"/>` the residue template's charge applies.
  - 15 shipped files that `load_force_field` refused now load, amber03 among them.
  - Refused, as in OpenMM: an entry without a charge when other entries give one and `UseAttributeFromResidue` is absent, a charge given both ways in one section, and an entry with both `type` and `class`. An empty `type` or `class` on such an entry is refused too. A file in which no entry gives a charge takes the templates' charges, which OpenMM refuses without `UseAttributeFromResidue`.
  - An atom that gets no charge from either place is listed in `missing_charge_atoms`, and its value in `charges` is 0.0. `strict_parameterization=True`, `load_force_field` and `Protein.to_openmm_system()` raise instead. The export also refuses a Protein whose `missing_charge_atoms` is `None` (unknown).
  - The raw force-field dictionary reports `None`, not 0.0, for an entry without a charge.
- **Changed (behaviour)**: each proper torsion takes the terms of one force-field entry: the first specific match in the file, otherwise the first wildcard match (debt 4598). Before, proxide merged the terms of every matching entry. Of the bundled protein force fields that load, only amber03 changes: its torsion energy was 77 kJ/mol too high on 1CRN and 203 kJ/mol on 1UBQ, with force errors up to about 150 kJ/mol/nm. **If you used amber03, parse again and recompute.** A custom file with overlapping `<Proper>` entries can change too. For such a file OpenMM does not always take the first entry in the file, so the two can differ.
- **Changed (behaviour)**: the disulfide and histidine checks that run on every parse now use angstrom distances (debts 4449 and 4540). Before, the limits were ten times too small, so no disulfide and no histidine hydrogen bond was found. Two cysteines with SG atoms within 2.5 Å are now named CYX, also without `parameterize_md`, and a histidine without hydrogens becomes HID when only ND1 has a hydrogen-bond partner, otherwise HIE. Residue types (`aatype`) do not change; residue names do.
  - Each cysteine is paired at most once, closest pair first. A user-named CYX without a partner keeps its name.
  - Hydrogens in the file win: if a paired SG carries a hydrogen or deuterium, both residues keep their names. Parsing then gives one warning that names the file and the residues, and `parameterize_md=True` raises `ValueError` with the same text.
  - A C-terminal residue with a variant name (CYX, HID and others) keeps its residue type with any of the terminal oxygen names OXT, OT1, OT2, OC1 and OC2. Before, it was typed unknown.
  - `proxide-tmalign` maps variant names to their parent residue's one-letter code instead of `X`.
  - A structure whose disulfides are named CYS now parameterizes and exports. On 1CRN with ff14SB, hydrogens placed by OpenMM, the exported energy agrees with OpenMM's to 0.001 kJ/mol.
- **Changed (behaviour)**: with `parameterize_md=True`, each residue is matched to its force-field template by elements and bonds, as OpenMM does, and no longer by atom name alone (debts 4469 and 4553). This removes the known difference listed under 0.3.1: a file that lists interchangeable atoms out of template order gets the impropers OpenMM gives it. Checked on 1UBQ, 1CRN and triosephosphate isomerase with the atoms of each residue shuffled.
  - `Protein.unmatched_template_residues` is new. It lists `(residue index, residue name, reason)` for each residue that does not match its template, or that matches only when its external bonds are ignored, as next to a chain gap. A residue that does not match keeps the assignment by name. An entry does not stop the parse or the export. `None` means unknown.
  - Hydrogens whose names differ from the template's (for example PDB v2 names) can now be assigned in terminal and renamed residues and in repeated chains, so charges, atom types and parameters of such files can change.
  - A residue template that names an atom it does not have raises `ValueError`.
  - See `docs/source/improper_torsions.rst`.
- `Protein.to_openmm_system()` returned a system with one force and zero energy: it wrote atom masses and nothing else. It now writes bonds, angles, torsions with impropers, nonbonded terms (charges, Lennard-Jones, exclusions, 1-4 pairs) and CMAP. On ubiquitin (1UBQ), bonds, angles, nonbonded (with and without a 1.0 nm reaction-field cutoff) and CMAP energies and forces match OpenMM's `ForceField` for ff14SB and ff19SB. Proper torsions match. Torsions with impropers match too, energy and forces (FR-25, debt 4378; see the entry on template matching above). Implicit solvent is not exported. Protein has no box field, so its export is never periodic.
- `AtomicSystem.to_openmm_system()` read angles and torsion phases as degrees, although proxide stores radians, so angle and torsion energies were wrong. It also raised for a pair that was both a 1-3 and a 1-4 pair, or reached by two torsions, because OpenMM refuses a second exception for the same pair. A 1-2 or 1-3 pair now wins over 1-4, and a pair is written once.
- **Changed (behaviour)**: `AtomicSystem` takes its 1-4 pairs from the bond graph (pairs three bonds apart) and the ends of its proper dihedrals, and scales them by the arguments. Before, only dihedral ends were scaled, and a 1-4 pair without a dihedral entry interacted at full, unscaled strength. Its 1-3 pairs now come from the bond graph as well as the angle list: a chain with no angles had full-strength 1-3 interactions, and a five-ring wrote its 1-3 pairs as 1-4 exceptions.
- Reaction-field dielectric: the export set 78.5. OpenMM's default is 78.3, which `createSystem` keeps, so the export now uses it. Cutoff energies were off by about 0.15 kJ/mol on 1UBQ before.
- **Changed (behaviour)**: joining and cropping keep atom and residue indices consistent (debt 4511). Before, `concatenate_proteins_for_inter_mode` joined bonds, angles and the other index fields without an offset, so the second structure's terms pointed at the first one's atoms. `truncate_protein` cut coordinates but could leave names, charges and topology of the whole structure.
  - `Protein.atom_residue_rows` is new: for each atom of a Full structure, its row in the residue arrays, or -1 for waters, ligands and ions. Cropping a Full structure uses it and raises `ValueError` without it. A Full structure that was built by hand, padded, or stored by an older version must be parsed again before it is cropped.
  - A Full crop keeps the residues of the kept atoms, and the topology terms whose atoms are all kept. A field whose length does not fit the structure raises an error that names the field. The OpenMM export still refuses a cropped structure.
  - An Atom37 or Atom14 crop sets topology and the per-atom parameter arrays to `None`. Charges, radii, sigmas, epsilons and `full_coordinates` stay together, uncropped, when they all have one row per atom, so `use_electrostatics` works as before on such structures.
  - Fields that cannot be carried become `None`, with one warning that names them.
- Two parses of one structure return identical arrays. Generated angles, proper dihedrals and impropers are sorted by atom index; before, their order, and with it `pairs_14` and the `missing_*` lists, changed from run to run. Values did not change with one exception: a non-standard hydrogen exactly as far from two heavy atoms could take either atom's hydrogen parameters, and now always goes with the atom that comes first in the file (debt 4512).
- The `oxidize.pyi` stubs for `parse_pdb` and `parse_mmcif` declare `altloc="all"`, the default the extension has. Runtime behaviour is unchanged.
- The `<LennardJonesForce>`, `<Include>` and empty-document errors of the force-field XML parser name the force-field file. `EmptyForceField` names the path, not the file stem.
- The README, the `parse_structure` docstring, `docs/source/gaff_integration.rst` and `crates/proxide-core/README.md` show `force_field` examples that run as printed. With `parameterize_md`, `OutputSpec.force_field` opens a literal path, so those examples pass `str(resolve_force_field_path(...))`; `force_field="gaff"` without `parameterize_md` assigns GAFF atom types. The README reads `protein.sigmas`, not `protein.sigma`. The GAFF page's `protein.topology` example is replaced by `bonds`, which `Protein` has.
- The assets README and `scripts/sync_forcefields.py` no longer recommend `opc_standard.xml` or call `charmm36.xml` complete: both include other files and raise. `charmm36_protein.xml` is noted as raising.

### Changed (behaviour)
- `add_hydrogens=True` now raises `ValueError` for PDB, mmCIF and PQR input, and `load_rust` defaults to `add_hydrogens=False` (debt 4448). proxide's own placement is wrong and is switched off: it duplicates hydrogens that are present and places too few when they are missing. Add hydrogens with OpenMM's `Modeller.addHydrogens`, save the structure, and parse that.
  - This applies to `parse_structure`, `load_rust`, `load_pqr`, `load_structure` for these formats, `parse_amber_trajectory`, `proxide.tools.convert` and the command line's `--add-hydrogens`. Files read with MDTraj, MD-CATH files included, still accept it and get their hydrogens from hydride.
  - A call that relied on the old default of `load_rust` gets no added hydrogens.
  - `create_protein_dataset` with `use_electrostatics` or `use_vdw` no longer adds hydrogens to PDB and mmCIF sources, so any charges it computes (when `parse_kwargs` asks for parameterization) cover only the atoms in the file. Sources read with MDTraj are unchanged. It no longer changes the `parse_kwargs` dictionary it is given.
  - The Rust crates still contain the placement code.
- A force-field file with content that proxide does not read now raises `ValueError` instead of loading without it (debt 4513). The message names the file and lists the problems found. Several problems in one element may be reported one at a time.
  - Eight shipped files are refused: `GLYCAM_06j-1.xml` (two copies), `lipid21.xml` and `lipid21_merged.xml` (the scripts in these four change the 1-4 scaling), `charmm36_cgenff.xml`, `charmm_polar_2013.xml`, `swm4ndp.xml` and `amber99Test.xml`. Every other shipped file that loaded before loads with the same parameters, except that `glycam-hydrogens.xml` gains the `SO3` residue, which was skipped.
  - `allow_unread_elements=True`, on `load_force_field`, `load_forcefield` and `OutputSpec`, skips such elements instead of refusing them. It lifts only that refusal: `load_force_field` still cannot load the two `GLYCAM_06j-1.xml` files, `charmm36_cgenff.xml`, `charmm_polar_2013.xml` or `swm4ndp.xml`, for other reasons, while `load_forcefield` can. `unread_force_field_elements`, on the loaded force field and on `Protein`, lists what was skipped. `LennardJonesForce`, `Include` and missing 1-4 scales are refused even then.
  - A `<NonbondedForce>` without `coulomb14scale` or `lj14scale` raises. Before, proxide filled in 0.8333 and 0.5.
  - Numbers that cannot be read, truncated files, and repeated or unquoted attributes raise.
- **Changed (behaviour)**: atoms with no Lennard-Jones entry in the force field are refused by `strict_parameterization=True` and by `Protein.to_openmm_system()` (debt 4599). The export also refuses a Protein whose `missing_nonbonded_atoms` is `None` (unknown). Before, such atoms were exported with a sigma and epsilon of zero. Parsing without strict mode still lists them, and now logs a warning.
- `Protein.to_openmm_system()` raises `ValueError` when the Protein has no force-field parameters, when `unparameterized_atoms` is not empty, when it holds Urey-Bradley terms or virtual sites, when `pairs_14` is missing or `pairs_14` and `exception_14_params` are not both present (a Protein never derives 1-4 pairs), or when `coulomb14scale` or `lj14scale` is passed (the 1-4 rows are already scaled). Calls that used to return a zero-energy system now stop. Parse with `parameterize_md=True` and a force field, and with every atom parameterized.
- `Protein.to_openmm_system()` refuses a structure with missing template atoms (FR-26, debt 4450). The parser already knew which template atoms each residue lacks; the list now reaches Python as `Protein.missing_template_atoms` (`(residue index, atom name)` pairs). A non-empty list raises, naming the first five atoms (residue name, number and chain where the layout keeps them, otherwise a 0-based residue index) and the total. Before, a heavy-atom-only 1UBQ (no hydrogens, `add_hydrogens=False`) exported with no error, a net charge of about -76 e, and every atom reported as parameterized. `None` (the Protein was not parameterized by proxide, or was read from an older file or an npz) is refused too: the export does not assume that nothing is missing. Re-parse with `parameterize_md=True` to get the list. Concatenation keeps the list, with residue indices offset; if any part is unknown, the whole list is unknown. Truncation keeps it for the Atom37 and Atom14 layouts. For a Full (per-atom) structure truncation makes it unknown, and the export refuses that. Stacking into a batch and `write_npz` leave it unknown.
- `AtomicSystem.to_openmm_system()` and `project_to_openmm_system()` take `nonbonded_cutoff` (nm) and no other keyword: an unknown keyword raises `TypeError`. Bonds, angles or torsions with no parameters, and charges, sigmas or epsilons given only in part, raise `ValueError`. An all-zero angle row (the parser's missing marker) raises; `theta0 = 0` with k > 0 and a linear angle stored as float32 pi are accepted. CMAP data raises: AtomicSystem has no CMAP export. A torsion term with k = 0 adds no energy; an all-zero torsion row is skipped. A system with none of the three nonbonded arrays has no `NonbondedForce`. With `box_vectors` the method is CutoffPeriodic and the box is set; without one it is NoCutoff, or CutoffNonPeriodic when `nonbonded_cutoff` is given. Padding atoms in `atom_mask`, and non-finite values, raise.
- `Protein.to_openmm_system()` and `AtomicSystem.to_openmm_system()` raise when a bond row is zero (the parser's missing marker, also refused for a length of 0 or less), and `AtomicSystem` raises when an angle row is all zero or theta is outside [0, pi].
- Rust: `parse_bonded_geometry_only_xml` and `parse_bonded_geometry_only_reader` raise `ParseError::NoBondedGeometry` for a file with no harmonic bonds and no harmonic angles. Relative to 0.3.1, this variant is new.
- Rust: `ParseError::UnsupportedInclude` is now `UnsupportedInclude { file, targets }`, and `ParseError::UnsupportedLennardJonesForce` is now `UnsupportedLennardJonesForce { file }`. Code that matches the 0.3.1 tuple or unit forms must be updated.
- **Changed (behaviour)**: `proxide-physics` parameterization gives a template atom to the exact atom name before the `H`/`H1` alias, and reports a second atom claiming it as unparameterized. Output for input without such duplicates is unchanged.

### Added
- `Protein` carries the four parameter gap lists from the parameterizer: `missing_charge_atoms` and `missing_nonbonded_atoms` (atom indices), and `missing_bond_params` and `missing_angle_params` (indices into `bonds` and `angles`). `None` means unknown (no parameterization, or an older file). A list is empty when every atom matched to a template atom has a parameter. Atoms that match no template atom are not in the atom lists; they are in `unparameterized_atoms`, so check that list too. The chain filter remaps the atom lists, and sets the bond and angle lists to `None`. Truncation remaps them on a per-atom crop, concatenation offsets each input and is `None` when any input is unknown, and stacking leaves all four `None`.
- `project_to_mpnn_batch` accepts `modified_residue_typing` (`"parent_residue"`, the default, or `"unknown"`). It previously always typed MSE as MET, even for callers who asked `parse_structure` for `"unknown"`.
- `proxide-physics`: `MDParameters` lists atoms with no charge from the force field or no nonbonded entry, bonds and angles with no parameters, unmatched proper dihedrals, missing template atoms and chain ends that no terminal template covers. `terminal_template_name` is public.
- Wheels, the sdist and the `proxide_rs` crate ship the BSD-3-Clause notice for the hydride-derived `fragments.bin` (`src/proxide/assets/licences/HYDRIDE-NOTICE.txt`).

### Known problems
- **False bonds in structures with strained geometry** (found after the release, debt 4681). With `parameterize_md=True`, bonds come from distances between atoms, not from the force field's residue templates. Atoms that are too close can get a bond that does not exist, and a stretched bond can be lost. With a force field that matches by class, such as ff14SB, a false bond can get parameters without an error, and `strict_parameterization=True` does not refuse it. On lysozyme 1LYZ, 26 bonds were false and 6 were missing. To check a structure, compare `len(protein.bonds)` with the number of bonds in OpenMM's `PDBFile(path).topology`, and compare the pairs if you can: false and missing bonds can cancel in the count.
- **Water cannot be exported to OpenMM.** Its O-H bond rows are zero, so `to_openmm_system()` raises for any structure with water (5awl's 12 waters, for example).
- **proxide cannot add hydrogens** to PDB, mmCIF or PQR input: see `add_hydrogens=True` under **Changed (behaviour)** (debt 4448).
- A chain-filtered Full Protein cannot be exported: the chain filter drops the topology, so `pairs_14` is missing and the export refuses it. Export from the unfiltered structure.

### Crates not published with this release
These entries concern `proxide_fixer`, `proxide-confind` and `proxide-rotlib`. This release does not publish them to crates.io.

- `proxide_fixer` (not yet published): `SystemPrep::run()` returns a `PreparedSystem` with the final structure, per-atom parameters, template bonds, angles, dihedrals, impropers, 1-4 pairs, the lists of everything that is missing, and a per-step report. A value proxide does not know is `None`, never zero. `is_complete()` says whether anything is missing, and `require_complete` turns that into an error.
- `proxide_fixer`: `PreparedSystem::to_atomic_system()` returns an `AtomicSystem` with bonds, angles, dihedrals, impropers, charges, sigma (angstrom) and epsilon (kcal/mol), or `Incomplete` when anything is missing.
- `proxide_fixer`: `repack_sidechains = true` rebuilds incomplete side chains from the rotamer library and places their hydrogens again. Protonation and disulfide variant names (HIE, CYX and the others) use the standard residue's rotamers, and a bonded SG is not moved. It is an error without a library, or when a side chain is still incomplete afterwards.
- `proxide_fixer` no longer adds duplicate OXT or N-terminal hydrogens, gives proline H2 and H3 only, ignores trailing waters when choosing chain ends, distinguishes insertion codes in disulfide pairing, and leaves a bonded SG in place when repacking.
- `SystemPrep::run()` repack: a side chain whose rebuilt SG lands within 2.5 Å of another cysteine's SG now has that pair renamed to CYX, as step 1 does, before hydrogens are placed. Before, both stayed CYS with no bond and the result still reported complete. Skipped when `detect_disulfides` is false.
- `proxide_fixer` PROPKA: an `N+` or `C-` row no longer sets a side chain's pKa. Each residue takes the pKa printed for its own position, whatever its chain id, number or insertion code. A titratable side chain with no PROPKA row keeps its name, is listed in `SystemPrepReport::unassigned_titratable` and makes the result incomplete. A cysteine that repack then bonds is renamed CYX and is no longer listed. Waters PROPKA ignores (HOH, H2O) are not written to its input. A non-finite pH is refused before PROPKA runs. Each PROPKA run works in its own temporary directory, which is removed on success and on failure.
- `proxide_fixer` mutation: after a mutation, the hydrogens of every residue whose heavy atoms changed are removed and placed again when `place_hydrogens` is set. A residue with no force-field template (CYH or TYM in ff14SB) is left without them, so the result is incomplete. The neighbourhood repack uses the standard residue's rotamers for HID, HIE, HIP, ASH, GLH, LYN, CYM, CYH and TYM and keeps their names. A cysteine with a bonded SG is not moved, whatever its name. A mutation to proline removes the backbone amide hydrogen.
- `proxide_fixer`: `approximate_atoms` lists only atoms in the returned structure, and `protonation_renames` gives each renamed residue's final name.
- **Changed (behaviour)**: `proxide_fixer`'s `SystemPrep` takes the corrected impropers of 0.3.1.
- **Changed (behaviour)**: `proxide_fixer` `SystemPrepReport::protonation_renames` holds `(chain, res_id, insertion_code, name)`, not `(chain, res_id, name)`. `IncompleteCounts` has a new `unassigned_titratable` count. A NaN or infinite pH is `ProtonationStateError::NonFinitePh`, not `PhNeedsPropka`.
- **Changed (behaviour)**: `proxide_fixer` backbone and geometry gates now run inside `SystemPrep::run()`. `SystemPrep::new` requires `&CharmmIdeals`.
- **Changed (behaviour)**: a requested step that cannot run is now an error instead of a warning: mutations without a rotamer library; a mutated residue left without its side chain; `model_loops` without `seqres` or with more than one loop; a sanitizer flag whose feature is not compiled in; `build_solvation_box`; and a force field with CMAP torsions or GBSA entries.
- **Changed (behaviour)**: with PROPKA3 installed, `ProtonationStateError::TempPdb` refuses a structure that the PDB written for PROPKA cannot hold: a residue name over 3 characters, an atom name over 4, a coordinate that does not fit 8 columns, more than 9999 written residues or 62 written chains. Without PROPKA3 at pH 7.4 that structure is accepted, as before. Waters PROPKA ignores do not count toward the limits. Occupancy and B-factor are written as 1.00 and 0.00: PROPKA does not use them for pKa values, so they cannot cause a refusal.
- **Changed (behaviour)**: `ProtonationStateSanitizer` and `SystemPrep` return `ProtonationStateError::PhNeedsPropka` when PROPKA3 is not installed and the requested `ph` is not 7.4. The rule-based fallback only implements pH 7.4; before, any `ph` passed and produced the same names. `SystemPrepReport` now records `used_propka` (`None` if the step did not run) and `protonation_renames`.
- **Changed (behaviour)**: `proxide_fixer::mutate::Mutator::apply` no longer renames every unpaired CYM, CYH or CYX in the structure to CYS. It renames to CYX any pair it finds by SG-SG distance, and resets to CYS only a CYX whose disulfide partner was the mutated residue and which is no longer bonded. Every cysteine rename is listed in the new `MutationReport::cysteine_renames`.
- **Changed (behaviour)**: input that carries terminal caps (ACE, NME, NHE, NH2) is an error, as is a structure with no protein residue or with a missing backbone atom.
- **Changed (behaviour)**: a chain break is an error under the default config, because capping a break is not supported yet. Set `cap_breaks = false`; the missing peptide bond is then listed.
- **Changed (behaviour)**: `proxide-confind` reports an error instead of a number when rotamer data is missing or inconsistent. An amino acid with no rotamer in a residue's backbone bin, a negative or non-finite rotamer weight, and inconsistent counts or masses are errors; `confind` then exits non-zero and writes no output file. `evaluate_candidates`, `ResidueCache::crowdedness` and `compute_freedom` now return `Result`, and `ResidueCache` has a new `state` field. Native glycine still reports crowdedness 0 and freedom 0.
- `proxide-confind`: `ConFindError` has four new variants, `EmptyRotamerBin`, `InvalidRotamerWeight`, `InconsistentResidueCache` and `InvalidFreedomInput`.
- **Changed (behaviour)**: `proxide-rotlib` `validate_and_fill_ic` takes the isoleucine `CD1` geometry from CHARMM `CD` instead of the Engh-Huber fallback.
- **Changed (behaviour)**: `proxide-rotlib` `validate_and_fill_ic` errors on a residue name the CHARMM file does not contain or a side-chain atom with no bond entry, and `fully_covered()` is false for an empty report.

## [0.3.1] - 2026-12-25

A patch release for wrong force-field values that were assigned without an error. If you used 0.3.0 or earlier with `parameterize_md=True` and an Amber protein, DNA or RNA force field, about half of the improper torsions could be missing (see **Fixed**). Also check results from ff19SB through `load_force_field`, from a CHARMM36 file, and from a force-field name under `openmm_bundled/` or `amber/`. Several calls that returned wrong values now raise. The Cargo workspace is `0.3.1-alpha.1` (crates.io stays pre-release).

### Fixed
- **Changed (behaviour)**: `parse_structure` with `parameterize_md=True` assigns the improper torsions that OpenMM assigns for the same force-field file. Before, many were missing: on ubiquitin (1UBQ) with ff14SB, 114 of 216, and 75 of 76 backbone carbonyl carbons had none. Energies and forces change for structures parameterized with one of the 45 shipped files that declare impropers and load. The topology-only output (no `parameterize_md`) is unchanged.
  - In a parameterized structure, each row of `impropers` is now `(a, b, centre, c)`, with the central atom at index 2, as in OpenMM. It was at index 1.
  - The file's `ordering` attribute is read. A value other than `default` or `amber` raises.
  - A parameterized structure with no impropers returns `impropers` of shape (0, 4), not the topology-only list. Water takes part in no improper.
  - A residue `<Atom>` with an empty `type` raises. So does an improper that needs the mass of an element proxide does not tabulate or, with `amber` ordering, one that involves an atom with no residue template.
  - Known difference: with `amber` ordering, a file that lists interchangeable atoms out of template order (for example ARG HH12 before HH11) can give another atom order for some impropers than OpenMM. See `docs/source/improper_torsions.rst`.
- `load_force_field` loads the file the name says. Before, 59 of the 124 listed names could load a directory or a same-named file from another folder, mostly names under `openmm_bundled/` and `amber/`, and which file you got could differ between installations.
- `load_force_field` no longer invents Lennard-Jones values. `protein.ff19SB` and its copies `amber/protein.ff19SB` and `openmm_bundled/amber19/protein.ff19SB` now load the sigma and epsilon the file gives for 84 atoms each, not 3.5 and 0.1. `parse_structure` was not affected by this one.

### Added
- `proxide.physics.force_fields.resolve_force_field_path()` returns the path of a shipped or local force-field file. `load_force_field` also accepts a `Path`.
- Rust: `parse_bonded_geometry_only_xml` and `BondedGeometry` read bonded geometry, including from CHARMM files. `proxide-rotlib` uses them.

### Changed (behaviour)
- **Changed (behaviour)**: a force-field file with a `<LennardJonesForce>` block raises, in `parse_structure` (`OutputSpec.force_field`) and in `load_force_field`. proxide does not read that block, so these files loaded with zero Lennard-Jones epsilon on every atom. 24 shipped files are affected: the CHARMM36 protein, full and water/ion files, `charmm_polar_2019.xml` and `charmm_polar_2023.xml`. CHARMM36 cannot be used for energies in this release.
- **Changed (behaviour)**: a file with `<Include>` raises and names the included files. Shipped files affected: `charmm/charmm36.xml`, `water/opc_standard.xml`, `openmm_bundled/amber14-all.xml` and `openmm_bundled/amber19-all.xml`.
- **Changed (behaviour)**: a file from which nothing was parsed raises. Shipped files affected: `openmm_bundled/amoeba{2009,2013,2018}_gk.xml` and `openmm_bundled/implicit/{gbn,gbn2,hct,obc1,obc2}.xml`.
- **Changed (behaviour)**: a bare name shared by several files raises and lists them: `DNA.OL15`, `DNA.OL21`, `DNA.bsc1`, `GLYCAM_06j-1`, `RNA.OL3`, `charmm36`, `lipid17`, `opc`, `opc3`, `protein.ff15ipq`, `spce`, `tip3p`, `tip3p-pme-b`, `tip3p-pme-f`, `tip3pfb`, `tip4p2005`, `tip4pew`, `tip4pfb`, `tip5p`, `tip5pew`, `water`. Pass the path under the assets folder, e.g. `openmm_bundled/amber19/tip3p`. A name with a folder is looked up only under the assets folder, and never resolves to a directory.
- **Changed (behaviour)**: `load_force_field` raises for a file with atoms that have no Lennard-Jones entry by type or class: `amber/phosaa10`, `amber/GLYCAM_06j-1`, `openmm_bundled/amber14/GLYCAM_06j-1` and `charmm/charmm36_cgenff`. `get_charge`, `get_lj_params` and `get_gbsa_params` raise for an atom the force field does not hold.
- Rust: `ParseError` has four new variants, `UnsupportedInclude`, `EmptyForceField`, `UnsupportedLennardJonesForce` and `UnsupportedImproperOrdering`. `ParamError` has a new variant `Improper`. `ImproperTorsionParam` has a new field `ordering`.

### Known problems
- **Adding hydrogens** (`add_hydrogens=True`) gives wrong structures. If the file already has hydrogens, proxide adds a second set. If it has none, too few are placed. On 1UBQ with ff14SB the net charge came out as +19.3 and -23.1. Add hydrogens with another tool, such as OpenMM's `Modeller.addHydrogens`, and parse with `add_hydrogens=False`. `OutputSpec` defaults to `False`, but `proxide.io.parsing.backend.load_rust` defaults to `True`.
- **Disulfides named CYS** are parameterized as free cysteines, without a warning. Name both bonded cysteines CYX before you parse.
- **OpenMM export**: `Protein.to_openmm_system()` writes atom masses but no force-field terms, so every energy is zero. `AtomicSystem.to_openmm_system()` reads angles and torsion phases as degrees, although proxide stores radians. Do not use either for energies in this release.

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
