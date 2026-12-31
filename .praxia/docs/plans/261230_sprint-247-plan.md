---
title: 'Sprint 247 plan: release 0.3.2, then the hydrogen placer and parameter fidelity for 0.3.3'
description: Requirements, acceptance checks, assumptions and order for the 0.3.2 release, the force-field parameter fixes, the residue file order, the development build and the hydrogen placer.
status: approved
task_id: 261230_placer-and-parameter-fidelity
date: '261230'
---

# Sprint 247 plan

## Goal

Release 0.3.2 from main. Then make the values proxide takes from a force-field file the values OpenMM takes from it, and replace the switched-off hydrogen placement with one that is right. Base commit: `origin/main` at `2dabad4`.

## Owner rulings (2026-12-30)

- Scope is the hydrogen placer plus the parameter fixes (debts 4616, 4600, 4601, 4604, 4436). CHARMM (4338) waits again.
- The 0.3.2 release moves here from sprint 244 as the first track. Publishing still needs its own approval.
- hydride's licence notice (4548) is added before 0.3.2 is published.
- Also in scope: the six agent rules (backlog 7580 to 7585), the residue file order (aminx debt 4602, ruled to belong in proxide) and the development build (4626).
- Earlier rulings on the placer (2026-12-27) stand. They are listed in its spec.

## Non-goals

- CHARMM support, Drude, virtual sites, rigid-water bonds and angles (4379), GBSA energies (4370).
- Changing the order in which residues are returned. FR-13 only reports the file order.
- Releasing 0.3.3. It gets its own item when the work is merged.
- ConFind (backlog 7405), which waits for a session opened by the owner.
- Changing aminx or prolix. Their owners are told.

## Evidence

Read or probed on 2026-12-30 at `2dabad4`. The probes were throwaway; no number here is a citable result.

| Finding | How |
|---|---|
| `lookup_bond` and `lookup_angle` compare classes only | read, `md_params.rs` 1287 to 1316 |
| The parser stores a type name and a class name in the same field, so nothing records which was written | read, `xml_parser.rs` 1233 and 1275 |
| 30 shipped files key bonds or angles by type: 9 CHARMM, 2 GLYCAM, ff14SB, ff15ipq, OL15, bsc1, OL3 and lipid17 under `amber14/`, and 13 water files | XML scan of `src/proxide/assets` |
| A type name equals another type's class only in the three AMOEBA files | same scan |
| Water always comes from the built-in table, by the `water_model` option, default `"TIP3P"`. The default cannot be told from a choice | read, `md_params.rs` 645 to 760, `spec.rs` 144 and 218 |
| 35 shipped files have a water template; 15 of them have more than three sites | same scan |
| Lennard-Jones: the type entry is tried first, then the class entry | read, `md_params.rs` 526 to 534 |
| Charges on `GBSAOBCForce` entries are never read | read, `parse_gbsa_obc` |
| Atoms with no GBSA entry keep 0.0 in the Rust arrays too, not only in `loader.py` | read, `md_params.rs` 302 to 313 and 538 to 555 |
| The four files with a `GBSAOBCForce` have no atom types and no residues | same scan |
| Residues are sorted by chain, number and insertion code; `rebuild_topology` sorts the atoms the same way, so file order is lost after it | read, `residues.rs` 195 and 631 |
| openmmforcefields has one version on PyPI, 0.15.1, and it is yanked. `>=0.15.1` does not resolve; `==0.15.1` does | PyPI JSON, `uv pip compile` |
| prolix `origin/main` passes `add_hydrogens=True` in 2 scripts and 13 test files, more than the sprint 244 plan says. aminx has one test. Both ask for `proxide>=`, so a new install gets 0.3.2 | `git grep`; which loader each call reaches was not checked |

## Track 1: release 0.3.2 (backlog 7466, 7577, 7578, 7586)

- FR-1 (4548): hydride's full BSD-3 text and copyright line ship with the fragment library, in the source tree, in the wheel and in the `proxide_rs` crate. The notice says that `fragments.bin` is converted from hydride. Its source version is recorded if it can be shown, otherwise it says that the version is unknown. The data file does not change.
- FR-2: the Unreleased section of the changelog is edited as one text. Warnings that a user must recompute come first (amber99sb and amber03 charges, amber03 torsions, disulfides, atom order). Version and date are set everywhere the 0.3.1 release set them.
- FR-3: the three Python blocks of the README run as printed against the built wheel. `scripts/smoke_wheel.py` passes on the wheel and on the sdist, each in a clean environment.
- FR-4: before publishing, the owner gets the list of calls in aminx and prolix that raise with 0.3.2, by file and line, searched again on that day.
- FR-5: the release PR and the publish are two separate approvals. The tag is what publishes (`publish.yml` runs on `v*`), so nobody pushes a tag without the second one.

Acceptance:

- AC-0: a check in `scripts/smoke_wheel.py` fails when the installed package lacks hydride's licence text, and is seen to fail on a wheel built without it. `cargo package --list -p proxide_rs` lists the notice.

## Track 2: parameters as OpenMM reads them (three PRs, in this order)

PR 2a, backlog 7587 (debts 4616 and 4604):

- FR-6: bond and angle entries record for each atom whether the file named a type or a class. A type matches the atom's type and a class its class. An atom with both attributes is an error, as in OpenMM. The first matching entry is used, as today. Torsions stay as they are. In the Python force-field data the present fields and tuple lengths do not change; the kinds are new parallel fields. `charmm_ic.rs` in `proxide-rotlib` reads these entries as classes and rejects a type-keyed one by name.
- FR-7: Lennard-Jones entries match a type by type and a class by class. Among those that match an atom, the last in document order decides, as for charges (`resolve_nonbonded_charges`). `md_params.rs` (two places) and `loader.py` use one resolution, made once in `proxide-core`.

PR 2a2 (debt 4681), added 2026-12-30 by owner decision, after PR 2a and before PR 2b:

- FR-6a: with `parameterize_md`, the bonds of a residue that matches a force-field template come from the template, with links between residues added by the rules below. Distances are used only for residues without a template. Before, all bonds came from distances (`generate_topology`, factor 1.3), which on lysozyme 1LYZ gave 26 bonds OpenMM does not have and missed 6.
  - Refinement during implementation (2026-12-30): a residue whose distance bonds form its template's graph, with each atom at the place of an equivalent template atom, keeps them. Every other residue gets the template's bonds by name and is listed with the reason. Heavy atoms of two residues within bonding distance that no rule bonds are listed too. Strict mode lists, but does not refuse, bonds and angles inside water molecules.
  - Links (owner decision, 2026-12-30): two consecutive residues of a chain are linked when C to N is under 1.341 x 1.5 = 2.01 Å (nucleic acids: O3' to P under 1.6 x 1.5 = 2.4 Å). This is gemmi's rule (`gemmi/polyheur.hpp`, `in_peptide_bond_distance` and `in_nucleotide_bond_distance`). OpenMM links them at any distance; proxide leaves a chain gap open and reports it. Disulfides follow OpenMM's `Topology.createDisulfideBonds`.
  - A bond that touches a residue without a template still comes from distances.
- FR-6b (owner decision, 2026-12-30): strict mode refuses a structure with a bond or angle that has no parameters, as it refuses missing charges and Lennard-Jones values. Non-strict mode still lists them.

PR 2b, backlog 7588 (debt 4600):

- FR-8: `water_model` defaults to None in `OutputSpec`, its Python binding and `ParamOptions`. The water template of a file is the residue template that has one O, two H and otherwise only massless sites, whatever its name (HOH, TIP3, SPCE, TIP5). It serves every name in `SOLVENT_RESIDUE_NAMES`. Atoms are matched by element, massless sites by count. Charges, Lennard-Jones values, types and classes come from the template. A template with one O, two H and any site that has mass (`swm4ndp.xml`) raises when the structure has water. If the file has neither, `water_model` is used, or TIP3P when it is None, as today.
- FR-9: these raise when the structure has water: a file with a water template together with a `water_model` that was set (the message names both and says to remove one); a file with two different water templates; an unknown `water_model` name, which today only logs a warning.
- FR-10: a water whose atoms do not fit the template is not parameterized. It is listed in `unparameterized_atoms`, and strict mode raises. This covers three atoms against a four-site template. It never falls back to another model. A water that has all sites of its template, virtual ones included, gets the template's values; nothing places or moves a site.

PR 2c, backlog 7589 (debts 4601 and 4436):

- FR-11: the charge of each `GBSAOBCForce` entry is read. Loading raises and names the types when it differs, as a parsed number, from the resolved `NonbondedForce` charge of that type or from the charge of a template atom of that type. A file with neither has nothing to compare and loads as today; the four shipped files are such files.
- FR-12: GBSA entries match by type only. When any atom has no entry, `radii` and `scales` are None, in the Rust result and in `load_force_field`, and the atoms are listed in `missing_gbsa_atoms`; water counts. The list travels the same way as `missing_nonbonded_atoms`. Strict mode and the OpenMM export refuse on that list only when the file has GBSA entries and some atoms have none. A file with no GBSA entries gives None and an empty list, and nothing refuses. `get_gbsa_params` raises when there are no values. Before the PR, every reader of radii and scales in proxide, aminx and prolix is listed in it.

Acceptance. OpenMM is an optional dependency, so each check below must be shown as passed, not skipped, in the CI run or the recorded run of its PR. Paths are under `openmm_bundled/` unless they say root.

- AC-1: with `amber14/protein.ff14SB.xml` and `amber14/protein.ff15ipq.xml`, on committed, well-formed structures with all hydrogens that together contain all 20 amino acids, HID, HIE, HIP, a disulfide and both chain ends: the sets of bonds and of angles by atom name equal OpenMM's in both directions (`constraints=None`, `rigidWater=False`), none is missing a parameter, and each parameter agrees within 1e-5 relative.
- AC-1a, for PR 2a2: the comparison of AC-1 also holds on lysozyme 1LYZ with hydrogens, whose geometry is strained. PR 2a does not have to pass it.
- AC-1b, for PR 2a2: a chain gap stays open and is reported; two atoms of different residues in close contact get no bond; strict mode raises on a missing bond or angle parameter; AC-2 still passes unchanged.
- AC-2: before PR 2a changes any code, it commits a baseline. The baseline is recorded with the code of the 0.3.2 tag, or of `2dabad4` if the PR starts earlier, and the commit is named in the file: bonds, angles, torsions, charges, sigma, epsilon and 1-4 rows for named structures with the root `protein.ff14SB.xml` and `protein.ff19SB.xml`. After each PR of the track they are equal bit for bit.
- AC-3: type-then-class, class-then-type, and a class entry whose name is also a type give OpenMM's sigma and epsilon through both `parse_structure` and `load_force_field`.
- AC-4: a checked-in table lists every shipped file with a water template and its expected result: refused at load, parameterized, or unparameterized. For each three-site file that loads, one water gives the charge, sigma and epsilon that OpenMM gives; WAT is tested as well as HOH. For each larger one, a three-atom water is listed as unparameterized and strict mode raises, and a complete water with every site gives OpenMM's charge, sigma and epsilon on each site. A file that changes column fails the test; the refused files are those refused at `2dabad4`. A protein with water and the root `protein.ff14SB.xml` is unchanged.
  - Refinement during implementation (2026-12-30): a scan of all shipped files finds 51 with a water template, not 35: 13 three-site files and 12 larger ones load, and 26 are refused. No PDB, mmCIF or PQR file can hold a massless site, so complete four- and five-site waters are compared with OpenMM in Rust, on structures built in memory (debt 4707). A site counts as massless only when its element is absent or `EP`. A water template with a site that proxide cannot identify raises when the structure has water, and so does a residue named like water that is not one. FR-8's error for an extra site with mass applies only to a site without an element: united-atom residues in `amber/protein.ff03ua.xml` have one O, two H and ordinary heavy atoms, and are not waters.
- AC-5: each error in FR-6, FR-9, FR-11 and FR-12 has a test that checks the names in its message: the atom or type, the file, and for FR-9 the option or the two templates. A file with GBSA entries for all atoms but one gives None and lists that atom.

## Track 3: residue file order (backlog 7590, aminx debt 4602)

- FR-13: `Protein` gets `residue_file_rank`, one integer per returned residue: its rank, from 0, among all residues of the first selected model in the order of their first atoms in the file. Water, ligands and ions count. The rank is fixed when the file is read and is never renumbered, so after a selection it has gaps. The order in which residues are returned does not change.
- FR-14: these keep each residue's rank: `filter_by_output_spec`, `rebuild_topology`, chain selection in `backend.py`, crop, pad (with -1, in slots the existing mask already marks as padding; -1 never stands for an unknown rank) and model stacking. Joining residues from different sources sets it to None. It is None for a source without a file order. The parse cache stores it, and a cache entry written before this change is not reused.

Acceptance:

- AC-6: residues written as 111, 112B, 112A, 112, 113 are returned sorted as today with ranks 0, 3, 2, 1, 4, for PDB and mmCIF. Four more cases with expected ranks written by hand: a water before the first residue; chain B written before chain A, then A selected; `remove_solvent=True`; a file that already has hydrogens, with a force field. The first case parsed twice with the cache on gives the same ranks. Each step in FR-14 has a test. The cases run with Atom37 and with Full output.

## Track 4: hydrogen placer (backlog 7579, then 7464)

The spec is `.praxia/docs/specs/261227_hydrogen-placer.md`. It failed two reviews.

- FR-15: the spec is revised and reviewed until a review finds it ready, at most three new rounds. Its open questions are settled first by probes: its A3 (does direct geometry cover every case, so that the fragment library can go), its A4 (one placer behind two structure types), and OpenMM's own spread over ten seeds.
- FR-16: the owner approves the reviewed spec, the limits in its AC-2 and the fate of the fragment library before any code is written.
- FR-17: the placer is then built to that spec, and `add_hydrogens=True` works again. The acceptance checks are the spec's. The default stays False.

If the spec is not ready after three rounds, the track stops and goes back to the owner. The other tracks do not wait for it.

## Track 5: development build and agent rules (backlog 7591, and 7580 to 7585; two PRs)

- FR-18 (4626): the dev group pins `openmmforcefields==0.15.1`, with a comment that says it is the only version and is yanked. `uv lock --check` and `uv sync --locked --dry-run` pass on 3.11 and 3.12, and `maturin develop --uv` works in a new environment.
- FR-19: the six approved rules reach agents through `AGENTS.md`. The `praxia:triaging-harness-files` skill decides what stands in the file and what stands in a reference document behind a one-line pointer.

## Assumptions

- A1 (verified, read): type-keyed bonds and angles fail because of the class-only lookup.
- A2 (unverified): with FR-6, all bonds and angles of AC-1 match. Probe first; terminal templates or missing atoms could leave others.
- A3 (verified for loading, read): one parse takes one force-field file, so a protein with water uses either the file's water or `water_model`, never two files.
- A4 (unverified): no caller depends on `water_model` reading `"TIP3P"` when it was not set. Search aminx and prolix.
- A5 (verified, scanned): FR-11 refuses no shipped file. The four files with a `GBSAOBCForce` hold nothing to compare with.
- A6 (unverified): `maturin develop` fails only because of the yanked package.
- A7 (verified, read): the publish workflow already runs the smoke test on wheels and sdist, so FR-3 repeats it before the tag.

## Order

1. Track 1. FR-1 and track 5 may merge before the release commit. Nothing that changes parsed or parameterized values merges between that commit and the tag.
2. Tracks 2 and 3 can be developed during track 1 and merge after the tag. The PRs of track 2 are sequential, because they share `md_params.rs` and `xml_parser.rs`.
3. FR-15 starts after the release. FR-17 starts after FR-16 and after PR 2c, because it uses the templates and `py_parsers.rs`.
4. Before each merge, main is merged into the open branch and the combined tree is tested.

Haiku implements, Sonnet reviews, Opus audits PR 2a and FR-17. Every merge is the owner's decision.

## Revision log

- 2026-12-30: first draft.
- 2026-12-30: adversarial review by a Sonnet spec-challenger (dispatch `dsp_ecd76ea63b59bfaf`), not ready: five blocking and nine smaller objections, all accepted. FR-6 to FR-14 and AC-0 to AC-6 are rewritten. The value comparison in FR-9 is replaced by a plain refusal.
- 2026-12-30: second review round (same dispatch), ready with changes. Two blocking and six smaller points, all taken: massive extra water sites, complete four- and five-site waters, files without GBSA entries, padding, the baseline commit, output formats. These changes were not reviewed a third time.
- 2026-12-30: approved by the owner. Sprint 247 starts with the pre-release work; sprint 244 is closed.
