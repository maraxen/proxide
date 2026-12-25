# Force Field Assets

This directory contains force field XML files from:
- [openmmforcefields](https://github.com/openmm/openmmforcefields)
- [OpenMM](https://github.com/openmm/openmm) bundled data

## Directory Structure

```
assets/
├── amber/          # Amber protein, lipid, nucleic acid force fields (from openmmforcefields)
├── charmm/         # CHARMM force fields (from openmmforcefields)
├── gaff/           # GAFF small molecule force fields
│   ├── ffxml/      # OpenMM-format XML files (from openmmforcefields)
│   └── dat/        # GAFF .dat parameter files (from openmmforcefields) --
│                   # EXCEPT ATOMTYPE_GFF2.DEF, which is NOT from
│                   # openmmforcefields (it never shipped that file -- see
│                   # scripts/sync_forcefields.py's FILE_MAPPINGS, which only
│                   # globs *.dat/*.xml). ATOMTYPE_GFF2.DEF is antechamber's
│                   # own GAFF2 atom-typing rule grammar, sourced directly
│                   # from GPL-licensed Amber-MD/AmberClassic and, unlike
│                   # every other file here, deliberately NOT committed to
│                   # this repo -- see scripts/fetch_amber_assets.py.
├── implicit/       # Implicit solvent (GBSA-OBC) parameters
├── openmm_bundled/ # Force fields bundled with OpenMM itself
│   ├── amber14/    # Amber ff14SB with water models
│   ├── amber19/    # Amber ff19SB with water models
│   └── charmm36/   # CHARMM36 with water models
└── water/          # Water models and ion parameters
```

## Supported Force Fields

### Amber Protein Force Fields (openmmforcefields)
- `ff14SB.xml` - Amber ff14SB (recommended for proteins)
- `protein.ff19SB.xml` - Amber ff19SB (latest)
- `ff99SBildn.xml` - Amber ff99SB-ILDN

### Amber Protein Force Fields (OpenMM bundled)
- `amber14/` - ff14SB with tip3p, tip3pfb, tip4pew, tip4pfb
- `amber19/` - ff19SB with opc, opc3

### GAFF (Small Molecules)
- `gaff-2.11.xml` - GAFF 2.11 (recommended)
- `gaff-2.2.20.xml` - GAFF 2.2.20 (latest)
- `gaff-1.81.xml` - GAFF 1.81 (legacy)

### Water Models
- `tip3p_standard.xml` - TIP3P
- `opc_standard.xml` - OPC (includes other files; raises, see below)
- `tip4pew_standard.xml` - TIP4P-Ew

### Implicit Solvent (GBSA-OBC)
- `amber99_obc.xml` - GBSA-OBC parameters for Amber99
- `amber03_obc.xml` - GBSA-OBC parameters for Amber03
- `amber10_obc.xml` - GBSA-OBC parameters for Amber10
- `amber96_obc.xml` - GBSA-OBC parameters for Amber96

### CHARMM
- `charmm36.xml` - CHARMM36 (includes other files; raises, see below)
- `charmm36_protein.xml` - CHARMM36 proteins only (has a `<LennardJonesForce>` block; raises, see below)

`charmm36.xml`, `opc_standard.xml` and `openmm_bundled/amber*-all.xml` only
`<Include>` other files. proxide does not resolve includes and raises an error
for them. CHARMM files with a `<LennardJonesForce>` block (including
`charmm36_protein.xml`) also raise an error: proxide does not read that block.

## Updating Assets

To update these files from the source repositories:

```bash
uv run python scripts/sync_forcefields.py
```

To force a fresh clone:

```bash
uv run python scripts/sync_forcefields.py --force
```

## License

`FORCEFIELD-LICENCES.tsv` records, for every XML here, the upstream file it is
byte-identical to (repository, path and commit) and the licence it ships under.
The upstream licence texts are in `licences/`, checked in verbatim. XMLs
converted from the MacKerell lab's CHARMM toppar files point at
`licences/CHARMM-TOPPAR-NOTICE.md`: no licence is stated upstream for that
parameter data.

After every sync, regenerate the record and review its diff:

```bash
uv run python scripts/forcefield_provenance.py --history --emit-tsv
```
