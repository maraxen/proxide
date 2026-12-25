//! Every XML shipped under `src/proxide/assets` must load as a non-empty force
//! field or fail with a known error. The failing set is pinned exactly, so a file
//! that starts (or stops) failing has to be acknowledged here.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use proxide_core::forcefield::{parse_forcefield_xml, ForceField, ParseError};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Include,
    Empty,
    NotImplemented,
    MissingAttribute,
    LennardJones,
}

const EXPECTED_ERRORS: &[(&str, Kind)] = &[
    ("charmm/charmm36.xml", Kind::Include),
    ("openmm_bundled/amber14-all.xml", Kind::Include),
    ("openmm_bundled/amber19-all.xml", Kind::Include),
    ("openmm_bundled/amoeba2009.xml", Kind::NotImplemented),
    ("openmm_bundled/amoeba2009_gk.xml", Kind::Empty),
    ("openmm_bundled/amoeba2013.xml", Kind::NotImplemented),
    ("openmm_bundled/amoeba2013_gk.xml", Kind::Empty),
    ("openmm_bundled/amoeba2018.xml", Kind::NotImplemented),
    ("openmm_bundled/amoeba2018_gk.xml", Kind::Empty),
    ("openmm_bundled/iamoeba.xml", Kind::NotImplemented),
    ("openmm_bundled/implicit/gbn.xml", Kind::Empty),
    ("openmm_bundled/implicit/gbn2.xml", Kind::Empty),
    ("openmm_bundled/implicit/hct.xml", Kind::Empty),
    ("openmm_bundled/implicit/obc1.xml", Kind::Empty),
    ("openmm_bundled/implicit/obc2.xml", Kind::Empty),
    ("openmm_bundled/pdbNames.xml", Kind::MissingAttribute),
    ("water/opc_standard.xml", Kind::Include),
    ("charmm/charmm36_nowaters.xml", Kind::LennardJones),
    ("charmm/charmm36_protein.xml", Kind::LennardJones),
    ("charmm/waters_ions_default.xml", Kind::LennardJones),
    ("charmm/waters_ions_tip3p_pme_b.xml", Kind::LennardJones),
    ("openmm_bundled/charmm36.xml", Kind::LennardJones),
    ("openmm_bundled/charmm36/spce.xml", Kind::LennardJones),
    (
        "openmm_bundled/charmm36/tip3p-pme-b.xml",
        Kind::LennardJones,
    ),
    (
        "openmm_bundled/charmm36/tip3p-pme-f.xml",
        Kind::LennardJones,
    ),
    ("openmm_bundled/charmm36/tip4p2005.xml", Kind::LennardJones),
    ("openmm_bundled/charmm36/tip4pew.xml", Kind::LennardJones),
    ("openmm_bundled/charmm36/tip5p.xml", Kind::LennardJones),
    ("openmm_bundled/charmm36/tip5pew.xml", Kind::LennardJones),
    ("openmm_bundled/charmm36/water.xml", Kind::LennardJones),
    ("openmm_bundled/charmm36_2024.xml", Kind::LennardJones),
    ("openmm_bundled/charmm36_2024/spce.xml", Kind::LennardJones),
    (
        "openmm_bundled/charmm36_2024/tip3p-pme-b.xml",
        Kind::LennardJones,
    ),
    (
        "openmm_bundled/charmm36_2024/tip3p-pme-f.xml",
        Kind::LennardJones,
    ),
    (
        "openmm_bundled/charmm36_2024/tip4p2005.xml",
        Kind::LennardJones,
    ),
    (
        "openmm_bundled/charmm36_2024/tip4pew.xml",
        Kind::LennardJones,
    ),
    ("openmm_bundled/charmm36_2024/tip5p.xml", Kind::LennardJones),
    (
        "openmm_bundled/charmm36_2024/tip5pew.xml",
        Kind::LennardJones,
    ),
    ("openmm_bundled/charmm36_2024/water.xml", Kind::LennardJones),
    ("openmm_bundled/charmm_polar_2019.xml", Kind::LennardJones),
    ("openmm_bundled/charmm_polar_2023.xml", Kind::LennardJones),
];

fn collect_xml(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(dir).expect("readable asset directory") {
        let path = entry.expect("readable directory entry").path();
        if path.is_dir() {
            collect_xml(&path, out);
        } else if path.extension().is_some_and(|x| x == "xml") {
            out.push(path);
        }
    }
}

fn is_empty(ff: &ForceField) -> bool {
    ff.atom_types.is_empty()
        && ff.residue_templates.is_empty()
        && ff.harmonic_bonds.is_empty()
        && ff.harmonic_angles.is_empty()
        && ff.proper_torsions.is_empty()
        && ff.improper_torsions.is_empty()
        && ff.nonbonded_params.is_empty()
        && ff.gbsa_obc_params.is_empty()
        && ff.exceptions.is_empty()
        && ff.cmap_data.is_none()
}

#[test]
fn every_shipped_xml_loads_non_empty_or_errors() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../src/proxide/assets");
    let mut files = Vec::new();
    collect_xml(&root, &mut files);
    assert!(!files.is_empty(), "no XML found under {}", root.display());

    let mut errors = BTreeMap::new();
    for path in &files {
        let rel = path
            .strip_prefix(&root)
            .expect("under asset root")
            .to_str()
            .expect("UTF-8 asset path")
            .replace('\\', "/");
        match parse_forcefield_xml(path.to_str().expect("UTF-8 asset path")) {
            Ok(ff) => assert!(!is_empty(&ff), "{rel} returned an empty force field as Ok"),
            Err(err) => {
                let kind = match &err {
                    ParseError::UnsupportedInclude { targets, .. } => {
                        let text = std::fs::read_to_string(path).expect("readable XML");
                        let declared = text.matches("<Include ").count();
                        assert_eq!(targets.len(), declared, "{rel}: {targets:?}");
                        let message = err.to_string();
                        for target in targets {
                            assert!(message.contains(target.as_str()), "{rel}: {message}");
                        }
                        Kind::Include
                    }
                    ParseError::EmptyForceField(_) => Kind::Empty,
                    ParseError::NotImplemented(_) => Kind::NotImplemented,
                    ParseError::MissingAttribute(_) => Kind::MissingAttribute,
                    ParseError::UnsupportedLennardJonesForce { .. } => Kind::LennardJones,
                    other => panic!("{rel}: unexpected error {other}"),
                };
                errors.insert(rel, kind);
            }
        }
    }

    let expected: BTreeMap<String, Kind> = EXPECTED_ERRORS
        .iter()
        .map(|(p, k)| (p.to_string(), *k))
        .collect();
    assert_eq!(errors, expected);
}
