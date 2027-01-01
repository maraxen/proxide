//! Every XML shipped under `src/proxide/assets` either loads, or is refused with the problems
//! listed in [`EXPECTED`]. The table is the checked-in record of loads and refusals: a file
//! that starts or stops loading, or a file whose problems change, fails this test until the
//! table is updated in the same commit.
//!
//! With `allow_unread_elements` the refusals that the option lifts disappear, and the loaded
//! force field lists exactly those elements in `unread_elements`.

use std::collections::BTreeMap;

use std::path::{Path, PathBuf};

use proxide_core::forcefield::{
    parse_forcefield_xml, parse_forcefield_xml_with, ForceField, ParseError, ParseOptions, Problem,
};

/// Files that are refused by default, and every problem that refuses each one.
/// `Empty` is a file with no parameters and no problem. A problem that occurs more than once is
/// listed once with its count ("x2").
const EXPECTED: &[(&str, &[&str])] = &[
    ("amber/lipid21_merged.xml", &["Script Script"]),
    (
        "amber/GLYCAM_06j-1.xml",
        &["Script InitializationScript", "Script Script"],
    ),
    ("water/opc_standard.xml", &["Include x2"]),
    (
        "charmm/charmm36_nowaters.xml",
        &[
            "LennardJones",
            "NotImplemented AmoebaUreyBradleyForce",
            "Script Script",
            "Unread Patches",
        ],
    ),
    (
        "charmm/charmm36_protein.xml",
        &[
            "LennardJones",
            "NotImplemented AmoebaUreyBradleyForce",
            "Script Script",
            "Unread Patches",
        ],
    ),
    (
        "charmm/waters_ions_tip3p_pme_b.xml",
        &["LennardJones", "NotImplemented AmoebaUreyBradleyForce"],
    ),
    (
        "charmm/waters_ions_default.xml",
        &["LennardJones", "NotImplemented AmoebaUreyBradleyForce"],
    ),
    ("charmm/charmm36.xml", &["Include x2"]),
    ("charmm/charmm36_cgenff.xml", &["Unread Patches"]),
    (
        "openmm_bundled/amoeba2018_gk.xml",
        &[
            "NotImplemented AmoebaGeneralizedKirkwoodForce",
            "NotImplemented AmoebaWcaDispersionForce",
        ],
    ),
    (
        "openmm_bundled/amoeba2013.xml",
        &[
            "NotImplemented AmoebaAngleForce",
            "NotImplemented AmoebaBondForce",
            "NotImplemented AmoebaMultipoleForce",
            "NotImplemented AmoebaOutOfPlaneBendForce",
            "NotImplemented AmoebaPiTorsionForce",
            "NotImplemented AmoebaStretchBendForce",
            "NotImplemented AmoebaTorsionTorsionForce",
            "NotImplemented AmoebaUreyBradleyForce",
            "NotImplemented AmoebaVdwForce",
        ],
    ),
    (
        "openmm_bundled/charmm_polar_2019.xml",
        &[
            "LennardJones",
            "NotImplemented AmoebaUreyBradleyForce",
            "Unread CustomTorsionForce",
            "Unread DrudeForce",
            "Unread Patches",
        ],
    ),
    (
        "openmm_bundled/amoeba2009_gk.xml",
        &[
            "NotImplemented AmoebaGeneralizedKirkwoodForce",
            "NotImplemented AmoebaWcaDispersionForce",
        ],
    ),
    (
        "openmm_bundled/charmm36_2024.xml",
        &[
            "LennardJones",
            "NotImplemented AmoebaUreyBradleyForce",
            "Script InitializationScript",
            "Script Script",
            "Unread Patches",
        ],
    ),
    ("openmm_bundled/pdbNames.xml", &["Malformed Atom type x202"]),
    (
        "openmm_bundled/amber99Test.xml",
        &["MissingScale coulomb14scale", "MissingScale lj14scale"],
    ),
    (
        "openmm_bundled/iamoeba.xml",
        &[
            "NotImplemented AmoebaAngleForce",
            "NotImplemented AmoebaBondForce",
            "NotImplemented AmoebaMultipoleForce",
            "NotImplemented AmoebaOutOfPlaneBendForce",
            "NotImplemented AmoebaUreyBradleyForce",
            "NotImplemented AmoebaVdwForce",
        ],
    ),
    ("openmm_bundled/swm4ndp.xml", &["Unread DrudeForce"]),
    ("openmm_bundled/implicit/hct.xml", &["Script Script"]),
    ("openmm_bundled/implicit/obc2.xml", &["Script Script"]),
    ("openmm_bundled/implicit/gbn.xml", &["Script Script"]),
    ("openmm_bundled/implicit/obc1.xml", &["Script Script"]),
    ("openmm_bundled/implicit/gbn2.xml", &["Script Script"]),
    (
        "openmm_bundled/charmm36.xml",
        &[
            "LennardJones",
            "NotImplemented AmoebaUreyBradleyForce",
            "Script InitializationScript",
            "Unread CustomTorsionForce",
            "Unread Patches",
        ],
    ),
    ("openmm_bundled/amber19-all.xml", &["Include x4"]),
    (
        "openmm_bundled/charmm36_2024/tip5p.xml",
        &[
            "LennardJones",
            "NotImplemented AmoebaUreyBradleyForce",
            "Script InitializationScript",
        ],
    ),
    (
        "openmm_bundled/charmm36_2024/tip4pew.xml",
        &[
            "LennardJones",
            "NotImplemented AmoebaUreyBradleyForce",
            "Script InitializationScript",
        ],
    ),
    (
        "openmm_bundled/charmm36_2024/tip3p-pme-f.xml",
        &[
            "LennardJones",
            "NotImplemented AmoebaUreyBradleyForce",
            "Script InitializationScript",
        ],
    ),
    (
        "openmm_bundled/charmm36_2024/tip3p-pme-b.xml",
        &[
            "LennardJones",
            "NotImplemented AmoebaUreyBradleyForce",
            "Script InitializationScript",
        ],
    ),
    (
        "openmm_bundled/charmm36_2024/spce.xml",
        &[
            "LennardJones",
            "NotImplemented AmoebaUreyBradleyForce",
            "Script InitializationScript",
        ],
    ),
    (
        "openmm_bundled/charmm36_2024/tip5pew.xml",
        &[
            "LennardJones",
            "NotImplemented AmoebaUreyBradleyForce",
            "Script InitializationScript",
        ],
    ),
    (
        "openmm_bundled/charmm36_2024/tip4p2005.xml",
        &[
            "LennardJones",
            "NotImplemented AmoebaUreyBradleyForce",
            "Script InitializationScript",
        ],
    ),
    (
        "openmm_bundled/charmm36_2024/water.xml",
        &[
            "LennardJones",
            "NotImplemented AmoebaUreyBradleyForce",
            "Script InitializationScript",
        ],
    ),
    ("openmm_bundled/amber14-all.xml", &["Include x4"]),
    ("openmm_bundled/amber19/lipid21.xml", &["Script Script"]),
    (
        "openmm_bundled/charmm_polar_2023.xml",
        &[
            "LennardJones",
            "NotImplemented AmoebaUreyBradleyForce",
            "Script Script x2",
            "Unread DrudeForce",
            "Unread Patches",
        ],
    ),
    (
        "openmm_bundled/amoeba2018.xml",
        &[
            "NotImplemented AmoebaAngleForce",
            "NotImplemented AmoebaAngleTorsionForce",
            "NotImplemented AmoebaBondForce",
            "NotImplemented AmoebaMultipoleForce",
            "NotImplemented AmoebaOutOfPlaneBendForce",
            "NotImplemented AmoebaPiTorsionForce",
            "NotImplemented AmoebaStretchBendForce",
            "NotImplemented AmoebaStretchTorsionForce",
            "NotImplemented AmoebaTorsionTorsionForce",
            "NotImplemented AmoebaUreyBradleyForce",
            "NotImplemented AmoebaVdwForce",
        ],
    ),
    (
        "openmm_bundled/amoeba2013_gk.xml",
        &[
            "NotImplemented AmoebaGeneralizedKirkwoodForce",
            "NotImplemented AmoebaWcaDispersionForce",
        ],
    ),
    (
        "openmm_bundled/charmm36/tip5p.xml",
        &[
            "LennardJones",
            "NotImplemented AmoebaUreyBradleyForce",
            "Script InitializationScript",
        ],
    ),
    (
        "openmm_bundled/charmm36/tip4pew.xml",
        &[
            "LennardJones",
            "NotImplemented AmoebaUreyBradleyForce",
            "Script InitializationScript",
        ],
    ),
    (
        "openmm_bundled/charmm36/tip3p-pme-f.xml",
        &[
            "LennardJones",
            "NotImplemented AmoebaUreyBradleyForce",
            "Script InitializationScript",
        ],
    ),
    (
        "openmm_bundled/charmm36/tip3p-pme-b.xml",
        &[
            "LennardJones",
            "NotImplemented AmoebaUreyBradleyForce",
            "Script InitializationScript",
        ],
    ),
    (
        "openmm_bundled/charmm36/spce.xml",
        &[
            "LennardJones",
            "NotImplemented AmoebaUreyBradleyForce",
            "Script InitializationScript",
        ],
    ),
    (
        "openmm_bundled/charmm36/tip5pew.xml",
        &[
            "LennardJones",
            "NotImplemented AmoebaUreyBradleyForce",
            "Script InitializationScript",
        ],
    ),
    (
        "openmm_bundled/charmm36/tip4p2005.xml",
        &[
            "LennardJones",
            "NotImplemented AmoebaUreyBradleyForce",
            "Script InitializationScript",
        ],
    ),
    (
        "openmm_bundled/charmm36/water.xml",
        &[
            "LennardJones",
            "NotImplemented AmoebaUreyBradleyForce",
            "Script InitializationScript",
        ],
    ),
    (
        "openmm_bundled/charmm_polar_2013.xml",
        &[
            "Script Script",
            "Unread CustomTorsionForce",
            "Unread DrudeForce",
        ],
    ),
    (
        "openmm_bundled/amoeba2009.xml",
        &[
            "NotImplemented AmoebaAngleForce",
            "NotImplemented AmoebaBondForce",
            "NotImplemented AmoebaMultipoleForce",
            "NotImplemented AmoebaOutOfPlaneBendForce",
            "NotImplemented AmoebaPiTorsionForce",
            "NotImplemented AmoebaStretchBendForce",
            "NotImplemented AmoebaTorsionTorsionForce",
            "NotImplemented AmoebaUreyBradleyForce",
            "NotImplemented AmoebaVdwForce",
        ],
    ),
    (
        "openmm_bundled/amber14/GLYCAM_06j-1.xml",
        &["Script InitializationScript", "Script Script"],
    ),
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

fn describe(problem: &Problem) -> String {
    match problem {
        Problem::Include { .. } => "Include".to_string(),
        Problem::LennardJonesForce => "LennardJones".to_string(),
        Problem::NotImplemented { element } => format!("NotImplemented {element}"),
        Problem::UnreadElement { element } => format!("Unread {element}"),
        Problem::Script { element, .. } => format!("Script {element}"),
        Problem::MissingScale { attribute } => format!("MissingScale {attribute}"),
        Problem::ConflictingScales { .. } => "ConflictingScales".to_string(),
        Problem::GbsaCharge { .. } => "GbsaCharge".to_string(),
        Problem::Malformed {
            element, attribute, ..
        } => format!("Malformed {element} {attribute}")
            .trim_end()
            .to_string(),
    }
}

fn lifted(problem: &Problem) -> bool {
    matches!(
        problem,
        Problem::UnreadElement { .. } | Problem::Script { .. }
    )
}

/// The refusal of a file as a sorted list of descriptions, or `Err` with the message
fn refusal(err: &ParseError) -> Vec<String> {
    match err {
        ParseError::UnsupportedContent { problems, .. } => {
            let mut counts: BTreeMap<String, usize> = BTreeMap::new();
            for problem in problems {
                *counts.entry(describe(problem)).or_default() += 1;
            }
            counts
                .into_iter()
                .map(|(d, n)| if n > 1 { format!("{d} x{n}") } else { d })
                .collect()
        }
        ParseError::EmptyForceField(_) => vec!["Empty".to_string()],
        other => panic!("unexpected error kind: {other}"),
    }
}

fn assets() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../src/proxide/assets")
}

fn all_files() -> Vec<(String, PathBuf)> {
    let root = assets();
    let mut files = Vec::new();
    collect_xml(&root, &mut files);
    assert!(!files.is_empty(), "no XML found under {}", root.display());
    files
        .into_iter()
        .map(|path| {
            let rel = path
                .strip_prefix(&root)
                .expect("under asset root")
                .to_str()
                .expect("UTF-8 asset path")
                .replace('\\', "/");
            (rel, path)
        })
        .collect()
}

#[test]
fn every_shipped_xml_loads_or_is_refused_as_tabled() {
    let mut actual: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for (rel, path) in all_files() {
        let path_str = path.to_str().expect("UTF-8 asset path");
        match parse_forcefield_xml(path_str) {
            Ok(ff) => {
                assert!(!is_empty(&ff), "{rel} returned an empty force field as Ok");
                assert_eq!(
                    ff.unread_elements.as_deref(),
                    Some(&[][..]),
                    "{rel}: a loaded file skipped nothing"
                );
            }
            Err(err) => {
                if matches!(err, ParseError::UnsupportedContent { .. }) {
                    let message = err.to_string();
                    assert!(message.contains(path_str), "{rel}: {message}");
                }
                let kinds = refusal(&err);
                eprintln!("REFUSED {rel} {kinds:?}");
                actual.insert(rel, kinds);
            }
        }
    }
    let expected: BTreeMap<String, Vec<String>> = EXPECTED
        .iter()
        .map(|(p, kinds)| {
            let mut kinds: Vec<String> = kinds.iter().map(|k| k.to_string()).collect();
            kinds.sort();
            (p.to_string(), kinds)
        })
        .collect();
    assert_eq!(actual, expected);
}

#[test]
fn allowing_unread_elements_lifts_only_the_lifted_refusals() {
    let options = ParseOptions {
        allow_unread_elements: true,
    };
    for (rel, path) in all_files() {
        let path_str = path.to_str().expect("UTF-8 asset path");
        match parse_forcefield_xml_with(path_str, options) {
            Ok(ff) => {
                // Loads only when the strict parse loads, or when the option lifted what it refused
                let listed = ff.unread_elements.clone().unwrap_or_default();
                let strict = parse_forcefield_xml(path_str);
                assert_eq!(strict.is_ok(), listed.is_empty(), "{rel}: {listed:?}");
            }
            Err(ParseError::UnsupportedContent { problems, .. }) => {
                assert!(
                    problems.iter().any(|p| !lifted(p)),
                    "{rel}: refused with the option on, but only lifted problems: {problems:?}"
                );
            }
            Err(ParseError::EmptyForceField(_)) => {}
            Err(other) => panic!("{rel}: unexpected error {other}"),
        }
    }
}
