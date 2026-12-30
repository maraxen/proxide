//! Golden digests of the parameters proxide reads from the force fields it ships
//! with a default. A change to the XML parser must leave these digests unchanged,
//! so that a loader change cannot alter physics without a test failing.
//!
//! Each parameter collection is hashed from the `Debug` text of its entries, in
//! file order. `f32` prints its shortest round-trip form, so equal text means equal
//! bits, except that `-0.0` and `0.0` differ and NaN prints as `NaN`.
//! Bonds and angles are hashed without their `kind` fields (type or class), which were
//! added after the digests were recorded: the digests stay valid for names and values.
//! Regenerate the digests only with a physics citation and its own commit.

use std::path::Path;

use proxide_core::forcefield::{
    parse_forcefield_xml, ForceField, HarmonicAngleParam, HarmonicBondParam,
};

fn fnv1a(text: &str) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in text.as_bytes() {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

/// The names and values of a bond entry, printed as `HarmonicBondParam` was before it had kinds.
fn bond_text(b: &HarmonicBondParam) -> String {
    format!(
        "HarmonicBondParam {{ class1: {:?}, class2: {:?}, k: {:?}, length: {:?} }}\n",
        b.class1, b.class2, b.k, b.length
    )
}

/// The names and values of an angle entry, printed as `HarmonicAngleParam` was before it had kinds.
fn angle_text(a: &HarmonicAngleParam) -> String {
    format!(
        "HarmonicAngleParam {{ class1: {:?}, class2: {:?}, class3: {:?}, k: {:?}, angle: {:?} }}\n",
        a.class1, a.class2, a.class3, a.k, a.angle
    )
}

/// (collection name, entry count, digest) for every parameter collection
fn digest(ff: &ForceField) -> Vec<Digest> {
    fn one<T: std::fmt::Debug>(items: &[T]) -> (usize, u64) {
        let mut text = String::new();
        for item in items {
            text.push_str(&format!("{item:?}\n"));
        }
        (items.len(), fnv1a(&text))
    }
    let collections: Vec<(&'static str, (usize, u64))> = vec![
        ("atom_types", one(&ff.atom_types)),
        ("residue_templates", one(&ff.residue_templates)),
        (
            "harmonic_bonds",
            (
                ff.harmonic_bonds.len(),
                fnv1a(&ff.harmonic_bonds.iter().map(bond_text).collect::<String>()),
            ),
        ),
        (
            "harmonic_angles",
            (
                ff.harmonic_angles.len(),
                fnv1a(
                    &ff.harmonic_angles
                        .iter()
                        .map(angle_text)
                        .collect::<String>(),
                ),
            ),
        ),
        ("proper_torsions", one(&ff.proper_torsions)),
        ("improper_torsions", one(&ff.improper_torsions)),
        ("nonbonded_params", one(&ff.nonbonded_params)),
        ("gbsa_obc_params", one(&ff.gbsa_obc_params)),
        ("exceptions", one(&ff.exceptions)),
        (
            "scales",
            (
                2,
                fnv1a(&format!("{:?} {:?}", ff.lj14scale, ff.coulomb14scale)),
            ),
        ),
        ("cmap_data", one(&ff.cmap_data.iter().collect::<Vec<_>>())),
    ];
    collections
        .into_iter()
        .map(|(name, (n, h))| (name, n, h))
        .collect()
}

/// (collection, entry count, digest)
type Digest = (&'static str, usize, u64);

const GOLDEN: &[(&str, &[Digest])] = &[
    (
        "protein.ff14SB.xml",
        &[
            ("atom_types", 34, 1808861566705149591),
            ("residue_templates", 78, 1155869353708414015),
            ("harmonic_bonds", 96, 5463512533010711492),
            ("harmonic_angles", 276, 8686664152088945773),
            ("proper_torsions", 209, 1621673187540310502),
            ("improper_torsions", 36, 3442165615604787997),
            ("nonbonded_params", 34, 7779253033455666087),
            ("gbsa_obc_params", 0, 14695981039346656037),
            ("exceptions", 0, 14695981039346656037),
            ("scales", 2, 12764456496122946958),
            ("cmap_data", 0, 14695981039346656037),
        ],
    ),
    (
        "protein.ff19SB.xml",
        &[
            ("atom_types", 120, 14945022546782502403),
            ("residue_templates", 78, 2423054495310955479),
            ("harmonic_bonds", 102, 15856042982447119187),
            ("harmonic_angles", 329, 965835518570342454),
            ("proper_torsions", 295, 13694865503518409931),
            ("improper_torsions", 39, 10918152674014967990),
            ("nonbonded_params", 36, 6206715518366092109),
            ("gbsa_obc_params", 0, 14695981039346656037),
            ("exceptions", 0, 14695981039346656037),
            ("scales", 2, 12764456496122946958),
            ("cmap_data", 1, 5191341964562589796),
        ],
    ),
    (
        "water/tip3p_standard.xml",
        &[
            ("atom_types", 59, 8127622552778170648),
            ("residue_templates", 58, 9860902051363799229),
            ("harmonic_bonds", 1, 11937646603609584652),
            ("harmonic_angles", 1, 7476042419584804441),
            ("proper_torsions", 0, 14695981039346656037),
            ("improper_torsions", 0, 14695981039346656037),
            ("nonbonded_params", 59, 341798593143665468),
            ("gbsa_obc_params", 0, 14695981039346656037),
            ("exceptions", 0, 14695981039346656037),
            ("scales", 2, 12764456496122946958),
            ("cmap_data", 0, 14695981039346656037),
        ],
    ),
    (
        "water/tip4pew_standard.xml",
        &[
            ("atom_types", 60, 15850470799832353916),
            ("residue_templates", 58, 8970028506231218245),
            ("harmonic_bonds", 1, 11709764681570434866),
            ("harmonic_angles", 1, 8027429589833939868),
            ("proper_torsions", 0, 14695981039346656037),
            ("improper_torsions", 0, 14695981039346656037),
            ("nonbonded_params", 60, 2835996079019707934),
            ("gbsa_obc_params", 0, 14695981039346656037),
            ("exceptions", 0, 14695981039346656037),
            ("scales", 2, 12764456496122946958),
            ("cmap_data", 0, 14695981039346656037),
        ],
    ),
    (
        "openmm_bundled/tip5p.xml",
        &[
            ("atom_types", 3, 17831233158930775268),
            ("residue_templates", 1, 14438243980540394919),
            ("harmonic_bonds", 1, 13350424378700504326),
            ("harmonic_angles", 1, 8420435223207227431),
            ("proper_torsions", 0, 14695981039346656037),
            ("improper_torsions", 0, 14695981039346656037),
            ("nonbonded_params", 3, 8788386206970787459),
            ("gbsa_obc_params", 0, 14695981039346656037),
            ("exceptions", 0, 14695981039346656037),
            ("scales", 2, 15069512334535094537),
            ("cmap_data", 0, 14695981039346656037),
        ],
    ),
];

fn assets() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../src/proxide/assets")
}

#[test]
fn shipped_default_parameters_are_unchanged() {
    let mut mismatches = Vec::new();
    let mut actual = Vec::new();
    for rel in [
        "protein.ff14SB.xml",
        "protein.ff19SB.xml",
        "water/tip3p_standard.xml",
        "water/tip4pew_standard.xml",
        "openmm_bundled/tip5p.xml",
    ] {
        let path = assets().join(rel);
        let ff = parse_forcefield_xml(path.to_str().expect("UTF-8 path"))
            .unwrap_or_else(|e| panic!("{rel} must load: {e}"));
        let got = digest(&ff);
        println!("GOLDEN {rel} {got:?}");
        actual.push((rel, got.clone()));
        if let Some((_, expected)) = GOLDEN.iter().find(|(r, _)| *r == rel) {
            if *expected != got.as_slice() {
                mismatches.push(format!("{rel}: expected {expected:?}, got {got:?}"));
            }
        } else {
            mismatches.push(format!("{rel}: no golden entry yet"));
        }
    }
    assert!(mismatches.is_empty(), "{}", mismatches.join("\n"));
}
