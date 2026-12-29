//! The bonded-geometry reader ([`parse_bonded_geometry_only_xml`]) accepts and refuses exactly
//! the shipped XML that it accepted and refused before the strict parser change. proxide-rotlib
//! reads `charmm36_protein.xml` through it, so a file that stops loading here breaks rotlib.
//!
//! [`GEOMETRY_OUTCOMES`] is the record taken from `origin/main` (dd55d03): `true` loads, `false`
//! is refused. A change to any row is a change to what callers can read, and must be made with
//! the table in the same commit.

use std::path::{Path, PathBuf};

use proxide_core::forcefield::parse_bonded_geometry_only_xml;

/// Geometry-reader outcome of every XML under `src/proxide/assets`, as on `origin/main`
const GEOMETRY_OUTCOMES: &[(&str, bool)] = &[
    ("amber/DNA.OL15.xml", true),
    ("amber/DNA.OL21.xml", true),
    ("amber/DNA.bsc1.xml", true),
    ("amber/GLYCAM_06j-1.xml", true),
    ("amber/RNA.OL3.xml", true),
    ("amber/RNA.ROC.xml", true),
    ("amber/ff14SB.xml", true),
    ("amber/ff99.xml", true),
    ("amber/ff99SB.xml", true),
    ("amber/ff99SBildn.xml", true),
    ("amber/lipid17.xml", true),
    ("amber/lipid17_merged.xml", true),
    ("amber/lipid21_merged.xml", true),
    ("amber/phosaa10.xml", true),
    ("amber/protein.fb15.xml", true),
    ("amber/protein.ff03ua.xml", true),
    ("amber/protein.ff15ipq.xml", true),
    ("amber/protein.ff19SB.xml", true),
    ("charmm/charmm36.xml", false),
    ("charmm/charmm36_cgenff.xml", false),
    ("charmm/charmm36_nowaters.xml", true),
    ("charmm/charmm36_protein.xml", true),
    ("charmm/waters_ions_default.xml", true),
    ("charmm/waters_ions_tip3p_pme_b.xml", true),
    ("gaff/ffxml/gaff-1.4.xml", true),
    ("gaff/ffxml/gaff-1.7.xml", true),
    ("gaff/ffxml/gaff-1.8.xml", true),
    ("gaff/ffxml/gaff-1.81.xml", true),
    ("gaff/ffxml/gaff-2.1.xml", true),
    ("gaff/ffxml/gaff-2.11.xml", true),
    ("gaff/ffxml/gaff-2.2.20.xml", true),
    ("gaff/ffxml/gaff.xml", true),
    ("implicit/amber03_obc.xml", false),
    ("implicit/amber10_obc.xml", false),
    ("implicit/amber96_obc.xml", false),
    ("implicit/amber99_obc.xml", false),
    ("openmm_bundled/amber03.xml", true),
    ("openmm_bundled/amber10.xml", true),
    ("openmm_bundled/amber14-all.xml", false),
    ("openmm_bundled/amber14/DNA.OL15.xml", true),
    ("openmm_bundled/amber14/DNA.bsc1.xml", true),
    ("openmm_bundled/amber14/GLYCAM_06j-1.xml", true),
    ("openmm_bundled/amber14/RNA.OL3.xml", true),
    ("openmm_bundled/amber14/lipid17.xml", true),
    ("openmm_bundled/amber14/opc.xml", true),
    ("openmm_bundled/amber14/opc3.xml", true),
    ("openmm_bundled/amber14/protein.ff14SB.xml", true),
    ("openmm_bundled/amber14/protein.ff15ipq.xml", true),
    ("openmm_bundled/amber14/spce.xml", true),
    ("openmm_bundled/amber14/tip3p.xml", true),
    ("openmm_bundled/amber14/tip3pfb.xml", true),
    ("openmm_bundled/amber14/tip4pew.xml", true),
    ("openmm_bundled/amber14/tip4pfb.xml", true),
    ("openmm_bundled/amber19-all.xml", false),
    ("openmm_bundled/amber19/DNA.OL21.xml", true),
    ("openmm_bundled/amber19/lipid21.xml", true),
    ("openmm_bundled/amber19/opc.xml", true),
    ("openmm_bundled/amber19/opc3.xml", true),
    ("openmm_bundled/amber19/protein.ff19SB.xml", true),
    ("openmm_bundled/amber19/spce.xml", true),
    ("openmm_bundled/amber19/tip3p.xml", true),
    ("openmm_bundled/amber19/tip3pfb.xml", true),
    ("openmm_bundled/amber19/tip4pew.xml", true),
    ("openmm_bundled/amber19/tip4pfb.xml", true),
    ("openmm_bundled/amber96.xml", true),
    ("openmm_bundled/amber99Test.xml", true),
    ("openmm_bundled/amber99sb.xml", true),
    ("openmm_bundled/amber99sbildn.xml", true),
    ("openmm_bundled/amber99sbnmr.xml", true),
    ("openmm_bundled/amberfb15.xml", true),
    ("openmm_bundled/amoeba2009.xml", false),
    ("openmm_bundled/amoeba2009_gk.xml", false),
    ("openmm_bundled/amoeba2013.xml", false),
    ("openmm_bundled/amoeba2013_gk.xml", false),
    ("openmm_bundled/amoeba2018.xml", false),
    ("openmm_bundled/amoeba2018_gk.xml", false),
    ("openmm_bundled/charmm36.xml", true),
    ("openmm_bundled/charmm36/spce.xml", true),
    ("openmm_bundled/charmm36/tip3p-pme-b.xml", true),
    ("openmm_bundled/charmm36/tip3p-pme-f.xml", true),
    ("openmm_bundled/charmm36/tip4p2005.xml", true),
    ("openmm_bundled/charmm36/tip4pew.xml", true),
    ("openmm_bundled/charmm36/tip5p.xml", true),
    ("openmm_bundled/charmm36/tip5pew.xml", true),
    ("openmm_bundled/charmm36/water.xml", true),
    ("openmm_bundled/charmm36_2024.xml", true),
    ("openmm_bundled/charmm36_2024/spce.xml", true),
    ("openmm_bundled/charmm36_2024/tip3p-pme-b.xml", true),
    ("openmm_bundled/charmm36_2024/tip3p-pme-f.xml", true),
    ("openmm_bundled/charmm36_2024/tip4p2005.xml", true),
    ("openmm_bundled/charmm36_2024/tip4pew.xml", true),
    ("openmm_bundled/charmm36_2024/tip5p.xml", true),
    ("openmm_bundled/charmm36_2024/tip5pew.xml", true),
    ("openmm_bundled/charmm36_2024/water.xml", true),
    ("openmm_bundled/charmm_polar_2013.xml", true),
    ("openmm_bundled/charmm_polar_2019.xml", true),
    ("openmm_bundled/charmm_polar_2023.xml", true),
    ("openmm_bundled/glycam-hydrogens.xml", false),
    ("openmm_bundled/hydrogens.xml", false),
    ("openmm_bundled/iamoeba.xml", false),
    ("openmm_bundled/implicit/gbn.xml", false),
    ("openmm_bundled/implicit/gbn2.xml", false),
    ("openmm_bundled/implicit/hct.xml", false),
    ("openmm_bundled/implicit/obc1.xml", false),
    ("openmm_bundled/implicit/obc2.xml", false),
    ("openmm_bundled/opc.xml", true),
    ("openmm_bundled/opc3.xml", true),
    ("openmm_bundled/pdbNames.xml", false),
    ("openmm_bundled/residues.xml", false),
    ("openmm_bundled/spce.xml", true),
    ("openmm_bundled/swm4ndp.xml", true),
    ("openmm_bundled/tip3p.xml", true),
    ("openmm_bundled/tip3pfb.xml", true),
    ("openmm_bundled/tip4pew.xml", true),
    ("openmm_bundled/tip4pfb.xml", true),
    ("openmm_bundled/tip5p.xml", true),
    ("protein.ff14SB.xml", true),
    ("protein.ff19SB.xml", true),
    ("water/opc_standard.xml", false),
    ("water/tip3p_HFE_multivalent.xml", false),
    ("water/tip3p_IOD_multivalent.xml", false),
    ("water/tip3p_standard.xml", true),
    ("water/tip4pew_standard.xml", true),
    ("water/tip4pfb_standard.xml", true),
];

fn collect_xml(dir: &Path, out: &mut Vec<PathBuf>) {
    let mut entries: Vec<PathBuf> = std::fs::read_dir(dir)
        .expect("assets directory")
        .map(|e| e.expect("directory entry").path())
        .collect();
    entries.sort();
    for path in entries {
        if path.is_dir() {
            collect_xml(&path, out);
        } else if path.extension().is_some_and(|x| x == "xml") {
            out.push(path);
        }
    }
}

#[test]
fn geometry_reader_accepts_and_refuses_as_on_main() {
    let assets = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../src/proxide/assets");
    let mut files = Vec::new();
    collect_xml(&assets, &mut files);

    let mut seen = Vec::new();
    let mut mismatches = Vec::new();
    for path in &files {
        let rel = path
            .strip_prefix(&assets)
            .expect("under assets")
            .to_string_lossy()
            .into_owned();
        let loads = parse_bonded_geometry_only_xml(path.to_str().expect("UTF-8 path")).is_ok();
        match GEOMETRY_OUTCOMES.iter().find(|(name, _)| *name == rel) {
            None => mismatches.push(format!("{rel}: not in the table")),
            Some((_, expected)) if *expected != loads => mismatches.push(format!(
                "{rel}: expected {}, got {}",
                if *expected { "load" } else { "refusal" },
                if loads { "load" } else { "refusal" }
            )),
            Some(_) => {}
        }
        seen.push(rel);
    }
    for (name, _) in GEOMETRY_OUTCOMES {
        if !seen.iter().any(|s| s == name) {
            mismatches.push(format!("{name}: in the table but not on disk"));
        }
    }
    assert!(
        mismatches.is_empty(),
        "geometry outcomes differ from origin/main:\n{}",
        mismatches.join("\n")
    );
}
