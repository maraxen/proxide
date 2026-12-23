//! Missing or inconsistent rotamer data is an error, never a number (debt 3225).

mod common;

use common::{crambin_path, make_synthetic_backbone};
use prost::Message;
use proxide_confind::cache::{
    build_backbone_grid, evaluate_candidates, ResidueCache, ResidueState, RotamerCandidate,
};
use proxide_confind::coords::ProteinBackbone;
use proxide_confind::{
    compute_freedom, CbClashPolicy, ConFind, ConFindError, CrowdednessMode, FreedomMode,
    ResidueIndex, AA_NAMES,
};
use proxide_rotlib::{rotlib_v1 as pb, RotamerLibrary};
use std::process::Command;
use std::sync::Arc;

const I: ResidueIndex = ResidueIndex(1);
const MODES: [CrowdednessMode; 2] = [
    CrowdednessMode::ProbabilityWeighted,
    CrowdednessMode::PrunedCountFraction,
];

/// All 18 amino acids on a two-bin phi grid (-60, 60). The `default_bin` (phi = 60) is
/// always populated, so construction (which derives R_max) succeeds; the phi = -60 bin of
/// `empty_aa` holds no rotamer.
fn library_pb(empty_aa: Option<&str>) -> pb::RotamerLibrary {
    let rotamer = pb::Rotamer {
        prob: 1.0,
        chi: vec![],
        coords: vec![pb::Vec3 {
            x: 1.5,
            y: 0.0,
            z: 0.0,
        }],
    };
    let bin = |phi: f64, rotamers: Vec<pb::Rotamer>| pb::Bin {
        phi,
        psi: -45.0,
        freq: 1.0,
        rotamers,
    };
    let residues = AA_NAMES
        .iter()
        .map(|&aa| {
            let at_minus_60 = if Some(aa) == empty_aa {
                vec![]
            } else {
                vec![rotamer.clone()]
            };
            pb::ResidueEntry {
                code: aa.to_string(),
                atom_names: vec!["CB".to_string()],
                num_chi: 0,
                phi_centers: vec![-60.0, 60.0],
                psi_centers: vec![-45.0],
                default_bin: 1,
                bins: vec![bin(-60.0, at_minus_60), bin(60.0, vec![rotamer.clone()])],
            }
        })
        .collect();
    pb::RotamerLibrary {
        attribution: "synthetic-test".to_string(),
        geometry_mode: pb::GeometryMode::Precomputed as i32,
        residues,
        ..Default::default()
    }
}

fn library(empty_aa: Option<&str>) -> Arc<RotamerLibrary> {
    Arc::new(RotamerLibrary::from_protobuf(&library_pb(empty_aa)).unwrap())
}

/// Residue 1 (interior: phi = -60, psi = -45) evaluated with injected candidates.
fn evaluate(res_name: &str, weights: &[(f64, f64)]) -> Result<ResidueCache, ConFindError> {
    let bb = make_synthetic_backbone(3, 50.0);
    let grid = build_backbone_grid(&bb);
    let candidates = weights
        .iter()
        .enumerate()
        .map(|(rot_idx, &(p_a, p_r))| RotamerCandidate {
            aa: "LEU",
            rot_idx,
            p_a,
            p_r,
            cont_atoms: vec![[300.0, 300.0, 300.0]],
            cb: None,
        })
        .collect();
    evaluate_candidates(
        I,
        res_name,
        false,
        candidates,
        &grid,
        2.0,
        CbClashPolicy::default(),
    )
}

fn assert_inconsistent(rc: &ResidueCache, what: &str) {
    for mode in MODES {
        let got = rc.crowdedness(mode);
        assert!(
            matches!(
                got,
                Err(ConFindError::InconsistentResidueCache { residue: I, .. })
            ),
            "{what}, {mode}: got {got:?}"
        );
    }
}

#[test]
fn one_empty_amino_acid_bin_is_an_error() {
    let cf = ConFind::new(
        library(Some("TRP")),
        make_synthetic_backbone(3, 50.0),
        false,
    )
    .unwrap();
    for got in [cf.crowdedness(I), cf.freedom(I)] {
        assert!(
            matches!(
                got,
                Err(ConFindError::EmptyRotamerBin {
                    residue: I,
                    aa: "TRP"
                })
            ),
            "got {got:?}"
        );
    }
}

#[test]
fn filled_bins_succeed() {
    let cf = ConFind::new(library(None), make_synthetic_backbone(3, 50.0), false).unwrap();
    assert_eq!(cf.crowdedness(I).unwrap(), 0.0);
    assert_eq!(cf.freedom(I).unwrap(), 1.0);
}

#[test]
fn invalid_rotamer_weight_is_an_error() {
    for p_r in [f64::NAN, f64::INFINITY, -0.5] {
        let got = evaluate("LEU", &[(10.0, 0.5), (10.0, p_r)]);
        assert!(
            matches!(
                got,
                Err(ConFindError::InvalidRotamerWeight {
                    residue: I,
                    aa: "LEU",
                    rot_idx: 1,
                    ..
                })
            ),
            "p_r = {p_r}: got {got:?}"
        );
    }
}

/// Turns a consistent cache into an inconsistent one.
type Edit = fn(&mut ResidueCache);

#[test]
fn inconsistent_counts_and_masses_are_errors() {
    let good = evaluate("LEU", &[(10.0, 0.5), (10.0, 0.5)]).unwrap();
    for mode in MODES {
        assert_eq!(good.crowdedness(mode).unwrap(), 0.0);
    }

    let broken = |edit: Edit| {
        let mut rc = good.clone();
        edit(&mut rc);
        rc
    };
    let cases: [(&str, Edit); 8] = [
        ("n_library = 0", |rc| {
            rc.n_library = 0;
            rc.n_surviving = 0;
        }),
        ("n_surviving > n_library", |rc| rc.n_surviving = 3),
        ("omega_i > omega_lib", |rc| {
            rc.omega_i = rc.omega_lib * (1.0 + f64::EPSILON)
        }),
        ("NaN omega_i", |rc| rc.omega_i = f64::NAN),
        ("negative omega_i", |rc| rc.omega_i = -1.0),
        ("NaN omega_lib", |rc| rc.omega_lib = f64::NAN),
        ("infinite omega_lib", |rc| rc.omega_lib = f64::INFINITY),
        ("zero omega_lib", |rc| {
            rc.omega_i = 0.0;
            rc.omega_lib = 0.0;
        }),
    ];
    for (what, edit) in cases {
        assert_inconsistent(&broken(edit), what);
    }
}

#[test]
fn empty_candidates_named_gly_are_not_native_glycine() {
    let rc = evaluate("GLY", &[]).unwrap();
    assert_eq!(rc.state, ResidueState::Rotamers);
    assert_inconsistent(&rc, "no candidates, residue name GLY");
}

#[test]
fn native_glycine_reports_zero() {
    let mut bb: ProteinBackbone = (*make_synthetic_backbone(3, 5.0)).clone();
    bb.bb[1].res_name = "GLY".to_string();
    for mode in MODES {
        let cf = ConFind::with_config(
            library(None),
            Arc::new(bb.clone()),
            false,
            proxide_confind::ConFindConfig::default().with_crowdedness_mode(mode),
        )
        .unwrap();
        assert_eq!(
            cf.residue_cache(I).unwrap().state,
            ResidueState::NativeGlycine
        );
        assert_eq!(cf.crowdedness(I).unwrap(), 0.0);
        assert_eq!(cf.freedom(I).unwrap(), 0.0);
    }
}

#[test]
fn fully_pruned_residue_has_crowdedness_one() {
    let bb = make_synthetic_backbone(3, 50.0);
    let grid = build_backbone_grid(&bb);
    let candidate = RotamerCandidate {
        aa: "LEU",
        rot_idx: 0,
        p_a: 10.0,
        p_r: 1.0,
        // 1.9 A from the CA of residue 0.
        cont_atoms: vec![[0.0, -1.9, 0.0]],
        cb: None,
    };
    let rc = evaluate_candidates(
        I,
        "LEU",
        false,
        vec![candidate],
        &grid,
        2.0,
        CbClashPolicy::default(),
    )
    .unwrap();
    assert_eq!(rc.n_surviving, 0);
    for mode in MODES {
        assert_eq!(rc.crowdedness(mode).unwrap(), 1.0);
    }
}

#[test]
fn freedom_rejects_inconsistent_inputs() {
    for mode in [FreedomMode::Rms, FreedomMode::SingleThreshold] {
        let cases: [(&str, &[f64], usize, usize); 3] = [
            ("n_library = 0", &[], 0, 0),
            ("n_surviving > n_library", &[], 5, 4),
            ("contested > n_surviving", &[0.1, 0.1], 1, 4),
        ];
        for (what, p_coll, n_surv, n_lib) in cases {
            let got = compute_freedom(mode, p_coll, n_surv, n_lib, 0.5, 2.0);
            assert!(
                matches!(got, Err(ConFindError::InvalidFreedomInput(_))),
                "{what}: got {got:?}"
            );
        }
    }
}

#[test]
fn binary_exits_non_zero_and_writes_no_output() {
    let dir = tempfile::tempdir().unwrap();
    let rlib = dir.path().join("lib.pb");
    let out = dir.path().join("out.txt");
    let run = |empty: Option<&str>| {
        std::fs::write(&rlib, library_pb(empty).encode_to_vec()).unwrap();
        Command::new(env!("CARGO_BIN_EXE_confind"))
            .args(["--p", crambin_path().to_str().unwrap()])
            .args(["--rLib", rlib.to_str().unwrap()])
            .args(["--o", out.to_str().unwrap()])
            .output()
            .expect("failed to spawn confind")
    };

    let failed = run(Some("TRP"));
    let stderr = String::from_utf8_lossy(&failed.stderr);
    assert!(!failed.status.success(), "confind must fail");
    assert!(
        stderr.contains("TRP"),
        "stderr lacks the amino acid: {stderr}"
    );
    assert!(!out.exists(), "no output file may be written");

    let ok = run(None);
    assert!(
        ok.status.success(),
        "{}",
        String::from_utf8_lossy(&ok.stderr)
    );
    assert!(out.exists());
}
