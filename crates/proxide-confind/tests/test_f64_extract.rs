use proxide_confind::{extract_f64_backbone, load_pdb_f64, ResidueIndex};
use proxide_core::processing::residues::ProcessedStructure;
use std::io::Write;
use tempfile::NamedTempFile;

#[test]
fn extract_f64_backbone_from_synthetic_pdb() {
    // Create a minimal synthetic PDB with 2 residues (ALA + GLY)
    let pdb_content = r#"ATOM      1  N   ALA A   1       1.000   2.000   3.000  1.00  0.00           N
ATOM      2  CA  ALA A   1       2.000   2.000   3.000  1.00  0.00           C
ATOM      3  C   ALA A   1       3.000   2.000   3.000  1.00  0.00           C
ATOM      4  O   ALA A   1       3.000   3.000   3.000  1.00  0.00           O
ATOM      5  N   GLY A   2       4.000   2.000   3.000  1.00  0.00           N
ATOM      6  CA  GLY A   2       5.000   2.000   3.000  1.00  0.00           C
ATOM      7  C   GLY A   2       6.000   2.000   3.000  1.00  0.00           C
ATOM      8  O   GLY A   2       6.000   3.000   3.000  1.00  0.00           O
END
"#;

    // Write to temp file
    let mut temp_file = NamedTempFile::new().expect("failed to create temp file");
    temp_file
        .write_all(pdb_content.as_bytes())
        .expect("failed to write PDB content");
    let temp_path = temp_file.path().to_path_buf();

    // Parse with proxide_io
    let (raw, _) =
        proxide_io::formats::pdb::parse_pdb_file(&temp_path).expect("failed to parse PDB");
    let processed = ProcessedStructure::from_raw(raw).expect("failed to create ProcessedStructure");

    // Extract backbone
    let backbone = extract_f64_backbone(&processed).expect("failed to extract backbone");

    // Assertions
    assert_eq!(backbone.bb.len(), 2, "should have 2 residues");

    // Check residue 0 (ALA)
    assert_eq!(backbone.bb[0].res_name, "ALA");
    assert!(backbone.bb[0].ca.is_some());
    assert_eq!(backbone.bb[0].phi, None, "N-terminus should have phi=None");

    // Check residue 1 (GLY)
    assert_eq!(backbone.bb[1].res_name, "GLY");
    assert!(backbone.bb[1].ca.is_some());
    assert_eq!(backbone.bb[1].psi, None, "C-terminus should have psi=None");

    // Check that CA coords are present
    let ca0 = backbone.bb[0].ca.unwrap();
    let ca1 = backbone.bb[1].ca.unwrap();
    assert!((ca0[0] - 2.0).abs() < 1e-6);
    assert!((ca1[0] - 5.0).abs() < 1e-6);
}

#[test]
fn extract_f64_backbone_single_residue_minimal() {
    // Create a minimal single-residue PDB with only required backbone atoms
    let pdb_content = r#"ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00  0.00           N
ATOM      2  CA  ALA A   1       1.000   0.000   0.000  1.00  0.00           C
ATOM      3  C   ALA A   1       2.000   0.000   0.000  1.00  0.00           C
ATOM      4  O   ALA A   1       2.000   1.000   0.000  1.00  0.00           O
END
"#;

    let mut temp_file = NamedTempFile::new().expect("failed to create temp file");
    temp_file
        .write_all(pdb_content.as_bytes())
        .expect("failed to write PDB content");
    let temp_path = temp_file.path().to_path_buf();

    let (raw, _) =
        proxide_io::formats::pdb::parse_pdb_file(&temp_path).expect("failed to parse PDB");
    let processed = ProcessedStructure::from_raw(raw).expect("failed to create ProcessedStructure");

    let backbone = extract_f64_backbone(&processed).expect("failed to extract backbone");

    assert_eq!(backbone.bb.len(), 1);
    assert_eq!(backbone.ids.len(), 1);
    assert_eq!(backbone.chain_map.len(), 1);
    assert_eq!(backbone.bb[0].res_name, "ALA");
    assert!(backbone.bb[0].ca.is_some());
}

#[test]
fn chain_terminal_undefined_angle_reaches_rotlib_and_records_default_bin() {
    use proxide_confind::{ConFind, ResidueIndex};
    use proxide_rotlib::pb::rotlib_v1::{
        Bin, GeometryMode, ResidueEntry, Rotamer, RotamerLibrary as PbRotamerLibrary, Vec3,
    };
    use proxide_rotlib::RotamerLibrary;
    use std::sync::Arc;

    // 3-residue synthetic peptide (ALA-ALA-ALA) with realistic non-collinear geometry
    let pdb_content = r#"ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00  0.00           N
ATOM      2  CA  ALA A   1       1.458   0.000   0.000  1.00  0.00           C
ATOM      3  C   ALA A   1       2.009   1.420   0.000  1.00  0.00           C
ATOM      4  O   ALA A   1       1.251   2.390   0.000  1.00  0.00           O
ATOM      5  N   ALA A   2       3.330   1.540   0.000  1.00  0.00           N
ATOM      6  CA  ALA A   2       3.980   2.845   0.000  1.00  0.00           C
ATOM      7  C   ALA A   2       5.490   2.710   0.000  1.00  0.00           C
ATOM      8  O   ALA A   2       6.030   1.600   0.000  1.00  0.00           O
ATOM      9  N   ALA A   3       6.160   3.860   0.000  1.00  0.00           N
ATOM     10  CA  ALA A   3       7.610   3.890   0.000  1.00  0.00           C
ATOM     11  C   ALA A   3       8.160   5.310   0.000  1.00  0.00           C
ATOM     12  O   ALA A   3       7.400   6.280   0.000  1.00  0.00           O
END
"#;

    let mut temp_file = NamedTempFile::new().expect("failed to create temp file");
    temp_file
        .write_all(pdb_content.as_bytes())
        .expect("failed to write PDB content");
    let (raw, _) =
        proxide_io::formats::pdb::parse_pdb_file(temp_file.path()).expect("failed to parse PDB");
    let processed = ProcessedStructure::from_raw(raw).expect("failed to create ProcessedStructure");
    let backbone = extract_f64_backbone(&processed).expect("failed to extract backbone");

    // Verify N-terminal phi is None, interior phi/psi are Some, C-terminal psi is None
    assert_eq!(backbone.bb[0].phi, None);
    assert!(backbone.bb[0].psi.is_some());
    assert!(backbone.bb[1].phi.is_some());
    assert!(backbone.bb[1].psi.is_some());
    assert!(backbone.bb[2].phi.is_some());
    assert_eq!(backbone.bb[2].psi, None);

    // Build minimal synthetic RotamerLibrary covering all 20 AAs so ConFind::cache_residue runs
    let aas = [
        "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE", "LEU", "LYS", "MET",
        "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
    ];
    let residues = aas
        .iter()
        .map(|&code| ResidueEntry {
            code: code.to_string(),
            atom_names: if code == "GLY" {
                vec![]
            } else {
                vec!["CB".to_string()]
            },
            num_chi: 0,
            phi_centers: vec![-120.0, -60.0],
            psi_centers: vec![-45.0, 120.0],
            default_bin: 2,
            bins: [
                (-120.0, -45.0),
                (-120.0, 120.0),
                (-60.0, -45.0),
                (-60.0, 120.0),
            ]
            .iter()
            .map(|&(phi, psi)| Bin {
                phi,
                psi,
                freq: 0.25,
                rotamers: vec![Rotamer {
                    prob: 1.0,
                    coords: if code == "GLY" {
                        vec![]
                    } else {
                        vec![Vec3 {
                            x: 0.5,
                            y: 1.2,
                            z: 0.8,
                        }]
                    },
                    chi: vec![],
                }],
            })
            .collect(),
        })
        .collect();
    let pb_lib = PbRotamerLibrary {
        version: 1,
        provenance: "synthetic".to_string(),
        attribution: "synthetic".to_string(),
        data_license: "MIT".to_string(),
        geometry_mode: GeometryMode::Precomputed as i32,
        residues,
        geometry_source: String::new(),
        geometry_license: String::new(),
    };
    let rotlib = Arc::new(RotamerLibrary::from_protobuf(&pb_lib).unwrap());

    // Direct rotlib boundary verification: chain-terminal residue 0 (phi=None) triggers default_bin
    let (bin0, fb0) = rotlib
        .backbone_bin_with_fallback(
            &backbone.bb[0].res_name,
            backbone.bb[0].phi,
            backbone.bb[0].psi,
            backbone.bb[0].is_cis_peptide,
        )
        .unwrap();
    assert_eq!(
        bin0, 2,
        "chain-terminal residue must resolve to default_bin"
    );
    assert!(
        fb0,
        "chain-terminal residue must record used_default_bin=true"
    );

    // Interior residue 1 (phi=Some, psi=Some) does NOT use default_bin fallback
    let (_, fb1) = rotlib
        .backbone_bin_with_fallback(
            &backbone.bb[1].res_name,
            backbone.bb[1].phi,
            backbone.bb[1].psi,
            backbone.bb[1].is_cis_peptide,
        )
        .unwrap();
    assert!(!fb1, "interior residue must record used_default_bin=false");

    // End-to-end ConFind verification
    let cf = ConFind::new(rotlib, Arc::new(backbone), false).unwrap();
    assert!(
        cf.used_default_bin(ResidueIndex(0)).unwrap(),
        "N-terminal residue must record used_default_bin=true in ConFind"
    );
    assert!(
        !cf.used_default_bin(ResidueIndex(1)).unwrap(),
        "Interior residue must record used_default_bin=false in ConFind"
    );
    assert!(
        cf.used_default_bin(ResidueIndex(2)).unwrap(),
        "C-terminal residue must record used_default_bin=true in ConFind"
    );
}

/// Interior φ, ψ and ω, including sign, against a hand-computed IUPAC torsion.
///
/// Convention (spec §3.5): looking along B→C, the angle is positive when A→B must
/// rotate clockwise to eclipse C→D. The calibration quadruplet
/// A=(0,1,0), B=(0,0,0), C=(1,0,0), D=(1,0,1) is +90°. The same right-handed
/// formula, applied to the orthogonal coordinates below, fixes every angle here
/// to a multiple of 90° (or 0° / −180°). `is_cis_peptide` is |ω| < 30°.
///
/// Atoms (Å), residue order preserved, consecutive Cα–Cα ≤ 2.3 Å so no chain break:
///   res 1: N(0,1,−1) CA(0,1,0) C(0,0,0)
///   res 2: N(1,0,0)  CA(1,0,1) C(1,1,1)
///   res 3: N(0,1,1)  CA(0,0,1) C(0,0,0)
///   res 4: N(1,0,0)  CA(1,0,−1) C(1,1,−1)
#[test]
fn interior_dihedrals_match_iupac_sign() {
    let pdb_content = "\
ATOM      1  N   ALA A   1       0.000   1.000  -1.000  1.00  0.00           N
ATOM      2  CA  ALA A   1       0.000   1.000   0.000  1.00  0.00           C
ATOM      3  C   ALA A   1       0.000   0.000   0.000  1.00  0.00           C
ATOM      4  O   ALA A   1      -1.000   0.000   0.000  1.00  0.00           O
ATOM      5  N   ALA A   2       1.000   0.000   0.000  1.00  0.00           N
ATOM      6  CA  ALA A   2       1.000   0.000   1.000  1.00  0.00           C
ATOM      7  C   ALA A   2       1.000   1.000   1.000  1.00  0.00           C
ATOM      8  O   ALA A   2       2.000   1.000   1.000  1.00  0.00           O
ATOM      9  N   ALA A   3       0.000   1.000   1.000  1.00  0.00           N
ATOM     10  CA  ALA A   3       0.000   0.000   1.000  1.00  0.00           C
ATOM     11  C   ALA A   3       0.000   0.000   0.000  1.00  0.00           C
ATOM     12  O   ALA A   3       0.000  -1.000   0.000  1.00  0.00           O
ATOM     13  N   ALA A   4       1.000   0.000   0.000  1.00  0.00           N
ATOM     14  CA  ALA A   4       1.000   0.000  -1.000  1.00  0.00           C
ATOM     15  C   ALA A   4       1.000   1.000  -1.000  1.00  0.00           C
ATOM     16  O   ALA A   4       2.000   1.000  -1.000  1.00  0.00           O
END
";

    let mut temp_file = NamedTempFile::new().expect("failed to create temp file");
    temp_file
        .write_all(pdb_content.as_bytes())
        .expect("failed to write PDB content");
    let (raw, _) =
        proxide_io::formats::pdb::parse_pdb_file(temp_file.path()).expect("failed to parse PDB");
    let processed = ProcessedStructure::from_raw(raw).expect("failed to create ProcessedStructure");
    let backbone = extract_f64_backbone(&processed).expect("failed to extract backbone");
    assert_eq!(backbone.bb.len(), 4);

    let angle = |got: Option<f64>, expected: f64, label: &str| {
        let got = got.unwrap_or_else(|| panic!("{label} is undefined"));
        assert!(
            (got - expected).abs() < 1e-6,
            "{label}: got {got}, IUPAC expected {expected}"
        );
    };

    // N-terminus: φ and ω undefined. ψ(N, CA, C, N_next) = +90.
    assert_eq!(backbone.bb[0].phi, None);
    assert_eq!(backbone.bb[0].omega, None);
    assert!(!backbone.bb[0].is_cis_peptide);
    angle(backbone.bb[0].psi, 90.0, "psi0");

    // Interior residue 1: φ = −90, ψ = +90, ω = +90 (trans).
    angle(backbone.bb[1].phi, -90.0, "phi1");
    angle(backbone.bb[1].psi, 90.0, "psi1");
    angle(backbone.bb[1].omega, 90.0, "omega1");
    assert!(!backbone.bb[1].is_cis_peptide);

    // Interior residue 2: ω = 0, so |ω| < 30 and the peptide is cis.
    angle(backbone.bb[2].phi, -90.0, "phi2");
    angle(backbone.bb[2].psi, 90.0, "psi2");
    angle(backbone.bb[2].omega, 0.0, "omega2");
    assert!(backbone.bb[2].is_cis_peptide);

    // C-terminus: ψ undefined. ω = −180 (trans; the branch of atan2, not +180).
    assert_eq!(backbone.bb[3].psi, None);
    angle(backbone.bb[3].phi, 90.0, "phi3");
    angle(backbone.bb[3].omega, -180.0, "omega3");
    assert!(!backbone.bb[3].is_cis_peptide);
}

/// Debt #3215: an explicit `TER` record between two residues with the SAME
/// chain ID ('A') and consecutive CA–CA distance <= 4.5 Å (here 1.0 Å)
/// must be retained on `ProcessedStructure::ter_positions` and sever `psi` of
/// the pre-TER residue as well as `phi`, `omega`, and `is_cis_peptide` of the
/// post-TER residue in `extract_f64_backbone`.
#[test]
fn internal_ter_same_chain_close_ca_severs_dihedrals() {
    let pdb_content = "\
ATOM      1  N   ALA A   1       0.000   1.000  -1.000  1.00  0.00           N
ATOM      2  CA  ALA A   1       0.000   1.000   0.000  1.00  0.00           C
ATOM      3  C   ALA A   1       0.000   0.000   0.000  1.00  0.00           C
ATOM      4  O   ALA A   1      -1.000   0.000   0.000  1.00  0.00           O
ATOM      5  N   ALA A   2       1.000   0.000   0.000  1.00  0.00           N
ATOM      6  CA  ALA A   2       1.000   0.000   1.000  1.00  0.00           C
ATOM      7  C   ALA A   2       1.000   1.000   1.000  1.00  0.00           C
ATOM      8  O   ALA A   2       2.000   1.000   1.000  1.00  0.00           O
TER       9      ALA A   2
ATOM     10  N   ALA A   3       0.000   1.000   1.000  1.00  0.00           N
ATOM     11  CA  ALA A   3       0.000   0.000   1.000  1.00  0.00           C
ATOM     12  C   ALA A   3       0.000   0.000   0.000  1.00  0.00           C
ATOM     13  O   ALA A   3       0.000  -1.000   0.000  1.00  0.00           O
ATOM     14  N   ALA A   4       1.000   0.000   0.000  1.00  0.00           N
ATOM     15  CA  ALA A   4       1.000   0.000  -1.000  1.00  0.00           C
ATOM     16  C   ALA A   4       1.000   1.000  -1.000  1.00  0.00           C
ATOM     17  O   ALA A   4       2.000   1.000  -1.000  1.00  0.00           O
END
";

    let mut temp_file = NamedTempFile::new().expect("failed to create temp file");
    temp_file
        .write_all(pdb_content.as_bytes())
        .expect("failed to write PDB content");
    let (raw, _) =
        proxide_io::formats::pdb::parse_pdb_file(temp_file.path()).expect("failed to parse PDB");
    let processed = ProcessedStructure::from_raw(raw).expect("failed to create ProcessedStructure");
    assert_eq!(
        processed.ter_positions,
        vec![2],
        "ProcessedStructure must retain residue boundary index 2 for the internal TER"
    );

    let via_processed = extract_f64_backbone(&processed).expect("failed to extract backbone");
    let via_direct = load_pdb_f64(temp_file.path()).expect("failed to load_pdb_f64");
    assert_eq!(via_processed.bb.len(), 4);

    // Pre-TER residue (index 1, res_seq 2): phi and omega intact, psi severed at TER.
    assert!(via_processed.bb[1].phi.is_some());
    assert!(via_processed.bb[1].omega.is_some());
    assert_eq!(
        via_processed.bb[1].psi, None,
        "psi before internal TER must be severed (None)"
    );

    // Post-TER residue (index 2, res_seq 3): phi and omega severed at TER (even though
    // without TER omega would be 0.0° cis and CA-CA is only 1.0 Å <= 4.5 Å), psi intact.
    assert_eq!(
        via_processed.bb[2].phi, None,
        "phi after internal TER must be severed (None)"
    );
    assert_eq!(
        via_processed.bb[2].omega, None,
        "omega after internal TER must be severed (None)"
    );
    assert!(
        !via_processed.bb[2].is_cis_peptide,
        "is_cis_peptide after internal TER must be false when omega is severed"
    );
    assert!(via_processed.bb[2].psi.is_some());

    // Exact parity between extract_f64_backbone and load_pdb_f64 across all 4 residues.
    for i in 0..4 {
        assert_eq!(via_processed.bb[i].phi, via_direct.bb[i].phi, "phi[{i}]");
        assert_eq!(via_processed.bb[i].psi, via_direct.bb[i].psi, "psi[{i}]");
        assert_eq!(
            via_processed.bb[i].omega, via_direct.bb[i].omega,
            "omega[{i}]"
        );
        assert_eq!(
            via_processed.bb[i].is_cis_peptide, via_direct.bb[i].is_cis_peptide,
            "is_cis_peptide[{i}]"
        );
    }
}

/// Debt #3215 regression: `load_pdb_f64` concatenates models, so a `TER` before
/// `ENDMDL` is what severs the boundary when the models' termini are within
/// 4.5 Å of each other. The line scan removed in #3215 did this.
#[test]
fn ter_before_endmdl_severs_dihedrals_between_models() {
    let pdb_content = "\
MODEL        1
ATOM      1  N   ALA A   1       0.000   1.000  -1.000  1.00  0.00           N
ATOM      2  CA  ALA A   1       0.000   1.000   0.000  1.00  0.00           C
ATOM      3  C   ALA A   1       0.000   0.000   0.000  1.00  0.00           C
ATOM      4  O   ALA A   1      -1.000   0.000   0.000  1.00  0.00           O
ATOM      5  N   ALA A   2       1.000   0.000   0.000  1.00  0.00           N
ATOM      6  CA  ALA A   2       1.000   0.000   1.000  1.00  0.00           C
ATOM      7  C   ALA A   2       1.000   1.000   1.000  1.00  0.00           C
ATOM      8  O   ALA A   2       2.000   1.000   1.000  1.00  0.00           O
TER       9      ALA A   2
ENDMDL
MODEL        2
ATOM     10  N   ALA A   1       0.000   1.000   1.000  1.00  0.00           N
ATOM     11  CA  ALA A   1       0.000   0.000   1.000  1.00  0.00           C
ATOM     12  C   ALA A   1       0.000   0.000   0.000  1.00  0.00           C
ATOM     13  O   ALA A   1       0.000  -1.000   0.000  1.00  0.00           O
ATOM     14  N   ALA A   2       1.000   0.000   0.000  1.00  0.00           N
ATOM     15  CA  ALA A   2       1.000   0.000  -1.000  1.00  0.00           C
ATOM     16  C   ALA A   2       1.000   1.000  -1.000  1.00  0.00           C
ATOM     17  O   ALA A   2       2.000   1.000  -1.000  1.00  0.00           O
TER      18      ALA A   2
ENDMDL
END
";

    let mut temp_file = NamedTempFile::new().expect("failed to create temp file");
    temp_file
        .write_all(pdb_content.as_bytes())
        .expect("failed to write PDB content");
    let backbone = load_pdb_f64(temp_file.path()).expect("failed to load_pdb_f64");
    assert_eq!(backbone.bb.len(), 4);

    assert_eq!(backbone.bb[1].psi, None, "psi before the model boundary");
    assert_eq!(backbone.bb[2].phi, None, "phi after the model boundary");
    assert_eq!(backbone.bb[2].omega, None, "omega after the model boundary");
    assert!(!backbone.bb[2].is_cis_peptide);
    // Positive control: dihedrals inside each model are still computed.
    assert!(backbone.bb[1].phi.is_some());
    assert!(backbone.bb[2].psi.is_some());
    assert!(backbone.bb[3].phi.is_some());
}

/// Debt #3215: `extract_f64_backbone` must reject non-finite (NaN / ±∞) f32
/// coordinates on `ProcessedStructure` at the f32->f64 copy boundary with
/// `ConFindError::NonFiniteCoordinate`.
#[test]
fn non_finite_coordinate_in_processed_structure_errors() {
    let pdb_content = "\
ATOM      1  N   ALA A   1       0.000   1.000  -1.000  1.00  0.00           N
ATOM      2  CA  ALA A   1       0.000   1.000   0.000  1.00  0.00           C
ATOM      3  C   ALA A   1       0.000   0.000   0.000  1.00  0.00           C
ATOM      4  O   ALA A   1      -1.000   0.000   0.000  1.00  0.00           O
ATOM      5  N   ALA A   2       1.000   0.000   0.000  1.00  0.00           N
ATOM      6  CA  ALA A   2       1.000   0.000   1.000  1.00  0.00           C
ATOM      7  C   ALA A   2       1.000   1.000   1.000  1.00  0.00           C
ATOM      8  O   ALA A   2       2.000   1.000   1.000  1.00  0.00           O
END
";
    let (raw, _) = proxide_io::formats::pdb::parse_pdb_from_reader(pdb_content.as_bytes())
        .expect("failed to parse PDB");

    for bad_val in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut bad_raw = raw.clone();
        // Atom index 5 is residue 1's CA atom; corrupt its y coordinate.
        bad_raw.coords[5 * 3 + 1] = bad_val;
        let processed =
            ProcessedStructure::from_raw(bad_raw).expect("failed to create ProcessedStructure");
        let err = extract_f64_backbone(&processed)
            .expect_err("non-finite coordinate must error in extract_f64_backbone");
        match err {
            proxide_confind::error::ConFindError::NonFiniteCoordinate { residue, atom_name } => {
                assert_eq!(residue, ResidueIndex(1));
                assert_eq!(atom_name, "CA");
            }
            other => panic!("expected NonFiniteCoordinate, got {other:?}"),
        }
    }
}

fn assert_phi_psi_omega_masks_match(
    a: &proxide_confind::ProteinBackbone,
    b: &proxide_confind::ProteinBackbone,
    context: &str,
) {
    assert_eq!(a.bb.len(), b.bb.len(), "{context}: residue count mismatch");
    for i in 0..a.bb.len() {
        assert_eq!(
            a.bb[i].res_name, b.bb[i].res_name,
            "{context}: res_name[{i}]"
        );
        assert_eq!(
            a.bb[i].phi.is_some(),
            b.bb[i].phi.is_some(),
            "{context}: phi mask[{i}]"
        );
        assert_eq!(
            a.bb[i].psi.is_some(),
            b.bb[i].psi.is_some(),
            "{context}: psi mask[{i}]"
        );
        assert_eq!(
            a.bb[i].omega.is_some(),
            b.bb[i].omega.is_some(),
            "{context}: omega mask[{i}]"
        );
        assert_eq!(
            a.bb[i].is_cis_peptide, b.bb[i].is_cis_peptide,
            "{context}: is_cis_peptide[{i}]"
        );
    }
}

#[test]
fn mid_residue_ter_agreement_between_load_pdb_f64_and_processed_structure() {
    // 4 close residues (CA-CA <= 2.3 Å) with an internal TER inside residue 2 (between CA and C),
    // and a second case with TER inside residue 1 (index 0).
    let pdb_mid_res2 = "\
ATOM      1  N   ALA A   1       0.000   1.000  -1.000  1.00  0.00           N
ATOM      2  CA  ALA A   1       0.000   1.000   0.000  1.00  0.00           C
ATOM      3  C   ALA A   1       0.000   0.000   0.000  1.00  0.00           C
ATOM      4  O   ALA A   1      -1.000   0.000   0.000  1.00  0.00           O
ATOM      5  N   ALA A   2       1.000   0.000   0.000  1.00  0.00           N
ATOM      6  CA  ALA A   2       1.000   0.000   1.000  1.00  0.00           C
TER       7      ALA A   2
ATOM      8  C   ALA A   2       1.000   1.000   1.000  1.00  0.00           C
ATOM      9  O   ALA A   2       2.000   1.000   1.000  1.00  0.00           O
ATOM     10  N   ALA A   3       0.000   1.000   1.000  1.00  0.00           N
ATOM     11  CA  ALA A   3       0.000   0.000   1.000  1.00  0.00           C
ATOM     12  C   ALA A   3       0.000   0.000   0.000  1.00  0.00           C
ATOM     13  O   ALA A   3       0.000  -1.000   0.000  1.00  0.00           O
ATOM     14  N   ALA A   4       1.000   0.000   0.000  1.00  0.00           N
ATOM     15  CA  ALA A   4       1.000   0.000  -1.000  1.00  0.00           C
ATOM     16  C   ALA A   4       1.000   1.000  -1.000  1.00  0.00           C
ATOM     17  O   ALA A   4       2.000   1.000  -1.000  1.00  0.00           O
END
";
    let mut f = NamedTempFile::new().unwrap();
    f.write_all(pdb_mid_res2.as_bytes()).unwrap();
    let (raw, _) = proxide_io::formats::pdb::parse_pdb_file(f.path()).unwrap();
    let processed = ProcessedStructure::from_raw(raw).unwrap();
    assert_eq!(processed.ter_positions, vec![1, 2]);

    let via_processed = extract_f64_backbone(&processed).unwrap();
    let via_direct = load_pdb_f64(f.path()).unwrap();
    assert_phi_psi_omega_masks_match(&via_processed, &via_direct, "mid-residue TER in res 2");
    assert_eq!(via_processed.bb[0].psi, None);
    assert_eq!(via_processed.bb[1].phi, None);
    assert_eq!(via_processed.bb[1].omega, None);
    assert_eq!(via_processed.bb[1].psi, None);
    assert_eq!(via_processed.bb[2].phi, None);
    assert_eq!(via_processed.bb[2].omega, None);
    // Boundary between res 3 and res 4 remains intact
    assert!(via_processed.bb[2].psi.is_some());
    assert!(via_processed.bb[3].phi.is_some());
    assert!(via_processed.bb[3].omega.is_some());

    // Mid-residue TER in residue 1 (index 0) must still sever boundary 0 <-> 1
    let pdb_mid_res1 = "\
ATOM      1  N   ALA A   1       0.000   1.000  -1.000  1.00  0.00           N
ATOM      2  CA  ALA A   1       0.000   1.000   0.000  1.00  0.00           C
TER       3      ALA A   1
ATOM      4  C   ALA A   1       0.000   0.000   0.000  1.00  0.00           C
ATOM      5  O   ALA A   1      -1.000   0.000   0.000  1.00  0.00           O
ATOM      6  N   ALA A   2       1.000   0.000   0.000  1.00  0.00           N
ATOM      7  CA  ALA A   2       1.000   0.000   1.000  1.00  0.00           C
ATOM      8  C   ALA A   2       1.000   1.000   1.000  1.00  0.00           C
ATOM      9  O   ALA A   2       2.000   1.000   1.000  1.00  0.00           O
END
";
    let mut f1 = NamedTempFile::new().unwrap();
    f1.write_all(pdb_mid_res1.as_bytes()).unwrap();
    let (raw1, _) = proxide_io::formats::pdb::parse_pdb_file(f1.path()).unwrap();
    let processed1 = ProcessedStructure::from_raw(raw1).unwrap();
    assert_eq!(processed1.ter_positions, vec![1]);

    let via_processed1 = extract_f64_backbone(&processed1).unwrap();
    let via_direct1 = load_pdb_f64(f1.path()).unwrap();
    assert_phi_psi_omega_masks_match(&via_processed1, &via_direct1, "mid-residue TER in res 1");
    assert_eq!(via_processed1.bb[0].psi, None);
    assert_eq!(via_processed1.bb[1].phi, None);
    assert_eq!(via_processed1.bb[1].omega, None);
}

#[test]
fn intervening_hetatm_and_water_agreement_between_load_pdb_f64_and_processed_structure() {
    for (label, het_lines) in [
        (
            "intervening water",
            "HETATM    5  O   HOH A 200      10.000   0.000   0.000  1.00  0.00           O\n",
        ),
        (
            "intervening ion",
            "HETATM    5  ZN  ZN  A 200      10.000   0.000   0.000  1.00  0.00          ZN\n",
        ),
        (
            "intervening ligand",
            "HETATM    5  C1  LIG A 200      10.000   0.000   0.000  1.00  0.00           C\n\
             HETATM    6  C2  LIG A 200      11.500   0.000   0.000  1.00  0.00           C\n",
        ),
    ] {
        let pdb_content = format!(
            "\
ATOM      1  N   ALA A   1       0.000   1.000  -1.000  1.00  0.00           N
ATOM      2  CA  ALA A   1       0.000   1.000   0.000  1.00  0.00           C
ATOM      3  C   ALA A   1       0.000   0.000   0.000  1.00  0.00           C
ATOM      4  O   ALA A   1      -1.000   0.000   0.000  1.00  0.00           O
{het_lines}\
ATOM     10  N   ALA A   2       1.000   0.000   0.000  1.00  0.00           N
ATOM     11  CA  ALA A   2       1.000   0.000   1.000  1.00  0.00           C
ATOM     12  C   ALA A   2       1.000   1.000   1.000  1.00  0.00           C
ATOM     13  O   ALA A   2       2.000   1.000   1.000  1.00  0.00           O
END
"
        );
        let mut f = NamedTempFile::new().unwrap();
        f.write_all(pdb_content.as_bytes()).unwrap();
        let (raw, _) = proxide_io::formats::pdb::parse_pdb_file(f.path()).unwrap();
        let processed = ProcessedStructure::from_raw(raw).unwrap();
        let via_processed = extract_f64_backbone(&processed).unwrap();
        let via_direct = load_pdb_f64(f.path()).unwrap();

        assert_eq!(via_processed.bb.len(), 2, "{label}: processed bb len");
        assert_phi_psi_omega_masks_match(&via_processed, &via_direct, label);
        assert_eq!(via_processed.bb[0].psi, None, "{label}: psi[0] severed");
        assert_eq!(via_processed.bb[1].phi, None, "{label}: phi[1] severed");
        assert_eq!(via_processed.bb[1].omega, None, "{label}: omega[1] severed");
    }

    // Positive control: rescued protein HETATM (MSE) remains in backbone and stays connected.
    let pdb_mse = "\
ATOM      1  N   ALA A   1       0.000   1.000  -1.000  1.00  0.00           N
ATOM      2  CA  ALA A   1       0.000   1.000   0.000  1.00  0.00           C
ATOM      3  C   ALA A   1       0.000   0.000   0.000  1.00  0.00           C
ATOM      4  O   ALA A   1      -1.000   0.000   0.000  1.00  0.00           O
HETATM    5  N   MSE A   2       1.000   0.000   0.000  1.00  0.00           N
HETATM    6  CA  MSE A   2       1.000   0.000   1.000  1.00  0.00           C
HETATM    7  C   MSE A   2       1.000   1.000   1.000  1.00  0.00           C
HETATM    8  O   MSE A   2       2.000   1.000   1.000  1.00  0.00           O
ATOM      9  N   ALA A   3       0.000   1.000   1.000  1.00  0.00           N
ATOM     10  CA  ALA A   3       0.000   0.000   1.000  1.00  0.00           C
ATOM     11  C   ALA A   3       0.000   0.000   0.000  1.00  0.00           C
ATOM     12  O   ALA A   3       0.000  -1.000   0.000  1.00  0.00           O
END
";
    let mut f_mse = NamedTempFile::new().unwrap();
    f_mse.write_all(pdb_mse.as_bytes()).unwrap();
    let (raw_mse, _) = proxide_io::formats::pdb::parse_pdb_file(f_mse.path()).unwrap();
    let processed_mse = ProcessedStructure::from_raw(raw_mse).unwrap();
    let via_processed_mse = extract_f64_backbone(&processed_mse).unwrap();
    let via_direct_mse = load_pdb_f64(f_mse.path()).unwrap();
    assert_eq!(via_processed_mse.bb.len(), 3);
    assert_phi_psi_omega_masks_match(&via_processed_mse, &via_direct_mse, "protein HETATM MSE");
    assert!(via_processed_mse.bb[0].psi.is_some());
    assert!(via_processed_mse.bb[1].phi.is_some());
    assert!(via_processed_mse.bb[1].psi.is_some());
    assert!(via_processed_mse.bb[1].omega.is_some());
    assert!(via_processed_mse.bb[2].phi.is_some());
    assert!(via_processed_mse.bb[2].omega.is_some());
}

#[test]
fn pqr_ter_severs_dihedrals_in_extract_f64_backbone() {
    let pqr_content = "\
ATOM      1  N   ALA A   1       0.000   1.000  -1.000  -0.40  1.80
ATOM      2  CA  ALA A   1       0.000   1.000   0.000   0.10  1.70
ATOM      3  C   ALA A   1       0.000   0.000   0.000   0.50  1.70
ATOM      4  O   ALA A   1      -1.000   0.000   0.000  -0.50  1.50
TER
ATOM      5  N   ALA A   2       1.000   0.000   0.000  -0.40  1.80
ATOM      6  CA  ALA A   2       1.000   0.000   1.000   0.10  1.70
ATOM      7  C   ALA A   2       1.000   1.000   1.000   0.50  1.70
ATOM      8  O   ALA A   2       2.000   1.000   1.000  -0.50  1.50
END
";
    let raw =
        proxide_io::formats::pqr::parse_pqr_reader(std::io::Cursor::new(pqr_content)).unwrap();
    let processed = ProcessedStructure::from_raw(raw).unwrap();
    assert_eq!(processed.ter_positions, vec![1]);
    let backbone = extract_f64_backbone(&processed).unwrap();
    assert_eq!(backbone.bb[0].psi, None);
    assert_eq!(backbone.bb[1].phi, None);
    assert_eq!(backbone.bb[1].omega, None);
}

#[test]
fn deuterated_hetatm_variant_alias_matches_processed_structure() {
    let pdb_content = "\
ATOM      1  N   ALA A   1       0.000   1.000  -1.000  1.00  0.00           N
ATOM      2  CA  ALA A   1       0.000   1.000   0.000  1.00  0.00           C
ATOM      3  C   ALA A   1       0.000   0.000   0.000  1.00  0.00           C
ATOM      4  O   ALA A   1      -1.000   0.000   0.000  1.00  0.00           O
HETATM    5  N   HSD A   2       1.000   0.000   0.000  1.00  0.00           N
HETATM    6  CA  HSD A   2       1.000   0.000   1.000  1.00  0.00           C
HETATM    7  C   HSD A   2       1.000   1.000   1.000  1.00  0.00           C
HETATM    8  O   HSD A   2       2.000   1.000   1.000  1.00  0.00           O
HETATM    9  DE2 HSD A   2       1.500   0.500   2.000  1.00  0.00           D
END
";
    let mut f = NamedTempFile::new().unwrap();
    f.write_all(pdb_content.as_bytes()).unwrap();
    let (raw, _) = proxide_io::formats::pdb::parse_pdb_file(f.path()).unwrap();
    let processed = ProcessedStructure::from_raw(raw).unwrap();
    let via_processed = extract_f64_backbone(&processed).unwrap();
    let via_direct = load_pdb_f64(f.path()).unwrap();

    assert_eq!(via_processed.bb.len(), 2);
    assert_phi_psi_omega_masks_match(&via_processed, &via_direct, "deuterated HETATM HSD");
    assert!(via_processed.bb[0].psi.is_some());
    assert!(via_processed.bb[1].phi.is_some());
    assert!(via_processed.bb[1].omega.is_some());
}

#[test]
fn heavy_water_d2o_and_hdo_treated_as_solvent_like_dod() {
    for solvent_name in ["DOD", "D2O", "HDO"] {
        let pdb_content = format!(
            "\
ATOM      1  N   ALA A   1       0.000   1.000  -1.000  1.00  0.00           N
ATOM      2  CA  ALA A   1       0.000   1.000   0.000  1.00  0.00           C
ATOM      3  C   ALA A   1       0.000   0.000   0.000  1.00  0.00           C
ATOM      4  O   ALA A   1      -1.000   0.000   0.000  1.00  0.00           O
HETATM    5  O   {solvent_name:<3} A   2       5.000   5.000   5.000  1.00  0.00           O
HETATM    6  D1  {solvent_name:<3} A   2       5.900   5.000   5.000  1.00  0.00
ATOM      7  N   ALA A   3       1.000   0.000   0.000  1.00  0.00           N
ATOM      8  CA  ALA A   3       1.000   0.000   1.000  1.00  0.00           C
ATOM      9  C   ALA A   3       1.000   1.000   1.000  1.00  0.00           C
ATOM     10  O   ALA A   3       2.000   1.000   1.000  1.00  0.00           O
END
"
        );
        let mut f = NamedTempFile::new().unwrap();
        f.write_all(pdb_content.as_bytes()).unwrap();
        let (raw, _) = proxide_io::formats::pdb::parse_pdb_file(f.path()).unwrap();
        let processed = ProcessedStructure::from_raw(raw).unwrap();
        let via_processed = extract_f64_backbone(&processed).unwrap();
        let via_direct = load_pdb_f64(f.path()).unwrap();

        assert_eq!(via_processed.bb.len(), 2, "{solvent_name} processed bb len");
        assert_phi_psi_omega_masks_match(&via_processed, &via_direct, solvent_name);
        assert_eq!(via_processed.bb[0].psi, None, "{solvent_name} psi[0]");
        assert_eq!(via_processed.bb[1].phi, None, "{solvent_name} phi[1]");
    }
}
