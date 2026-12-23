use thiserror::Error;

use crate::models::CANONICAL_AA_NAMES;
use proxide_rotlib::RotamerLibrary;

use crate::models::Topology;
use crate::repack::{RepackError, SidechainRepacker};

/// Compute Euclidean distance between two 3D coordinates.
fn euclidean_distance(a: &[f32; 3], b: &[f32; 3]) -> f32 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    (dx * dx + dy * dy + dz * dz).sqrt()
}

#[derive(Debug, Clone)]
pub struct MutationRequest {
    pub chain_id: String,
    pub res_id: i32,
    pub insertion_code: char,
    pub target_aa: String,
}

#[derive(Debug, Clone)]
pub struct MutationReport {
    pub applied: Vec<(String, i32, String, String)>, // chain, res_id, from_aa, to_aa
    pub neighbourhood_repacked: usize,
    pub disulfides_reevaluated: usize, // count of disulfide bonds found
    /// Cysteine renames made by disulfide re-evaluation:
    /// `(chain, res_id, from, to)`. Empty when none were needed.
    pub cysteine_renames: Vec<(String, i32, String, String)>,
}

#[derive(Error, Debug)]
pub enum MutationError {
    #[error("residue {chain}:{res_id} not found")]
    ResidueNotFound { chain: String, res_id: i32 },
    #[error("target AA '{0}' is not a canonical residue")]
    InvalidTargetAa(String),
    #[error("residue {chain}:{res_id} missing backbone anchor {atom}")]
    MissingBackbone {
        chain: String,
        res_id: i32,
        atom: &'static str,
    },
    #[error("rebuild failed: {0}")]
    Rebuild(#[from] RepackError),
    #[error("disulfide re-evaluation failed: {0}")]
    Disulfide(String),
}

pub struct Mutator<'a> {
    topology: &'a mut Topology,
    lib: &'a RotamerLibrary,
    shell_radius: f32,
}

impl<'a> Mutator<'a> {
    pub fn new(topology: &'a mut Topology, lib: &'a RotamerLibrary) -> Self {
        Self {
            topology,
            lib,
            shell_radius: 8.0,
        }
    }

    pub fn with_shell(topology: &'a mut Topology, lib: &'a RotamerLibrary, shell: f32) -> Self {
        Self {
            topology,
            lib,
            shell_radius: shell,
        }
    }

    /// Disulfide pairs by SG-SG distance: any two Cys-family residues with
    /// SG-SG <= 2.5 A, paired greedily closest first, each residue at most once.
    /// Returns `((chain, residue), (chain, residue))` index pairs.
    fn disulfide_pairs(&self) -> Vec<((usize, usize), (usize, usize))> {
        const THRESHOLD: f32 = 2.5;

        let mut sg_residues = Vec::new();
        for (chain_idx, chain) in self.topology.chains.iter().enumerate() {
            for (res_idx, residue) in chain.residues.iter().enumerate() {
                let is_cys_variant = matches!(residue.name.as_str(), "CYS" | "CYH" | "CYM" | "CYX");
                if is_cys_variant {
                    if let Some(sg_atom) = residue.atoms.iter().find(|a| a.name == "SG") {
                        sg_residues.push(((chain_idx, res_idx), sg_atom.coords));
                    }
                }
            }
        }

        let mut candidates = Vec::new();
        for i in 0..sg_residues.len() {
            for j in (i + 1)..sg_residues.len() {
                let distance = euclidean_distance(&sg_residues[i].1, &sg_residues[j].1);
                if distance <= THRESHOLD {
                    candidates.push((sg_residues[i].0, sg_residues[j].0, distance));
                }
            }
        }
        candidates.sort_by(|a, b| a.2.partial_cmp(&b.2).unwrap());

        let mut bonded = std::collections::HashSet::new();
        let mut pairs = Vec::new();
        for (key_i, key_j, _) in candidates {
            if !bonded.contains(&key_i) && !bonded.contains(&key_j) {
                bonded.insert(key_i);
                bonded.insert(key_j);
                pairs.push((key_i, key_j));
            }
        }
        pairs
    }

    /// Re-evaluate disulfides after a mutation.
    ///
    /// SG-SG <= 2.5 A renames both residues to CYX. The only residue renamed
    /// back to CYS is a CYX in `orphan_candidates` (the former partner of a
    /// mutated residue) that is no longer bonded. An unpaired CYM, CYH or CYX
    /// elsewhere is left alone: its name is the caller's choice, not ours.
    /// Returns the bond count and every rename as `(chain, res_id, from, to)`.
    fn reevaluate_disulfides(
        &mut self,
        orphan_candidates: &[(usize, usize)],
    ) -> (usize, Vec<(String, i32, String, String)>) {
        let pairs = self.disulfide_pairs();
        let mut renames = Vec::new();
        let mut bonded = std::collections::HashSet::new();

        for (key_i, key_j) in &pairs {
            for key in [key_i, key_j] {
                bonded.insert(*key);
                let chain = &mut self.topology.chains[key.0];
                let residue = &mut chain.residues[key.1];
                if residue.name != "CYX" {
                    renames.push((
                        chain.id.clone(),
                        residue.res_id,
                        residue.name.clone(),
                        "CYX".to_string(),
                    ));
                    residue.name = "CYX".to_string();
                }
            }
        }

        for key in orphan_candidates {
            let chain = &mut self.topology.chains[key.0];
            let residue = &mut chain.residues[key.1];
            if residue.name == "CYX" && !bonded.contains(key) {
                renames.push((
                    chain.id.clone(),
                    residue.res_id,
                    "CYX".to_string(),
                    "CYS".to_string(),
                ));
                residue.name = "CYS".to_string();
            }
        }

        (pairs.len(), renames)
    }

    pub fn apply(&mut self, requests: &[MutationRequest]) -> Result<MutationReport, MutationError> {
        // Step 0: trivial case
        if requests.is_empty() {
            return Ok(MutationReport {
                applied: vec![],
                neighbourhood_repacked: 0,
                disulfides_reevaluated: 0,
                cysteine_renames: vec![],
            });
        }

        // Step 1: validate all requests upfront
        let mut validated_mutations = Vec::new();
        for req in requests {
            // Check target AA is canonical
            if !CANONICAL_AA_NAMES.contains(&req.target_aa.as_str()) {
                return Err(MutationError::InvalidTargetAa(req.target_aa.clone()));
            }

            // Check target AA has rotlib entry
            if self.lib.sidechain_atom_names(&req.target_aa).is_err() {
                return Err(MutationError::InvalidTargetAa(req.target_aa.clone()));
            }

            // Find residue in topology
            let (chain_idx, res_idx) = self
                .topology
                .chains
                .iter()
                .enumerate()
                .find_map(|(c_idx, chain)| {
                    if chain.id == req.chain_id {
                        chain
                            .residues
                            .iter()
                            .enumerate()
                            .find_map(|(r_idx, residue)| {
                                if residue.res_id == req.res_id
                                    && residue.insertion_code == req.insertion_code
                                {
                                    Some((c_idx, r_idx))
                                } else {
                                    None
                                }
                            })
                    } else {
                        None
                    }
                })
                .ok_or(MutationError::ResidueNotFound {
                    chain: req.chain_id.clone(),
                    res_id: req.res_id,
                })?;

            // Check for backbone atoms N, CA, C, O
            let residue = &self.topology.chains[chain_idx].residues[res_idx];
            for backbone_atom in &["N", "CA", "C", "O"] {
                if !residue.atoms.iter().any(|a| a.name == *backbone_atom) {
                    return Err(MutationError::MissingBackbone {
                        chain: req.chain_id.clone(),
                        res_id: req.res_id,
                        atom: backbone_atom,
                    });
                }
            }

            validated_mutations.push((req.clone(), chain_idx, res_idx));
        }

        // Disulfide partners of the residues about to change. If the partner
        // is not bonded again afterwards, it is a CYX with no bond.
        let before_pairs = self.disulfide_pairs();
        let mut orphan_candidates = Vec::new();
        for (_, chain_idx, res_idx) in &validated_mutations {
            let key = (*chain_idx, *res_idx);
            for (a, b) in &before_pairs {
                if *a == key {
                    orphan_candidates.push(*b);
                } else if *b == key {
                    orphan_candidates.push(*a);
                }
            }
        }

        // Step 2: apply name changes
        let mut applied_log = Vec::new();
        for (req, chain_idx, res_idx) in &validated_mutations {
            let old_aa = self.topology.chains[*chain_idx].residues[*res_idx]
                .name
                .clone();
            self.topology.chains[*chain_idx].residues[*res_idx].name = req.target_aa.clone();
            applied_log.push((
                req.chain_id.clone(),
                req.res_id,
                old_aa,
                req.target_aa.clone(),
            ));
        }

        // Step 3: rebuild sidechains
        let mut repacker = SidechainRepacker::new(&mut *self.topology, self.lib);
        for (req, _chain_idx, _res_idx) in &validated_mutations {
            repacker.rebuild_residue(&req.chain_id, req.res_id, req.insertion_code)?;
        }

        // Step 4: repack neighbourhood
        let targets: Vec<(String, i32, char)> = validated_mutations
            .iter()
            .map(|(req, _, _)| (req.chain_id.clone(), req.res_id, req.insertion_code))
            .collect();
        let neighbourhood_count = targets.len();
        repacker.repack_neighbourhood(&targets, self.shell_radius)?;

        // Step 5: re-evaluate disulfides via SG-SG distance
        let (disulfides_found, cysteine_renames) = self.reevaluate_disulfides(&orphan_candidates);

        // Step 6: build report
        Ok(MutationReport {
            applied: applied_log,
            neighbourhood_repacked: neighbourhood_count,
            disulfides_reevaluated: disulfides_found,
            cysteine_renames,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::{Atom, Chain, Residue};

    fn make_test_topology() -> Topology {
        // Simple 2-residue topology: A:1 ALA and A:2 ALA
        let residue_1 = Residue {
            name: "ALA".to_string(),
            res_id: 1,
            insertion_code: ' ',
            atoms: vec![
                Atom {
                    name: "N".to_string(),
                    element: "N".to_string(),
                    coords: [0.0, 0.0, 0.0],
                    alt_loc: ' ',
                    serial: 1,
                    b_factor: 0.0,
                    occupancy: 1.0,
                    is_hetatm: false,
                },
                Atom {
                    name: "CA".to_string(),
                    element: "C".to_string(),
                    coords: [1.5, 0.0, 0.0],
                    alt_loc: ' ',
                    serial: 2,
                    b_factor: 0.0,
                    occupancy: 1.0,
                    is_hetatm: false,
                },
                Atom {
                    name: "C".to_string(),
                    element: "C".to_string(),
                    coords: [2.5, 1.0, 0.0],
                    alt_loc: ' ',
                    serial: 3,
                    b_factor: 0.0,
                    occupancy: 1.0,
                    is_hetatm: false,
                },
                Atom {
                    name: "O".to_string(),
                    element: "O".to_string(),
                    coords: [2.5, 2.0, 0.0],
                    alt_loc: ' ',
                    serial: 4,
                    b_factor: 0.0,
                    occupancy: 1.0,
                    is_hetatm: false,
                },
                Atom {
                    name: "CB".to_string(),
                    element: "C".to_string(),
                    coords: [1.5, 1.0, 1.0],
                    alt_loc: ' ',
                    serial: 5,
                    b_factor: 0.0,
                    occupancy: 1.0,
                    is_hetatm: false,
                },
            ],
        };

        let residue_2 = Residue {
            name: "ALA".to_string(),
            res_id: 2,
            insertion_code: ' ',
            atoms: vec![
                Atom {
                    name: "N".to_string(),
                    element: "N".to_string(),
                    coords: [3.5, 1.0, 0.0],
                    alt_loc: ' ',
                    serial: 6,
                    b_factor: 0.0,
                    occupancy: 1.0,
                    is_hetatm: false,
                },
                Atom {
                    name: "CA".to_string(),
                    element: "C".to_string(),
                    coords: [4.5, 1.0, 0.0],
                    alt_loc: ' ',
                    serial: 7,
                    b_factor: 0.0,
                    occupancy: 1.0,
                    is_hetatm: false,
                },
                Atom {
                    name: "C".to_string(),
                    element: "C".to_string(),
                    coords: [5.5, 1.0, 0.0],
                    alt_loc: ' ',
                    serial: 8,
                    b_factor: 0.0,
                    occupancy: 1.0,
                    is_hetatm: false,
                },
                Atom {
                    name: "O".to_string(),
                    element: "O".to_string(),
                    coords: [5.5, 2.0, 0.0],
                    alt_loc: ' ',
                    serial: 9,
                    b_factor: 0.0,
                    occupancy: 1.0,
                    is_hetatm: false,
                },
                Atom {
                    name: "CB".to_string(),
                    element: "C".to_string(),
                    coords: [4.5, 1.0, 1.0],
                    alt_loc: ' ',
                    serial: 10,
                    b_factor: 0.0,
                    occupancy: 1.0,
                    is_hetatm: false,
                },
            ],
        };

        let chain = Chain {
            id: "A".to_string(),
            residues: vec![residue_1, residue_2],
        };

        Topology {
            chains: vec![chain],
        }
    }

    #[derive(Debug)]
    enum RotlibLoadResult {
        Loaded(RotamerLibrary),
        NotConfigured(String),
        Failed(String),
    }

    fn classify_rotlib_load(paths: &[std::path::PathBuf]) -> RotlibLoadResult {
        for path in paths {
            if path.exists() {
                return match RotamerLibrary::load_pb_zst(path) {
                    Ok(lib) => RotlibLoadResult::Loaded(lib),
                    Err(err) => RotlibLoadResult::Failed(format!(
                        "Failed to load rotlib from {}: {err}",
                        path.display()
                    )),
                };
            }
        }
        RotlibLoadResult::NotConfigured(
            "data/rotlibs/proxide-rotlib-dunbrack2010-ccd.pb.zst not found".to_string(),
        )
    }

    /// Load the committed workspace Dunbrack 2010 rotamer library from
    /// `data/rotlibs/proxide-rotlib-dunbrack2010-ccd.pb.zst` via a
    /// `CARGO_MANIFEST_DIR`-relative path, panicking loudly if the asset is
    /// missing or corrupt (never silently skipping).
    fn require_rotlib() -> &'static RotamerLibrary {
        static ROTLIB: std::sync::OnceLock<RotamerLibrary> = std::sync::OnceLock::new();
        ROTLIB.get_or_init(|| {
            let manifest_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
            let path = manifest_dir
                .parent()
                .unwrap()
                .parent()
                .unwrap()
                .join("data/rotlibs/proxide-rotlib-dunbrack2010-ccd.pb.zst");
            match classify_rotlib_load(std::slice::from_ref(&path)) {
                RotlibLoadResult::Loaded(lib) => lib,
                RotlibLoadResult::NotConfigured(msg) => panic!(
                    "Rotamer library not found at {} ({msg}). The file is committed in plain git; \
                     verify your checkout is complete.",
                    path.display()
                ),
                RotlibLoadResult::Failed(err) => {
                    panic!("CORRUPT ROTAMER LIBRARY ASSET at {}: {err}", path.display())
                }
            }
        })
    }

    #[test]
    fn corrupt_rotlib_archive_is_failed_not_skipped() {
        let dir = std::env::temp_dir().join(format!(
            "proxide-f6-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let corrupt = dir.join("corrupt.pb.zst");
        std::fs::write(&corrupt, b"this is not a zstd frame").unwrap();
        let missing = dir.join("missing.pb.zst");
        let corrupt_result = classify_rotlib_load(std::slice::from_ref(&corrupt));
        let missing_result = classify_rotlib_load(std::slice::from_ref(&missing));
        let _ = std::fs::remove_dir_all(&dir);
        assert!(
            matches!(missing_result, RotlibLoadResult::NotConfigured(_)),
            "a missing archive is NotConfigured, got {missing_result:?}"
        );
        assert!(
            matches!(corrupt_result, RotlibLoadResult::Failed(_)),
            "a corrupt archive must be Failed, not a skip, got {corrupt_result:?}"
        );
    }

    #[test]
    fn apply_empty_returns_ok() {
        let mut topology = make_test_topology();
        let lib = require_rotlib();
        let mut mutator = Mutator::new(&mut topology, lib);
        let requests = vec![];
        let result = mutator.apply(&requests);
        assert!(result.is_ok());
        let report = result.unwrap();
        assert_eq!(report.applied.len(), 0);
        assert_eq!(report.neighbourhood_repacked, 0);
        assert_eq!(report.disulfides_reevaluated, 0);
    }

    #[test]
    fn apply_invalid_target_aa_returns_error() {
        let mut topology = make_test_topology();
        let lib = require_rotlib();
        let mut mutator = Mutator::new(&mut topology, lib);
        let requests = vec![MutationRequest {
            chain_id: "A".to_string(),
            res_id: 1,
            insertion_code: ' ',
            target_aa: "XYZ".to_string(),
        }];
        let result = mutator.apply(&requests);
        assert!(result.is_err());
        if let Err(MutationError::InvalidTargetAa(aa)) = result {
            assert_eq!(aa, "XYZ");
        } else {
            panic!("Expected InvalidTargetAa error");
        }
    }

    #[test]
    fn apply_missing_residue_returns_error() {
        let mut topology = make_test_topology();
        let lib = require_rotlib();
        let mut mutator = Mutator::new(&mut topology, lib);
        let requests = vec![MutationRequest {
            chain_id: "A".to_string(),
            res_id: 999,
            insertion_code: ' ',
            target_aa: "LEU".to_string(),
        }];
        let result = mutator.apply(&requests);
        assert!(result.is_err());
        if let Err(MutationError::ResidueNotFound { chain, res_id }) = result {
            assert_eq!(chain, "A");
            assert_eq!(res_id, 999);
        } else {
            panic!("Expected ResidueNotFound error");
        }
    }

    #[test]
    fn apply_missing_backbone_returns_error() {
        let mut topology = Topology {
            chains: vec![Chain {
                id: "A".to_string(),
                residues: vec![Residue {
                    name: "ALA".to_string(),
                    res_id: 1,
                    insertion_code: ' ',
                    atoms: vec![
                        Atom {
                            name: "CA".to_string(), // Missing N
                            element: "C".to_string(),
                            coords: [1.5, 0.0, 0.0],
                            alt_loc: ' ',
                            serial: 1,
                            b_factor: 0.0,
                            occupancy: 1.0,
                            is_hetatm: false,
                        },
                        Atom {
                            name: "C".to_string(),
                            element: "C".to_string(),
                            coords: [2.5, 1.0, 0.0],
                            alt_loc: ' ',
                            serial: 2,
                            b_factor: 0.0,
                            occupancy: 1.0,
                            is_hetatm: false,
                        },
                        Atom {
                            name: "O".to_string(),
                            element: "O".to_string(),
                            coords: [2.5, 2.0, 0.0],
                            alt_loc: ' ',
                            serial: 3,
                            b_factor: 0.0,
                            occupancy: 1.0,
                            is_hetatm: false,
                        },
                    ],
                }],
            }],
        };
        let lib = require_rotlib();
        let mut mutator = Mutator::new(&mut topology, lib);
        let requests = vec![MutationRequest {
            chain_id: "A".to_string(),
            res_id: 1,
            insertion_code: ' ',
            target_aa: "LEU".to_string(),
        }];
        let result = mutator.apply(&requests);
        assert!(result.is_err());
        if let Err(MutationError::MissingBackbone {
            chain,
            res_id,
            atom,
        }) = result
        {
            assert_eq!(chain, "A");
            assert_eq!(res_id, 1);
            assert_eq!(atom, "N");
        } else {
            panic!("Expected MissingBackbone error, got {:?}", result);
        }
    }

    #[test]
    fn apply_ala_to_leu_rebuilds_sidechain() {
        let mut topology = make_test_topology();
        let lib = require_rotlib();
        let mut mutator = Mutator::new(&mut topology, lib);
        let requests = vec![MutationRequest {
            chain_id: "A".to_string(),
            res_id: 1,
            insertion_code: ' ',
            target_aa: "LEU".to_string(),
        }];
        let result = mutator.apply(&requests);
        assert!(result.is_ok());
        let report = result.unwrap();
        assert_eq!(report.applied.len(), 1);
        assert_eq!(report.applied[0].2, "ALA"); // from_aa
        assert_eq!(report.applied[0].3, "LEU"); // to_aa
                                                // Check that residue name was updated
        let residue = &topology.chains[0].residues[0];
        assert_eq!(residue.name, "LEU");
    }

    #[test]
    fn canonical_aa_names_accessible() {
        assert!(CANONICAL_AA_NAMES.contains(&"ALA"));
        assert!(CANONICAL_AA_NAMES.contains(&"TYR"));
        assert!(CANONICAL_AA_NAMES.contains(&"CYS"));
        assert!(CANONICAL_AA_NAMES.contains(&"CYX"));
        assert!(!CANONICAL_AA_NAMES.contains(&"NOTANAA"));
    }

    #[test]
    fn mutation_error_display() {
        let err = MutationError::InvalidTargetAa("XYZ".to_string());
        assert!(err.to_string().contains("XYZ"));
    }

    #[test]
    fn sg_sg_within_threshold_becomes_cyx() {
        // Two CYS residues with SG atoms 2.0 Å apart → both renamed to CYX
        let mut topology = Topology {
            chains: vec![Chain {
                id: "A".to_string(),
                residues: vec![
                    Residue {
                        name: "CYS".to_string(),
                        res_id: 1,
                        insertion_code: ' ',
                        atoms: vec![
                            Atom {
                                name: "N".to_string(),
                                element: "N".to_string(),
                                coords: [0.0, 0.0, 0.0],
                                alt_loc: ' ',
                                serial: 1,
                                b_factor: 0.0,
                                occupancy: 1.0,
                                is_hetatm: false,
                            },
                            Atom {
                                name: "CA".to_string(),
                                element: "C".to_string(),
                                coords: [1.5, 0.0, 0.0],
                                alt_loc: ' ',
                                serial: 2,
                                b_factor: 0.0,
                                occupancy: 1.0,
                                is_hetatm: false,
                            },
                            Atom {
                                name: "C".to_string(),
                                element: "C".to_string(),
                                coords: [2.5, 1.0, 0.0],
                                alt_loc: ' ',
                                serial: 3,
                                b_factor: 0.0,
                                occupancy: 1.0,
                                is_hetatm: false,
                            },
                            Atom {
                                name: "O".to_string(),
                                element: "O".to_string(),
                                coords: [2.5, 2.0, 0.0],
                                alt_loc: ' ',
                                serial: 4,
                                b_factor: 0.0,
                                occupancy: 1.0,
                                is_hetatm: false,
                            },
                            Atom {
                                name: "SG".to_string(),
                                element: "S".to_string(),
                                coords: [0.0, 0.0, 0.0],
                                alt_loc: ' ',
                                serial: 5,
                                b_factor: 0.0,
                                occupancy: 1.0,
                                is_hetatm: false,
                            },
                        ],
                    },
                    Residue {
                        name: "CYS".to_string(),
                        res_id: 2,
                        insertion_code: ' ',
                        atoms: vec![
                            Atom {
                                name: "N".to_string(),
                                element: "N".to_string(),
                                coords: [3.5, 1.0, 0.0],
                                alt_loc: ' ',
                                serial: 6,
                                b_factor: 0.0,
                                occupancy: 1.0,
                                is_hetatm: false,
                            },
                            Atom {
                                name: "CA".to_string(),
                                element: "C".to_string(),
                                coords: [4.5, 1.0, 0.0],
                                alt_loc: ' ',
                                serial: 7,
                                b_factor: 0.0,
                                occupancy: 1.0,
                                is_hetatm: false,
                            },
                            Atom {
                                name: "C".to_string(),
                                element: "C".to_string(),
                                coords: [5.5, 1.0, 0.0],
                                alt_loc: ' ',
                                serial: 8,
                                b_factor: 0.0,
                                occupancy: 1.0,
                                is_hetatm: false,
                            },
                            Atom {
                                name: "O".to_string(),
                                element: "O".to_string(),
                                coords: [5.5, 2.0, 0.0],
                                alt_loc: ' ',
                                serial: 9,
                                b_factor: 0.0,
                                occupancy: 1.0,
                                is_hetatm: false,
                            },
                            Atom {
                                name: "SG".to_string(),
                                element: "S".to_string(),
                                coords: [2.0, 0.0, 0.0],
                                alt_loc: ' ',
                                serial: 10,
                                b_factor: 0.0,
                                occupancy: 1.0,
                                is_hetatm: false,
                            },
                        ],
                    },
                ],
            }],
        };

        let lib = require_rotlib();
        let mut mutator = Mutator::new(&mut topology, lib);
        let (count, _renames) = mutator.reevaluate_disulfides(&[]);

        // Should have found 1 disulfide bond
        assert_eq!(count, 1);
        // Both residues should be renamed to CYX
        assert_eq!(topology.chains[0].residues[0].name, "CYX");
        assert_eq!(topology.chains[0].residues[1].name, "CYX");
    }

    #[test]
    fn sg_sg_outside_threshold_stays_cys() {
        // Two CYS residues with SG atoms 5.0 Å apart → stay CYS
        let mut topology = Topology {
            chains: vec![Chain {
                id: "A".to_string(),
                residues: vec![
                    Residue {
                        name: "CYS".to_string(),
                        res_id: 1,
                        insertion_code: ' ',
                        atoms: vec![
                            Atom {
                                name: "N".to_string(),
                                element: "N".to_string(),
                                coords: [0.0, 0.0, 0.0],
                                alt_loc: ' ',
                                serial: 1,
                                b_factor: 0.0,
                                occupancy: 1.0,
                                is_hetatm: false,
                            },
                            Atom {
                                name: "CA".to_string(),
                                element: "C".to_string(),
                                coords: [1.5, 0.0, 0.0],
                                alt_loc: ' ',
                                serial: 2,
                                b_factor: 0.0,
                                occupancy: 1.0,
                                is_hetatm: false,
                            },
                            Atom {
                                name: "C".to_string(),
                                element: "C".to_string(),
                                coords: [2.5, 1.0, 0.0],
                                alt_loc: ' ',
                                serial: 3,
                                b_factor: 0.0,
                                occupancy: 1.0,
                                is_hetatm: false,
                            },
                            Atom {
                                name: "O".to_string(),
                                element: "O".to_string(),
                                coords: [2.5, 2.0, 0.0],
                                alt_loc: ' ',
                                serial: 4,
                                b_factor: 0.0,
                                occupancy: 1.0,
                                is_hetatm: false,
                            },
                            Atom {
                                name: "SG".to_string(),
                                element: "S".to_string(),
                                coords: [0.0, 0.0, 0.0],
                                alt_loc: ' ',
                                serial: 5,
                                b_factor: 0.0,
                                occupancy: 1.0,
                                is_hetatm: false,
                            },
                        ],
                    },
                    Residue {
                        name: "CYS".to_string(),
                        res_id: 2,
                        insertion_code: ' ',
                        atoms: vec![
                            Atom {
                                name: "N".to_string(),
                                element: "N".to_string(),
                                coords: [3.5, 1.0, 0.0],
                                alt_loc: ' ',
                                serial: 6,
                                b_factor: 0.0,
                                occupancy: 1.0,
                                is_hetatm: false,
                            },
                            Atom {
                                name: "CA".to_string(),
                                element: "C".to_string(),
                                coords: [4.5, 1.0, 0.0],
                                alt_loc: ' ',
                                serial: 7,
                                b_factor: 0.0,
                                occupancy: 1.0,
                                is_hetatm: false,
                            },
                            Atom {
                                name: "C".to_string(),
                                element: "C".to_string(),
                                coords: [5.5, 1.0, 0.0],
                                alt_loc: ' ',
                                serial: 8,
                                b_factor: 0.0,
                                occupancy: 1.0,
                                is_hetatm: false,
                            },
                            Atom {
                                name: "O".to_string(),
                                element: "O".to_string(),
                                coords: [5.5, 2.0, 0.0],
                                alt_loc: ' ',
                                serial: 9,
                                b_factor: 0.0,
                                occupancy: 1.0,
                                is_hetatm: false,
                            },
                            Atom {
                                name: "SG".to_string(),
                                element: "S".to_string(),
                                coords: [5.0, 0.0, 0.0],
                                alt_loc: ' ',
                                serial: 10,
                                b_factor: 0.0,
                                occupancy: 1.0,
                                is_hetatm: false,
                            },
                        ],
                    },
                ],
            }],
        };

        let lib = require_rotlib();
        let mut mutator = Mutator::new(&mut topology, lib);
        let (count, _renames) = mutator.reevaluate_disulfides(&[]);

        // Should have found 0 disulfide bonds
        assert_eq!(count, 0);
        // Both residues should still be CYS
        assert_eq!(topology.chains[0].residues[0].name, "CYS");
        assert_eq!(topology.chains[0].residues[1].name, "CYS");
    }

    #[test]
    fn unpaired_orphaned_cyx_renamed_to_cys() {
        // One CYX residue alone (no partner within 2.5 Å) that the caller names as
        // having lost its partner → renamed to CYS and the rename is reported
        let mut topology = Topology {
            chains: vec![Chain {
                id: "A".to_string(),
                residues: vec![Residue {
                    name: "CYX".to_string(),
                    res_id: 1,
                    insertion_code: ' ',
                    atoms: vec![
                        Atom {
                            name: "N".to_string(),
                            element: "N".to_string(),
                            coords: [0.0, 0.0, 0.0],
                            alt_loc: ' ',
                            serial: 1,
                            b_factor: 0.0,
                            occupancy: 1.0,
                            is_hetatm: false,
                        },
                        Atom {
                            name: "CA".to_string(),
                            element: "C".to_string(),
                            coords: [1.5, 0.0, 0.0],
                            alt_loc: ' ',
                            serial: 2,
                            b_factor: 0.0,
                            occupancy: 1.0,
                            is_hetatm: false,
                        },
                        Atom {
                            name: "C".to_string(),
                            element: "C".to_string(),
                            coords: [2.5, 1.0, 0.0],
                            alt_loc: ' ',
                            serial: 3,
                            b_factor: 0.0,
                            occupancy: 1.0,
                            is_hetatm: false,
                        },
                        Atom {
                            name: "O".to_string(),
                            element: "O".to_string(),
                            coords: [2.5, 2.0, 0.0],
                            alt_loc: ' ',
                            serial: 4,
                            b_factor: 0.0,
                            occupancy: 1.0,
                            is_hetatm: false,
                        },
                        Atom {
                            name: "SG".to_string(),
                            element: "S".to_string(),
                            coords: [0.0, 0.0, 0.0],
                            alt_loc: ' ',
                            serial: 5,
                            b_factor: 0.0,
                            occupancy: 1.0,
                            is_hetatm: false,
                        },
                    ],
                }],
            }],
        };

        let lib = require_rotlib();
        let mut mutator = Mutator::new(&mut topology, lib);
        let (count, renames) = mutator.reevaluate_disulfides(&[(0, 0)]);

        // Should have found 0 disulfide bonds
        assert_eq!(count, 0);
        // The orphaned CYX is renamed back to CYS
        assert_eq!(topology.chains[0].residues[0].name, "CYS");
        assert_eq!(
            renames,
            vec![("A".to_string(), 1, "CYX".to_string(), "CYS".to_string())]
        );
    }

    #[test]
    fn missing_sg_atom_treated_as_free_thiol() {
        // CYS residue with no SG atom → remains CYS (no panic)
        let mut topology = Topology {
            chains: vec![Chain {
                id: "A".to_string(),
                residues: vec![Residue {
                    name: "CYS".to_string(),
                    res_id: 1,
                    insertion_code: ' ',
                    atoms: vec![
                        Atom {
                            name: "N".to_string(),
                            element: "N".to_string(),
                            coords: [0.0, 0.0, 0.0],
                            alt_loc: ' ',
                            serial: 1,
                            b_factor: 0.0,
                            occupancy: 1.0,
                            is_hetatm: false,
                        },
                        Atom {
                            name: "CA".to_string(),
                            element: "C".to_string(),
                            coords: [1.5, 0.0, 0.0],
                            alt_loc: ' ',
                            serial: 2,
                            b_factor: 0.0,
                            occupancy: 1.0,
                            is_hetatm: false,
                        },
                        Atom {
                            name: "C".to_string(),
                            element: "C".to_string(),
                            coords: [2.5, 1.0, 0.0],
                            alt_loc: ' ',
                            serial: 3,
                            b_factor: 0.0,
                            occupancy: 1.0,
                            is_hetatm: false,
                        },
                        Atom {
                            name: "O".to_string(),
                            element: "O".to_string(),
                            coords: [2.5, 2.0, 0.0],
                            alt_loc: ' ',
                            serial: 4,
                            b_factor: 0.0,
                            occupancy: 1.0,
                            is_hetatm: false,
                        },
                        // Missing SG atom!
                    ],
                }],
            }],
        };

        let lib = require_rotlib();
        let mut mutator = Mutator::new(&mut topology, lib);
        let (count, _renames) = mutator.reevaluate_disulfides(&[]);

        // Should not panic and should find 0 disulfides
        assert_eq!(count, 0);
        // Residue should still be CYS
        assert_eq!(topology.chains[0].residues[0].name, "CYS");
    }

    /// Three-residue topology: A:1 CYX and A:2 CYS disulfide-bonded (SG 1.5 A
    /// apart), A:3 `free_name` with a far-away SG. Residue 2 is mutated by tests.
    fn cys_topology(free_name: &str) -> Topology {
        let mut topology = make_test_topology();
        let sg = |x: f32, y: f32| Atom {
            name: "SG".to_string(),
            element: "S".to_string(),
            coords: [x, y, 0.0],
            alt_loc: ' ',
            serial: 99,
            b_factor: 0.0,
            occupancy: 1.0,
            is_hetatm: false,
        };
        let mut third = topology.chains[0].residues[0].clone();
        third.res_id = 3;
        for atom in &mut third.atoms {
            atom.coords[0] += 40.0;
        }
        third.name = free_name.to_string();
        third.atoms.push(sg(40.0, 3.0));
        let residues = &mut topology.chains[0].residues;
        residues[0].name = "CYX".to_string();
        residues[0].atoms.push(sg(3.0, 0.0));
        residues[1].name = "CYS".to_string();
        residues[1].atoms.push(sg(3.0, 1.5));
        residues.push(third);
        topology
    }

    fn mutate_res2_to_ala(topology: &mut Topology) -> MutationReport {
        let lib = require_rotlib();
        Mutator::new(topology, lib)
            .apply(&[MutationRequest {
                chain_id: "A".to_string(),
                res_id: 2,
                insertion_code: ' ',
                target_aa: "ALA".to_string(),
            }])
            .expect("mutation")
    }

    #[test]
    fn sp_fr7_mutation_leaves_unpaired_cym_alone() {
        let mut topology = cys_topology("CYM");
        let report = mutate_res2_to_ala(&mut topology);
        let names: Vec<&str> = topology.chains[0]
            .residues
            .iter()
            .map(|r| r.name.as_str())
            .collect();
        // The mutated partner is gone, so A:1 loses its bond and is reset; the
        // thiolate A:3 is not ours to rename.
        assert_eq!(names, ["CYS", "ALA", "CYM"]);
        assert_eq!(
            report.cysteine_renames,
            vec![("A".to_string(), 1, "CYX".to_string(), "CYS".to_string())]
        );
    }

    #[test]
    fn sp_fr7_mutation_leaves_unrelated_cyx_and_cyh_alone() {
        for name in ["CYX", "CYH"] {
            let mut topology = cys_topology(name);
            let report = mutate_res2_to_ala(&mut topology);
            assert_eq!(topology.chains[0].residues[2].name, name);
            assert!(
                report.cysteine_renames.iter().all(|r| r.1 != 3),
                "{:?}",
                report.cysteine_renames
            );
        }
    }
}
