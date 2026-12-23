use crate::models::{Residue, Topology};
use crate::prepared::ResidueRef;
use crate::propka_wrap::{self, PkaTable, PropkaCommand, PropkaError, SIDE_CHAIN_GROUPS};
use crate::repack::base_residue_name;
use log::warn;
use thiserror::Error;

/// Error type for protonation state assignment.
#[derive(Error, Debug)]
pub enum ProtonationStateError {
    #[error("propka error: {0}")]
    Propka(#[from] PropkaError),

    #[error("IO error during PROPKA run: {0}")]
    Io(#[from] std::io::Error),

    /// The structure cannot be written in the fixed columns PROPKA reads.
    #[error("structure does not fit the PDB columns PROPKA reads: {0}")]
    TempPdb(String),

    /// The pH is NaN or infinite. Checked before PROPKA3 is run.
    #[error("pH {ph} is not a finite number")]
    NonFinitePh { ph: f32 },

    /// PROPKA3 is not installed, so only the fixed pH-7.4 rules are available,
    /// and the requested pH is not 7.4.
    #[error(
        "pH {ph} was requested but PROPKA3 is not installed; the rule-based fallback only \
         implements pH {FALLBACK_PH}. Install PROPKA3 or request pH {FALLBACK_PH}"
    )]
    PhNeedsPropka { ph: f32 },
}

/// A residue renamed by the protonation step: `(chain, res_id, insertion_code, name)`.
pub type RenamedResidue = (String, i32, char, String);

/// The only pH the rule-based fallback (no PROPKA3) can assign names for.
pub const FALLBACK_PH: f32 = 7.4;

/// Report of protonation state changes applied.
#[derive(Debug, Clone)]
pub struct ProtonationReport {
    /// `(chain_id, res_id, insertion_code, new_res_name)` for renamed residues
    pub renamed: Vec<RenamedResidue>,
    /// Whether PROPKA3 was actually used (vs. fallback)
    pub used_propka: bool,
    /// Titratable side chains PROPKA3 printed no pKa row for. They keep their
    /// name. Empty when PROPKA3 was not used.
    pub unassigned: Vec<ResidueRef>,
}

/// Chain letters used in the PDB written for PROPKA, one per chain in order.
const TEMP_CHAIN_LETTERS: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";

/// The PDB written for PROPKA, and the key of each residue in PROPKA's table.
struct TempStructure {
    pdb: String,
    /// `keys[chain][residue]` is `(chain letter, residue number)` in the PDB.
    keys: Vec<Vec<(String, i32)>>,
}

/// Sanitizer for pH-dependent protonation state assignment.
///
/// Wraps PROPKA3 (if available) to assign AMBER-style protonation state residue names.
/// Falls back to fixed pH-7.4 rules if PROPKA3 is not installed.
pub struct ProtonationStateSanitizer<'a> {
    topology: &'a mut Topology,
    ph: f32,
    command: PropkaCommand,
}

impl<'a> ProtonationStateSanitizer<'a> {
    /// Create a new protonation state sanitizer at the given pH.
    pub fn new(topology: &'a mut Topology, ph: f32) -> Self {
        Self {
            topology,
            ph,
            command: PropkaCommand::default(),
        }
    }

    /// Run this program instead of `propka3`.
    pub(crate) fn with_command(mut self, command: PropkaCommand) -> Self {
        self.command = command;
        self
    }

    /// Run protonation state assignment.
    ///
    /// Writes the topology to PDB text, calls PROPKA3 if available,
    /// or falls back to fixed pH-7.4 rules. Returns a report of changes.
    pub fn run(&mut self) -> Result<ProtonationReport, ProtonationStateError> {
        // Before PROPKA is run, and whether or not it is installed. `!(..)` also
        // catches NaN, which compares false with everything.
        if !self.ph.is_finite() {
            return Err(ProtonationStateError::NonFinitePh { ph: self.ph });
        }

        let structure = self.temp_structure()?;
        match propka_wrap::run_propka(&self.command, &structure.pdb, self.ph) {
            Ok(pka_table) => {
                let (renamed, unassigned) = self.assign_by_pka(&pka_table, &structure.keys);
                Ok(ProtonationReport {
                    renamed,
                    used_propka: true,
                    unassigned,
                })
            }
            Err(PropkaError::NotInstalled) => {
                // PROPKA3 not on PATH; the fixed rules are only valid at pH 7.4.
                // Anything else would silently certify a pH that was never used.
                // The pH is finite here (checked above).
                if (self.ph - FALLBACK_PH).abs() > 1e-6 {
                    return Err(ProtonationStateError::PhNeedsPropka { ph: self.ph });
                }
                warn!("PROPKA3 not found; using fixed pH-7.4 protonation rules");

                let renamed = self.assign_fixed_ph_7_4()?;
                Ok(ProtonationReport {
                    renamed,
                    used_propka: false,
                    unassigned: Vec::new(),
                })
            }
            // PROPKA3 was found but failed; hard error
            Err(e) => Err(ProtonationStateError::Propka(e)),
        }
    }

    /// Write the topology as PDB text for PROPKA.
    ///
    /// Chain `i` gets the `i`-th letter of [`TEMP_CHAIN_LETTERS`], and residues
    /// are numbered 1, 2, ... across all chains. Original chain ids, residue
    /// numbers and insertion codes are not written, so any of them is accepted.
    /// Residue numbers and atom serials must fit the PDB columns, else this is
    /// an error.
    fn temp_structure(&self) -> Result<TempStructure, ProtonationStateError> {
        if self.topology.chains.len() > TEMP_CHAIN_LETTERS.len() {
            return Err(ProtonationStateError::TempPdb(format!(
                "{} chains, at most {} fit",
                self.topology.chains.len(),
                TEMP_CHAIN_LETTERS.len()
            )));
        }
        let residues: usize = self.topology.chains.iter().map(|c| c.residues.len()).sum();
        if residues > 9999 {
            return Err(ProtonationStateError::TempPdb(format!(
                "{residues} residues, at most 9999 fit"
            )));
        }

        let mut pdb = String::from("REMARK  Temporary PDB for PROPKA3 pKa prediction\n");
        let mut keys = Vec::with_capacity(self.topology.chains.len());
        let mut serial: usize = 0;
        let mut number: i32 = 0;
        for (chain_index, chain) in self.topology.chains.iter().enumerate() {
            let letter = (TEMP_CHAIN_LETTERS[chain_index] as char).to_string();
            let mut chain_keys = Vec::with_capacity(chain.residues.len());
            for residue in &chain.residues {
                number += 1;
                chain_keys.push((letter.clone(), number));
                for atom in &residue.atoms {
                    serial += 1;
                    pdb.push_str(&pdb_atom_line(serial, atom, residue, &letter, number)?);
                }
            }
            keys.push(chain_keys);
            pdb.push_str("TER\n");
        }
        pdb.push_str("END\n");
        Ok(TempStructure { pdb, keys })
    }

    /// Assign protonation states from the pKa rows.
    ///
    /// A residue takes the row at its own key, and only when the row's group is
    /// the residue's own group. A bonded cysteine (pKa 99.99) keeps its name. A
    /// titratable side chain with no matching row keeps its name and is listed.
    fn assign_by_pka(
        &mut self,
        pka_table: &PkaTable,
        keys: &[Vec<(String, i32)>],
    ) -> (Vec<RenamedResidue>, Vec<ResidueRef>) {
        let mut renamed = Vec::new();
        let mut unassigned = Vec::new();

        for (chain, chain_keys) in self.topology.chains.iter_mut().zip(keys) {
            let chain_id = chain.id.clone();
            for (residue, key) in chain.residues.iter_mut().zip(chain_keys) {
                let group = base_residue_name(&residue.name);
                let row = pka_table
                    .get(key)
                    .filter(|row| row.group == group && SIDE_CHAIN_GROUPS.contains(&group));
                let Some(row) = row else {
                    if is_titratable(&residue.name) {
                        unassigned.push(ResidueRef::new(&chain_id, residue));
                    }
                    continue;
                };
                // PROPKA prints 99.99 for a cysteine bonded to another SG. That
                // row means bonded, not a pKa, and never a rename.
                if residue.name == "CYS" && row.pka == 99.99 {
                    continue;
                }
                let protonated = self.ph < row.pka;
                let new_name = match residue.name.as_str() {
                    "HIS" => {
                        // pH < pKa => doubly-protonated HIP (+1). Neutral HIS defaults
                        // to HIE (Nepsilon2-H, the more common neutral tautomer).
                        // HID-vs-HIE selection needs PROPKA H-bond determinant analysis
                        // (tracked as a follow-up).
                        if protonated {
                            "HIP".to_string()
                        } else {
                            "HIE".to_string()
                        }
                    }
                    "ASP" => {
                        if protonated {
                            "ASH".to_string() // Protonated aspartic acid
                        } else {
                            "ASP".to_string()
                        }
                    }
                    "GLU" => {
                        if protonated {
                            "GLH".to_string() // Protonated glutamic acid
                        } else {
                            "GLU".to_string()
                        }
                    }
                    "LYS" => {
                        if protonated {
                            "LYS".to_string()
                        } else {
                            "LYN".to_string() // Neutral lysine
                        }
                    }
                    "CYS" => {
                        if protonated {
                            "CYS".to_string()
                        } else {
                            "CYM".to_string() // Deprotonated cysteine
                        }
                    }
                    "TYR" => {
                        if protonated {
                            "TYR".to_string()
                        } else {
                            "TYM".to_string() // Deprotonated tyrosine
                        }
                    }
                    "ARG" => "ARG".to_string(), // Always protonated
                    other => other.to_string(), // Keep unchanged
                };

                if new_name != residue.name {
                    renamed.push((
                        chain_id.clone(),
                        residue.res_id,
                        residue.insertion_code,
                        new_name.clone(),
                    ));
                    residue.name = new_name;
                }
            }
        }

        (renamed, unassigned)
    }

    /// Assign protonation states using fixed pH-7.4 rules.
    fn assign_fixed_ph_7_4(&mut self) -> Result<Vec<RenamedResidue>, ProtonationStateError> {
        let mut renamed = Vec::new();

        for chain in &mut self.topology.chains {
            for residue in &mut chain.residues {
                let new_name = match residue.name.as_str() {
                    "HIS" => "HIE".to_string(), // Default to HIE at neutral pH
                    "ASP" => "ASP".to_string(), // Deprotonated at pH 7.4 (pKa ~3.9)
                    "GLU" => "GLU".to_string(), // Deprotonated at pH 7.4 (pKa ~4.2)
                    "LYS" => "LYS".to_string(), // Protonated at pH 7.4 (pKa ~10.5)
                    "CYS" => "CYS".to_string(), // Neutral (protonated) at pH 7.4 (pKa ~8.3)
                    "TYR" => "TYR".to_string(), // Neutral (protonated) at pH 7.4 (pKa ~10.1)
                    "ARG" => "ARG".to_string(), // Always protonated
                    other => other.to_string(), // Keep unchanged
                };

                if new_name != residue.name {
                    renamed.push((
                        chain.id.clone(),
                        residue.res_id,
                        residue.insertion_code,
                        new_name.clone(),
                    ));
                    residue.name = new_name;
                }
            }
        }

        Ok(renamed)
    }
}

/// Residues whose PROPKA row decides their protonation name.
fn is_titratable(name: &str) -> bool {
    matches!(name, "ASP" | "GLU" | "HIS" | "LYS" | "CYS" | "TYR")
}

/// One ATOM line in PDB fixed columns. A field that does not fit its columns is
/// an error, since PROPKA would read the shifted columns as other data.
fn pdb_atom_line(
    serial: usize,
    atom: &crate::models::Atom,
    residue: &Residue,
    chain: &str,
    number: i32,
) -> Result<String, ProtonationStateError> {
    let fit = |what: &str, value: &str, width: usize| -> Result<(), ProtonationStateError> {
        if value.len() > width {
            Err(ProtonationStateError::TempPdb(format!(
                "{what} '{value}' is wider than {width} columns"
            )))
        } else {
            Ok(())
        }
    };
    if serial > 99_999 {
        return Err(ProtonationStateError::TempPdb(format!(
            "atom serial {serial} is above 99999"
        )));
    }
    fit("atom name", &atom.name, 4)?;
    fit("residue name", &residue.name, 3)?;
    fit("element", &atom.element, 2)?;
    let coords: Vec<String> = atom.coords.iter().map(|c| format!("{c:.3}")).collect();
    for c in &coords {
        fit("coordinate", c, 8)?;
    }
    let occupancy = format!("{:.2}", atom.occupancy);
    fit("occupancy", &occupancy, 6)?;
    let b_factor = format!("{:.2}", atom.b_factor);
    fit("B-factor", &b_factor, 6)?;

    let record = if atom.is_hetatm { "HETATM" } else { "ATOM  " };
    Ok(format!(
        "{record:<6}{serial:>5} {name:>4}{alt}{res:<3} {chain}{number:>4}    {x:>8}{y:>8}{z:>8}{occ:>6}{b:>6}          {el:>2}\n",
        name = atom.name,
        alt = atom.alt_loc,
        res = residue.name,
        x = coords[0],
        y = coords[1],
        z = coords[2],
        occ = occupancy,
        b = b_factor,
        el = atom.element,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::{Atom, Chain, Residue};

    fn make_test_topology() -> Topology {
        Topology {
            chains: vec![Chain {
                id: "A".to_string(),
                residues: vec![
                    Residue {
                        name: "HIS".to_string(),
                        res_id: 1,
                        insertion_code: ' ',
                        atoms: vec![Atom {
                            name: "CA".to_string(),
                            element: "C".to_string(),
                            coords: [0.0, 0.0, 0.0],
                            alt_loc: ' ',
                            serial: 1,
                            b_factor: 0.0,
                            occupancy: 1.0,
                            is_hetatm: false,
                        }],
                    },
                    Residue {
                        name: "ASP".to_string(),
                        res_id: 2,
                        insertion_code: ' ',
                        atoms: vec![Atom {
                            name: "CA".to_string(),
                            element: "C".to_string(),
                            coords: [1.0, 0.0, 0.0],
                            alt_loc: ' ',
                            serial: 2,
                            b_factor: 0.0,
                            occupancy: 1.0,
                            is_hetatm: false,
                        }],
                    },
                    Residue {
                        name: "LYS".to_string(),
                        res_id: 3,
                        insertion_code: ' ',
                        atoms: vec![Atom {
                            name: "CA".to_string(),
                            element: "C".to_string(),
                            coords: [2.0, 0.0, 0.0],
                            alt_loc: ' ',
                            serial: 3,
                            b_factor: 0.0,
                            occupancy: 1.0,
                            is_hetatm: false,
                        }],
                    },
                ],
            }],
        }
    }

    #[test]
    fn test_protonation_state_fallback_no_propka() {
        // Test: PROPKA3 not on PATH -> fallback to fixed pH-7.4 rules
        // NO panic, NO error. Should succeed and return used_propka=false.
        let mut topology = make_test_topology();
        let mut sanitizer = ProtonationStateSanitizer::new(&mut topology, 7.4);

        let result = sanitizer.run();

        // Should succeed (fallback)
        let report = result.expect("fallback should not error");
        assert!(!report.used_propka, "Should use fallback, not PROPKA3");

        // Verify state changes were applied
        // HIS -> HIE, ASP stays ASP (deprot), LYS stays LYS (prot)
        let his_res = &sanitizer.topology.chains[0].residues[0];
        assert_eq!(his_res.name, "HIE", "HIS should become HIE");

        let asp_res = &sanitizer.topology.chains[0].residues[1];
        assert_eq!(asp_res.name, "ASP", "ASP should stay ASP");

        let lys_res = &sanitizer.topology.chains[0].residues[2];
        assert_eq!(lys_res.name, "LYS", "LYS should stay LYS");
    }

    #[test]
    fn sp_fr6_ph_other_than_7_4_without_propka_is_an_error() {
        // propka3 is absent in CI (see propka_wrap's ENOENT test); the rule-based
        // fallback only knows pH 7.4, so any other pH must fail, not pass quietly.
        let mut topology = make_test_topology();
        let before = topology.chains[0].residues[0].name.clone();
        for ph in [2.0_f32, 6.5, 13.0] {
            let mut sanitizer = ProtonationStateSanitizer::new(&mut topology, ph);
            match sanitizer.run() {
                Err(ProtonationStateError::PhNeedsPropka { ph: got }) => assert_eq!(got, ph),
                other => panic!("pH {ph}: expected PhNeedsPropka, got {other:?}"),
            }
        }
        assert_eq!(
            topology.chains[0].residues[0].name, before,
            "no rename on error"
        );
    }

    #[test]
    fn sp_fr6_non_finite_ph_without_propka_is_an_error() {
        let mut topology = make_test_topology();
        for ph in [f32::NAN, f32::INFINITY] {
            let mut sanitizer = ProtonationStateSanitizer::new(&mut topology, ph);
            assert!(
                matches!(
                    sanitizer.run(),
                    Err(ProtonationStateError::NonFinitePh { .. })
                ),
                "pH {ph} must not be treated as 7.4"
            );
        }
    }

    #[test]
    fn test_fixed_ph_7_4_rules() {
        // Test the fixed pH-7.4 assignment logic directly
        let mut topology = make_test_topology();
        let mut sanitizer = ProtonationStateSanitizer::new(&mut topology, 7.4);

        let renamed = sanitizer.assign_fixed_ph_7_4().expect("assign failed");

        // HIS should be renamed to HIE
        assert_eq!(
            renamed
                .iter()
                .find(|r| r.0 == "A" && r.1 == 1)
                .map(|r| &r.3),
            Some(&"HIE".to_string()),
            "HIS at res 1 should map to HIE"
        );

        // ASP should stay ASP (but renamed = false in this case)
        // LYS should stay LYS
    }

    #[test]
    fn test_protonation_state_run_no_panic() {
        // Minimal test: just ensure run() doesn't panic or error fatally
        // when PROPKA3 is missing (which it will be in CI).
        let mut topology = make_test_topology();
        let mut sanitizer = ProtonationStateSanitizer::new(&mut topology, 7.4);

        // This should NOT panic, even if PROPKA3 is not installed
        let result = sanitizer.run();

        // Result should be Ok (fallback applied)
        assert!(result.is_ok(), "Should succeed with fallback");
    }

    #[test]
    fn test_protonation_state_canonicalize_his() {
        let mut topology = Topology {
            chains: vec![Chain {
                id: "X".to_string(),
                residues: vec![Residue {
                    name: "HIS".to_string(),
                    res_id: 42,
                    insertion_code: ' ',
                    atoms: vec![],
                }],
            }],
        };

        let mut sanitizer = ProtonationStateSanitizer::new(&mut topology, 7.4);
        let renamed = sanitizer.assign_fixed_ph_7_4().expect("assign failed");

        assert!(
            renamed
                .iter()
                .any(|r| r.0 == "X" && r.1 == 42 && r.3 == "HIE"),
            "HIS should be canonicalized to HIE"
        );
    }

    #[test]
    fn test_assign_by_pka_his_tautomers() {
        let mut topology = Topology {
            chains: vec![Chain {
                id: "A".to_string(),
                residues: vec![
                    Residue {
                        name: "HIS".to_string(),
                        res_id: 1,
                        insertion_code: ' ',
                        atoms: vec![],
                    },
                    Residue {
                        name: "HIS".to_string(),
                        res_id: 2,
                        insertion_code: ' ',
                        atoms: vec![],
                    },
                ],
            }],
        };
        let mut table: crate::propka_wrap::PkaTable = std::collections::HashMap::new();
        let row = |pka| crate::propka_wrap::PkaRow {
            group: "HIS".to_string(),
            pka,
        };
        table.insert(("A".to_string(), 1), row(8.0)); // pKa 8.0 > pH 7.4 => protonated => HIP
        table.insert(("A".to_string(), 2), row(5.0)); // pKa 5.0 < pH 7.4 => neutral  => HIE
        let keys = vec![vec![("A".to_string(), 1), ("A".to_string(), 2)]];
        let mut sanitizer = ProtonationStateSanitizer::new(&mut topology, 7.4);
        let (renamed, _) = sanitizer.assign_by_pka(&table, &keys);
        assert!(
            renamed.iter().any(|r| r.1 == 1 && r.3 == "HIP"),
            "pH<pKa HIS -> HIP"
        );
        assert!(
            renamed.iter().any(|r| r.1 == 2 && r.3 == "HIE"),
            "pH>pKa HIS -> HIE"
        );
    }

    /// Crambin with residue 1 renamed to `name`. PROPKA prints no side-chain row
    /// for residue 1 in the captures, and a pKa row for N+ 1.
    fn crambin_with_residue1(name: &str) -> Topology {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../proxide-io/tests/data/1CRN.pdb"
        );
        let (raw, _) = proxide_io::formats::pdb::parse_pdb_file(path).expect("1CRN");
        let mut topology = Topology::from_raw_atom_data(&raw);
        topology.chains[0].residues[0].name = name.to_string();
        topology
    }

    fn marker(tag: &str) -> std::path::PathBuf {
        std::env::temp_dir().join(format!("sp236_{tag}_{}.marker", std::process::id()))
    }

    #[test]
    fn sp236_propka_terminus_does_not_rename_a_side_chain() {
        // N+ 1 A has pKa 7.77 and pH is 7.4. The old code read it as residue 1's
        // side-chain pKa and renamed GLU 1 to GLH.
        let marker = marker("terminus");
        let mut topology = crambin_with_residue1("GLU");
        let command = crate::propka_wrap::test_support::replay("1crn_res1_GLU.pka", &marker);
        ProtonationStateSanitizer::new(&mut topology, 7.4)
            .with_command(command)
            .run()
            .expect("replayed capture");
        assert_eq!(topology.chains[0].residues[0].name, "GLU");
    }

    #[test]
    fn sp236_propka_no_row_lists_the_residue() {
        for (name, capture) in [
            ("GLU", "1crn_res1_GLU.pka"),
            ("ASP", "1crn_res1_ASP.pka"),
            ("HIS", "1crn_res1_HIS.pka"),
        ] {
            let marker = marker(&format!("norow_{name}"));
            let mut topology = crambin_with_residue1(name);
            let command = crate::propka_wrap::test_support::replay(capture, &marker);
            let report = ProtonationStateSanitizer::new(&mut topology, 7.4)
                .with_command(command)
                .run()
                .expect("replayed capture");
            assert_eq!(
                topology.chains[0].residues[0].name, name,
                "{name} keeps its name"
            );
            assert_eq!(report.unassigned.len(), 1, "{name} is listed");
            assert_eq!(report.unassigned[0].chain, "A");
            assert_eq!(report.unassigned[0].res_id, 1);
            assert_eq!(report.unassigned[0].name, name);
        }
    }

    #[test]
    fn sp236_propka_no_row_skips_variant_names() {
        let marker = marker("variant");
        let mut topology = crambin_with_residue1("HID");
        let command = crate::propka_wrap::test_support::replay("1crn_res1_HIS.pka", &marker);
        let report = ProtonationStateSanitizer::new(&mut topology, 7.4)
            .with_command(command)
            .run()
            .expect("replayed capture");
        assert_eq!(topology.chains[0].residues[0].name, "HID");
        assert!(report.unassigned.is_empty(), "a variant name is not listed");
    }

    #[test]
    fn sp236_propka_identity_uses_the_residue_not_its_number() {
        // Chain QQ, insertion code B on TYR 29. Its pKa row is printed as
        // residue 29 of chain A, so the old (chain, number) key found nothing.
        // At pH 10.2, pKa 10.09 gives TYM and pKa 10.41 keeps TYR.
        let marker = marker("identity");
        let mut topology = crambin_with_residue1("GLU");
        for chain in &mut topology.chains {
            chain.id = "QQ".to_string();
        }
        let tyr29 = topology.chains[0]
            .residues
            .iter_mut()
            .find(|r| r.res_id == 29)
            .expect("residue 29");
        tyr29.name = "TYR".to_string();
        tyr29.insertion_code = 'B';
        let command = crate::propka_wrap::test_support::replay("1crn_res1_GLU.pka", &marker);
        ProtonationStateSanitizer::new(&mut topology, 10.2)
            .with_command(command)
            .run()
            .expect("replayed capture");
        let residues = &topology.chains[0].residues;
        let tyr29 = residues
            .iter()
            .find(|r| r.res_id == 29)
            .expect("residue 29");
        assert_eq!(tyr29.name, "TYM");
        let tyr44 = residues
            .iter()
            .find(|r| r.res_id == 44)
            .expect("residue 44");
        assert_eq!(tyr44.name, "TYR");
    }

    #[test]
    fn sp236_ph_finite_is_checked_before_propka() {
        for ph in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let marker = marker("ph_finite");
            let _ = std::fs::remove_file(&marker);
            let mut topology = crambin_with_residue1("GLU");
            let command = crate::propka_wrap::test_support::replay("1crn_res1_GLU.pka", &marker);
            let result = ProtonationStateSanitizer::new(&mut topology, ph)
                .with_command(command)
                .run();
            assert!(
                matches!(result, Err(ProtonationStateError::NonFinitePh { .. })),
                "pH {ph}: got {result:?}"
            );
            assert!(!marker.exists(), "PROPKA was run for pH {ph}");
            assert_eq!(topology.chains[0].residues[0].name, "GLU");
        }
    }

    #[test]
    fn sp236_propka_no_row_keeps_a_bonded_cysteine_unlisted() {
        // PROPKA prints 99.99 for a bonded cysteine. CYS 3 has that row in the
        // capture: it keeps its name and is not listed.
        let marker = marker("bonded_cys");
        let mut topology = crambin_with_residue1("GLU");
        let command = crate::propka_wrap::test_support::replay("1crn_res1_GLU.pka", &marker);
        let report = ProtonationStateSanitizer::new(&mut topology, 7.4)
            .with_command(command)
            .run()
            .expect("replayed capture");
        let cys3 = topology.chains[0]
            .residues
            .iter()
            .find(|r| r.res_id == 3)
            .expect("residue 3");
        assert_eq!(cys3.name, "CYS");
        assert!(report.unassigned.iter().all(|r| r.res_id != 3));
    }

    #[test]
    fn sp236_propka_identity_numbers_are_unique() {
        // Two chains, one with a two-letter id. Every residue gets its own key.
        let mut topology = crambin_with_residue1("GLU");
        let mut second = topology.chains[0].clone();
        second.id = "QQ".to_string();
        let tail = second.residues.split_off(23);
        topology.chains[0].residues.truncate(23);
        second.residues = tail;
        topology.chains.push(second);
        let sanitizer = ProtonationStateSanitizer::new(&mut topology, 7.4);
        let structure = sanitizer.temp_structure().expect("fits the columns");
        let mut keys: Vec<(String, i32)> = structure.keys.concat();
        let total = keys.len();
        keys.sort();
        keys.dedup();
        assert_eq!(keys.len(), total, "every residue has its own key");
        assert_eq!(total, 46);
        let numbers: Vec<i32> = structure
            .pdb
            .lines()
            .filter(|l| l.starts_with("ATOM"))
            .map(|l| l[22..26].trim().parse().unwrap())
            .collect();
        assert!(numbers.iter().all(|n| *n >= 1 && *n <= 9999));
    }

    #[test]
    fn sp236_propka_identity_overflow_is_an_error() {
        let mut topology = crambin_with_residue1("GLU");
        let template = topology.chains[0].residues[0].clone();
        topology.chains[0].residues = vec![template; 10_000];
        let sanitizer = ProtonationStateSanitizer::new(&mut topology, 7.4);
        assert!(matches!(
            sanitizer.temp_structure(),
            Err(ProtonationStateError::TempPdb(_))
        ));
    }
}
