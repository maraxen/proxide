//! XML parser for OpenMM-style force field files.
//!
//! Parses force field XML files (e.g., protein.ff19SB.xml) into
//! the ForceField data structure.
//!
//! The parser never drops content silently. Every direct child of the root that it
//! does not read, every unknown child of a section it reads (unless it is on the list of
//! harmless children), every `<Include>`, every `<LennardJonesForce>`, every missing 1-4
//! scale factor, every conflicting pair of 1-4 scale factors, every unparsable or non-finite
//! number and every malformed or duplicated attribute is a [`Problem`]. A file with any problem
//! the caller has not allowed fails with [`ParseError::UnsupportedContent`], which names all of
//! its problems in document order.
//!
//! Attributes that proxide does not read are ignored: an unknown attribute on a read element
//! loads as before. Only attributes that cannot be read at all (unquoted, duplicated) are errors.
//! A file that ends before its root element closes, and any content after the root, is an error.

use std::collections::HashMap;
use std::fs::File;
use std::io::BufReader;
use std::path::Path;

use quick_xml::events::{BytesCData, BytesStart, Event};
use quick_xml::Reader;
use thiserror::Error;

use super::types::*;

/// What the caller allows. The default refuses everything proxide does not read.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ParseOptions {
    /// Load direct children of the root that proxide does not read (for example
    /// `<Patches>`, `<DrudeForce>` or `<Script>`), and list them in
    /// [`ForceField::unread_elements`]. Their parameters are not used.
    ///
    /// This does not lift the refusal of `<LennardJonesForce>`, `<Include>`, the AMOEBA
    /// forces, a missing 1-4 scale factor, a conflict between 1-4 scale factors, an unknown
    /// child of a section that proxide reads, or any malformed value.
    pub allow_unread_elements: bool,
}

/// One thing in a file that proxide does not load
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Problem {
    /// `<Include>`: the included files are not resolved
    Include { targets: Vec<String> },
    /// `<LennardJonesForce>`: not read, so the Lennard-Jones parameters would be missing
    LennardJonesForce,
    /// A force proxide does not implement (the AMOEBA forces and `MultipoleForce`)
    NotImplemented { element: String },
    /// An element that proxide does not read, by its path below the root
    /// (`DrudeForce`, or `HarmonicBondForce/Constraint`)
    UnreadElement { element: String },
    /// A `<Script>` or `<InitializationScript>`. `effect` is what the script changes,
    /// when its text makes that known.
    Script {
        element: String,
        effect: Option<&'static str>,
    },
    /// A `<NonbondedForce>` without this 1-4 scale factor. proxide does not assume one.
    MissingScale { attribute: &'static str },
    /// Two `<NonbondedForce>` sections give different 1-4 scale factors. OpenMM refuses this.
    ConflictingScales { detail: String },
    /// A `<GBSAOBCForce>` charge that differs from the force field's charge for its atom type,
    /// from `<NonbondedForce>` or from a residue template (FR-11). `types` lists every such type
    /// once, in file order; `example` gives the first conflict in full.
    GbsaCharge { types: Vec<String>, example: String },
    /// A value or structure that cannot be read as given. `element` and `attribute` are empty
    /// when the problem is not about one attribute.
    Malformed {
        element: String,
        attribute: String,
        detail: String,
    },
}

impl Problem {
    /// Whether [`ParseOptions::allow_unread_elements`] lets this problem through
    fn lifted_by_option(&self) -> bool {
        matches!(self, Problem::UnreadElement { .. } | Problem::Script { .. })
    }

    /// Path listed in [`ForceField::unread_elements`], for the problems the option lifts
    fn unread_path(&self, root: &str) -> Option<String> {
        match self {
            Problem::UnreadElement { element } | Problem::Script { element, .. } => {
                // A residue library's root is `Residues`, and its sections are named from it
                let element = if root == "Residues" {
                    element.strip_prefix("Residues/").unwrap_or(element)
                } else {
                    element
                };
                Some(format!("{root}/{element}"))
            }
            _ => None,
        }
    }

    fn refused_under(&self, options: ParseOptions) -> bool {
        !(self.lifted_by_option() && options.allow_unread_elements)
    }

    /// Whether this problem stops the bonded-geometry reader
    fn blocks_geometry(&self) -> bool {
        match self {
            Problem::Include { .. } | Problem::Malformed { .. } => true,
            Problem::NotImplemented { element } => matches!(
                element.as_str(),
                "AmoebaMultipoleForce" | "MultipoleForce" | "AmoebaVdwForce"
            ),
            _ => false,
        }
    }
}

impl std::fmt::Display for Problem {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Problem::Include { targets } => {
                write!(f, "<Include> of [{}] is not resolved", targets.join(", "))
            }
            Problem::LennardJonesForce => write!(
                f,
                "<LennardJonesForce> is not read, so the Lennard-Jones parameters would be missing"
            ),
            Problem::NotImplemented { element } => {
                write!(f, "<{element}> is not implemented")
            }
            Problem::UnreadElement { element } => {
                write!(f, "<{element}> is not read by proxide")
            }
            Problem::Script { element, effect } => match effect {
                Some(effect) => write!(f, "<{element}> {effect}"),
                None => write!(
                    f,
                    "<{element}> changes the force field with Python, and proxide does not know what it changes"
                ),
            },
            Problem::MissingScale { attribute } => write!(
                f,
                "<NonbondedForce> has no {attribute}; proxide does not assume a 1-4 scale factor"
            ),
            Problem::ConflictingScales { detail } => write!(
                f,
                "<NonbondedForce> sections give different 1-4 scale factors ({detail}); OpenMM refuses this"
            ),
            Problem::GbsaCharge { types, example } => {
                // A long list is capped; the total is always given
                const SHOWN: usize = 10;
                let shown: Vec<&str> = types.iter().take(SHOWN).map(String::as_str).collect();
                let more = types.len().saturating_sub(SHOWN);
                let more = if more == 0 {
                    String::new()
                } else {
                    format!(", and {more} more")
                };
                write!(
                    f,
                    "<GBSAOBCForce> charge differs from the force field's charge for {} atom type(s) ({}{more}); for example, {example}",
                    types.len(),
                    shown.join(", ")
                )
            }
            Problem::Malformed {
                element,
                attribute,
                detail,
            } => match (element.is_empty(), attribute.is_empty()) {
                (true, _) => write!(f, "{detail}"),
                (false, true) => write!(f, "<{element}>: {detail}"),
                (false, false) => write!(f, "<{element}> {attribute}: {detail}"),
            },
        }
    }
}

/// Text of [`ParseError::UnsupportedContent`]: the problems found in the file, then how to opt in
fn unsupported_message(file: &str, problems: &[Problem]) -> String {
    let listed: Vec<String> = problems.iter().map(|p| p.to_string()).collect();
    let mut text = format!("{file} cannot be loaded: {}.", listed.join("; "));
    // The opt-in advice is given only when the option would make this file load
    if !problems.is_empty() && problems.iter().all(Problem::lifted_by_option) {
        text.push_str(
            " To load the elements proxide does not read anyway, pass allow_unread_elements=True. \
             Their parameters are then not used, and they are listed in unread_force_field_elements.",
        );
    }
    if problems.iter().any(|p| {
        matches!(
            p,
            Problem::Script {
                effect: Some(_),
                ..
            }
        )
    }) {
        text.push_str(
            " For GLYCAM and Lipid21 that gives wrong 1-4 terms, because the 1-4 scaling their \
             scripts set is not applied.",
        );
    }
    text
}

/// Errors that can occur during force field parsing
#[derive(Error, Debug)]
pub enum ParseError {
    /// The file cannot be opened or read
    #[error("{file} cannot be read: {detail}")]
    Unreadable { file: String, detail: String },

    /// The document is not well-formed XML
    #[error("{file} is not well-formed XML: {detail}")]
    Document { file: String, detail: String },

    /// The file holds problems that the caller has not allowed. `problems` lists all of
    /// them, in document order.
    #[error("{}", unsupported_message(.file, .problems))]
    UnsupportedContent {
        file: String,
        problems: Vec<Problem>,
    },

    #[error("Force field '{0}' is empty: no supported parameters or templates were parsed")]
    EmptyForceField(String),

    /// The file has no harmonic bond and no harmonic angle, so there is no bonded geometry to
    /// read. A file of templates alone is not a geometry source.
    #[error("{file} has no bonds and no angles: there is no bonded geometry to read")]
    NoBondedGeometry { file: String },
}

/// Parse a force field XML file, refusing any content proxide does not read
pub fn parse_forcefield_xml(path: &str) -> Result<ForceField, ParseError> {
    parse_forcefield_xml_with(path, ParseOptions::default())
}

/// [`parse_forcefield_xml`] with the caller's [`ParseOptions`]
pub fn parse_forcefield_xml_with(
    path: &str,
    options: ParseOptions,
) -> Result<ForceField, ParseError> {
    let file_path = Path::new(path);
    let file = File::open(file_path).map_err(|e| ParseError::Unreadable {
        file: path.to_string(),
        detail: e.to_string(),
    })?;
    let reader = BufReader::new(file);

    let name = file_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("unknown")
        .to_string();

    parse_xml_reader_in(reader, name, path, options)
}

/// Parse from any reader, refusing any content proxide does not read.
///
/// `<Include>` is not resolved and `<LennardJonesForce>` is not read: both are refused with
/// the other problems of the file. A document that yields no parameters or templates returns
/// [`ParseError::EmptyForceField`].
pub fn parse_xml_reader<R: std::io::BufRead>(
    reader: R,
    name: String,
) -> Result<ForceField, ParseError> {
    parse_xml_reader_with(reader, name, ParseOptions::default())
}

/// [`parse_xml_reader`] with the caller's [`ParseOptions`]
pub fn parse_xml_reader_with<R: std::io::BufRead>(
    reader: R,
    name: String,
    options: ParseOptions,
) -> Result<ForceField, ParseError> {
    let file = name.clone();
    parse_xml_reader_in(reader, name, &file, options)
}

/// [`parse_xml_reader_with`] for a document read from `file`, which the errors name.
fn parse_xml_reader_in<R: std::io::BufRead>(
    mut reader: R,
    name: String,
    file: &str,
    options: ParseOptions,
) -> Result<ForceField, ParseError> {
    let mut document = Vec::new();
    reader
        .read_to_end(&mut document)
        .map_err(|e| ParseError::Unreadable {
            file: file.to_string(),
            detail: e.to_string(),
        })?;
    let (mut ff, problems) = parse_sections(&document, name, file)?;

    if problems.iter().any(|p| p.refused_under(options)) {
        return Err(ParseError::UnsupportedContent {
            file: file.to_string(),
            problems,
        });
    }
    if is_empty(&ff) {
        return Err(ParseError::EmptyForceField(file.to_string()));
    }
    let root = ff_root_name(&document);
    ff.unread_elements = Some(
        problems
            .iter()
            .filter_map(|p| p.unread_path(&root))
            .collect(),
    );
    Ok(ff)
}

/// Root element name of a document, for the paths listed in `unread_elements`
fn ff_root_name(document: &[u8]) -> String {
    let mut reader = Reader::from_reader(document);
    let mut buf = Vec::new();
    loop {
        match reader.read_event_into(&mut buf) {
            Ok(Event::Start(e)) | Ok(Event::Empty(e)) => {
                return String::from_utf8_lossy(e.name().as_ref()).into_owned();
            }
            Ok(Event::Eof) | Err(_) => return "ForceField".to_string(),
            _ => {}
        }
        buf.clear();
    }
}

/// The bonded geometry of a force field. It exposes residue names, the atom
/// class of each residue atom, and harmonic bond and angle parameters. It gives
/// no access to charges or to nonbonded or torsion parameters, and cannot be
/// turned into a [`ForceField`].
pub struct BondedGeometry(ForceField);

impl BondedGeometry {
    /// Whether a residue template of this name exists
    pub fn has_residue(&self, name: &str) -> bool {
        self.0.get_residue(name).is_some()
    }

    /// Atom class of the named atom in the named residue template
    pub fn atom_class(&self, residue: &str, atom: &str) -> Option<&str> {
        let residue = self.0.get_residue(residue)?;
        let atom = residue.atoms.iter().find(|a| a.name == atom)?;
        self.0
            .get_atom_type(&atom.atom_type)
            .map(|t| t.class.as_str())
    }

    /// Harmonic bond parameters
    pub fn harmonic_bonds(&self) -> &[HarmonicBondParam] {
        &self.0.harmonic_bonds
    }

    /// Harmonic angle parameters
    pub fn harmonic_angles(&self) -> &[HarmonicAngleParam] {
        &self.0.harmonic_angles
    }
}

/// Read only the bonded geometry from a force field XML file.
///
/// For callers that need ideal bond lengths and angles and nothing else. It accepts and
/// refuses the same files as before the strict parser: it accepts files with
/// `<LennardJonesForce>`, unread elements, Scripts, AMOEBA `Amoeba*` forces other than the
/// three it always refused, and missing 1-4 scales. It refuses `<Include>`, the three
/// `MultipoleForce`/`AmoebaVdwForce` elements, malformed values and empty files.
pub fn parse_bonded_geometry_only_xml(path: &str) -> Result<BondedGeometry, ParseError> {
    let file_path = Path::new(path);
    let file = File::open(file_path).map_err(|e| ParseError::Unreadable {
        file: path.to_string(),
        detail: e.to_string(),
    })?;
    let reader = BufReader::new(file);
    let name = file_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("unknown")
        .to_string();

    parse_bonded_geometry_in(reader, name, path)
}

/// [`parse_bonded_geometry_only_xml`] for any reader
pub fn parse_bonded_geometry_only_reader<R: std::io::BufRead>(
    reader: R,
    name: String,
) -> Result<BondedGeometry, ParseError> {
    let file = name.clone();
    parse_bonded_geometry_in(reader, name, &file)
}

/// [`parse_bonded_geometry_only_reader`] for a document read from `file`, which the errors name.
/// A document with neither harmonic bonds nor harmonic angles is an error: it has no geometry.
fn parse_bonded_geometry_in<R: std::io::BufRead>(
    mut reader: R,
    name: String,
    file: &str,
) -> Result<BondedGeometry, ParseError> {
    let mut document = Vec::new();
    reader
        .read_to_end(&mut document)
        .map_err(|e| ParseError::Unreadable {
            file: file.to_string(),
            detail: e.to_string(),
        })?;
    let (ff, problems) = parse_sections(&document, name, file)?;
    if problems.iter().any(Problem::blocks_geometry) {
        return Err(ParseError::UnsupportedContent {
            file: file.to_string(),
            problems,
        });
    }
    if is_empty(&ff) {
        return Err(ParseError::EmptyForceField(file.to_string()));
    }
    if ff.harmonic_bonds.is_empty() && ff.harmonic_angles.is_empty() {
        return Err(ParseError::NoBondedGeometry {
            file: file.to_string(),
        });
    }
    Ok(BondedGeometry(ff))
}

/// Every problem found, with the byte position where it was found, and the 1-4 scales of the
/// first `<NonbondedForce>` read
#[derive(Default)]
struct Findings {
    found: Vec<(usize, Problem)>,
    scales: Option<(f32, f32)>,
    /// Uncharged <Atom> entries of sections without UseAttributeFromResidue: (position, entry).
    /// Whether they are refused depends on the whole file, so it is decided after the sections.
    uncharged_without_residue: Vec<(usize, String)>,
}

impl Findings {
    fn push(&mut self, at: usize, problem: Problem) {
        self.found.push((at, problem));
    }

    /// Record every problem among the attribute reads of one element, so that a refusal
    /// names all of its bad attributes and not only the first.
    fn push_all(&mut self, at: usize, reads: impl IntoIterator<Item = Option<Problem>>) {
        for problem in reads.into_iter().flatten() {
            self.push(at, problem);
        }
    }
}

/// Children of a section that proxide does not read but that carry nothing its parameters need.
/// Each pair is (section path below the root, child name). They are skipped without a problem.
const HARMLESS_CHILDREN: &[(&str, &str)] = &[
    ("Residues/Residue", "VirtualSite"),
    ("Residues/Residue", "AllowPatch"),
    ("Residues/Residue", "H"),
    ("Residues/Residue", "Variant"),
];

/// Children that say a parameter comes from the residue template. Harmless only when `name` is
/// `charge`: proxide reads the charge of a `NonbondedForce` from its `Atom` entries and the template
/// (see `parse_nonbonded`), and reads no other attribute that way. GBSA radii and scales come from
/// the `Atom` entries of the `GBSAOBCForce`; its charges are only compared (`gbsa_charge_conflicts`).
const CHARGE_FROM_RESIDUE: &[(&str, &str)] = &[
    ("NonbondedForce", "UseAttributeFromResidue"),
    ("GBSAOBCForce", "UseAttributeFromResidue"),
];

/// The name of an element as text
fn name_of(e: &BytesStart) -> String {
    String::from_utf8_lossy(e.name().as_ref()).into_owned()
}

/// A problem about the element `e`, and optionally one of its attributes
fn bad(e: &BytesStart, attribute: &str, detail: impl Into<String>) -> Problem {
    Problem::Malformed {
        element: name_of(e),
        attribute: attribute.to_string(),
        detail: detail.into(),
    }
}

/// Parse the document. Returns the force field and every [`Problem`] in it, in document order.
///
/// Only direct children of the root are dispatched to section parsers. A section reads its own
/// children; an unknown child is recorded as an unread element and skipped whole, so a nested
/// element cannot be read as a section. Self-closing and closing-tag spellings of an element
/// arrive as the same events.
fn parse_sections(
    document: &[u8],
    name: String,
    file: &str,
) -> Result<(ForceField, Vec<Problem>), ParseError> {
    parse_sections_body(document, name, file).map_err(|e| e.in_file(file))
}

fn parse_sections_body(
    document: &[u8],
    name: String,
    file: &str,
) -> Result<(ForceField, Vec<Problem>), ParseError> {
    let mut findings = Findings::default();
    prescan(document, &mut findings, file)?;

    let mut xml_reader = Reader::from_reader(document);
    xml_reader.trim_text(true);
    xml_reader.expand_empty_elements(true);

    let mut ff = ForceField::new(name);
    let mut buf = Vec::new();
    let mut in_root = false;

    loop {
        let at = xml_reader.buffer_position();
        let event = xml_reader
            .read_event_into(&mut buf)
            .map_err(|e| document_error(file, e))?;
        match event {
            Event::Start(e) if !in_root => {
                in_root = true;
                if e.name().as_ref() == b"Residues" {
                    // A residue library: the root is the section
                    parse_residues(&mut xml_reader, &mut ff, &mut findings)?;
                    break;
                }
            }
            Event::Start(e) => {
                let child = name_of(&e).into_bytes();
                match child.as_slice() {
                    b"AtomTypes" => parse_atom_types(&mut xml_reader, &mut ff, &mut findings)?,
                    b"Residues" => parse_residues(&mut xml_reader, &mut ff, &mut findings)?,
                    b"HarmonicBondForce" => {
                        parse_harmonic_bonds(&mut xml_reader, &mut ff, &mut findings)?
                    }
                    b"HarmonicAngleForce" => {
                        parse_harmonic_angles(&mut xml_reader, &mut ff, &mut findings)?
                    }
                    b"PeriodicTorsionForce" => match improper_ordering_attr(&e) {
                        Ok(ordering) => parse_periodic_torsions(
                            &mut xml_reader,
                            &mut ff,
                            &mut findings,
                            ordering,
                        )?,
                        Err(problem) => {
                            findings.push(at, problem);
                            skip_rest(&mut xml_reader)?;
                        }
                    },
                    b"NonbondedForce" => {
                        parse_nonbonded(&mut xml_reader, &mut ff, &mut findings, &e)?
                    }
                    b"GBSAOBCForce" => parse_gbsa_obc(&mut xml_reader, &mut ff, &mut findings)?,
                    b"CMAPTorsionForce" => parse_cmap(&mut xml_reader, &mut ff, &mut findings)?,
                    b"Info" => skip_rest(&mut xml_reader)?,
                    // Recorded by `prescan`, which sees them at any depth
                    b"Include" | b"LennardJonesForce" => skip_rest(&mut xml_reader)?,
                    b"Script" | b"InitializationScript" => {
                        let element = name_of(&e);
                        match read_text_until(&mut xml_reader, &child) {
                            Ok(text) => findings.push(
                                at,
                                Problem::Script {
                                    element,
                                    effect: script_effect(&text),
                                },
                            ),
                            Err(problem) => findings.push(at, problem),
                        }
                    }
                    b"MultipoleForce" | b"AmoebaMultipoleForce" | b"AmoebaVdwForce" => {
                        findings.push(
                            at,
                            Problem::NotImplemented {
                                element: name_of(&e),
                            },
                        );
                        skip_rest(&mut xml_reader)?;
                    }
                    other if other.starts_with(b"Amoeba") => {
                        findings.push(
                            at,
                            Problem::NotImplemented {
                                element: name_of(&e),
                            },
                        );
                        skip_rest(&mut xml_reader)?;
                    }
                    _ => {
                        findings.push(
                            at,
                            Problem::UnreadElement {
                                element: name_of(&e),
                            },
                        );
                        skip_rest(&mut xml_reader)?;
                    }
                }
            }
            Event::End(_) | Event::Eof => break,
            _ => {}
        }
        buf.clear();
    }

    let Findings {
        mut found,
        uncharged_without_residue,
        ..
    } = findings;
    // After every section is read: an <Atom> charge in <NonbondedForce> overrides the template's.
    // The GBSA charges are compared with the result below (FR-11).
    ff.resolve_nonbonded_charges();
    // OpenMM's registerAtom raises "No value specified for charge" for an entry without a charge
    // unless the charge comes from the residue. That is refused only when the file gives a charge
    // somewhere: where no entry gives one, the residue template is the only source, and the
    // atom with no charge in its template is listed as missing (see resolve_nonbonded_charges).
    if ff.nonbonded_params.iter().any(|p| p.charge.is_some()) {
        for (at, entry) in uncharged_without_residue {
            found.push((
                at,
                Problem::Malformed {
                    element: "NonbondedForce".to_string(),
                    attribute: "charge".to_string(),
                    detail: format!(
                        "<Atom {entry}> has no charge, while other <Atom> entries in this file give one, and <UseAttributeFromResidue name=\"charge\"/> is absent; OpenMM refuses this"
                    ),
                },
            ));
        }
    }
    // FR-11: a GBSA charge that differs from the force field's charge for its type. It has no
    // position of its own, so it is listed after the others.
    if let Some(problem) = gbsa_charge_conflicts(&ff) {
        found.push((usize::MAX, problem));
    }
    // Stable: problems found at the same position keep their order
    found.sort_by_key(|(at, _)| *at);
    let problems = found.into_iter().map(|(_, p)| p).collect();

    ff.build_indices();
    Ok((ff, problems))
}

impl ParseError {
    /// Attach the file name to a fatal error raised without one
    fn in_file(self, file: &str) -> Self {
        match self {
            ParseError::Document { file: _, detail } => ParseError::Document {
                file: file.to_string(),
                detail,
            },
            other => other,
        }
    }
}

/// A fatal error: the document is not well-formed
fn document_error(file: &str, e: quick_xml::Error) -> ParseError {
    ParseError::Document {
        file: file.to_string(),
        detail: e.to_string(),
    }
}

/// Whole-document checks, at any depth: well-formedness, the root element, content after the
/// root, a truncated file, every attribute that cannot be read, `<Include>` and
/// `<LennardJonesForce>` wherever they occur.
fn prescan(document: &[u8], findings: &mut Findings, file: &str) -> Result<(), ParseError> {
    let mut reader = Reader::from_reader(document);
    reader.expand_empty_elements(true);
    let mut buf = Vec::new();
    let mut depth = 0usize;
    let mut root_seen = false;
    let mut root_closed = false;

    loop {
        let at = reader.buffer_position();
        match reader
            .read_event_into(&mut buf)
            .map_err(|e| document_error(file, e))?
        {
            Event::Start(e) => {
                let name = name_of(&e);
                if depth == 0 {
                    if root_closed {
                        findings.push(
                            at,
                            Problem::Malformed {
                                element: String::new(),
                                attribute: String::new(),
                                detail: format!("<{name}> follows the root element"),
                            },
                        );
                    } else if !root_seen {
                        root_seen = true;
                        if name != "ForceField" && name != "Residues" {
                            findings.push(
                                at,
                                Problem::Malformed {
                                    element: String::new(),
                                    attribute: String::new(),
                                    detail: format!(
                                        "unexpected root element <{name}>; expected ForceField or Residues"
                                    ),
                                },
                            );
                        }
                    }
                }
                if let Some((attribute, detail)) = attribute_error(&e) {
                    findings.push(
                        at,
                        bad(
                            &e,
                            &attribute,
                            format!("an attribute cannot be read ({detail})"),
                        ),
                    );
                }
                match e.name().as_ref() {
                    b"Include" => match get_attr_opt(&e, b"file") {
                        Some(target) => findings.push(
                            at,
                            Problem::Include {
                                targets: vec![target],
                            },
                        ),
                        None => findings.push(at, bad(&e, "file", "missing required attribute")),
                    },
                    b"LennardJonesForce" => findings.push(at, Problem::LennardJonesForce),
                    _ => {}
                }
                depth += 1;
            }
            Event::End(_) => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    root_closed = true;
                }
            }
            Event::Eof => {
                // A document with no root at all is empty, not truncated
                if depth != 0 {
                    findings.push(
                        reader.buffer_position(),
                        Problem::Malformed {
                            element: String::new(),
                            attribute: String::new(),
                            detail: "the file ends before its root element closes".to_string(),
                        },
                    );
                }
                break;
            }
            _ => {}
        }
        buf.clear();
    }
    Ok(())
}

/// One attribute of a start tag, as written: its name and whether its value was quoted
struct RawAttribute {
    name: String,
    quoted: bool,
}

/// The attributes of a start tag, in order, read from its raw text. A quoted value may contain
/// either quote character and any `=`, so values are skipped as whole quoted strings.
fn raw_attributes(e: &BytesStart) -> Vec<RawAttribute> {
    let raw = e.as_ref();
    let n = raw.len();
    let mut i = 0;
    let mut out = Vec::new();
    // The element name comes first
    while i < n && !raw[i].is_ascii_whitespace() {
        i += 1;
    }
    loop {
        while i < n && raw[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= n {
            break;
        }
        let start = i;
        while i < n && !raw[i].is_ascii_whitespace() && raw[i] != b'=' {
            i += 1;
        }
        if i == start {
            // A stray '=' with no name before it: step over it
            i += 1;
            continue;
        }
        let name = String::from_utf8_lossy(&raw[start..i]).into_owned();
        while i < n && raw[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= n || raw[i] != b'=' {
            out.push(RawAttribute {
                name,
                quoted: false,
            });
            continue;
        }
        i += 1;
        while i < n && raw[i].is_ascii_whitespace() {
            i += 1;
        }
        if i < n && (raw[i] == b'"' || raw[i] == b'\'') {
            let quote = raw[i];
            i += 1;
            while i < n && raw[i] != quote {
                i += 1;
            }
            i = (i + 1).min(n);
            out.push(RawAttribute { name, quoted: true });
        } else {
            while i < n && !raw[i].is_ascii_whitespace() {
                i += 1;
            }
            out.push(RawAttribute {
                name,
                quoted: false,
            });
        }
    }
    out
}

/// The first attribute of `e` that cannot be read, or a name given twice, with the problem.
/// `None` when all of them can be read.
fn attribute_error(e: &BytesStart) -> Option<(String, String)> {
    let attrs = raw_attributes(e);
    for (i, attr) in attrs.iter().enumerate() {
        if attrs[..i].iter().any(|earlier| earlier.name == attr.name) {
            return Some((attr.name.clone(), "given twice".to_string()));
        }
    }
    if let Some(attr) = attrs.iter().find(|attr| !attr.quoted) {
        return Some((attr.name.clone(), "the value is not quoted".to_string()));
    }
    for attr in e.attributes() {
        if let Err(err) = attr {
            return Some((String::new(), err.to_string()));
        }
    }
    None
}

/// Skip the element whose start tag was just read, through its end tag
fn skip_rest<R: std::io::BufRead>(reader: &mut Reader<R>) -> Result<(), ParseError> {
    let mut depth = 1usize;
    let mut buf = Vec::new();
    loop {
        match reader.read_event_into(&mut buf) {
            Ok(Event::Start(_)) => depth += 1,
            Ok(Event::End(_)) => {
                depth -= 1;
                if depth == 0 {
                    return Ok(());
                }
            }
            // A truncated file is refused by `prescan`
            Ok(Event::Eof) => return Ok(()),
            Err(e) => return Err(document_error("", e)),
            _ => {}
        }
        buf.clear();
    }
}

/// An unknown child of the section `path` whose start tag was just read. It is recorded as an
/// unread element, unless it is a harmless child or one that `prescan` already refused.
fn unknown_child<R: std::io::BufRead>(
    reader: &mut Reader<R>,
    findings: &mut Findings,
    at: usize,
    path: &str,
    e: &BytesStart,
) -> Result<(), ParseError> {
    let name = name_of(e);
    let refused_by_prescan = name == "Include" || name == "LennardJonesForce";
    let listed = |list: &[(&str, &str)]| {
        list.iter()
            .any(|(section, child)| *section == path && *child == name)
    };
    let harmless = listed(HARMLESS_CHILDREN)
        || (listed(CHARGE_FROM_RESIDUE) && get_attr_opt(e, b"name").as_deref() == Some("charge"));
    if !refused_by_prescan && !harmless {
        findings.push(
            at,
            Problem::UnreadElement {
                element: format!("{path}/{name}"),
            },
        );
    }
    skip_rest(reader)
}

/// Read the text of the element that was just opened, up to its end tag. Text and CDATA are
/// both content; a comment separates the text on either side of it.
fn read_text_until<R: std::io::BufRead>(
    reader: &mut Reader<R>,
    end: &[u8],
) -> Result<String, Problem> {
    let mut buf = Vec::new();
    let mut text = String::new();
    loop {
        match reader.read_event_into(&mut buf) {
            Ok(Event::Text(e)) => {
                text.push_str(&e.unescape().map_err(|err| text_problem(end, err))?);
                text.push(' ');
            }
            Ok(Event::CData(e)) => {
                text.push_str(&cdata_text(&e).map_err(|err| text_problem(end, err))?);
                text.push(' ');
            }
            Ok(Event::End(ref e)) if e.name().as_ref() == end => break,
            Ok(Event::Eof) => break,
            Err(e) => return Err(text_problem(end, e)),
            _ => {}
        }
        buf.clear();
    }
    Ok(text)
}

fn text_problem(element: &[u8], err: impl std::fmt::Display) -> Problem {
    Problem::Malformed {
        element: String::from_utf8_lossy(element).into_owned(),
        attribute: String::new(),
        detail: format!("text cannot be read ({err})"),
    }
}

/// The content of a CDATA section, as text
fn cdata_text(e: &BytesCData) -> Result<String, std::str::Utf8Error> {
    std::str::from_utf8(e).map(str::to_string)
}

/// What a `<Script>` changes, when its text says so
fn script_effect(text: &str) -> Option<&'static str> {
    if text.contains("1-4 interactions should be unscaled") || text.contains("scee_table") {
        Some("changes the 1-4 scaling of this force field")
    } else {
        None
    }
}

/// FR-11: the `<GBSAOBCForce>` charges that differ from the force field's charge for their atom
/// type. The force field's charge is the winning `<NonbondedForce>` entry's (by type or by class),
/// when that entry has one, and each residue-template atom of the type that has a charge. Each
/// comparison is of parsed numbers, so "0.50" and "0.5" agree. An entry without a charge has
/// nothing to compare and is skipped. Returns None when no charge conflicts.
fn gbsa_charge_conflicts(ff: &ForceField) -> Option<Problem> {
    let class_of: HashMap<&str, &str> = ff
        .atom_types
        .iter()
        .map(|t| (t.name.as_str(), t.class.as_str()))
        .collect();
    let mut types: Vec<String> = Vec::new();
    let mut example: Option<String> = None;
    for entry in &ff.gbsa_obc_params {
        let Some(gbsa_charge) = entry.charge else {
            continue;
        };
        let atom_type = entry.atom_type.as_str();
        // A type missing from AtomTypes is its own class, as in resolve_nonbonded_charges
        let class = class_of.get(atom_type).copied().unwrap_or(atom_type);
        let mut sources: Vec<(f32, String)> = Vec::new();
        if let Some(charge) = ff
            .resolve_nonbonded_lj(atom_type, class)
            .and_then(|p| p.charge)
        {
            sources.push((charge, "<NonbondedForce>".to_string()));
        }
        for template in &ff.residue_templates {
            for atom in &template.atoms {
                if atom.atom_type == atom_type {
                    if let Some(charge) = atom.charge {
                        sources.push((charge, format!("the residue template {}", template.name)));
                    }
                }
            }
        }
        for (charge, source) in sources {
            if charge != gbsa_charge {
                if !types.iter().any(|t| t == atom_type) {
                    types.push(atom_type.to_string());
                }
                example.get_or_insert_with(|| {
                    format!(
                        "type {atom_type} has charge {gbsa_charge} in <GBSAOBCForce> but {charge} in {source}"
                    )
                });
                break;
            }
        }
    }
    example.map(|example| Problem::GbsaCharge { types, example })
}

/// True when no parameter or template collection received any entry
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

/// Helper to get a required attribute as string. Attributes are checked by `prescan`, so an
/// attribute that is there is read.
fn get_attr(e: &BytesStart, name: &[u8]) -> Result<String, Problem> {
    get_attr_opt(e, name).ok_or_else(|| {
        bad(
            e,
            &String::from_utf8_lossy(name),
            "missing required attribute",
        )
    })
}

/// Helper to get an optional attribute as string
fn get_attr_opt(e: &BytesStart, name: &[u8]) -> Option<String> {
    e.attributes()
        .flatten()
        .find(|attr| attr.key.as_ref() == name)
        .map(|attr| String::from_utf8_lossy(&attr.value).to_string())
}

/// Helper to get one of two attributes (e.g. "class1" or "type1")
fn get_attr_either(e: &BytesStart, name1: &[u8], name2: &[u8]) -> Result<String, Problem> {
    get_attr_opt(e, name1)
        .or_else(|| get_attr_opt(e, name2))
        .ok_or_else(|| {
            bad(
                e,
                &format!(
                    "{} or {}",
                    String::from_utf8_lossy(name1),
                    String::from_utf8_lossy(name2)
                ),
                "missing required attribute",
            )
        })
}

/// Parse a number that must be finite. NaN and infinity are refused, not stored.
fn parse_finite_f32(e: &BytesStart, name: &[u8], text: &str) -> Result<f32, Problem> {
    match text.trim().parse::<f32>() {
        Ok(value) if value.is_finite() => Ok(value),
        _ => Err(bad(
            e,
            &String::from_utf8_lossy(name),
            format!("'{text}' is not a finite number"),
        )),
    }
}

/// Helper to parse f32 attribute
fn get_attr_f32(e: &BytesStart, name: &[u8]) -> Result<f32, Problem> {
    let val = get_attr(e, name)?;
    parse_finite_f32(e, name, &val)
}

/// Helper to parse optional f32 attribute: `None` when absent, an error when unparsable
fn get_attr_f32_opt(e: &BytesStart, name: &[u8]) -> Result<Option<f32>, Problem> {
    match get_attr_opt(e, name) {
        None => Ok(None),
        Some(text) => parse_finite_f32(e, name, &text).map(Some),
    }
}

/// Helper to parse u32 attribute
fn get_attr_u32(e: &BytesStart, name: &[u8]) -> Result<u32, Problem> {
    let val = get_attr(e, name)?;
    val.trim().parse::<u32>().map_err(|_| {
        bad(
            e,
            &String::from_utf8_lossy(name),
            format!("'{val}' is not a non-negative integer"),
        )
    })
}

/// Parse the children of <AtomTypes>
fn parse_atom_types<R: std::io::BufRead>(
    reader: &mut Reader<R>,
    ff: &mut ForceField,
    findings: &mut Findings,
) -> Result<(), ParseError> {
    let mut buf = Vec::new();
    loop {
        let at = reader.buffer_position();
        match reader.read_event_into(&mut buf) {
            Ok(Event::Start(ref e)) if e.name().as_ref() == b"Type" => {
                let name = get_attr(e, b"name");
                let class = get_attr_either(e, b"class", b"type");
                let element = get_attr_opt(e, b"element");
                let mass = get_attr_f32(e, b"mass");
                let charge = get_attr_f32_opt(e, b"charge");
                match (name, class, element, mass, charge) {
                    (Ok(name), class, element, Ok(mass), Ok(charge)) => {
                        // class falls back to name, and element to empty, as before
                        let class = class.unwrap_or_else(|_| name.clone());
                        ff.atom_types.push(AtomType {
                            name,
                            class,
                            element: element.unwrap_or_default(),
                            mass,
                            charge,
                        });
                    }
                    (name, _, _, mass, charge) => {
                        findings.push_all(at, [name.err(), mass.err(), charge.err()])
                    }
                }
            }
            Ok(Event::Start(ref e)) => {
                unknown_child(reader, findings, at, "AtomTypes", e)?;
            }
            Ok(Event::End(ref e)) if e.name().as_ref() == b"AtomTypes" => break,
            Ok(Event::Eof) => break,
            Err(e) => return Err(document_error("", e)),
            _ => {}
        }
        buf.clear();
    }
    Ok(())
}

/// Parse the children of <Residues>
fn parse_residues<R: std::io::BufRead>(
    reader: &mut Reader<R>,
    ff: &mut ForceField,
    findings: &mut Findings,
) -> Result<(), ParseError> {
    let mut buf = Vec::new();
    loop {
        let at = reader.buffer_position();
        match reader.read_event_into(&mut buf) {
            Ok(Event::Start(ref e)) if e.name().as_ref() == b"Residue" => {
                if let Some(template) = parse_single_residue(reader, e, findings)? {
                    ff.residue_templates.push(template);
                }
            }
            Ok(Event::Start(ref e)) => {
                unknown_child(reader, findings, at, "Residues", e)?;
            }
            Ok(Event::End(ref e)) if e.name().as_ref() == b"Residues" => break,
            Ok(Event::Eof) => break,
            Err(e) => return Err(document_error("", e)),
            _ => {}
        }
        buf.clear();
    }
    Ok(())
}

/// Parse a single <Residue> element, whose start tag was just read. `None` when the residue
/// has a problem: the problem is recorded and the residue is skipped whole.
fn parse_single_residue<R: std::io::BufRead>(
    reader: &mut Reader<R>,
    start: &BytesStart,
    findings: &mut Findings,
) -> Result<Option<ResidueTemplate>, ParseError> {
    let at = reader.buffer_position();
    let header = (|| -> Result<(String, Option<u32>), Problem> {
        let name = get_attr(start, b"name")?;
        let override_level = match get_attr_opt(start, b"override") {
            None => None,
            Some(text) => Some(
                text.trim()
                    .parse::<u32>()
                    .map_err(|_| bad(start, "override", format!("'{text}' is not an integer")))?,
            ),
        };
        Ok((name, override_level))
    })();
    let (name, override_level) = match header {
        Ok(header) => header,
        Err(problem) => {
            findings.push(at, problem);
            skip_rest(reader)?;
            return Ok(None);
        }
    };

    let mut atoms: Vec<ResidueAtom> = Vec::new();
    let mut bonds = Vec::new();
    let mut external_bonds = Vec::new();
    let mut buf = Vec::new();

    loop {
        let at = reader.buffer_position();
        match reader.read_event_into(&mut buf) {
            Ok(Event::Start(ref e)) => match e.name().as_ref() {
                b"Atom" => {
                    let atom = (|| -> Result<ResidueAtom, Problem> {
                        let atom_name = get_attr(e, b"name")?;
                        let atom_type = get_attr(e, b"type")?;
                        // L2: an empty type is not a type. Impropers would skip the atom without a
                        // word, so refuse it here, where the residue and atom are still known.
                        if atom_type.is_empty() {
                            return Err(bad(
                                e,
                                "type",
                                format!("residue '{name}' atom '{atom_name}' has an empty type"),
                            ));
                        }
                        Ok(ResidueAtom {
                            name: atom_name,
                            atom_type,
                            charge: get_attr_f32_opt(e, b"charge")?,
                        })
                    })();
                    match atom {
                        Ok(atom) => atoms.push(atom),
                        Err(problem) => findings.push(at, problem),
                    }
                }
                b"Bond" => {
                    let pair = (|| -> Result<(String, String), Problem> {
                        // Try "atomName1"/"atomName2" first
                        if let (Some(n1), Some(n2)) =
                            (get_attr_opt(e, b"atomName1"), get_attr_opt(e, b"atomName2"))
                        {
                            return Ok((n1, n2));
                        }
                        // Try "from"/"to" (indices or names)
                        let from = get_attr(e, b"from")?;
                        let to = get_attr(e, b"to")?;
                        Ok((
                            atom_ref(e, &atoms, &from, "Bond")?,
                            atom_ref(e, &atoms, &to, "Bond")?,
                        ))
                    })();
                    match pair {
                        Ok(pair) => bonds.push(pair),
                        Err(problem) => findings.push(at, problem),
                    }
                }
                b"ExternalBond" => {
                    let name = (|| -> Result<String, Problem> {
                        match get_attr_opt(e, b"atomName") {
                            Some(name) => Ok(name),
                            None => atom_ref(e, &atoms, &get_attr(e, b"from")?, "ExternalBond"),
                        }
                    })();
                    match name {
                        Ok(name) => external_bonds.push(name),
                        Err(problem) => findings.push(at, problem),
                    }
                }
                _ => {
                    unknown_child(reader, findings, at, "Residues/Residue", e)?;
                }
            },
            Ok(Event::End(ref e)) if e.name().as_ref() == b"Residue" => break,
            Ok(Event::Eof) => break,
            Err(e) => return Err(document_error("", e)),
            _ => {}
        }
        buf.clear();
    }

    Ok(Some(ResidueTemplate {
        name,
        atoms,
        bonds,
        external_bonds,
        override_level,
    }))
}

/// The atom name that a `from`/`to` value refers to: an index into the atoms read so far, or a
/// name
fn atom_ref(
    e: &BytesStart,
    atoms: &[ResidueAtom],
    value: &str,
    kind: &str,
) -> Result<String, Problem> {
    match value.parse::<usize>() {
        Ok(idx) => atoms
            .get(idx)
            .map(|a| a.name.clone())
            .ok_or_else(|| bad(e, "", format!("{kind} index {idx} out of bounds"))),
        Err(_) => Ok(value.to_string()),
    }
}

/// One atom of a bonded entry: `class{n}` or `type{n}`, never both (OpenMM's rule). Returns the
/// name and what it names. The message names the element, the attribute and the value.
fn get_key(e: &BytesStart, n: u8) -> Result<(String, KeyKind), Problem> {
    let class_attr = format!("class{n}");
    let type_attr = format!("type{n}");
    let class = get_attr_opt(e, class_attr.as_bytes());
    let typ = get_attr_opt(e, type_attr.as_bytes());
    match (typ, class) {
        (Some(t), Some(c)) => Err(bad(
            e,
            &format!("{type_attr}/{class_attr}"),
            format!(
                "atom {n} names both a type (\"{t}\") and a class (\"{c}\"); OpenMM refuses this"
            ),
        )),
        (Some(name), None) | (None, Some(name)) if name.is_empty() => Err(bad(
            e,
            &format!("{type_attr} or {class_attr}"),
            "is empty; proxide refuses an empty type or class in a bonded entry",
        )),
        (Some(name), None) => Ok((name, KeyKind::Type)),
        (None, Some(name)) => Ok((name, KeyKind::Class)),
        (None, None) => Err(bad(
            e,
            &format!("{class_attr} or {type_attr}"),
            "missing required attribute",
        )),
    }
}

/// Parse the children of <HarmonicBondForce>
fn parse_harmonic_bonds<R: std::io::BufRead>(
    reader: &mut Reader<R>,
    ff: &mut ForceField,
    findings: &mut Findings,
) -> Result<(), ParseError> {
    let mut buf = Vec::new();
    loop {
        let at = reader.buffer_position();
        match reader.read_event_into(&mut buf) {
            Ok(Event::Start(ref e)) if e.name().as_ref() == b"Bond" => {
                let key1 = get_key(e, 1);
                let key2 = get_key(e, 2);
                let k = get_attr_f32(e, b"k");
                let length = get_attr_f32(e, b"length");
                match (key1, key2, k, length) {
                    (Ok((class1, kind1)), Ok((class2, kind2)), Ok(k), Ok(length)) => {
                        ff.harmonic_bonds.push(HarmonicBondParam {
                            class1,
                            class2,
                            kind1,
                            kind2,
                            k,
                            length,
                        });
                    }
                    (key1, key2, k, length) => {
                        findings.push_all(at, [key1.err(), key2.err(), k.err(), length.err()])
                    }
                }
            }
            Ok(Event::Start(ref e)) => {
                unknown_child(reader, findings, at, "HarmonicBondForce", e)?;
            }
            Ok(Event::End(ref e)) if e.name().as_ref() == b"HarmonicBondForce" => break,
            Ok(Event::Eof) => break,
            Err(e) => return Err(document_error("", e)),
            _ => {}
        }
        buf.clear();
    }
    Ok(())
}

/// Parse the children of <HarmonicAngleForce>
fn parse_harmonic_angles<R: std::io::BufRead>(
    reader: &mut Reader<R>,
    ff: &mut ForceField,
    findings: &mut Findings,
) -> Result<(), ParseError> {
    let mut buf = Vec::new();
    loop {
        let at = reader.buffer_position();
        match reader.read_event_into(&mut buf) {
            Ok(Event::Start(ref e)) if e.name().as_ref() == b"Angle" => {
                let key1 = get_key(e, 1);
                let key2 = get_key(e, 2);
                let key3 = get_key(e, 3);
                let k = get_attr_f32(e, b"k");
                let angle = get_attr_f32(e, b"angle");
                match (key1, key2, key3, k, angle) {
                    (
                        Ok((class1, kind1)),
                        Ok((class2, kind2)),
                        Ok((class3, kind3)),
                        Ok(k),
                        Ok(angle),
                    ) => {
                        ff.harmonic_angles.push(HarmonicAngleParam {
                            class1,
                            class2,
                            class3,
                            kind1,
                            kind2,
                            kind3,
                            k,
                            angle,
                        });
                    }
                    (key1, key2, key3, k, angle) => findings.push_all(
                        at,
                        [key1.err(), key2.err(), key3.err(), k.err(), angle.err()],
                    ),
                }
            }
            Ok(Event::Start(ref e)) => {
                unknown_child(reader, findings, at, "HarmonicAngleForce", e)?;
            }
            Ok(Event::End(ref e)) if e.name().as_ref() == b"HarmonicAngleForce" => break,
            Ok(Event::Eof) => break,
            Err(e) => return Err(document_error("", e)),
            _ => {}
        }
        buf.clear();
    }
    Ok(())
}

/// Read the `ordering` attribute of a `<PeriodicTorsionForce>` start tag.
///
/// OpenMM applies this attribute to every `<Improper>` in the element. Any value other than
/// `default` or `amber` is a problem that names the value; it is never read as a default.
fn improper_ordering_attr(e: &BytesStart) -> Result<ImproperOrdering, Problem> {
    match get_attr_opt(e, b"ordering").as_deref() {
        None | Some("default") => Ok(ImproperOrdering::Default),
        Some("amber") => Ok(ImproperOrdering::Amber),
        Some(other) => Err(bad(
            e,
            "ordering",
            format!("\"{other}\" is not supported: only \"default\" (or no attribute) and \"amber\" are implemented"),
        )),
    }
}

/// Parse the children of <PeriodicTorsionForce>
fn parse_periodic_torsions<R: std::io::BufRead>(
    reader: &mut Reader<R>,
    ff: &mut ForceField,
    findings: &mut Findings,
    improper_ordering: ImproperOrdering,
) -> Result<(), ParseError> {
    let mut buf = Vec::new();
    loop {
        let at = reader.buffer_position();
        match reader.read_event_into(&mut buf) {
            Ok(Event::Start(ref e)) => match e.name().as_ref() {
                b"Proper" => match parse_torsion_element(e) {
                    Ok(torsion) => ff.proper_torsions.push(ProperTorsionParam {
                        class1: torsion.0,
                        class2: torsion.1,
                        class3: torsion.2,
                        class4: torsion.3,
                        terms: torsion.4,
                    }),
                    Err(problem) => findings.push(at, problem),
                },
                b"Improper" => match parse_torsion_element(e) {
                    Ok(torsion) => ff.improper_torsions.push(ImproperTorsionParam {
                        class1: torsion.0,
                        class2: torsion.1,
                        class3: torsion.2,
                        class4: torsion.3,
                        terms: torsion.4,
                        ordering: improper_ordering,
                    }),
                    Err(problem) => findings.push(at, problem),
                },
                _ => {
                    unknown_child(reader, findings, at, "PeriodicTorsionForce", e)?;
                }
            },
            Ok(Event::End(ref e)) if e.name().as_ref() == b"PeriodicTorsionForce" => break,
            Ok(Event::Eof) => break,
            Err(e) => return Err(document_error("", e)),
            _ => {}
        }
        buf.clear();
    }
    Ok(())
}

/// One torsion term from `periodicity`, `phase` and `k` attributes with the given names.
/// `None` when none of the three is present. Refuses a partial term and a periodicity that is
/// not a non-negative integer.
fn torsion_term(
    e: &BytesStart,
    per_key: &[u8],
    phase_key: &[u8],
    k_key: &[u8],
) -> Result<Option<TorsionTerm>, Problem> {
    let per = get_attr_f32_opt(e, per_key)?;
    let phase = get_attr_f32_opt(e, phase_key)?;
    let k = get_attr_f32_opt(e, k_key)?;
    match (per, phase, k) {
        (None, None, None) => Ok(None),
        (Some(per), Some(phase), Some(k)) => {
            if per < 0.0 || per.fract() != 0.0 {
                return Err(bad(
                    e,
                    &String::from_utf8_lossy(per_key),
                    format!("periodicity {per} is not a non-negative integer"),
                ));
            }
            Ok(Some(TorsionTerm {
                periodicity: per as u32,
                phase,
                k,
            }))
        }
        _ => Err(bad(
            e,
            &String::from_utf8_lossy(per_key),
            "torsion term is incomplete: periodicity, phase and k must be given together",
        )),
    }
}

/// Parse a torsion element with potentially multiple periodicities
fn parse_torsion_element(
    e: &BytesStart,
) -> Result<(String, String, String, String, Vec<TorsionTerm>), Problem> {
    let class1 = get_attr_opt(e, b"class1")
        .or(get_attr_opt(e, b"type1"))
        .unwrap_or_default();
    let class2 = get_attr_opt(e, b"class2")
        .or(get_attr_opt(e, b"type2"))
        .unwrap_or_default();
    let class3 = get_attr_opt(e, b"class3")
        .or(get_attr_opt(e, b"type3"))
        .unwrap_or_default();
    let class4 = get_attr_opt(e, b"class4")
        .or(get_attr_opt(e, b"type4"))
        .unwrap_or_default();

    let mut terms = Vec::new();

    // A term is periodicity, phase and k together. A partial term is an error, not a skip.
    if let Some(term) = torsion_term(e, b"periodicity", b"phase", b"k")? {
        terms.push(term);
    }
    for i in 1..=6 {
        let per_key = format!("periodicity{}", i);
        let phase_key = format!("phase{}", i);
        let k_key = format!("k{}", i);
        if let Some(term) = torsion_term(
            e,
            per_key.as_bytes(),
            phase_key.as_bytes(),
            k_key.as_bytes(),
        )? {
            terms.push(term);
        }
    }
    // Terms 7 and up are not read. Refuse them rather than drop them.
    for attr in e.attributes().flatten() {
        let key = String::from_utf8_lossy(attr.key.as_ref()).into_owned();
        if let Some(index) = key
            .strip_prefix("periodicity")
            .and_then(|n| n.parse::<u32>().ok())
        {
            if index > 6 {
                return Err(bad(
                    e,
                    &key,
                    format!(
                        "torsion term {index} is not read: only periodicity1 to periodicity6 are"
                    ),
                ));
            }
        }
    }

    Ok((class1, class2, class3, class4, terms))
}

/// Parse <NonbondedForce> section
///
/// Note: In some force fields (like ff19SB), atoms use "class" instead of "type",
/// and charges are defined per-residue rather than per-atom-type.
fn parse_nonbonded<R: std::io::BufRead>(
    reader: &mut Reader<R>,
    ff: &mut ForceField,
    findings: &mut Findings,
    e: &BytesStart,
) -> Result<(), ParseError> {
    let at = reader.buffer_position();
    // A missing scale is refused: proxide does not assume AMBER's 0.5 and 0.833333.
    let lj = match get_attr_f32_opt(e, b"lj14scale") {
        Ok(Some(value)) => Some(value),
        Ok(None) => {
            findings.push(
                at,
                Problem::MissingScale {
                    attribute: "lj14scale",
                },
            );
            None
        }
        Err(problem) => {
            findings.push(at, problem);
            None
        }
    };
    let coulomb = match get_attr_f32_opt(e, b"coulomb14scale") {
        Ok(Some(value)) => Some(value),
        Ok(None) => {
            findings.push(
                at,
                Problem::MissingScale {
                    attribute: "coulomb14scale",
                },
            );
            None
        }
        Err(problem) => {
            findings.push(at, problem);
            None
        }
    };
    if let (Some(lj), Some(coulomb)) = (lj, coulomb) {
        match findings.scales {
            None => findings.scales = Some((lj, coulomb)),
            Some((first_lj, first_coulomb)) if (first_lj, first_coulomb) != (lj, coulomb) => {
                findings.push(
                    at,
                    Problem::ConflictingScales {
                        detail: format!(
                            "lj14scale {lj}, coulomb14scale {coulomb} against lj14scale {first_lj}, coulomb14scale {first_coulomb}"
                        ),
                    },
                );
            }
            Some(_) => {}
        }
    }
    if let Some(lj) = lj {
        ff.lj14scale = lj;
    }
    if let Some(coulomb) = coulomb {
        ff.coulomb14scale = coulomb;
    }

    // Where an <Atom> gives a charge, and where UseAttributeFromResidue says the charge comes
    // from the residue. OpenMM refuses a section that has both.
    let mut atom_charge_at: Option<usize> = None;
    let mut residue_charge_at: Option<usize> = None;
    let mut uncharged_entries: Vec<(usize, String)> = Vec::new();
    let mut buf = Vec::new();
    loop {
        let at = reader.buffer_position();
        match reader.read_event_into(&mut buf) {
            Ok(Event::Start(ref e)) if e.name().as_ref() == b"Atom" => {
                // OpenMM names a type or a class, never both (`_findAtomTypes`), and refuses both.
                let type_name = get_attr_opt(e, b"type");
                let class_name = get_attr_opt(e, b"class");
                let by_class = class_name.is_some() && type_name.is_none();
                let atom_type = match (type_name, class_name) {
                    (Some(_), Some(_)) => Err(bad(
                        e,
                        "type",
                        "names both a type and a class; OpenMM refuses this",
                    )),
                    // OpenMM registers every type under the empty class, so an empty name means
                    // every type. proxide does not support that, and refuses it.
                    (Some(name), None) if name.is_empty() => Err(bad(
                        e,
                        "type",
                        "is empty; OpenMM applies an empty type to every type, and proxide refuses this",
                    )),
                    (None, Some(name)) if name.is_empty() => Err(bad(
                        e,
                        "class",
                        "is empty; OpenMM applies an empty class to every type, and proxide refuses this",
                    )),
                    (Some(name), None) | (None, Some(name)) => Ok(name),
                    (None, None) => Err(bad(e, "type or class", "missing required attribute")),
                };
                // Absent means this entry gives no charge; the residue template's charge applies
                // when this is the winning entry for its name (see resolve_nonbonded_charges)
                let charge = get_attr_f32_opt(e, b"charge");
                if matches!(charge, Ok(Some(_))) {
                    atom_charge_at.get_or_insert(at);
                }
                if matches!(charge, Ok(None)) {
                    if let Ok(name) = &atom_type {
                        let entry = if by_class {
                            format!("class=\"{name}\"")
                        } else {
                            format!("type=\"{name}\"")
                        };
                        uncharged_entries.push((at, entry));
                    }
                }
                let sigma = get_attr_f32(e, b"sigma");
                let epsilon = get_attr_f32(e, b"epsilon");
                match (atom_type, charge, sigma, epsilon) {
                    (Ok(atom_type), Ok(charge), Ok(sigma), Ok(epsilon)) => {
                        ff.nonbonded_params.push(NonbondedParam {
                            atom_type,
                            by_class,
                            charge,
                            sigma,
                            epsilon,
                        });
                    }
                    (atom_type, charge, sigma, epsilon) => findings.push_all(
                        at,
                        [atom_type.err(), charge.err(), sigma.err(), epsilon.err()],
                    ),
                }
            }
            Ok(Event::Start(ref e)) if e.name().as_ref() == b"Exception" => {
                let type1 = get_attr(e, b"type1");
                let type2 = get_attr(e, b"type2");
                let charge_prod = get_attr_f32(e, b"chargeProd");
                let sigma = get_attr_f32(e, b"sigma");
                let epsilon = get_attr_f32(e, b"epsilon");
                match (type1, type2, charge_prod, sigma, epsilon) {
                    (Ok(type1), Ok(type2), Ok(charge_prod), Ok(sigma), Ok(epsilon)) => {
                        ff.exceptions.push(NonbondedException {
                            type1,
                            type2,
                            charge_prod,
                            sigma,
                            epsilon,
                        });
                    }
                    (type1, type2, charge_prod, sigma, epsilon) => findings.push_all(
                        at,
                        [
                            type1.err(),
                            type2.err(),
                            charge_prod.err(),
                            sigma.err(),
                            epsilon.err(),
                        ],
                    ),
                }
            }
            Ok(Event::Start(ref e))
                if e.name().as_ref() == b"UseAttributeFromResidue"
                    && get_attr_opt(e, b"name").as_deref() == Some("charge") =>
            {
                residue_charge_at.get_or_insert(at);
                skip_rest(reader)?;
            }
            Ok(Event::Start(ref e)) => {
                unknown_child(reader, findings, at, "NonbondedForce", e)?;
            }
            Ok(Event::End(ref e)) if e.name().as_ref() == b"NonbondedForce" => break,
            Ok(Event::Eof) => break,
            Err(e) => return Err(document_error("", e)),
            _ => {}
        }
        buf.clear();
    }

    if residue_charge_at.is_none() {
        findings.uncharged_without_residue.extend(uncharged_entries);
    }
    if let (Some(atom_at), Some(_)) = (atom_charge_at, residue_charge_at) {
        findings.push(
            atom_at,
            Problem::Malformed {
                element: "NonbondedForce".to_string(),
                attribute: "charge".to_string(),
                detail: "given both by an <Atom> entry and by <UseAttributeFromResidue name=\"charge\"/>; OpenMM refuses this".to_string(),
            },
        );
    }

    Ok(())
}

/// Parse <GBSAOBCForce> section for implicit solvent
fn parse_gbsa_obc<R: std::io::BufRead>(
    reader: &mut Reader<R>,
    ff: &mut ForceField,
    findings: &mut Findings,
) -> Result<(), ParseError> {
    let mut buf = Vec::new();
    loop {
        let at = reader.buffer_position();
        match reader.read_event_into(&mut buf) {
            Ok(Event::Start(ref e)) if e.name().as_ref() == b"Atom" => {
                let atom_type = get_attr(e, b"type");
                let charge = get_attr_f32_opt(e, b"charge");
                let radius = get_attr_f32(e, b"radius");
                let scale = get_attr_f32(e, b"scale");
                match (atom_type, charge, radius, scale) {
                    (Ok(atom_type), Ok(charge), Ok(radius), Ok(scale)) => {
                        ff.gbsa_obc_params.push(GBSAOBCParam {
                            atom_type,
                            charge,
                            radius,
                            scale,
                        });
                    }
                    (atom_type, charge, radius, scale) => {
                        findings.push_all(
                            at,
                            [atom_type.err(), charge.err(), radius.err(), scale.err()],
                        );
                    }
                }
            }
            Ok(Event::Start(ref e)) => {
                unknown_child(reader, findings, at, "GBSAOBCForce", e)?;
            }
            Ok(Event::End(ref e)) if e.name().as_ref() == b"GBSAOBCForce" => break,
            Ok(Event::Eof) => break,
            Err(e) => return Err(document_error("", e)),
            _ => {}
        }
        buf.clear();
    }

    Ok(())
}

/// Parse <CMAPTorsionForce> section
fn parse_cmap<R: std::io::BufRead>(
    reader: &mut Reader<R>,
    ff: &mut ForceField,
    findings: &mut Findings,
) -> Result<(), ParseError> {
    let mut buf = Vec::new();
    let mut maps = Vec::new();
    let mut torsions = Vec::new();

    loop {
        let at = reader.buffer_position();
        match reader.read_event_into(&mut buf) {
            Ok(Event::Start(ref e)) if e.name().as_ref() == b"Map" => {
                // The grid is read to its end tag whether or not it is valid
                match parse_cmap_grid(reader)? {
                    Ok(grid) => maps.push(grid),
                    Err(problem) => findings.push(at, problem),
                }
            }
            Ok(Event::Start(ref e)) if e.name().as_ref() == b"Torsion" => {
                let torsion = (|| -> Result<CMAPTorsion, Problem> {
                    Ok(CMAPTorsion {
                        class1: get_attr_either(e, b"class1", b"type1")?,
                        type2: get_attr_either(e, b"class2", b"type2")?,
                        type3: get_attr_either(e, b"class3", b"type3")?,
                        type4: get_attr_either(e, b"class4", b"type4")?,
                        class5: get_attr_either(e, b"class5", b"type5")?,
                        map_index: get_attr_u32(e, b"map")? as usize,
                    })
                })();
                match torsion {
                    Ok(torsion) => torsions.push(torsion),
                    Err(problem) => findings.push(at, problem),
                }
            }
            Ok(Event::Start(ref e)) => {
                unknown_child(reader, findings, at, "CMAPTorsionForce", e)?;
            }
            Ok(Event::End(ref e)) if e.name().as_ref() == b"CMAPTorsionForce" => break,
            Ok(Event::Eof) => break,
            Err(e) => return Err(document_error("", e)),
            _ => {}
        }
        buf.clear();
    }

    if !maps.is_empty() {
        ff.cmap_data = Some(CMAPData { maps, torsions });
    }

    Ok(())
}

/// Parse the grid of one <Map>, whose start tag was just read, up to its end tag. The outer
/// `Result` is fatal; the inner one is the problem with this grid.
fn parse_cmap_grid<R: std::io::BufRead>(
    reader: &mut Reader<R>,
) -> Result<Result<CMAPGrid, Problem>, ParseError> {
    let mut buf = Vec::new();
    let mut text_content = String::new();
    let mut problem: Option<Problem> = None;
    let map = |detail: String| Problem::Malformed {
        element: "Map".to_string(),
        attribute: String::new(),
        detail,
    };

    loop {
        match reader.read_event_into(&mut buf) {
            Ok(Event::Text(e)) => match e.unescape() {
                // A comment or a CDATA section separates the numbers on either side of it
                Ok(text) => {
                    text_content.push_str(&text);
                    text_content.push(' ');
                }
                Err(err) => problem = problem.or(Some(map(format!("text cannot be read ({err})")))),
            },
            Ok(Event::CData(e)) => match cdata_text(&e) {
                Ok(text) => {
                    text_content.push_str(&text);
                    text_content.push(' ');
                }
                Err(err) => problem = problem.or(Some(map(format!("text cannot be read ({err})")))),
            },
            Ok(Event::Start(ref e)) => {
                problem = problem.or(Some(map(format!(
                    "<{}> is not part of a CMAP grid",
                    String::from_utf8_lossy(e.name().as_ref())
                ))));
            }
            Ok(Event::End(ref e)) if e.name().as_ref() == b"Map" => break,
            Ok(Event::Eof) => break,
            Err(e) => return Err(document_error("", e)),
            _ => {}
        }
        buf.clear();
    }

    if let Some(problem) = problem {
        return Ok(Err(problem));
    }
    // Parse space-separated floats
    let mut energies: Vec<f32> = Vec::new();
    for token in text_content.split_whitespace() {
        match token.parse::<f32>() {
            Ok(value) if value.is_finite() => energies.push(value),
            _ => {
                return Ok(Err(map(format!(
                    "CMAP energy '{token}' is not a finite number"
                ))))
            }
        }
    }
    if energies.is_empty() {
        return Ok(Err(map("CMAP grid is empty".to_string())));
    }

    // Determine grid size (typically 24x24 = 576): the grid must be square
    let size = (energies.len() as f64).sqrt().round() as usize;
    if size * size != energies.len() {
        return Ok(Err(map(format!(
            "CMAP grid of {} values is not square",
            energies.len()
        ))));
    }

    Ok(Ok(CMAPGrid { size, energies }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_atom_types_xml() {
        let xml = r#"<?xml version="1.0"?>
        <ForceField>
          <AtomTypes>
            <Type class="protein-C" element="C" mass="12.01" name="protein-C" />
            <Type class="protein-N" element="N" mass="14.01" name="protein-N" />
          </AtomTypes>
        </ForceField>"#;

        let ff = parse_xml_reader(xml.as_bytes(), "test".to_string()).unwrap();

        assert_eq!(ff.atom_types.len(), 2);
        assert_eq!(ff.atom_types[0].name, "protein-C");
        assert_eq!(ff.atom_types[0].mass, 12.01);
        assert_eq!(ff.atom_types[1].element, "N");
    }

    #[test]
    fn test_parse_residue_xml() {
        let xml = r#"<?xml version="1.0"?>
        <ForceField>
          <Residues>
            <Residue name="ALA">
              <Atom charge="-0.4157" name="N" type="protein-N" />
              <Atom charge="0.2719" name="H" type="protein-H" />
              <Bond atomName1="N" atomName2="H" />
              <ExternalBond atomName="N" />
            </Residue>
          </Residues>
        </ForceField>"#;

        let ff = parse_xml_reader(xml.as_bytes(), "test".to_string()).unwrap();

        assert_eq!(ff.residue_templates.len(), 1);
        assert_eq!(ff.residue_templates[0].name, "ALA");
        assert_eq!(ff.residue_templates[0].atoms.len(), 2);
        assert_eq!(ff.residue_templates[0].bonds.len(), 1);
        assert_eq!(ff.residue_templates[0].external_bonds.len(), 1);
    }

    #[test]
    fn test_bonded_entries_record_type_or_class_per_atom() {
        let xml = r#"<?xml version="1.0"?>
        <ForceField>
          <HarmonicBondForce>
            <Bond class1="C" class2="N" k="1.0" length="0.1" />
            <Bond type1="protein-C" type2="protein-N" k="2.0" length="0.2" />
          </HarmonicBondForce>
          <HarmonicAngleForce>
            <Angle class1="C" type2="protein-N" class3="H" k="3.0" angle="1.0" />
          </HarmonicAngleForce>
        </ForceField>"#;
        let ff = parse_xml_reader(xml.as_bytes(), "test".to_string()).unwrap();
        assert_eq!(ff.harmonic_bonds[0].kind1, KeyKind::Class);
        assert_eq!(ff.harmonic_bonds[0].kind2, KeyKind::Class);
        assert_eq!(ff.harmonic_bonds[1].class1, "protein-C");
        assert_eq!(ff.harmonic_bonds[1].kind1, KeyKind::Type);
        assert_eq!(ff.harmonic_bonds[1].kind2, KeyKind::Type);
        // Kinds are per atom: one angle may name its ends by class and its centre by type.
        assert_eq!(ff.harmonic_angles[0].kind1, KeyKind::Class);
        assert_eq!(ff.harmonic_angles[0].kind2, KeyKind::Type);
        assert_eq!(ff.harmonic_angles[0].kind3, KeyKind::Class);
    }

    #[test]
    fn test_bonded_atom_with_type_and_class_is_refused_with_its_values() {
        let xml = r#"<?xml version="1.0"?>
        <ForceField>
          <HarmonicBondForce>
            <Bond class1="C" type1="protein-C" class2="N" k="1.0" length="0.1" />
          </HarmonicBondForce>
        </ForceField>"#;
        let err = parse_xml_reader(xml.as_bytes(), "both.xml".to_string()).unwrap_err();
        let message = err.to_string();
        assert!(message.contains("both.xml"), "{message}");
        assert!(message.contains("<Bond>"), "{message}");
        assert!(
            message.contains("atom 1 names both a type (\"protein-C\") and a class (\"C\")"),
            "{message}"
        );
    }

    #[test]
    fn test_parse_harmonic_bond_xml() {
        let xml = r#"<?xml version="1.0"?>
        <ForceField>
          <HarmonicBondForce>
            <Bond class1="protein-C" class2="protein-N" k="410031.0" length="0.1335" />
          </HarmonicBondForce>
        </ForceField>"#;

        let ff = parse_xml_reader(xml.as_bytes(), "test".to_string()).unwrap();

        assert_eq!(ff.harmonic_bonds.len(), 1);
        assert_eq!(ff.harmonic_bonds[0].k, 410031.0);
        assert_eq!(ff.harmonic_bonds[0].length, 0.1335);
    }

    #[test]
    fn test_parse_periodic_torsion_xml() {
        let xml = r#"<?xml version="1.0"?>
        <ForceField>
          <PeriodicTorsionForce>
            <Proper class1="C" class2="CA" class3="CA" class4="C" periodicity1="3" phase1="0" k1="1.0" />
            <Improper class1="N" class2="C" class3="CA" class4="O" periodicity1="2" phase1="3.1415927" k1="2.5" />
          </PeriodicTorsionForce>
        </ForceField>"#;

        let ff = parse_xml_reader(xml.as_bytes(), "test".to_string()).unwrap();

        assert_eq!(ff.proper_torsions.len(), 1);
        assert_eq!(ff.proper_torsions[0].terms[0].periodicity, 3);
        assert_eq!(ff.proper_torsions[0].terms[0].k, 1.0);

        assert_eq!(ff.improper_torsions.len(), 1);
        assert!((ff.improper_torsions[0].terms[0].phase - std::f32::consts::PI).abs() < 0.01);
    }

    #[test]
    fn test_parse_nonbonded_exceptions_xml() {
        let xml = r#"<?xml version="1.0"?>
        <ForceField>
          <NonbondedForce lj14scale="0.5" coulomb14scale="0.833333">
            <Atom type="C" sigma="0.3" epsilon="0.1" />
            <Exception type1="C" type2="N" chargeProd="0.5" sigma="0.2" epsilon="0.05" />
          </NonbondedForce>
        </ForceField>"#;

        let ff = parse_xml_reader(xml.as_bytes(), "test".to_string()).unwrap();

        assert_eq!(ff.nonbonded_params.len(), 1);
        assert_eq!(ff.nonbonded_params[0].sigma, 0.3);

        assert_eq!(ff.exceptions.len(), 1);
        assert_eq!(ff.exceptions[0].type1, "C");
        assert_eq!(ff.exceptions[0].charge_prod, 0.5);
    }

    #[test]
    fn test_parse_malformed_xml() {
        let xml = r#"<?xml version="1.0"?>
        <ForceField>
          <HarmonicBondForce>
            <Bond class1="A" k="not_a_float" length="0.1" />
          </HarmonicBondForce>
        </ForceField>"#;

        let res = parse_xml_reader(xml.as_bytes(), "test".to_string());
        assert!(res.is_err());
    }

    #[test]
    fn test_parse_harmonic_angle_xml() {
        let xml = r#"<?xml version="1.0"?>
        <ForceField>
          <HarmonicAngleForce>
            <Angle angle="1.902" class1="C" class2="N" class3="H" k="418.4" />
          </HarmonicAngleForce>
        </ForceField>"#;

        let ff = parse_xml_reader(xml.as_bytes(), "test".to_string()).unwrap();

        assert_eq!(ff.harmonic_angles.len(), 1);
        assert_eq!(ff.harmonic_angles[0].angle, 1.902);
        assert_eq!(ff.harmonic_angles[0].k, 418.4);
        assert_eq!(ff.harmonic_angles[0].class1, "C");
    }

    #[test]
    fn test_parse_gbsa_obc_xml() {
        let xml = r#"<?xml version="1.0"?>
        <ForceField>
          <GBSAOBCForce>
            <Atom radius="0.15" scale="0.8" type="C" />
          </GBSAOBCForce>
        </ForceField>"#;

        let ff = parse_xml_reader(xml.as_bytes(), "test".to_string()).unwrap();

        assert_eq!(ff.gbsa_obc_params.len(), 1);
        assert_eq!(ff.gbsa_obc_params[0].radius, 0.15);
        assert_eq!(ff.gbsa_obc_params[0].scale, 0.8);
    }

    #[test]
    fn test_parse_cmap_xml() {
        let xml = r#"<?xml version="1.0"?>
        <ForceField>
          <CMAPTorsionForce>
            <Map>
              0.1 0.2
              0.3 0.4
            </Map>
            <Torsion class1="N" class2="CA" class3="C" class4="N" class5="CA" map="0" />
          </CMAPTorsionForce>
        </ForceField>"#;

        let ff = parse_xml_reader(xml.as_bytes(), "test".to_string()).unwrap();

        assert!(ff.cmap_data.is_some());
        let cmap = ff.cmap_data.as_ref().unwrap();
        assert_eq!(cmap.maps.len(), 1);
        assert_eq!(cmap.maps[0].size, 2); // sqrt(4)
        assert_eq!(cmap.maps[0].energies, vec![0.1, 0.2, 0.3, 0.4]);
        assert_eq!(cmap.torsions.len(), 1);
        assert_eq!(cmap.torsions[0].map_index, 0);
    }

    #[test]
    fn test_parse_residue_bond_indices() {
        let xml = r#"<?xml version="1.0"?>
        <ForceField>
          <Residues>
            <Residue name="TEST">
              <Atom name="N" type="NT" />
              <Atom name="CA" type="CT" />
              <Bond from="0" to="1" />
              <ExternalBond from="0" />
            </Residue>
          </Residues>
        </ForceField>"#;

        let ff = parse_xml_reader(xml.as_bytes(), "test".to_string()).unwrap();

        let res = &ff.residue_templates[0];
        assert_eq!(res.bonds[0], ("N".to_string(), "CA".to_string()));
        assert_eq!(res.external_bonds[0], "N".to_string());
    }

    #[test]
    fn test_parse_missing_attribute() {
        let xml = r#"<?xml version="1.0"?>
        <ForceField>
          <AtomTypes>
            <Type name="missing_mass" element="C" />
          </AtomTypes>
        </ForceField>"#;

        let problems = problems_of(xml);
        assert!(
            matches!(&problems[..], [Problem::Malformed { element, attribute, .. }]
                if element == "Type" && attribute == "mass"),
            "{problems:?}"
        );
    }

    fn include_targets(xml: &str) -> Vec<String> {
        match parse_xml_reader(xml.as_bytes(), "test".to_string()) {
            Err(ParseError::UnsupportedContent { problems, .. }) => problems
                .iter()
                .filter_map(|p| match p {
                    Problem::Include { targets } => Some(targets.clone()),
                    _ => None,
                })
                .flatten()
                .collect(),
            other => panic!("expected UnsupportedContent, got {other:?}"),
        }
    }

    #[test]
    fn test_include_errors_and_names_every_file() {
        let xml = r#"<ForceField>
          <Include file="a.xml"/>
          <Include file="sub/b.xml"></Include>
        </ForceField>"#;
        assert_eq!(include_targets(xml), ["a.xml", "sub/b.xml"]);
        let message = parse_xml_reader(xml.as_bytes(), "test".to_string())
            .unwrap_err()
            .to_string();
        assert!(message.contains("a.xml") && message.contains("sub/b.xml"));
    }

    #[test]
    fn test_include_errors_even_with_local_parameters() {
        let xml = r#"<ForceField>
          <AtomTypes><Type name="C" class="C" element="C" mass="12.01"/></AtomTypes>
          <Include file="more.xml"/>
        </ForceField>"#;
        assert_eq!(include_targets(xml), ["more.xml"]);
    }

    #[test]
    fn test_include_without_file_attribute_errors() {
        let problems = problems_of(r#"<ForceField><Include/></ForceField>"#);
        assert!(
            matches!(&problems[..], [Problem::Malformed { element, attribute, .. }]
                if element == "Include" && attribute == "file"),
            "{problems:?}"
        );
    }

    #[test]
    fn test_empty_force_field_errors() {
        for xml in ["", "<ForceField/>"] {
            let res = parse_xml_reader(xml.as_bytes(), "test".to_string());
            assert!(
                matches!(res, Err(ParseError::EmptyForceField(_))),
                "{xml:?}: {res:?}"
            );
        }
    }

    #[test]
    fn test_include_nested_in_a_section_errors() {
        let ty = r#"<Type name="C" class="C" element="C" mass="12.01"/>"#;
        for xml in [
            format!(
                r#"<ForceField><AtomTypes>{ty}<Include file="x.xml"/></AtomTypes></ForceField>"#
            ),
            r#"<ForceField><Residues><Residue name="A"><Include file="x.xml"/></Residue></Residues></ForceField>"#.to_string(),
            r#"<ForceField><HarmonicBondForce><Include file="x.xml"></Include></HarmonicBondForce></ForceField>"#.to_string(),
        ] {
            assert_eq!(include_targets(&xml), ["x.xml"], "{xml}");
        }
    }

    const WITH_LJ: &str = r#"<ForceField>
      <AtomTypes><Type name="C" class="C" element="C" mass="12.01"/></AtomTypes>
      <Residues><Residue name="A"><Atom name="C1" type="C"/></Residue></Residues>
      <HarmonicBondForce><Bond class1="C" class2="C" length="0.15" k="1.0"/></HarmonicBondForce>
      <LennardJonesForce lj14scale="1.0"><Atom class="C" sigma="0.3" epsilon="0.4"/></LennardJonesForce>
    </ForceField>"#;

    #[test]
    fn test_lennard_jones_force_errors_at_any_depth() {
        let nested = r#"<ForceField><AtomTypes><LennardJonesForce/></AtomTypes></ForceField>"#;
        for xml in [WITH_LJ, nested] {
            let err = parse_xml_reader(xml.as_bytes(), "test".to_string()).unwrap_err();
            assert!(
                matches!(&err, ParseError::UnsupportedContent { problems, .. }
                    if problems.contains(&Problem::LennardJonesForce)),
                "{err:?}"
            );
            assert!(err.to_string().contains("LennardJonesForce"), "{err}");
        }
    }

    #[test]
    fn test_bonded_geometry_only_reads_a_lennard_jones_file() {
        let geometry = parse_bonded_geometry_only_reader(WITH_LJ.as_bytes(), "test".to_string())
            .expect("geometry load");
        assert_eq!(geometry.harmonic_bonds().len(), 1);
        assert!(geometry.harmonic_angles().is_empty());
        assert!(geometry.has_residue("A"));
        assert!(!geometry.has_residue("B"));
        assert_eq!(geometry.atom_class("A", "C1"), Some("C"));
        assert_eq!(geometry.atom_class("A", "missing"), None);
    }

    #[test]
    fn test_bonded_geometry_only_still_rejects_include() {
        let res = parse_bonded_geometry_only_reader(
            r#"<ForceField><Include file="x.xml"/></ForceField>"#.as_bytes(),
            "test".to_string(),
        );
        assert!(matches!(res, Err(ParseError::UnsupportedContent { .. })));
    }

    /// A temporary file that is removed when the test ends, even if an assertion panics.
    struct TempXml(std::path::PathBuf);

    impl TempXml {
        fn new(stem: &str, contents: &str) -> Self {
            let path = std::env::temp_dir()
                .join(format!("sp236_parser_{stem}_{}.xml", std::process::id()));
            std::fs::write(&path, contents).expect("write temp force field");
            TempXml(path)
        }

        fn path_str(&self) -> &str {
            self.0.to_str().expect("UTF-8 temp path")
        }
    }

    impl Drop for TempXml {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    #[test]
    fn sp236_parser_geometry_only_raises_without_bonds_and_angles() {
        // Template-only file: atom types and residues, no HarmonicBondForce or angles.
        let xml = r#"<ForceField>
          <AtomTypes><Type name="C" class="C" element="C" mass="12.01"/></AtomTypes>
          <Residues><Residue name="A"><Atom name="C1" type="C"/></Residue></Residues>
        </ForceField>"#;
        let file = TempXml::new("geometry_empty", xml);
        let res = parse_bonded_geometry_only_xml(file.path_str());
        assert!(
            res.is_err(),
            "a file with no bonds and no angles must raise"
        );
        let message = res.err().expect("error").to_string();
        assert!(message.contains(file.path_str()), "{message}");
    }

    #[test]
    fn sp236_parser_lennard_jones_error_names_the_file() {
        let file = TempXml::new("lennard_jones", WITH_LJ);
        let message = parse_forcefield_xml(file.path_str())
            .expect_err("LennardJonesForce must raise")
            .to_string();
        assert!(message.contains(file.path_str()), "{message}");
    }

    #[test]
    fn sp236_parser_empty_force_field_names_the_path() {
        let xml = r#"<ForceField><AtomTypes></AtomTypes></ForceField>"#;
        let file = TempXml::new("empty", xml);
        let message = parse_forcefield_xml(file.path_str())
            .expect_err("an empty document must raise")
            .to_string();
        assert!(message.contains(file.path_str()), "{message}");
    }

    #[test]
    fn sp236_parser_include_error_names_the_file() {
        let xml = r#"<ForceField><Include file="other.xml"/></ForceField>"#;
        let file = TempXml::new("include", xml);
        let message = parse_forcefield_xml(file.path_str())
            .expect_err("Include must raise")
            .to_string();
        assert!(message.contains(file.path_str()), "{message}");
        assert!(message.contains("other.xml"), "{message}");
    }

    #[test]
    fn sp236_parser_geometry_only_include_error_names_the_file() {
        // An Include must stop the geometry-only reader too, before it can report that the
        // file has no bonded geometry.
        let xml = r#"<ForceField><Include file="other.xml"/></ForceField>"#;
        let file = TempXml::new("geometry_include", xml);
        match parse_bonded_geometry_only_xml(file.path_str()) {
            Err(ParseError::UnsupportedContent {
                file: named,
                problems,
            }) => {
                assert_eq!(named, file.path_str());
                assert!(
                    problems.contains(&Problem::Include {
                        targets: vec!["other.xml".to_string()]
                    }),
                    "{problems:?}"
                );
            }
            Err(other) => panic!("expected UnsupportedContent, got {other}"),
            Ok(_) => panic!("an Include must raise"),
        }
    }

    #[test]
    fn residue_atom_with_empty_type_is_a_parse_error() {
        let xml = r#"<ForceField><Residues><Residue name="XXX">
            <Atom name="CA" type=""/>
        </Residue></Residues></ForceField>"#;
        let problems = problems_of(xml);
        match &problems[..] {
            [Problem::Malformed { detail, .. }] => {
                assert!(
                    detail.contains("XXX") && detail.contains("CA"),
                    "detail: {detail}"
                )
            }
            other => panic!("expected one malformed problem, got {other:?}"),
        }
    }

    #[test]
    fn unknown_improper_ordering_is_an_error_on_a_self_closing_element() {
        // L3: `<PeriodicTorsionForce/>` has no end tag, so it never reached the section parser.
        let xml = r#"<ForceField><PeriodicTorsionForce ordering="charmm"/></ForceField>"#;
        assert_ordering_refused(xml);
    }

    #[test]
    fn unknown_improper_ordering_is_an_error_on_an_open_element() {
        let xml = r#"<ForceField><PeriodicTorsionForce ordering="charmm"></PeriodicTorsionForce></ForceField>"#;
        assert_ordering_refused(xml);
    }

    /// The problems of a document that is refused, for the tests that inspect them
    fn problems_of(xml: &str) -> Vec<Problem> {
        match parse_xml_reader(xml.as_bytes(), "test".to_string()) {
            Err(ParseError::UnsupportedContent { problems, .. }) => problems,
            other => panic!("expected UnsupportedContent, got {other:?}"),
        }
    }

    fn assert_ordering_refused(xml: &str) {
        let problems = problems_of(xml);
        assert!(
            matches!(&problems[..], [Problem::Malformed { attribute, detail, .. }]
                if attribute == "ordering" && detail.contains("charmm")),
            "{problems:?}"
        );
    }
}

#[cfg(test)]
mod nonbonded_charge_tests {
    //! OpenMM's charge rule for `<NonbondedForce>` (`_AtomTypeParameters.registerAtom`): the last
    //! entry in document order that names the atom's type or class gives its charge, and the
    //! residue template's charge is used when no entry gives one.

    use super::*;

    /// Two atom types of class CA and CB, residue RES with X (type A) and Y (type B).
    fn document(template: (&str, &str), nonbonded: &str, use_residue_charge: bool) -> String {
        let residue_charge = if use_residue_charge {
            "<UseAttributeFromResidue name=\"charge\"/>"
        } else {
            ""
        };
        format!(
            r#"<?xml version="1.0"?>
            <ForceField>
              <AtomTypes>
                <Type name="A" class="CA" element="C" mass="12.011"/>
                <Type name="B" class="CB" element="C" mass="12.011"/>
              </AtomTypes>
              <Residues>
                <Residue name="RES">
                  <Atom name="X" type="A" {}/>
                  <Atom name="Y" type="B" {}/>
                  <Bond atomName1="X" atomName2="Y"/>
                </Residue>
              </Residues>
              <NonbondedForce coulomb14scale="0.833333" lj14scale="0.5">
                {residue_charge}
                {nonbonded}
              </NonbondedForce>
            </ForceField>"#,
            template.0, template.1
        )
    }

    fn charge_of(ff: &ForceField, atom: &str) -> Option<f32> {
        let residue = ff.get_residue("RES").expect("RES template");
        residue
            .atoms
            .iter()
            .find(|a| a.name == atom)
            .expect("atom")
            .charge
    }

    fn parse(xml: &str) -> ForceField {
        parse_xml_reader(xml.as_bytes(), "test".to_string()).expect("parses")
    }

    #[test]
    fn type_entry_gives_the_template_atom_its_charge() {
        let xml = document(
            ("", ""),
            r#"<Atom type="A" charge="0.11" sigma="0.3" epsilon="0.5"/>
               <Atom type="B" charge="-0.22" sigma="0.3" epsilon="0.5"/>"#,
            false,
        );
        let ff = parse(&xml);
        assert_eq!(charge_of(&ff, "X"), Some(0.11));
        assert_eq!(charge_of(&ff, "Y"), Some(-0.22));
    }

    #[test]
    fn class_entry_applies_to_every_type_of_the_class() {
        let xml = document(
            ("", ""),
            r#"<Atom class="CA" charge="0.31" sigma="0.3" epsilon="0.5"/>
               <Atom type="B" charge="-0.22" sigma="0.3" epsilon="0.5"/>"#,
            false,
        );
        assert_eq!(charge_of(&parse(&xml), "X"), Some(0.31));
    }

    #[test]
    fn the_last_entry_in_document_order_wins_between_type_and_class() {
        let class_then_type = document(
            ("", ""),
            r#"<Atom class="CA" charge="0.31" sigma="0.3" epsilon="0.5"/>
               <Atom type="A" charge="0.11" sigma="0.3" epsilon="0.5"/>"#,
            false,
        );
        assert_eq!(charge_of(&parse(&class_then_type), "X"), Some(0.11));

        let type_then_class = document(
            ("", ""),
            r#"<Atom type="A" charge="0.11" sigma="0.3" epsilon="0.5"/>
               <Atom class="CA" charge="0.31" sigma="0.3" epsilon="0.5"/>"#,
            false,
        );
        assert_eq!(charge_of(&parse(&type_then_class), "X"), Some(0.31));
    }

    #[test]
    fn an_entry_charge_overrides_the_template_charge() {
        let xml = document(
            ("charge=\"0.5\"", "charge=\"-0.6\""),
            r#"<Atom type="A" charge="0.11" sigma="0.3" epsilon="0.5"/>
               <Atom type="B" charge="-0.22" sigma="0.3" epsilon="0.5"/>"#,
            false,
        );
        assert_eq!(charge_of(&parse(&xml), "X"), Some(0.11));
    }

    #[test]
    fn the_template_charge_is_used_when_use_attribute_from_residue_says_so() {
        let xml = document(
            ("charge=\"0.5\"", "charge=\"-0.6\""),
            r#"<Atom type="A" sigma="0.3" epsilon="0.5"/>
               <Atom type="B" sigma="0.3" epsilon="0.5"/>"#,
            true,
        );
        let ff = parse(&xml);
        assert_eq!(charge_of(&ff, "X"), Some(0.5));
        assert_eq!(charge_of(&ff, "Y"), Some(-0.6));
    }

    #[test]
    fn no_charge_in_either_place_stays_absent() {
        // The template has no charge, and the section takes the charge from it: no entry or
        // template supplies one, so the atom has no charge (absent, not 0.0).
        let xml = document(
            ("", "charge=\"-0.6\""),
            r#"<Atom type="A" sigma="0.3" epsilon="0.5"/>
               <Atom type="B" sigma="0.3" epsilon="0.5"/>"#,
            true,
        );
        let ff = parse(&xml);
        assert_eq!(charge_of(&ff, "X"), None);
        assert_eq!(charge_of(&ff, "Y"), Some(-0.6));
    }

    /// Both settings of `allow_unread_elements`: a Malformed problem is refused under each.
    fn parse_both(xml: &str) -> [Result<ForceField, ParseError>; 2] {
        [false, true].map(|allow| {
            parse_xml_reader_with(
                xml.as_bytes(),
                "test".to_string(),
                ParseOptions {
                    allow_unread_elements: allow,
                },
            )
        })
    }

    #[test]
    fn an_uncharged_entry_without_use_attribute_is_refused_when_the_file_gives_charges() {
        // OpenMM raises "No value specified for charge" here. Other entries in this file give
        // charges, so the template is not the only source, and proxide refuses too.
        let cases = [
            // one section: A charged, then A uncharged
            document(
                ("charge=\"0.5\"", "charge=\"-0.6\""),
                r#"<Atom type="A" charge="0.11" sigma="0.3" epsilon="0.5"/>
                   <Atom type="A" sigma="0.3" epsilon="0.5"/>
                   <Atom type="B" charge="-0.22" sigma="0.3" epsilon="0.5"/>"#,
                false,
            ),
            // class then type: CA charged, type A uncharged
            document(
                ("charge=\"0.5\"", "charge=\"-0.6\""),
                r#"<Atom class="CA" charge="0.11" sigma="0.3" epsilon="0.5"/>
                   <Atom type="A" sigma="0.3" epsilon="0.5"/>
                   <Atom type="B" charge="-0.22" sigma="0.3" epsilon="0.5"/>"#,
                false,
            ),
            // type then class: A charged, CA uncharged
            document(
                ("charge=\"0.5\"", "charge=\"-0.6\""),
                r#"<Atom type="A" charge="0.11" sigma="0.3" epsilon="0.5"/>
                   <Atom class="CA" sigma="0.3" epsilon="0.5"/>
                   <Atom type="B" charge="-0.22" sigma="0.3" epsilon="0.5"/>"#,
                false,
            ),
        ];
        for xml in cases {
            for result in parse_both(&xml) {
                let err = result.expect_err("refused under both settings");
                let text = err.to_string();
                assert!(text.contains("UseAttributeFromResidue"), "{text}");
                assert!(text.contains("NonbondedForce"), "{text}");
            }
        }
    }

    #[test]
    fn an_uncharged_entry_in_a_second_section_without_use_attribute_is_refused() {
        // Section 1 gives A a charge; section 2 names A without one and has no
        // UseAttributeFromResidue. The file gives charges, so the refusal applies.
        let xml = r#"<?xml version="1.0"?>
            <ForceField>
              <AtomTypes>
                <Type name="A" class="CA" element="C" mass="12.011"/>
                <Type name="B" class="CB" element="C" mass="12.011"/>
              </AtomTypes>
              <Residues>
                <Residue name="RES">
                  <Atom name="X" type="A" charge="0.5"/>
                  <Atom name="Y" type="B" charge="-0.6"/>
                  <Bond atomName1="X" atomName2="Y"/>
                </Residue>
              </Residues>
              <NonbondedForce coulomb14scale="0.833333" lj14scale="0.5">
                <Atom type="A" charge="0.11" sigma="0.3" epsilon="0.5"/>
                <Atom type="B" charge="-0.22" sigma="0.3" epsilon="0.5"/>
              </NonbondedForce>
              <NonbondedForce coulomb14scale="0.833333" lj14scale="0.5">
                <Atom type="A" sigma="0.3" epsilon="0.5"/>
              </NonbondedForce>
            </ForceField>"#;
        for result in parse_both(xml) {
            let text = result.expect_err("refused under both settings").to_string();
            assert!(text.contains("UseAttributeFromResidue"), "{text}");
        }
    }

    #[test]
    fn a_file_with_no_charge_on_any_entry_takes_the_template_charge() {
        // Every entry is uncharged and no section takes the charge from the residue: the
        // template is the only source for these atoms. OpenMM refuses this file; proxide
        // accepts it, as a known difference.
        let xml = document(
            ("charge=\"0.5\"", "charge=\"-0.6\""),
            r#"<Atom type="A" sigma="0.3" epsilon="0.5"/>
               <Atom type="B" sigma="0.3" epsilon="0.5"/>"#,
            false,
        );
        for result in parse_both(&xml) {
            let ff = result.expect("accepted under both settings");
            assert_eq!(charge_of(&ff, "X"), Some(0.5));
            assert_eq!(charge_of(&ff, "Y"), Some(-0.6));
        }
    }

    #[test]
    fn an_uncharged_entry_with_use_attribute_is_valid_after_a_charged_section() {
        // Section 2 takes the charge from the residue, so its uncharged entries are valid
        // even though section 1 gives charges for the same names.
        let xml = r#"<?xml version="1.0"?>
            <ForceField>
              <AtomTypes>
                <Type name="A" class="CA" element="C" mass="12.011"/>
                <Type name="B" class="CB" element="C" mass="12.011"/>
              </AtomTypes>
              <Residues>
                <Residue name="RES">
                  <Atom name="X" type="A" charge="0.5"/>
                  <Atom name="Y" type="B" charge="-0.6"/>
                  <Bond atomName1="X" atomName2="Y"/>
                </Residue>
              </Residues>
              <NonbondedForce coulomb14scale="0.833333" lj14scale="0.5">
                <Atom type="A" charge="0.11" sigma="0.3" epsilon="0.5"/>
                <Atom type="B" charge="-0.22" sigma="0.3" epsilon="0.5"/>
              </NonbondedForce>
              <NonbondedForce coulomb14scale="0.833333" lj14scale="0.5">
                <UseAttributeFromResidue name="charge"/>
                <Atom type="A" sigma="0.3" epsilon="0.5"/>
                <Atom type="B" sigma="0.3" epsilon="0.5"/>
              </NonbondedForce>
            </ForceField>"#;
        for result in parse_both(xml) {
            let ff = result.expect("valid under both settings");
            assert_eq!(charge_of(&ff, "X"), Some(0.5));
            assert_eq!(charge_of(&ff, "Y"), Some(-0.6));
        }
    }

    #[test]
    fn an_uncharged_last_entry_gives_way_to_the_template() {
        // Section 1 gives A and B charges. Section 2 takes the charge from the template, so its
        // entries name A and B without one. OpenMM keeps the last entry, which has no charge,
        // and uses the template: 0.5 and -0.6. The earlier 0.11 and -0.22 must not survive.
        let xml = r#"<?xml version="1.0"?>
            <ForceField>
              <AtomTypes>
                <Type name="A" class="CA" element="C" mass="12.011"/>
                <Type name="B" class="CB" element="C" mass="12.011"/>
              </AtomTypes>
              <Residues>
                <Residue name="RES">
                  <Atom name="X" type="A" charge="0.5"/>
                  <Atom name="Y" type="B" charge="-0.6"/>
                  <Bond atomName1="X" atomName2="Y"/>
                </Residue>
              </Residues>
              <NonbondedForce coulomb14scale="0.833333" lj14scale="0.5">
                <Atom type="A" charge="0.11" sigma="0.3" epsilon="0.5"/>
                <Atom type="B" charge="-0.22" sigma="0.3" epsilon="0.5"/>
              </NonbondedForce>
              <NonbondedForce coulomb14scale="0.833333" lj14scale="0.5">
                <UseAttributeFromResidue name="charge"/>
                <Atom type="A" sigma="0.3" epsilon="0.5"/>
                <Atom type="B" sigma="0.3" epsilon="0.5"/>
              </NonbondedForce>
            </ForceField>"#;
        let ff = parse(xml);
        assert_eq!(charge_of(&ff, "X"), Some(0.5));
        assert_eq!(charge_of(&ff, "Y"), Some(-0.6));
    }

    #[test]
    fn a_later_entry_for_the_same_name_overrides_an_earlier_one() {
        // Same type twice in one section, and again across two sections: the last one wins.
        let one_section = document(
            ("", ""),
            r#"<Atom type="A" charge="0.11" sigma="0.3" epsilon="0.5"/>
               <Atom type="A" charge="0.31" sigma="0.3" epsilon="0.5"/>
               <Atom type="B" charge="-0.22" sigma="0.3" epsilon="0.5"/>"#,
            false,
        );
        assert_eq!(charge_of(&parse(&one_section), "X"), Some(0.31));

        let two_sections = r#"<?xml version="1.0"?>
            <ForceField>
              <AtomTypes>
                <Type name="A" class="CA" element="C" mass="12.011"/>
                <Type name="B" class="CB" element="C" mass="12.011"/>
              </AtomTypes>
              <Residues>
                <Residue name="RES">
                  <Atom name="X" type="A"/>
                  <Atom name="Y" type="B"/>
                  <Bond atomName1="X" atomName2="Y"/>
                </Residue>
              </Residues>
              <NonbondedForce coulomb14scale="0.833333" lj14scale="0.5">
                <Atom type="A" charge="0.11" sigma="0.3" epsilon="0.5"/>
                <Atom type="B" charge="-0.22" sigma="0.3" epsilon="0.5"/>
              </NonbondedForce>
              <NonbondedForce coulomb14scale="0.833333" lj14scale="0.5">
                <Atom type="A" charge="0.31" sigma="0.3" epsilon="0.5"/>
              </NonbondedForce>
            </ForceField>"#;
        let ff = parse(two_sections);
        assert_eq!(charge_of(&ff, "X"), Some(0.31));
        assert_eq!(charge_of(&ff, "Y"), Some(-0.22));
    }

    #[test]
    fn an_empty_type_or_class_is_refused() {
        // OpenMM registers every type under the empty class '' (forcefield.py line 462), so an
        // empty type or class means every type. proxide does not support that and refuses it.
        for atom in [
            r#"<Atom type="" charge="0.1" sigma="0.3" epsilon="0.5"/>"#,
            r#"<Atom class="" charge="0.1" sigma="0.3" epsilon="0.5"/>"#,
        ] {
            let xml = document(("", ""), atom, false);
            assert!(
                parse_xml_reader(xml.as_bytes(), "test".to_string()).is_err(),
                "{atom} should be refused"
            );
        }
    }

    #[test]
    fn a_real_zero_is_a_value() {
        let xml = document(
            ("", ""),
            r#"<Atom type="A" charge="0.0" sigma="0.3" epsilon="0.5"/>
               <Atom type="B" charge="0.0" sigma="0.3" epsilon="0.5"/>"#,
            false,
        );
        assert_eq!(charge_of(&parse(&xml), "X"), Some(0.0));
    }

    #[test]
    fn an_atom_naming_both_a_type_and_a_class_is_refused() {
        let xml = document(
            ("", ""),
            r#"<Atom type="A" class="CA" charge="0.1" sigma="0.3" epsilon="0.5"/>"#,
            false,
        );
        assert!(parse_xml_reader(xml.as_bytes(), "test".to_string()).is_err());
    }

    #[test]
    fn a_charge_in_atom_and_use_attribute_from_residue_is_refused() {
        let xml = document(
            ("charge=\"0.5\"", "charge=\"-0.6\""),
            r#"<Atom type="A" charge="0.1" sigma="0.3" epsilon="0.5"/>"#,
            true,
        );
        assert!(parse_xml_reader(xml.as_bytes(), "test".to_string()).is_err());
    }
}
