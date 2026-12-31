//! mmCIF/PDBx file format parser
//!
//! High-performance parser for macromolecular Crystallographic Information File (mmCIF) format.
//! mmCIF is the primary deposition format for the Protein Data Bank.
//!
//! Format reference: https://mmcif.wwpdb.org/
//!
//! Sprint 25 (task 260922_autonomous-loop, track b, debt #1920, decisions
//! d-g/h/l/m) replaced the original line-at-a-time state machine -- which
//! tokenized ONE line at a time (so a legally wrapped row or a `;`
//! multi-line text field was silently skipped via
//! `if values.len() != column_names.len() { continue; }`), opened quotes
//! mid-token, silently dropped the rest of a line on an unterminated quote,
//! matched `_atom_site` as a PREFIX (so `_atom_sites.` / `_atom_site_anisotrop.`
//! were misread as the same category), collapsed CIF `.`/`?` into the same
//! empty string even for required fields, and zero-filled/defaulted every
//! numeric field on a parse failure -- with a fail-loud, line-anchored
//! tokenizer and row assembler. Every malformed row is now a hard, structured
//! [`CifFieldError`] naming the row's start line, the mmCIF column, the
//! `AtomRecord` field, and what precisely was wrong; `parse_mmcif_from_reader`
//! aborts the whole parse on the first one rather than silently skipping it.

use crate::formats::field_parse::{
    self, truncate_raw_str, TokenFieldErrorKind, IO_MALFORMED_RECORD_CODE,
};
use crate::formats::pdb_fields::{normalize_element_symbol, ResidueTracker};
use proxide_core::chem::masses::infer_element_with_context;
use proxide_core::structure::{AtomRecord, RawAtomData};
use std::collections::HashMap;
use std::fmt;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

/// A structured, non-silent mmCIF parse failure: the row's start line, the
/// mmCIF column name involved (dynamic -- it may be a `label_*` or `auth_*`
/// variant depending on decision f's per-column source resolution, or a
/// placeholder like `"<row>"` for a tokenizer/row-assembly failure that
/// is not about any one field), the `AtomRecord` field it maps to, the raw
/// value (see [`truncate_raw_str`]), and the [`TokenFieldErrorKind`].
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct CifFieldError {
    /// 1-based line number the offending row started on (decision d). For a
    /// tokenizer-level failure (unterminated quote, a too-long row) this is
    /// the line the problem was actually detected on, which is documented
    /// per call site below -- decision d distinguishes "the row's start
    /// line" (a boundary/EOF with a row pending) from "THAT line" (a line
    /// that pushes a row over its expected token count).
    pub row_start_line: usize,
    /// The mmCIF column name (e.g. `"Cartn_x"`, `"auth_atom_id"`), or a
    /// `"<...>"` placeholder for a non-field (tokenizer/structural) error.
    pub column: String,
    /// The `AtomRecord` field this maps to (e.g. `"x"`, `"atom_name"`).
    pub field: &'static str,
    /// The offending raw value, truncated (see [`truncate_raw_str`]).
    pub raw: String,
    pub kind: TokenFieldErrorKind,
}

impl CifFieldError {
    fn new(
        row_start_line: usize,
        column: impl Into<String>,
        field: &'static str,
        raw: &str,
        kind: TokenFieldErrorKind,
    ) -> Self {
        Self {
            row_start_line,
            column: column.into(),
            field,
            raw: truncate_raw_str(raw),
            kind,
        }
    }
}

impl fmt::Display for CifFieldError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "[{}] row starting at line {}: column '{}' (field '{}'): {} -- raw: {:?}",
            IO_MALFORMED_RECORD_CODE,
            self.row_start_line,
            self.column,
            self.field,
            self.kind,
            self.raw
        )
    }
}

impl std::error::Error for CifFieldError {}

/// A single mmCIF data value, distinguishing "genuinely present text" from
/// the two CIF placeholder tokens `.` (Inapplicable) and `?` (Unknown) --
/// decision e. A QUOTED `.` or `?` (single/double quote, or a `;` text
/// field) is always [`CifValue::Present`]: quoting is how CIF says "this is
/// literal text, not the placeholder".
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CifValue<'a> {
    Present(&'a str),
    Inapplicable,
    Unknown,
}

fn classify_value(text: &str, quoted: bool) -> CifValue<'_> {
    if !quoted {
        if text == "." {
            return CifValue::Inapplicable;
        }
        if text == "?" {
            return CifValue::Unknown;
        }
    }
    CifValue::Present(text)
}

fn cif_value<'a>(
    tokens: &'a [(String, bool)],
    column_map: &HashMap<String, usize>,
    column: &str,
) -> Option<CifValue<'a>> {
    let idx = *column_map.get(column)?;
    let (text, quoted) = tokens.get(idx)?;
    Some(classify_value(text.as_str(), *quoted))
}

// ---------------------------------------------------------------------
// Tokenizer (decision d): quotes open ONLY at token start; a quote closes
// on the same delimiter followed by whitespace/EOL (never mid-token); an
// unquoted token runs to the next whitespace, so `O5'` (no leading quote)
// is one literal token including the apostrophe.
// ---------------------------------------------------------------------

/// Tokenize a single physical line (or a `;`-text-field's closing-line
/// remainder) into `(text, quoted)` pairs. `Err(())` if a quote is opened
/// but never closed before the line ends -- the caller attaches the line
/// number and raw context to build an [`UnterminatedQuote`] error.
///
/// [`UnterminatedQuote`]: TokenFieldErrorKind::UnterminatedQuote
fn tokenize_line(line: &str) -> Result<Vec<(String, bool)>, ()> {
    let chars: Vec<char> = line.chars().collect();
    let n = chars.len();
    let mut i = 0;
    let mut tokens = Vec::new();

    while i < n {
        while i < n && (chars[i] == ' ' || chars[i] == '\t') {
            i += 1;
        }
        if i >= n {
            break;
        }
        let c = chars[i];
        if c == '\'' || c == '"' {
            let quote = c;
            let start = i + 1;
            let mut j = start;
            let mut end = None;
            while j < n {
                if chars[j] == quote {
                    let next_is_ws_or_eol =
                        j + 1 >= n || chars[j + 1] == ' ' || chars[j + 1] == '\t';
                    if next_is_ws_or_eol {
                        end = Some(j);
                        break;
                    }
                }
                j += 1;
            }
            let Some(end) = end else {
                return Err(());
            };
            let text: String = chars[start..end].iter().collect();
            tokens.push((text, true));
            i = end + 1;
        } else {
            let start = i;
            while i < n && chars[i] != ' ' && chars[i] != '\t' {
                i += 1;
            }
            let text: String = chars[start..i].iter().collect();
            tokens.push((text, false));
        }
    }

    Ok(tokens)
}

// ---------------------------------------------------------------------
// Structural / row-level error builders
// ---------------------------------------------------------------------

/// decision d: an incomplete row hitting a boundary/EOF is reported at the
/// row's START line; a row that exceeds the expected column count is
/// reported at the line where the overflow was detected. Both call sites
/// pass the correct `line_no` for their case -- this helper does not decide
/// which one to use.
fn row_length_error(line_no: usize, actual_tokens: usize, expected: usize) -> CifFieldError {
    CifFieldError::new(
        line_no,
        "<row>",
        "<tokens>",
        &format!("{actual_tokens} tokens (expected {expected})"),
        TokenFieldErrorKind::RowLength,
    )
}

fn unterminated_quote_error(line_no: usize, context: &str) -> CifFieldError {
    CifFieldError::new(
        line_no,
        "<quote>",
        "<token>",
        context,
        TokenFieldErrorKind::UnterminatedQuote,
    )
}

fn non_loop_error(line_no: usize, tag: &str) -> CifFieldError {
    CifFieldError::new(
        line_no,
        tag.to_string(),
        "<atom_site>",
        tag,
        TokenFieldErrorKind::NonLoopUnsupported,
    )
}

fn multiple_data_blocks_error(line_no: usize, data_block_index: usize) -> CifFieldError {
    CifFieldError::new(
        line_no,
        "_atom_site",
        "<data_block>",
        &format!("data block #{data_block_index}"),
        TokenFieldErrorKind::MultipleDataBlocks,
    )
}

// ---------------------------------------------------------------------
// Per-column label/auth source resolution (decision f)
// ---------------------------------------------------------------------

/// Which mmCIF numbering the parser reads chain ids and residue numbers from.
///
/// `Auth` (the default) reads `auth_asym_id` / `auth_seq_id`, the numbering the
/// PDB-format file of the same deposition uses (and Biopython and gemmi use by
/// default). `Label` reads `label_asym_id` / `label_seq_id` (the RCSB pipeline's
/// internal, entity-wide numbering), which was the only behaviour before the
/// default changed. Each choice falls back to the other numbering when its
/// column is absent from the `_atom_site` loop.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MmcifNumbering {
    /// `auth_asym_id` / `auth_seq_id`, falling back to label when absent.
    #[default]
    Auth,
    /// `label_asym_id` / `label_seq_id`, falling back to auth when absent.
    Label,
}

impl MmcifNumbering {
    /// Parse the user-facing option value: exactly `"auth"` or `"label"`.
    pub fn parse(value: &str) -> Result<Self, String> {
        match value {
            "auth" => Ok(Self::Auth),
            "label" => Ok(Self::Label),
            other => Err(format!(
                "numbering must be \"auth\" or \"label\", got {other:?}"
            )),
        }
    }

    /// The option value for this numbering (`"auth"` or `"label"`).
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auth => "auth",
            Self::Label => "label",
        }
    }

    /// The (preferred, fallback) column prefixes for this numbering.
    fn prefixes(self) -> (&'static str, &'static str) {
        match self {
            Self::Auth => ("auth", "label"),
            Self::Label => ("label", "auth"),
        }
    }
}

enum SeqMode {
    /// Exactly one of the two residue-number columns exists; read it directly.
    Only(&'static str),
    /// Both exist: `primary` is the source; a PER-ROW `.` falls back to
    /// `secondary`, a `?` is a hard [`TokenFieldErrorKind::Unknown`].
    WithFallback {
        primary: &'static str,
        secondary: &'static str,
    },
}

struct ColumnSources {
    atom_id: String,
    comp_id: String,
    asym_id: String,
    seq_mode: SeqMode,
}

/// Resolve `_atom_site.<base>` to whichever of `<prefer>_<base>` /
/// `<other>_<base>` the loop has, preferring `prefer`.
fn resolve_id_col(
    column_map: &HashMap<String, usize>,
    base: &str,
    prefer: &str,
) -> Result<String, Box<dyn std::error::Error>> {
    let other = if prefer == "auth" { "label" } else { "auth" };
    for prefix in [prefer, other] {
        let column = format!("{prefix}_{base}");
        if column_map.contains_key(&column) {
            return Ok(column);
        }
    }
    Err(format!(
        "mmCIF _atom_site loop is missing a required column: need {prefer}_{base} or {other}_{base}"
    )
    .into())
}

fn resolve_column_sources(
    column_map: &HashMap<String, usize>,
    numbering: MmcifNumbering,
) -> Result<ColumnSources, Box<dyn std::error::Error>> {
    let (prefer, other) = numbering.prefixes();
    // atom_id and comp_id are not chain/residue numbering: they stay label-first.
    let atom_id = resolve_id_col(column_map, "atom_id", "label")?;
    let comp_id = resolve_id_col(column_map, "comp_id", "label")?;
    let asym_id = resolve_id_col(column_map, "asym_id", prefer)?;
    let (primary, secondary) = match numbering {
        MmcifNumbering::Auth => ("auth_seq_id", "label_seq_id"),
        MmcifNumbering::Label => ("label_seq_id", "auth_seq_id"),
    };
    let seq_mode = match (
        column_map.contains_key(primary),
        column_map.contains_key(secondary),
    ) {
        (true, true) => SeqMode::WithFallback { primary, secondary },
        (true, false) => SeqMode::Only(primary),
        (false, true) => SeqMode::Only(secondary),
        (false, false) => {
            return Err(format!(
                "mmCIF _atom_site loop is missing a required column: need {prefer}_seq_id or {other}_seq_id"
            )
            .into())
        }
    };
    Ok(ColumnSources {
        atom_id,
        comp_id,
        asym_id,
        seq_mode,
    })
}

// ---------------------------------------------------------------------
// Field-level readers (decisions e-g, l)
// ---------------------------------------------------------------------

fn required_i32(
    tokens: &[(String, bool)],
    column_map: &HashMap<String, usize>,
    column: &str,
    field: &'static str,
    row_start_line: usize,
) -> Result<i32, CifFieldError> {
    match cif_value(tokens, column_map, column) {
        None => Err(CifFieldError::new(
            row_start_line,
            column,
            field,
            "<column missing>",
            TokenFieldErrorKind::Unparseable,
        )),
        Some(CifValue::Inapplicable) => Err(CifFieldError::new(
            row_start_line,
            column,
            field,
            ".",
            TokenFieldErrorKind::Inapplicable,
        )),
        Some(CifValue::Unknown) => Err(CifFieldError::new(
            row_start_line,
            column,
            field,
            "?",
            TokenFieldErrorKind::Unknown,
        )),
        Some(CifValue::Present(s)) => field_parse::parse_decimal_i32(s).ok_or_else(|| {
            CifFieldError::new(
                row_start_line,
                column,
                field,
                s,
                TokenFieldErrorKind::Unparseable,
            )
        }),
    }
}

fn required_f32(
    tokens: &[(String, bool)],
    column_map: &HashMap<String, usize>,
    column: &str,
    field: &'static str,
    row_start_line: usize,
) -> Result<f32, CifFieldError> {
    match cif_value(tokens, column_map, column) {
        None => Err(CifFieldError::new(
            row_start_line,
            column,
            field,
            "<column missing>",
            TokenFieldErrorKind::Unparseable,
        )),
        Some(CifValue::Inapplicable) => Err(CifFieldError::new(
            row_start_line,
            column,
            field,
            ".",
            TokenFieldErrorKind::Inapplicable,
        )),
        Some(CifValue::Unknown) => Err(CifFieldError::new(
            row_start_line,
            column,
            field,
            "?",
            TokenFieldErrorKind::Unknown,
        )),
        Some(CifValue::Present(s)) => field_parse::parse_finite_f32(s)
            .map_err(|kind| CifFieldError::new(row_start_line, column, field, s, kind)),
    }
}

fn required_str_from(
    tokens: &[(String, bool)],
    column_map: &HashMap<String, usize>,
    column: &str,
    field: &'static str,
    row_start_line: usize,
) -> Result<String, CifFieldError> {
    match cif_value(tokens, column_map, column) {
        None => Err(CifFieldError::new(
            row_start_line,
            column,
            field,
            "<column missing>",
            TokenFieldErrorKind::Unparseable,
        )),
        Some(CifValue::Inapplicable) => Err(CifFieldError::new(
            row_start_line,
            column,
            field,
            ".",
            TokenFieldErrorKind::Inapplicable,
        )),
        Some(CifValue::Unknown) => Err(CifFieldError::new(
            row_start_line,
            column,
            field,
            "?",
            TokenFieldErrorKind::Unknown,
        )),
        Some(CifValue::Present(s)) => Ok(s.to_string()),
    }
}

/// decision f, mirrored for the numbering choice: the primary residue-number
/// column is the source; ONLY an Inapplicable (`.`) falls back per row to the
/// secondary column (when that column exists) -- an Unknown (`?`) is always a
/// hard error, never a silent borrow from the other numbering.
fn read_seq_id(
    tokens: &[(String, bool)],
    column_map: &HashMap<String, usize>,
    seq_mode: &SeqMode,
    row_start_line: usize,
) -> Result<i32, CifFieldError> {
    match *seq_mode {
        SeqMode::Only(column) => {
            required_i32(tokens, column_map, column, "res_seq", row_start_line)
        }
        SeqMode::WithFallback { primary, secondary } => {
            match cif_value(tokens, column_map, primary) {
                None => required_i32(tokens, column_map, primary, "res_seq", row_start_line),
                Some(CifValue::Unknown) => Err(CifFieldError::new(
                    row_start_line,
                    primary,
                    "res_seq",
                    "?",
                    TokenFieldErrorKind::Unknown,
                )),
                // Per-row fallback to the other numbering (the RCSB HETATM/HOH case
                // when the primary is label).
                Some(CifValue::Inapplicable) => {
                    required_i32(tokens, column_map, secondary, "res_seq", row_start_line)
                }
                Some(CifValue::Present(s)) => field_parse::parse_decimal_i32(s).ok_or_else(|| {
                    CifFieldError::new(
                        row_start_line,
                        primary,
                        "res_seq",
                        s,
                        TokenFieldErrorKind::Unparseable,
                    )
                }),
            }
        }
    }
}

/// decision g: present but unparseable, `.`, or `?` -> InvalidModel. Absent
/// column -> keep the previous model number (documented-default: mmCIF rows
/// without a `pdbx_PDB_model_num` column carry no model information at all,
/// so there is nothing to update).
fn read_model_num(
    tokens: &[(String, bool)],
    column_map: &HashMap<String, usize>,
    row_start_line: usize,
    current_model: i32,
) -> Result<i32, CifFieldError> {
    match cif_value(tokens, column_map, "pdbx_PDB_model_num") {
        None => Ok(current_model), // documented-default: column absent -> keep previous model number
        Some(CifValue::Inapplicable) => Err(CifFieldError::new(
            row_start_line,
            "pdbx_PDB_model_num",
            "model_num",
            ".",
            TokenFieldErrorKind::InvalidModel,
        )),
        Some(CifValue::Unknown) => Err(CifFieldError::new(
            row_start_line,
            "pdbx_PDB_model_num",
            "model_num",
            "?",
            TokenFieldErrorKind::InvalidModel,
        )),
        Some(CifValue::Present(s)) => {
            let v = field_parse::parse_decimal_i32(s).ok_or_else(|| {
                CifFieldError::new(
                    row_start_line,
                    "pdbx_PDB_model_num",
                    "model_num",
                    s,
                    TokenFieldErrorKind::InvalidModel,
                )
            })?;
            if v < 0 {
                return Err(CifFieldError::new(
                    row_start_line,
                    "pdbx_PDB_model_num",
                    "model_num",
                    s,
                    TokenFieldErrorKind::InvalidModel,
                ));
            }
            Ok(v)
        }
    }
}

/// decision l: `group_PDB` present must be `ATOM` or `HETATM`, else
/// `BadGroup`; absent -> `ATOM` (today's behaviour). Returns `is_hetatm`.
fn read_group_pdb(
    tokens: &[(String, bool)],
    column_map: &HashMap<String, usize>,
    row_start_line: usize,
) -> Result<bool, CifFieldError> {
    match cif_value(tokens, column_map, "group_PDB") {
        None => Ok(false), // documented-default: group_PDB column absent -> ATOM
        Some(CifValue::Present("ATOM")) => Ok(false),
        Some(CifValue::Present("HETATM")) => Ok(true),
        Some(CifValue::Present(s)) => Err(CifFieldError::new(
            row_start_line,
            "group_PDB",
            "group_pdb",
            s,
            TokenFieldErrorKind::BadGroup,
        )),
        Some(CifValue::Inapplicable) => Err(CifFieldError::new(
            row_start_line,
            "group_PDB",
            "group_pdb",
            ".",
            TokenFieldErrorKind::BadGroup,
        )),
        Some(CifValue::Unknown) => Err(CifFieldError::new(
            row_start_line,
            "group_PDB",
            "group_pdb",
            "?",
            TokenFieldErrorKind::BadGroup,
        )),
    }
}

/// decision l: occupancy/B_iso_or_equiv absent, `.`, or `?` -> the
/// documented default; present-but-unparseable -> Unparseable; nan/inf ->
/// NonFinite.
fn read_occ_or_b(
    tokens: &[(String, bool)],
    column_map: &HashMap<String, usize>,
    column: &str,
    field: &'static str,
    row_start_line: usize,
    default: f32,
) -> Result<f32, CifFieldError> {
    match cif_value(tokens, column_map, column) {
        None => Ok(default), // documented-default: column absent -> occupancy 1.0 / B 0.0 (decision l)
        Some(CifValue::Inapplicable) | Some(CifValue::Unknown) => Ok(default), // documented-default: '.'/'?' -> occupancy 1.0 / B 0.0 (decision l)
        Some(CifValue::Present(s)) => field_parse::parse_finite_f32(s)
            .map_err(|kind| CifFieldError::new(row_start_line, column, field, s, kind)),
    }
}

/// decision e: `label_alt_id`/`pdbx_PDB_ins_code` are optional -- both `.`
/// and `?` (and an absent column) mean "not specified" (blank). decision g:
/// a present value longer than one character is `Unparseable` (previously
/// silently truncated by `chars().next()`).
fn read_optional_char(
    tokens: &[(String, bool)],
    column_map: &HashMap<String, usize>,
    column: &str,
    field: &'static str,
    row_start_line: usize,
) -> Result<char, CifFieldError> {
    match cif_value(tokens, column_map, column) {
        None => Ok(' '), // documented-default: column absent -> blank
        Some(CifValue::Inapplicable) | Some(CifValue::Unknown) => Ok(' '), // documented-default: '.'/'?' both mean "not specified" (decision e)
        Some(CifValue::Present("")) => Ok(' '), // documented-default: quoted empty string -> blank
        Some(CifValue::Present(s)) => {
            let mut chars = s.chars();
            let c = chars.next().expect("non-empty checked above");
            if chars.next().is_none() {
                Ok(c)
            } else {
                Err(CifFieldError::new(
                    row_start_line,
                    column,
                    field,
                    s,
                    TokenFieldErrorKind::Unparseable,
                ))
            }
        }
    }
}

/// decision e: `type_symbol` is optional; absent, `.`, or `?` -> empty
/// string (the caller falls back to name-based `infer_element`, same as
/// today).
fn read_optional_str(
    tokens: &[(String, bool)],
    column_map: &HashMap<String, usize>,
    column: &str,
) -> String {
    match cif_value(tokens, column_map, column) {
        None | Some(CifValue::Inapplicable) | Some(CifValue::Unknown) => String::new(), // documented-default: absent/'.'/'?' -> "" (infer_element fallback)
        Some(CifValue::Present(s)) => s.to_string(),
    }
}

/// Strip a trailing charge suffix matching `\d*[+-]$` (`Fe2+`, `O2-`, `Na+`),
/// so small-molecule style type symbols validate (debt #2366 review).
fn strip_charge_suffix(symbol: &str) -> &str {
    let Some(rest) = symbol.strip_suffix(|c: char| c == '+' || c == '-') else {
        return symbol;
    };
    rest.trim_end_matches(|c: char| c.is_ascii_digit())
}

fn extract_row(
    tokens: &[(String, bool)],
    column_map: &HashMap<String, usize>,
    sources: &ColumnSources,
    row_start_line: usize,
    current_model: i32,
) -> Result<(AtomRecord, i32), CifFieldError> {
    let new_model = read_model_num(tokens, column_map, row_start_line, current_model)?;
    let is_hetatm = read_group_pdb(tokens, column_map, row_start_line)?;
    let serial = required_i32(tokens, column_map, "id", "serial", row_start_line)?;
    let atom_name = required_str_from(
        tokens,
        column_map,
        &sources.atom_id,
        "atom_name",
        row_start_line,
    )?;
    let res_name = required_str_from(
        tokens,
        column_map,
        &sources.comp_id,
        "res_name",
        row_start_line,
    )?;
    let chain_id = required_str_from(
        tokens,
        column_map,
        &sources.asym_id,
        "chain_id",
        row_start_line,
    )?;
    let res_seq = read_seq_id(tokens, column_map, &sources.seq_mode, row_start_line)?;
    let alt_loc = read_optional_char(
        tokens,
        column_map,
        "label_alt_id",
        "alt_loc",
        row_start_line,
    )?;
    let i_code = read_optional_char(
        tokens,
        column_map,
        "pdbx_PDB_ins_code",
        "i_code",
        row_start_line,
    )?;
    let x = required_f32(tokens, column_map, "Cartn_x", "x", row_start_line)?;
    let y = required_f32(tokens, column_map, "Cartn_y", "y", row_start_line)?;
    let z = required_f32(tokens, column_map, "Cartn_z", "z", row_start_line)?;
    let occupancy = read_occ_or_b(
        tokens,
        column_map,
        "occupancy",
        "occupancy",
        row_start_line,
        1.0,
    )?;
    let temp_factor = read_occ_or_b(
        tokens,
        column_map,
        "B_iso_or_equiv",
        "temp_factor",
        row_start_line,
        0.0,
    )?;

    // `_atom_site.type_symbol` is mmCIF's element column, but unlike PDB's
    // fixed columns 77-78 it is genuinely optional per the mmCIF dictionary
    // (and absent entirely, or '.'/'?', in some non-RCSB-authored files).
    // Fall back to residue/HETATM-aware `infer_element_with_context` rather
    // than leaving `element` empty.
    let type_symbol = read_optional_str(tokens, column_map, "type_symbol");
    // Debt #2366: a filled type_symbol is normalised to the same canonical
    // title-case symbol as the blank-column fallback; an unknown one is an error.
    let element = if type_symbol.is_empty() {
        infer_element_with_context(&atom_name, &res_name, is_hetatm)
            .map(str::to_string)
            .ok_or_else(|| {
                CifFieldError::new(
                    row_start_line,
                    "label_atom_id",
                    "element",
                    &atom_name,
                    TokenFieldErrorKind::UnknownElement,
                )
            })?
    } else {
        normalize_element_symbol(strip_charge_suffix(&type_symbol)).ok_or_else(|| {
            CifFieldError::new(
                row_start_line,
                "type_symbol",
                "element",
                &type_symbol,
                TokenFieldErrorKind::UnknownElement,
            )
        })?
    };

    Ok((
        AtomRecord {
            serial,
            atom_name,
            alt_loc,
            res_name,
            chain_id,
            res_seq,
            i_code,
            x,
            y,
            z,
            occupancy,
            temp_factor,
            element,
            charge: None,
            radius: None,
            is_hetatm,
        },
        new_model,
    ))
}

// ---------------------------------------------------------------------
// Line-anchored row assembly + document-level state machine (decision d)
// ---------------------------------------------------------------------

struct CifParseState {
    column_names: Vec<String>,
    column_map: HashMap<String, usize>,
    /// True while plain (non-tag, non-reserved) lines should be tokenized as
    /// `_atom_site` row data -- i.e. the most recently opened `loop_`'s
    /// columns are `_atom_site.*` ones.
    current_loop_is_atom_site: bool,
    /// Set when an `_atom_site.group_PDB` column is registered. Kept here, not
    /// read back from `column_map` at EOF, because `handle_reserved` clears
    /// `column_map` on every later `loop_`/`data_` (writer spec D1, review of T2).
    saw_group_pdb: bool,
    column_sources: Option<ColumnSources>,
    /// Which `data_` block index first contained an `_atom_site` loop
    /// (decision m: a SECOND block containing one is `MultipleDataBlocks`).
    atom_site_data_block: Option<usize>,
    data_block_index: usize,
    current_model: i32,
    /// `Some((row_start_line, tokens))` while a row is only partially
    /// assembled (fewer tokens than `column_names.len()`).
    pending_row: Option<(usize, Vec<(String, bool)>)>,
    raw_data: RawAtomData,
    model_ids: Vec<usize>,
    /// Residue reappearance trackers, keyed by (model, chain_id)
    residue_trackers: HashMap<(i32, String), ResidueTracker>,
    /// Which numbering chain ids and residue numbers are read from.
    numbering: MmcifNumbering,
}

impl CifParseState {
    fn new(numbering: MmcifNumbering) -> Self {
        Self {
            column_names: Vec::new(),
            column_map: HashMap::new(),
            current_loop_is_atom_site: false,
            saw_group_pdb: false,
            column_sources: None,
            atom_site_data_block: None,
            data_block_index: 0,
            current_model: 1,
            pending_row: None,
            raw_data: RawAtomData::new(),
            model_ids: Vec::new(),
            residue_trackers: HashMap::new(),
            numbering,
        }
    }

    fn check_no_pending_row(&self) -> Result<(), Box<dyn std::error::Error>> {
        if let Some((start_line, tokens)) = &self.pending_row {
            return Err(Box::new(row_length_error(
                *start_line,
                tokens.len(),
                self.column_names.len(),
            )));
        }
        Ok(())
    }

    fn handle_token(&mut self, text: String, quoted: bool, line_no: usize) {
        if !self.current_loop_is_atom_site {
            return;
        }
        match &mut self.pending_row {
            Some((_, tokens)) => tokens.push((text, quoted)),
            None => self.pending_row = Some((line_no, vec![(text, quoted)])),
        }
    }

    /// Called once all tokens sourced from physical line `line_no` have
    /// been pushed via [`Self::handle_token`]. Completes the row if it now
    /// has exactly `column_names.len()` tokens, errors `RowLength` if it has
    /// more (decision d: "a completed row leaves tokens on the same line"),
    /// and otherwise leaves it pending for the next line.
    fn finish_line(&mut self, line_no: usize) -> Result<(), Box<dyn std::error::Error>> {
        let n = self.column_names.len();
        let len = match &self.pending_row {
            None => return Ok(()),
            Some((_, tokens)) => tokens.len(),
        };
        if len < n {
            return Ok(());
        }
        if len > n {
            return Err(Box::new(row_length_error(line_no, len, n)));
        }
        let (start_line, tokens) = self.pending_row.take().expect("checked Some above");
        if self.column_sources.is_none() {
            self.column_sources = Some(resolve_column_sources(&self.column_map, self.numbering)?);
        }
        let sources = self.column_sources.as_ref().expect("just set");
        let (atom, new_model) = extract_row(
            &tokens,
            &self.column_map,
            sources,
            start_line,
            self.current_model,
        )?;
        self.current_model = new_model;
        self.model_ids.push(new_model as usize);

        // Check for residue reappearance
        let key = (atom.res_seq, atom.i_code);
        let tracker = self
            .residue_trackers
            .entry((new_model, atom.chain_id.clone()))
            .or_insert_with(ResidueTracker::new);

        if tracker.check_reappearance(key).is_err() {
            // The key is the seq id the reader resolved (label_seq_id, or
            // auth_seq_id where label is inapplicable) plus
            // pdbx_PDB_ins_code, per model and resolved chain id.
            return Err(Box::new(CifFieldError::new(
                start_line,
                "label_seq_id|auth_seq_id + pdbx_PDB_ins_code",
                "residue key",
                &format!(
                    "model {} chain {} seq {} ins '{}'",
                    new_model, atom.chain_id, atom.res_seq, atom.i_code
                ),
                TokenFieldErrorKind::ResidueReappears,
            )));
        }

        self.raw_data.add_atom(atom);
        Ok(())
    }

    fn handle_reserved(
        &mut self,
        lower: &str,
        _line_no: usize,
    ) -> Result<(), Box<dyn std::error::Error>> {
        self.check_no_pending_row()?;
        if lower.starts_with("data_") {
            self.data_block_index += 1;
        }
        self.column_names.clear();
        self.column_map.clear();
        self.current_loop_is_atom_site = false;
        Ok(())
    }

    fn handle_tag_line(
        &mut self,
        trimmed: &str,
        line_no: usize,
    ) -> Result<(), Box<dyn std::error::Error>> {
        self.check_no_pending_row()?;
        let mut parts = trimmed.splitn(2, char::is_whitespace);
        let tag = parts.next().expect("trimmed line is non-empty");
        let rest_val = parts.next().map(str::trim).unwrap_or(""); // documented-default: a bare tag with nothing after it -> no inline value (the normal loop-header form)
        let dot = tag.find('.');
        let category = match dot {
            Some(d) => &tag[..d],
            None => tag,
        };
        if category == "_atom_site" {
            if !rest_val.is_empty() {
                return Err(Box::new(non_loop_error(line_no, tag)));
            }
            match self.atom_site_data_block {
                Some(prev_block) if prev_block != self.data_block_index => {
                    return Err(Box::new(multiple_data_blocks_error(
                        line_no,
                        self.data_block_index,
                    )));
                }
                Some(_) => {}
                None => self.atom_site_data_block = Some(self.data_block_index),
            }
            let col_name = dot.map(|d| tag[d + 1..].to_string()).unwrap_or_default(); // documented-default: a bare "_atom_site" tag with no ".column" suffix has no column name
            if !self.current_loop_is_atom_site {
                self.current_loop_is_atom_site = true;
                self.column_sources = None;
            }
            if col_name == "group_PDB" {
                self.saw_group_pdb = true;
            }
            self.column_map
                .insert(col_name.clone(), self.column_names.len());
            self.column_names.push(col_name);
        } else {
            self.current_loop_is_atom_site = false;
        }
        Ok(())
    }
}

/// Tabular representation of macromolecular structure atoms returned by [`parse_mmcif_batch`].
#[derive(Debug, Clone, PartialEq)]
pub struct PolymerAtomTable {
    /// Chemical element symbol (e.g. "C", "N", "O")
    pub element: Vec<String>,
    /// Atom name (e.g. "CA", "CB", "N", "O")
    pub atom_name: Vec<String>,
    /// Chain identifier (asym id)
    pub chain: Vec<String>,
    /// Residue name (e.g. "ALA", "GLY", "ASP")
    pub residue: Vec<String>,
    /// Cartesian coordinates in Angstroms, flattened [x0, y0, z0, x1, y1, z1, ...]
    pub xyz: Vec<f32>,
    /// Temperature factor (B-factor)
    pub b_factor: Vec<f32>,
    /// Residue sequence number (from label_seq_id, or auth_seq_id fallback)
    pub label_seq_id: Vec<i32>,
    /// Flag indicating whether the atom belongs to a ligand/HETATM/non-polymer entity
    pub ligand_flag: Vec<bool>,
}

/// Concurrently parse a batch of mmCIF files using rayon (#2642).
///
/// Returns a vector of results corresponding 1:1 with `paths`.
/// If parsing fails for a file or if `fail_on_ligands` is true and ligand atoms are present,
/// that file's result is an `Err` containing the error message, swallowing none.
#[cfg(feature = "parallel")]
pub fn parse_mmcif_batch<P: AsRef<Path> + Sync>(
    paths: &[P],
    fail_on_ligands: bool,
    numbering: MmcifNumbering,
) -> Vec<Result<PolymerAtomTable, String>> {
    use rayon::prelude::*;
    paths
        .par_iter()
        .map(|p| {
            let path = p.as_ref();
            let (raw_data, _model_ids) = match parse_mmcif_file_with(path, numbering) {
                Ok(data) => data,
                Err(e) => return Err(format!("{}: {}", path.display(), e)),
            };

            if fail_on_ligands && raw_data.is_hetatm.iter().any(|&flag| flag) {
                return Err(format!(
                    "{}: structure contains ligand/HETATM atoms (fail_on_ligands=true)",
                    path.display()
                ));
            }

            Ok(PolymerAtomTable {
                element: raw_data.elements,
                atom_name: raw_data.atom_names,
                chain: raw_data.chain_ids,
                residue: raw_data.res_names,
                xyz: raw_data.coords,
                b_factor: raw_data.b_factors,
                label_seq_id: raw_data.res_ids,
                ligand_flag: raw_data.is_hetatm,
            })
        })
        .collect()
}

#[cfg(not(feature = "parallel"))]
pub fn parse_mmcif_batch<P: AsRef<Path>>(
    paths: &[P],
    fail_on_ligands: bool,
    numbering: MmcifNumbering,
) -> Vec<Result<PolymerAtomTable, String>> {
    paths
        .iter()
        .map(|p| {
            let path = p.as_ref();
            let (raw_data, _model_ids) = match parse_mmcif_file_with(path, numbering) {
                Ok(data) => data,
                Err(e) => return Err(format!("{}: {}", path.display(), e)),
            };

            if fail_on_ligands && raw_data.is_hetatm.iter().any(|&flag| flag) {
                return Err(format!(
                    "{}: structure contains ligand/HETATM atoms (fail_on_ligands=true)",
                    path.display()
                ));
            }

            Ok(PolymerAtomTable {
                element: raw_data.elements,
                atom_name: raw_data.atom_names,
                chain: raw_data.chain_ids,
                residue: raw_data.res_names,
                xyz: raw_data.coords,
                b_factor: raw_data.b_factors,
                label_seq_id: raw_data.res_ids,
                ligand_flag: raw_data.is_hetatm,
            })
        })
        .collect()
}

/// Parse mmCIF file and return raw atom data with model IDs
pub fn parse_mmcif_file<P: AsRef<Path>>(
    path: P,
) -> Result<(RawAtomData, Vec<usize>), Box<dyn std::error::Error>> {
    parse_mmcif_file_with(path, MmcifNumbering::default())
}

/// Parse an mmCIF file, reading chain ids and residue numbers from `numbering`.
pub fn parse_mmcif_file_with<P: AsRef<Path>>(
    path: P,
    numbering: MmcifNumbering,
) -> Result<(RawAtomData, Vec<usize>), Box<dyn std::error::Error>> {
    let file = File::open(path)?;
    let reader = BufReader::new(file);
    parse_mmcif_from_reader_with(reader, numbering)
}

/// Parse an mmCIF reader with the default numbering ([`MmcifNumbering::Auth`]).
pub fn parse_mmcif_from_reader<R: BufRead>(
    reader: R,
) -> Result<(RawAtomData, Vec<usize>), Box<dyn std::error::Error>> {
    parse_mmcif_from_reader_with(reader, MmcifNumbering::default())
}

/// Internal parser implementation taking any reader and a [`MmcifNumbering`].
pub fn parse_mmcif_from_reader_with<R: BufRead>(
    reader: R,
    numbering: MmcifNumbering,
) -> Result<(RawAtomData, Vec<usize>), Box<dyn std::error::Error>> {
    let mut state = CifParseState::new(numbering);
    let mut in_text_field = false;
    let mut text_field_buffer = String::new();
    let mut text_field_start_line = 0usize;
    let mut last_line_no = 0usize;

    for (idx, line_result) in reader.lines().enumerate() {
        let line = line_result?;
        let line_no = idx + 1;
        last_line_no = line_no;

        // ';' text fields take precedence over every other line classifier
        // (decision d) -- checked first, both to open and to close one.
        if in_text_field {
            if let Some(remainder) = line.strip_prefix(';') {
                let text = std::mem::take(&mut text_field_buffer);
                in_text_field = false;
                state.handle_token(text, true, text_field_start_line);
                if !remainder.trim().is_empty() {
                    match tokenize_line(remainder) {
                        Ok(toks) => {
                            for (t, q) in toks {
                                state.handle_token(t, q, line_no);
                            }
                        }
                        Err(()) => {
                            return Err(Box::new(unterminated_quote_error(line_no, remainder)))
                        }
                    }
                }
                state.finish_line(line_no)?;
            } else {
                if !text_field_buffer.is_empty() {
                    text_field_buffer.push('\n');
                }
                text_field_buffer.push_str(&line);
            }
            continue;
        }

        if let Some(remainder) = line.strip_prefix(';') {
            text_field_buffer = remainder.to_string();
            text_field_start_line = line_no;
            in_text_field = true;
            continue;
        }

        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }

        let lower = trimmed.to_ascii_lowercase();
        if lower.starts_with("loop_")
            || lower.starts_with("data_")
            || lower.starts_with("save_")
            || lower.starts_with("global_")
            || lower.starts_with("stop_")
        {
            state.handle_reserved(&lower, line_no)?;
            continue;
        }

        if trimmed.starts_with('_') {
            state.handle_tag_line(trimmed, line_no)?;
            continue;
        }

        if state.current_loop_is_atom_site {
            match tokenize_line(&line) {
                Ok(toks) => {
                    for (t, q) in toks {
                        state.handle_token(t, q, line_no);
                    }
                    state.finish_line(line_no)?;
                }
                Err(()) => return Err(Box::new(unterminated_quote_error(line_no, &line))),
            }
        }
    }

    if in_text_field {
        // EOF while a ';' text field was still open is the same class of
        // malformation as an unclosed '/" string -- never silently drop the
        // partial content.
        return Err(Box::new(unterminated_quote_error(
            last_line_no,
            &text_field_buffer,
        )));
    }

    if let Some((start_line, tokens)) = &state.pending_row {
        return Err(Box::new(row_length_error(
            *start_line,
            tokens.len(),
            state.column_names.len(),
        )));
    }

    if state.raw_data.num_atoms == 0 {
        return Err("No atoms found in mmCIF file".into());
    }

    // `read_group_pdb` takes `is_hetatm` from the `group_PDB` column when it is
    // present, and defaults every row to ATOM when it is absent. Only the
    // present case is a record type.
    state.raw_data.hetero_from_records = state.saw_group_pdb;
    // Numbered here, on every atom of the file, before any altloc or model filter can drop one.
    state.raw_data.assign_file_ranks(&state.model_ids)?;
    Ok((state.raw_data, state.model_ids))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse_str(text: &str) -> Result<(RawAtomData, Vec<usize>), Box<dyn std::error::Error>> {
        parse_mmcif_from_reader(text.as_bytes())
    }

    fn expect_ok(text: &str) -> RawAtomData {
        parse_str(text)
            .unwrap_or_else(|e| panic!("expected Ok, got Err: {e}"))
            .0
    }

    fn expect_cif_err(text: &str) -> CifFieldError {
        match parse_str(text) {
            Ok(_) => panic!("expected an error, got Ok"),
            Err(e) => e
                .downcast_ref::<CifFieldError>()
                .cloned()
                .unwrap_or_else(|| panic!("error was not a CifFieldError: {e}")),
        }
    }

    fn atom_site_header(cols: &[&str]) -> String {
        let mut s = String::from("data_TEST\nloop_\n");
        for c in cols {
            s.push_str("_atom_site.");
            s.push_str(c);
            s.push('\n');
        }
        s
    }

    fn line_of(text: &str, needle: &str) -> usize {
        for (i, line) in text.lines().enumerate() {
            if line.contains(needle) {
                return i + 1;
            }
        }
        panic!("needle {needle:?} not found in:\n{text}");
    }

    /// group_PDB, id, label_atom_id, label_alt_id, label_comp_id,
    /// label_asym_id, label_seq_id, pdbx_PDB_ins_code, Cartn_x, Cartn_y,
    /// Cartn_z, occupancy, B_iso_or_equiv, pdbx_PDB_model_num (14 columns).
    const FULL_COLS: &[&str] = &[
        "group_PDB",
        "id",
        "label_atom_id",
        "label_alt_id",
        "label_comp_id",
        "label_asym_id",
        "label_seq_id",
        "pdbx_PDB_ins_code",
        "Cartn_x",
        "Cartn_y",
        "Cartn_z",
        "occupancy",
        "B_iso_or_equiv",
        "pdbx_PDB_model_num",
    ];
    const VALID_ROW: &str = "ATOM 1 N . ALA A 1 ? 0.000 0.000 0.000 1.00 10.00 1";

    // -------------------------------------------------------------
    // Old tests preserved: still exercise the PUBLIC parse_mmcif_from_reader
    // API and their assertions hold unchanged under the new implementation
    // (verified by hand: no '.'/'?' collision with a real numeric value in
    // either fixture). `parse_cif_values`/`extract_atom_record` no longer
    // exist in their old shape (replaced by the tokenizer + extract_row
    // above), so the old unit tests that called them directly
    // (`test_parse_cif_values_simple`, `test_parse_cif_values_quoted`,
    // `test_extract_atom_record`) are removed; `test_extract_atom_record_
    // missing_type_symbol_falls_back_to_name` is REQUIRED to still pass by
    // the sprint plan and is re-expressed below against the public API,
    // preserving its exact intent (see that test for the deviation note).
    // -------------------------------------------------------------

    /// `hetero_from_records` (writer spec D1) is set only when the `group_PDB`
    /// column is present: that column is the record type. Without it every row
    /// defaults to ATOM and the flag is not a record type.
    #[test]
    fn group_pdb_column_sets_hetero_from_records() {
        let with_column = "
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.occupancy
_atom_site.B_iso_or_equiv
ATOM 1 N N . ALA A 1 ? 0.000 0.000 0.000 1.00 0.00
HETATM 2 ZN ZN . ZN A 2 ? 1.000 1.000 1.000 1.00 0.00
";
        let (raw, _) = parse_mmcif_from_reader(with_column.as_bytes()).unwrap();
        assert!(raw.hetero_from_records);
        assert_eq!(raw.is_hetatm, vec![false, true]);

        // Must-fire: a loop AFTER atom_site (e.g. `_atom_site_anisotrop`, common
        // in RCSB X-ray files) clears `column_map`; the flag must survive it.
        let trailing_loop = format!(
            "{with_column}#\nloop_\n_atom_site_anisotrop.id\n_atom_site_anisotrop.U[1][1]\n1 0.1\n2 0.2\n"
        );
        let (raw, _) = parse_mmcif_from_reader(trailing_loop.as_bytes()).unwrap();
        assert!(
            raw.hetero_from_records,
            "a trailing loop_ must not clear the flag"
        );
        assert_eq!(raw.is_hetatm, vec![false, true]);

        let without_column = "
loop_
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.occupancy
_atom_site.B_iso_or_equiv
1 N N . ALA A 1 ? 0.000 0.000 0.000 1.00 0.00
";
        let (raw, _) = parse_mmcif_from_reader(without_column.as_bytes()).unwrap();
        assert!(!raw.hetero_from_records);
    }

    #[test]
    fn test_mmcif_multiple_loops_and_missing() {
        let cif_content = "
# Dummy section
_entity.id 1
_entity.type polymer

loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.occupancy
_atom_site.B_iso_or_equiv
ATOM 1 N N . ALA A 1 ? 0.000 0.000 0.000 1.00 0.00
ATOM 2 C CA . ALA A 1 . 1.000 1.000 1.000 1.00 0.00

loop_
_next_category.field value
";
        let (raw_data, _) = parse_mmcif_from_reader(cif_content.as_bytes()).unwrap();
        assert_eq!(raw_data.num_atoms, 2);
        assert_eq!(raw_data.atom_names[0], "N");
        assert_eq!(raw_data.atom_names[1], "CA");
        assert_eq!(raw_data.insertion_codes[0], ' '); // '?' -> optional -> blank
        assert_eq!(raw_data.insertion_codes[1], ' '); // '.' -> optional -> blank
    }

    #[test]
    fn test_mmcif_permuted_columns() {
        let cif_content = "
loop_
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.group_PDB
_atom_site.id
_atom_site.label_atom_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_seq_id
0.0 0.0 0.0 ATOM 1 N ALA A 1
1.0 2.0 3.0 ATOM 2 CA ALA A 1
";
        let (raw_data, _) = parse_mmcif_from_reader(cif_content.as_bytes()).unwrap();
        assert_eq!(raw_data.num_atoms, 2);
        assert_eq!(raw_data.atom_names[1], "CA");
        assert_eq!(raw_data.coords[3], 1.0);
        assert_eq!(raw_data.coords[4], 2.0);
        assert_eq!(raw_data.coords[5], 3.0);
    }

    #[test]
    fn test_extract_atom_record_missing_type_symbol_falls_back_to_name() {
        // Re-expressed against the public API (decision h): the old
        // `extract_atom_record(values: &[&str], column_map: &HashMap<..>)`
        // this test called directly no longer exists in that shape -- row
        // extraction now works from `Vec<(String, bool)>` tokens plus a
        // resolved `ColumnSources`, not raw `&str` slices, since values now
        // carry a quoted flag (decision d). The BEHAVIOUR under test is
        // unchanged: `_atom_site.type_symbol` absent entirely -> fall back
        // to the same two-letter-aware `infer_element` used by
        // `pdb.rs`/`pqr.rs`, not an empty string and not a naive
        // first-character slice (which would wrongly report "C" for "CL").
        let text = format!(
            "{}ATOM 1 CL . CL A 500 ? 12.000 3.000 4.000 1.00 0.00 1\n",
            atom_site_header(FULL_COLS)
        );
        let raw = expect_ok(&text);
        assert_eq!(raw.atom_names[0], "CL");
        assert_eq!(raw.elements[0], "Cl");
    }

    #[test]
    fn type_symbol_is_normalised_and_unknown_is_an_error() {
        // Debt #2366: a filled type_symbol goes through the same normaliser as
        // the PDB element column; an unknown symbol is a loud error.
        let cols: Vec<&str> = FULL_COLS
            .iter()
            .copied()
            .chain(std::iter::once("type_symbol"))
            .collect();
        let header = atom_site_header(&cols);
        let (raw, _) =
            parse_mmcif_from_reader(format!("{header}{VALID_ROW} CL\n").as_bytes()).unwrap();
        assert_eq!(raw.elements[0], "Cl");
        let (raw, _) =
            parse_mmcif_from_reader(format!("{header}{VALID_ROW} zn\n").as_bytes()).unwrap();
        assert_eq!(raw.elements[0], "Zn");
        let boxed =
            parse_mmcif_from_reader(format!("{header}{VALID_ROW} XX\n").as_bytes()).unwrap_err();
        let err = boxed
            .downcast_ref::<CifFieldError>()
            .expect("CifFieldError");
        assert_eq!(err.kind, TokenFieldErrorKind::UnknownElement);
        assert_eq!(err.column, "type_symbol");
    }

    #[test]
    fn absent_type_symbol_with_unknown_name_is_an_error_not_carbon() {
        let text = format!(
            "{}ATOM 1 QZ . ALA A 500 ? 12.000 3.000 4.000 1.00 0.00 1\n",
            atom_site_header(FULL_COLS)
        );
        let boxed = parse_mmcif_from_reader(text.as_bytes()).unwrap_err();
        let err = boxed
            .downcast_ref::<CifFieldError>()
            .expect("CifFieldError");
        assert_eq!(err.kind, TokenFieldErrorKind::UnknownElement);
        assert_eq!(err.column, "label_atom_id");
    }

    #[test]
    fn type_symbol_charge_suffix_is_stripped_before_validation() {
        // Debt #2366 review: small-molecule style symbols carry a charge.
        let cols: Vec<&str> = FULL_COLS
            .iter()
            .copied()
            .chain(std::iter::once("type_symbol"))
            .collect();
        let header = atom_site_header(&cols);
        for (raw, want) in [("Fe2+", "Fe"), ("O2-", "O"), ("Na+", "Na")] {
            let (parsed, _) =
                parse_mmcif_from_reader(format!("{header}{VALID_ROW} {raw}\n").as_bytes()).unwrap();
            assert_eq!(parsed.elements[0], want, "type_symbol {raw}");
        }
    }

    #[test]
    fn test_mmcif_blank_type_symbol_ions_neutron_dod_and_atom_ca() {
        let cols: Vec<&str> = FULL_COLS
            .iter()
            .copied()
            .chain(std::iter::once("type_symbol"))
            .collect();
        let header = atom_site_header(&cols);
        let rows = "\
ATOM 1 CA . ALA A 1 ? 1.0 2.0 3.0 1.0 0.0 1 ?
ATOM 2 DA . ALA A 1 ? 1.5 2.5 3.0 1.0 0.0 1 ?
ATOM 3 CD1 . LEU A 2 ? 2.0 2.0 3.0 1.0 0.0 1 ?
HETATM 4 CA . CA B 1 ? 5.0 0.0 0.0 1.0 0.0 1 ?
HETATM 5 NA . NA B 2 ? 6.0 0.0 0.0 1.0 0.0 1 ?
HETATM 6 MG . MG B 3 ? 7.0 0.0 0.0 1.0 0.0 1 ?
HETATM 7 ZN . ZN B 4 ? 8.0 0.0 0.0 1.0 0.0 1 ?
HETATM 8 CA . MSE A 3 ? 9.0 0.0 0.0 1.0 0.0 1 ?
HETATM 9 O . DOD W 1 ? 10.0 0.0 0.0 1.0 0.0 1 O
HETATM 10 D1 . DOD W 1 ? 10.9 0.0 0.0 1.0 0.0 1 ?
HETATM 11 D2 . DOD W 1 ? 9.7 0.9 0.0 1.0 0.0 1 D
";
        let (raw, _) = parse_mmcif_from_reader(format!("{header}{rows}").as_bytes()).unwrap();
        assert_eq!(
            raw.elements,
            vec!["C", "D", "C", "Ca", "Na", "Mg", "Zn", "C", "O", "D", "D"]
        );
    }

    #[test]
    fn valid_row_parses_with_expected_defaults() {
        let text = format!("{}{}\n", atom_site_header(FULL_COLS), VALID_ROW);
        let raw = expect_ok(&text);
        assert_eq!(raw.num_atoms, 1);
        assert_eq!(raw.alt_locs[0], ' '); // '.' alt_id -> blank
        assert_eq!(raw.insertion_codes[0], ' '); // '?' ins_code -> blank
        assert_eq!(raw.chain_ids[0], "A");
        assert_eq!(raw.res_ids[0], 1);
        assert!(!raw.is_hetatm[0]);
    }

    // -------------------------------------------------------------
    // Parse Ok
    // -------------------------------------------------------------

    #[test]
    fn row_wrapped_over_two_lines_ok() {
        let text = format!(
            "{}ATOM 1 N . ALA A 1 ?\n0.000 0.000 0.000 1.00 10.00 1\n",
            atom_site_header(FULL_COLS)
        );
        let raw = expect_ok(&text);
        assert_eq!(raw.num_atoms, 1);
        assert_eq!(raw.atom_names[0], "N");
    }

    #[test]
    fn text_field_in_row_ok() {
        let text = format!(
            "{}ATOM 1\n;\nN\n;\n. ALA A 1 ? 0.000 0.000 0.000 1.00 10.00 1\n",
            atom_site_header(FULL_COLS)
        );
        let raw = expect_ok(&text);
        assert_eq!(raw.num_atoms, 1);
        assert_eq!(raw.atom_names[0], "N");
    }

    #[test]
    fn text_field_containing_line_starting_with_underscore_ok() {
        let text = format!(
            "{}ATOM 1 N .\n;\n_weird\nALA\n;\nA 1 ? 0.000 0.000 0.000 1.00 10.00 1\n",
            atom_site_header(FULL_COLS)
        );
        let raw = expect_ok(&text);
        assert_eq!(raw.num_atoms, 1);
        assert_eq!(raw.res_names[0], "_weird\nALA");
    }

    #[test]
    fn unquoted_o5_prime_ok() {
        let text = format!(
            "{}ATOM 1 O5' . ALA A 1 ? 0.000 0.000 0.000 1.00 10.00 1\n",
            atom_site_header(FULL_COLS)
        );
        let raw = expect_ok(&text);
        assert_eq!(raw.atom_names[0], "O5'");
    }

    #[test]
    fn double_quoted_o5_prime_ok() {
        let text = format!(
            "{}ATOM 1 \"O5'\" . ALA A 1 ? 0.000 0.000 0.000 1.00 10.00 1\n",
            atom_site_header(FULL_COLS)
        );
        let raw = expect_ok(&text);
        assert_eq!(raw.atom_names[0], "O5'");
    }

    #[test]
    fn single_quoted_o5_prime_ok() {
        let text = format!(
            "{}ATOM 1 'O5'' . ALA A 1 ? 0.000 0.000 0.000 1.00 10.00 1\n",
            atom_site_header(FULL_COLS)
        );
        let raw = expect_ok(&text);
        assert_eq!(raw.atom_names[0], "O5'");
    }

    #[test]
    fn quoted_value_with_internal_space_is_one_token() {
        // Replaces the removed test_parse_cif_values_quoted: an internal space
        // must not split a quoted token (else the row gains a column -> RowLength).
        let text = format!(
            "{}ATOM 1 'C A' . ALA A 1 ? 0.000 0.000 0.000 1.00 10.00 1\n\
             ATOM 2 \"C B\" . ALA A 1 ? 1.000 0.000 0.000 1.00 10.00 1\n",
            atom_site_header(FULL_COLS)
        );
        let raw = expect_ok(&text);
        assert_eq!(raw.num_atoms, 2);
        assert_eq!(raw.atom_names[0], "C A");
        assert_eq!(raw.atom_names[1], "C B");
    }

    #[test]
    fn auth_only_header_ok() {
        let cols = [
            "group_PDB",
            "id",
            "auth_atom_id",
            "auth_comp_id",
            "auth_asym_id",
            "auth_seq_id",
            "Cartn_x",
            "Cartn_y",
            "Cartn_z",
        ];
        let text = format!(
            "{}ATOM 1 N ALA A 1 0.000 0.000 0.000\n",
            atom_site_header(&cols)
        );
        let raw = expect_ok(&text);
        assert_eq!(raw.num_atoms, 1);
        assert_eq!(raw.atom_names[0], "N");
        assert_eq!(raw.chain_ids[0], "A");
        assert_eq!(raw.res_ids[0], 1);
    }

    #[test]
    fn dot_label_seq_id_with_auth_seq_id_ok() {
        let mut cols = FULL_COLS.to_vec();
        cols.push("auth_seq_id");
        let text = format!(
            "{}ATOM 1 N . ALA A . ? 0.000 0.000 0.000 1.00 10.00 1 55\n",
            atom_site_header(&cols)
        );
        let raw = expect_ok(&text);
        assert_eq!(raw.res_ids[0], 55);
    }

    #[test]
    fn question_ins_code_ok_blank() {
        // VALID_ROW's ins_code token is already '?'.
        let text = format!("{}{}\n", atom_site_header(FULL_COLS), VALID_ROW);
        let raw = expect_ok(&text);
        assert_eq!(raw.insertion_codes[0], ' ');
    }

    #[test]
    fn dot_alt_id_ok_blank() {
        // VALID_ROW's alt_id token is already '.'.
        let text = format!("{}{}\n", atom_site_header(FULL_COLS), VALID_ROW);
        let raw = expect_ok(&text);
        assert_eq!(raw.alt_locs[0], ' ');
    }

    // -------------------------------------------------------------
    // Parse Ok with a checked value
    // -------------------------------------------------------------

    #[test]
    fn quoted_question_mark_in_label_atom_id_is_present_text() {
        // type_symbol is filled because a name of "?" determines no element.
        let cols: Vec<&str> = FULL_COLS
            .iter()
            .copied()
            .chain(std::iter::once("type_symbol"))
            .collect();
        let text = format!(
            "{}ATOM 1 '?' . ALA A 1 ? 0.000 0.000 0.000 1.00 10.00 1 C\n",
            atom_site_header(&cols)
        );
        let raw = expect_ok(&text);
        assert_eq!(raw.atom_names[0], "?");
    }

    #[test]
    fn dot_occupancy_gives_1_0() {
        let text = format!(
            "{}ATOM 1 N . ALA A 1 ? 0.000 0.000 0.000 . 10.00 1\n",
            atom_site_header(FULL_COLS)
        );
        let raw = expect_ok(&text);
        assert_eq!(raw.occupancy[0], 1.0);
    }

    // -------------------------------------------------------------
    // Tokenizer and row errors
    // -------------------------------------------------------------

    #[test]
    fn unterminated_quote_errors() {
        let text = format!(
            "{}ATOM 1 'N . ALA A 1 ? 0.000 0.000 0.000 1.00 10.00 1\n",
            atom_site_header(FULL_COLS)
        );
        let err = expect_cif_err(&text);
        assert_eq!(err.kind, TokenFieldErrorKind::UnterminatedQuote);
    }

    #[test]
    fn one_extra_token_on_a_line_gives_row_length_naming_that_line() {
        let text = format!(
            "{}ATOM 1 N .\nALA A 1 ? 0.000 0.000 0.000 1.00 10.00 1 EXTRA\n",
            atom_site_header(FULL_COLS)
        );
        let expected_line = line_of(&text, "EXTRA");
        let err = expect_cif_err(&text);
        assert_eq!(err.kind, TokenFieldErrorKind::RowLength);
        assert_eq!(err.row_start_line, expected_line);
    }

    #[test]
    fn row_cut_by_eof_gives_row_length_naming_row_start() {
        let text = format!("{}ATOM 1 N .\n", atom_site_header(FULL_COLS));
        let expected_line = line_of(&text, "ATOM 1 N .");
        let err = expect_cif_err(&text);
        assert_eq!(err.kind, TokenFieldErrorKind::RowLength);
        assert_eq!(err.row_start_line, expected_line);
    }

    #[test]
    fn loop_mid_row_gives_row_length() {
        let text = format!("{}ATOM 1 N .\nloop_\n", atom_site_header(FULL_COLS));
        let expected_line = line_of(&text, "ATOM 1 N .");
        let err = expect_cif_err(&text);
        assert_eq!(err.kind, TokenFieldErrorKind::RowLength);
        assert_eq!(err.row_start_line, expected_line);
    }

    #[test]
    fn atom_sites_category_is_a_boundary() {
        let text = format!(
            "{}ATOM 1 N .\n_atom_sites.entry_id 1CRN\n",
            atom_site_header(FULL_COLS)
        );
        let err = expect_cif_err(&text);
        assert_eq!(err.kind, TokenFieldErrorKind::RowLength);
    }

    // -------------------------------------------------------------
    // Field errors
    // -------------------------------------------------------------

    #[test]
    fn question_cartn_x_is_unknown() {
        let text = format!(
            "{}ATOM 1 N . ALA A 1 ? ? 0.000 0.000 1.00 10.00 1\n",
            atom_site_header(FULL_COLS)
        );
        let err = expect_cif_err(&text);
        assert_eq!(err.kind, TokenFieldErrorKind::Unknown);
        assert_eq!(err.field, "x");
        assert_eq!(err.column, "Cartn_x");
    }

    #[test]
    fn dot_label_atom_id_is_inapplicable_label_present_auth_ignored() {
        let mut cols = FULL_COLS.to_vec();
        cols.push("auth_atom_id");
        let text = format!(
            "{}ATOM 1 . . ALA A 1 ? 0.000 0.000 0.000 1.00 10.00 1 REALNAME\n",
            atom_site_header(&cols)
        );
        let err = expect_cif_err(&text);
        assert_eq!(err.kind, TokenFieldErrorKind::Inapplicable);
        assert_eq!(err.column, "label_atom_id");
        assert_eq!(err.field, "atom_name");
    }

    #[test]
    fn question_label_seq_id_is_unknown() {
        let mut cols = FULL_COLS.to_vec();
        cols.push("auth_seq_id");
        let text = format!(
            "{}ATOM 1 N . ALA A ? ? 0.000 0.000 0.000 1.00 10.00 1 9\n",
            atom_site_header(&cols)
        );
        // Default (auth) numbering never reads label_seq_id, so the `?` is not hit.
        let (raw, _) = parse_mmcif_from_reader(text.as_bytes()).unwrap();
        assert_eq!(raw.res_ids[0], 9);
        // Label numbering reads label_seq_id first: `?` is a hard error.
        let err = parse_mmcif_from_reader_with(text.as_bytes(), MmcifNumbering::Label)
            .expect_err("expected an error")
            .downcast_ref::<CifFieldError>()
            .cloned()
            .expect("CifFieldError");
        assert_eq!(err.kind, TokenFieldErrorKind::Unknown);
        assert_eq!(err.column, "label_seq_id");
        assert_eq!(err.field, "res_seq");
    }

    #[test]
    fn ab_alt_id_is_unparseable() {
        let text = format!(
            "{}ATOM 1 N AB ALA A 1 ? 0.000 0.000 0.000 1.00 10.00 1\n",
            atom_site_header(FULL_COLS)
        );
        let err = expect_cif_err(&text);
        assert_eq!(err.kind, TokenFieldErrorKind::Unparseable);
        assert_eq!(err.column, "label_alt_id");
        assert_eq!(err.field, "alt_loc");
    }

    #[test]
    fn garbage_id_is_unparseable() {
        let text = format!(
            "{}ATOM garbage N . ALA A 1 ? 0.000 0.000 0.000 1.00 10.00 1\n",
            atom_site_header(FULL_COLS)
        );
        let err = expect_cif_err(&text);
        assert_eq!(err.kind, TokenFieldErrorKind::Unparseable);
        assert_eq!(err.column, "id");
        assert_eq!(err.field, "serial");
    }

    #[test]
    fn x_model_num_is_invalid_model() {
        let text = format!(
            "{}ATOM 1 N . ALA A 1 ? 0.000 0.000 0.000 1.00 10.00 x\n",
            atom_site_header(FULL_COLS)
        );
        let err = expect_cif_err(&text);
        assert_eq!(err.kind, TokenFieldErrorKind::InvalidModel);
        assert_eq!(err.field, "model_num");
    }

    #[test]
    fn dot_model_num_is_invalid_model() {
        let text = format!(
            "{}ATOM 1 N . ALA A 1 ? 0.000 0.000 0.000 1.00 10.00 .\n",
            atom_site_header(FULL_COLS)
        );
        let err = expect_cif_err(&text);
        assert_eq!(err.kind, TokenFieldErrorKind::InvalidModel);
        assert_eq!(err.field, "model_num");
    }

    #[test]
    fn garbage_occupancy_is_unparseable() {
        let text = format!(
            "{}ATOM 1 N . ALA A 1 ? 0.000 0.000 0.000 garbage 10.00 1\n",
            atom_site_header(FULL_COLS)
        );
        let err = expect_cif_err(&text);
        assert_eq!(err.kind, TokenFieldErrorKind::Unparseable);
        assert_eq!(err.field, "occupancy");
    }

    #[test]
    fn nan_b_is_nonfinite() {
        let text = format!(
            "{}ATOM 1 N . ALA A 1 ? 0.000 0.000 0.000 1.00 nan 1\n",
            atom_site_header(FULL_COLS)
        );
        let err = expect_cif_err(&text);
        assert_eq!(err.kind, TokenFieldErrorKind::NonFinite);
        assert_eq!(err.field, "temp_factor");
    }

    #[test]
    fn group_pdb_foo_is_bad_group() {
        let text = format!(
            "{}FOO 1 N . ALA A 1 ? 0.000 0.000 0.000 1.00 10.00 1\n",
            atom_site_header(FULL_COLS)
        );
        let err = expect_cif_err(&text);
        assert_eq!(err.kind, TokenFieldErrorKind::BadGroup);
        assert_eq!(err.column, "group_PDB");
    }

    // -------------------------------------------------------------
    // Structural errors
    // -------------------------------------------------------------

    #[test]
    fn non_loop_atom_site_is_non_loop_unsupported() {
        let text = "data_TEST\n_atom_site.id 5\n";
        let err = expect_cif_err(text);
        assert_eq!(err.kind, TokenFieldErrorKind::NonLoopUnsupported);
    }

    #[test]
    fn two_data_blocks_give_multiple_data_blocks() {
        let cols = [
            "group_PDB",
            "id",
            "label_atom_id",
            "label_comp_id",
            "label_asym_id",
            "label_seq_id",
            "Cartn_x",
            "Cartn_y",
            "Cartn_z",
        ];
        let block = |name: &str| {
            format!(
                "data_{name}\nloop_\n{}ATOM 1 N ALA A 1 0.000 0.000 0.000\n",
                atom_site_header(&cols)
                    .lines()
                    .skip(2) // drop the helper's own "data_TEST\nloop_\n" prefix
                    .map(|l| format!("{l}\n"))
                    .collect::<String>()
            )
        };
        let text = format!("{}{}", block("ONE"), block("TWO"));
        let err = expect_cif_err(&text);
        assert_eq!(err.kind, TokenFieldErrorKind::MultipleDataBlocks);
    }

    // -------------------------------------------------------
    // A3: Residue reappearance check (debt #1931)
    // -------------------------------------------------------

    #[test]
    fn residue_wraparound_contiguous_is_ok() {
        // Contiguous repeat of the same (chain, seq, icode) should be OK
        let cols = [
            "group_PDB",
            "id",
            "label_atom_id",
            "label_comp_id",
            "label_asym_id",
            "label_seq_id",
            "pdbx_PDB_ins_code",
            "Cartn_x",
            "Cartn_y",
            "Cartn_z",
            "occupancy",
            "B_iso_or_equiv",
        ];
        let text = format!(
            "{}ATOM 1 N ALA A 1 ? 0.000 0.000 0.000 1.00 10.00\n\
             ATOM 2 CA ALA A 1 . 1.000 1.000 1.000 1.00 10.00\n\
             ATOM 3 C ALA A 1 . 2.000 2.000 2.000 1.00 10.00\n",
            atom_site_header(&cols)
        );
        let (raw_data, _) = parse_mmcif_from_reader(text.as_bytes()).unwrap();
        assert_eq!(raw_data.num_atoms, 3);
    }

    #[test]
    fn residue_wraparound_duplicate_is_error() {
        // (chain, seq, icode) reappearing after a different residue should error
        let cols = [
            "group_PDB",
            "id",
            "label_atom_id",
            "label_comp_id",
            "label_asym_id",
            "label_seq_id",
            "pdbx_PDB_ins_code",
            "Cartn_x",
            "Cartn_y",
            "Cartn_z",
            "occupancy",
            "B_iso_or_equiv",
        ];
        let text = format!(
            "{}ATOM 1 N ALA A 1 ? 0.000 0.000 0.000 1.00 10.00\n\
             ATOM 2 CA ALA A 1 . 1.000 1.000 1.000 1.00 10.00\n\
             ATOM 3 N GLY A 2 . 2.000 2.000 2.000 1.00 10.00\n\
             ATOM 4 CA GLY A 2 . 3.000 3.000 3.000 1.00 10.00\n\
             ATOM 5 N ALA A 1 . 4.000 4.000 4.000 1.00 10.00\n",
            atom_site_header(&cols)
        );
        // Residue A 1 appears at atoms 1-2, then A 2 appears at atoms 3-4,
        // then A 1 appears again at atom 5 -> error
        let err = expect_cif_err(&text);
        // The error should be about residue reappearance
        assert_eq!(err.kind, TokenFieldErrorKind::ResidueReappears);
    }
}

#[cfg(test)]
mod numbering_tests {
    use super::*;

    const HEADER_LABEL_AND_AUTH: &str = "data_TEST
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.label_atom_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_seq_id
_atom_site.auth_asym_id
_atom_site.auth_seq_id
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
";

    fn parse(text: &str, numbering: MmcifNumbering) -> Result<RawAtomData, CifFieldError> {
        match parse_mmcif_from_reader_with(text.as_bytes(), numbering) {
            Ok((raw, _)) => Ok(raw),
            Err(e) => Err(e
                .downcast_ref::<CifFieldError>()
                .cloned()
                .unwrap_or_else(|| panic!("error was not a CifFieldError: {e}"))),
        }
    }

    fn parse_ok(text: &str, numbering: MmcifNumbering) -> RawAtomData {
        parse(text, numbering).unwrap_or_else(|e| panic!("expected Ok, got {e:?}"))
    }

    /// One ATOM row, label chain B / seq 1, auth chain A / seq 7.
    fn label_and_auth_differ() -> String {
        format!("{HEADER_LABEL_AND_AUTH}ATOM 1 N ALA B 1 A 7 0.000 0.000 0.000\n")
    }

    #[test]
    fn numbering_parses_and_defaults() {
        assert_eq!(MmcifNumbering::default(), MmcifNumbering::Auth);
        assert_eq!(MmcifNumbering::parse("auth"), Ok(MmcifNumbering::Auth));
        assert_eq!(MmcifNumbering::parse("label"), Ok(MmcifNumbering::Label));
        for bad in ["", "Auth", "LABEL", "both", " auth"] {
            let err = MmcifNumbering::parse(bad).unwrap_err();
            assert!(err.contains("\"auth\" or \"label\""), "{err}");
        }
        assert_eq!(MmcifNumbering::Auth.as_str(), "auth");
        assert_eq!(MmcifNumbering::Label.as_str(), "label");
    }

    #[test]
    fn default_reads_auth_chain_and_number() {
        let (raw, _) = parse_mmcif_from_reader(label_and_auth_differ().as_bytes()).unwrap();
        assert_eq!(raw.chain_ids[0], "A");
        assert_eq!(raw.res_ids[0], 7);
    }

    #[test]
    fn auth_mode_reads_auth_chain_and_number() {
        let raw = parse_ok(&label_and_auth_differ(), MmcifNumbering::Auth);
        assert_eq!(raw.chain_ids[0], "A");
        assert_eq!(raw.res_ids[0], 7);
    }

    #[test]
    fn label_mode_reads_label_chain_and_number() {
        let raw = parse_ok(&label_and_auth_differ(), MmcifNumbering::Label);
        assert_eq!(raw.chain_ids[0], "B");
        assert_eq!(raw.res_ids[0], 1);
    }

    #[test]
    fn label_only_file_reads_label_in_both_modes() {
        let text = "data_TEST
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.label_atom_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_seq_id
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
ATOM 1 N ALA B 4 0.000 0.000 0.000
";
        for numbering in [MmcifNumbering::Auth, MmcifNumbering::Label] {
            let raw = parse_ok(text, numbering);
            assert_eq!(raw.chain_ids[0], "B", "{numbering:?}");
            assert_eq!(raw.res_ids[0], 4, "{numbering:?}");
        }
    }

    #[test]
    fn auth_only_file_reads_auth_in_both_modes() {
        let text = "data_TEST
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.auth_atom_id
_atom_site.auth_comp_id
_atom_site.auth_asym_id
_atom_site.auth_seq_id
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
ATOM 1 N ALA C 9 0.000 0.000 0.000
";
        for numbering in [MmcifNumbering::Auth, MmcifNumbering::Label] {
            let raw = parse_ok(text, numbering);
            assert_eq!(raw.chain_ids[0], "C", "{numbering:?}");
            assert_eq!(raw.res_ids[0], 9, "{numbering:?}");
        }
    }

    /// A HETATM whose label_seq_id is `.` (non-polymer) with auth_seq_id 55, and
    /// a polymer ATOM where both numberings are present.
    fn hetatm_dot_label_text() -> String {
        format!(
            "{HEADER_LABEL_AND_AUTH}ATOM 1 N ALA B 1 A 7 0.000 0.000 0.000\n\
             HETATM 2 O HOH C . W 55 1.000 1.000 1.000\n"
        )
    }

    #[test]
    fn dot_label_seq_hetatm_uses_auth_number_in_label_mode() {
        // Label mode keeps the pre-change behaviour: `.` falls back per row to auth_seq_id.
        let raw = parse_ok(&hetatm_dot_label_text(), MmcifNumbering::Label);
        assert_eq!(raw.res_ids[0], 1);
        assert_eq!(raw.res_ids[1], 55);
        assert_eq!(raw.chain_ids[1], "C");
    }

    #[test]
    fn dot_label_seq_hetatm_uses_auth_number_in_auth_mode() {
        let raw = parse_ok(&hetatm_dot_label_text(), MmcifNumbering::Auth);
        assert_eq!(raw.res_ids[0], 7);
        assert_eq!(raw.res_ids[1], 55);
        assert_eq!(raw.chain_ids[1], "W");
    }

    #[test]
    fn dot_auth_seq_falls_back_to_label_in_auth_mode() {
        let text = format!("{HEADER_LABEL_AND_AUTH}ATOM 1 N ALA B 3 A . 0.000 0.000 0.000\n");
        let raw = parse_ok(&text, MmcifNumbering::Auth);
        assert_eq!(raw.res_ids[0], 3);
    }

    #[test]
    fn question_mark_is_hard_error_in_both_modes() {
        let label_q = format!("{HEADER_LABEL_AND_AUTH}ATOM 1 N ALA B ? A 7 0.000 0.000 0.000\n");
        let err = parse(&label_q, MmcifNumbering::Label).expect_err("expected an error");
        assert_eq!(err.kind, TokenFieldErrorKind::Unknown);
        assert_eq!(err.column, "label_seq_id");

        let auth_q = format!("{HEADER_LABEL_AND_AUTH}ATOM 1 N ALA B 1 A ? 0.000 0.000 0.000\n");
        let err = parse(&auth_q, MmcifNumbering::Auth).expect_err("expected an error");
        assert_eq!(err.kind, TokenFieldErrorKind::Unknown);
        assert_eq!(err.column, "auth_seq_id");
    }

    #[test]
    fn missing_both_seq_columns_is_an_error_naming_the_numbering() {
        let text = "data_TEST
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.label_atom_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
ATOM 1 N ALA A 0.000 0.000 0.000
";
        let err = parse_mmcif_from_reader_with(text.as_bytes(), MmcifNumbering::Auth)
            .expect_err("expected an error")
            .to_string();
        assert!(err.contains("need auth_seq_id or label_seq_id"), "{err}");
    }

    #[test]
    fn test_parse_mmcif_batch_parity_and_isolation() {
        use super::parse_mmcif_batch;
        let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
        let crn_path = manifest_dir.join("tests/data/1CRN.cif");
        let ubq_path = manifest_dir.join("tests/data/1UBQ.cif");
        let nonexistent_path = manifest_dir.join("tests/data/NONEXISTENT_XYZ.cif");

        let paths = vec![
            crn_path.clone(),
            nonexistent_path.clone(),
            ubq_path.clone(),
            crn_path.clone(),
        ];

        let results = parse_mmcif_batch(&paths, false, MmcifNumbering::Auth);
        assert_eq!(results.len(), 4);

        // 1CRN (index 0) must succeed
        let crn_res = results[0].as_ref().expect("1CRN should parse successfully");
        let (crn_expected, _) =
            parse_mmcif_file_with(&crn_path, MmcifNumbering::Auth).expect("serial parse of 1CRN");
        assert_eq!(crn_res.element, crn_expected.elements);
        assert_eq!(crn_res.atom_name, crn_expected.atom_names);
        assert_eq!(crn_res.chain, crn_expected.chain_ids);
        assert_eq!(crn_res.residue, crn_expected.res_names);
        assert_eq!(crn_res.xyz, crn_expected.coords);
        assert_eq!(crn_res.b_factor, crn_expected.b_factors);
        assert_eq!(crn_res.label_seq_id, crn_expected.res_ids);
        assert_eq!(crn_res.ligand_flag, crn_expected.is_hetatm);

        // Nonexistent (index 1) must return Err with path, swallowing none
        let nonexist_err = results[1].as_ref().expect_err("nonexistent must fail");
        assert!(
            nonexist_err.contains("NONEXISTENT_XYZ.cif"),
            "Error must name file: {nonexist_err}"
        );

        // 1UBQ (index 2) must succeed with fail_on_ligands=false
        let ubq_res = results[2].as_ref().expect("1UBQ should parse successfully");
        let (ubq_expected, _) =
            parse_mmcif_file_with(&ubq_path, MmcifNumbering::Auth).expect("serial parse of 1UBQ");
        assert_eq!(ubq_res.xyz, ubq_expected.coords);
        assert_eq!(ubq_res.label_seq_id, ubq_expected.res_ids);
        assert_eq!(ubq_res.ligand_flag, ubq_expected.is_hetatm);
        // Verify ligand flags are preserved (1UBQ has HOH)
        assert!(ubq_res.ligand_flag.iter().any(|&f| f));

        // 1CRN (index 3) duplicate in batch matches index 0 exactly
        assert_eq!(crn_res, results[3].as_ref().unwrap());
    }

    #[test]
    fn test_parse_mmcif_batch_fail_on_ligands() {
        use super::parse_mmcif_batch;
        let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
        let crn_path = manifest_dir.join("tests/data/1CRN.cif");
        let ubq_path = manifest_dir.join("tests/data/1UBQ.cif");

        let paths = vec![crn_path, ubq_path];
        let results = parse_mmcif_batch(&paths, true, MmcifNumbering::Auth);
        assert_eq!(results.len(), 2);

        // 1CRN has no ligands -> succeeds even with fail_on_ligands=true
        assert!(results[0].is_ok());

        // 1UBQ has ligands -> fails with fail_on_ligands=true
        let err = results[1]
            .as_ref()
            .expect_err("1UBQ should fail when fail_on_ligands=true");
        assert!(
            err.contains("contains ligand/HETATM atoms"),
            "Error message should mention ligands: {err}"
        );
    }
}
