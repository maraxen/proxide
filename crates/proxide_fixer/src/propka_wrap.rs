use std::collections::HashMap;
use std::process::Command;
use thiserror::Error;

/// Error type for PROPKA3 invocation and parsing.
#[derive(Error, Debug)]
pub enum PropkaError {
    #[error("propka3 not found on PATH")]
    NotInstalled,

    #[error("failed to spawn propka3: {0}")]
    Spawn(String),

    #[error("propka3 exited with non-zero status: {0}")]
    NonZeroExit(String),

    #[error("failed to parse propka output: {0}")]
    Parse(String),

    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),
}

/// One side-chain row of PROPKA's SUMMARY table.
#[derive(Debug, Clone, PartialEq)]
pub struct PkaRow {
    /// The group label as PROPKA prints it, e.g. `ASP`.
    pub group: String,
    pub pka: f32,
}

/// pKa rows keyed by `(chain, res_id)` as written in the PDB given to PROPKA.
/// Terminus rows (`N+`, `C-`) are not kept.
pub type PkaTable = HashMap<(String, i32), PkaRow>;

/// The program that runs PROPKA, and the arguments that come before the PDB path.
///
/// The default is `propka3` on `PATH`. Tests pass a stand-in script instead,
/// so no test changes `PATH`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PropkaCommand {
    pub program: std::ffi::OsString,
    pub args: Vec<std::ffi::OsString>,
}

impl Default for PropkaCommand {
    fn default() -> Self {
        Self {
            program: "propka3".into(),
            args: Vec::new(),
        }
    }
}

/// The PDB file name inside a run's directory. PROPKA writes `input.pka` beside it.
const INPUT_STEM: &str = "input";

/// Groups PROPKA prints for side chains. Terminus groups are not in this list.
pub const SIDE_CHAIN_GROUPS: [&str; 7] = ["ASP", "GLU", "HIS", "LYS", "ARG", "CYS", "TYR"];

/// Every group that can start a SUMMARY row: the side chains and the termini.
const ROW_GROUPS: [&str; 9] = ["ASP", "GLU", "HIS", "LYS", "ARG", "CYS", "TYR", "N+", "C-"];

static RUN_COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// A fresh directory for one PROPKA run. It is removed on drop, on success and
/// on failure, so nothing is left in the caller's working directory.
struct RunDir(std::path::PathBuf);

impl RunDir {
    fn create() -> std::io::Result<Self> {
        Self::create_in(&std::env::temp_dir())
    }

    /// A new run directory under `base`. The path is made absolute first, since
    /// PROPKA runs with this directory as its working directory.
    fn create_in(base: &std::path::Path) -> std::io::Result<Self> {
        let base = std::path::absolute(base)?;
        loop {
            let n = RUN_COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let path = base.join(format!("proxide_propka_{}_{n}", std::process::id()));
            match std::fs::create_dir(&path) {
                Ok(()) => return Ok(Self(path)),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(e),
            }
        }
    }
}

impl Drop for RunDir {
    fn drop(&mut self) {
        if let Err(e) = std::fs::remove_dir_all(&self.0) {
            log::warn!(
                "could not remove PROPKA run directory {}: {e}",
                self.0.display()
            );
        }
    }
}

/// Whether `command` can be found: on `PATH` for a bare program name, or as a file
/// for a path. Nothing is run, so "not installed" is known before PROPKA is started
/// or its input is written.
pub(crate) fn is_available(command: &PropkaCommand) -> bool {
    let program = std::path::Path::new(&command.program);
    if program.components().count() > 1 {
        return is_program_file(program, std::env::consts::EXE_SUFFIX);
    }
    std::env::var_os("PATH").is_some_and(|paths| {
        std::env::split_paths(&paths)
            .any(|dir| is_program_file(&dir.join(program), std::env::consts::EXE_SUFFIX))
    })
}

/// Whether `path`, or `path` with the platform's executable suffix, is a file.
/// Windows finds `propka3.exe` when asked to run `propka3`.
fn is_program_file(path: &std::path::Path, suffix: &str) -> bool {
    let mut with_suffix = path.as_os_str().to_owned();
    with_suffix.push(suffix);
    path.is_file() || std::path::Path::new(&with_suffix).is_file()
}

/// Run PROPKA on `pdb_text` at the given pH and return its side-chain pKa rows.
///
/// The PDB is written to a new directory and PROPKA runs with that directory as
/// its working directory. The directory is removed before this returns, on
/// success and on failure. The pH is not passed on: PROPKA's pKa values do not
/// depend on it, and the caller thresholds them.
///
/// Returns Err on any failure (spawn, non-zero exit, missing output, parse).
pub fn run_propka(
    command: &PropkaCommand,
    pdb_text: &str,
    _ph: f32,
) -> Result<PkaTable, PropkaError> {
    let run = RunDir::create()?;
    let input = run.0.join(format!("{INPUT_STEM}.pdb"));
    std::fs::write(&input, pdb_text)?;

    let output = Command::new(&command.program)
        .args(&command.args)
        .arg(&input)
        .current_dir(&run.0)
        .output()
        .map_err(|e| {
            if e.kind() == std::io::ErrorKind::NotFound {
                PropkaError::NotInstalled
            } else {
                PropkaError::Spawn(e.to_string())
            }
        })?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(PropkaError::NonZeroExit(stderr.to_string()));
    }

    let pka_path = run.0.join(format!("{INPUT_STEM}.pka"));
    let content = std::fs::read_to_string(&pka_path)
        .map_err(|e| PropkaError::Parse(format!("PROPKA wrote no {INPUT_STEM}.pka: {e}")))?;
    parse_pka_summary(&content)
}

/// Parse the SUMMARY section of a .pka file. The table ends at the first line
/// that is not a row, a rule or a blank line.
///
/// Each row is a group label, the residue number, the chain and the pKa:
/// `   ASP  43 A     3.66       3.80`. The label is the first three characters
/// of the trimmed line, so a number of four digits (`ASP1000 A`) still parses.
/// Rows for other groups (`N+`, `C-`) are skipped. A side-chain row whose pKa
/// is not a finite number is an error.
fn parse_pka_summary(content: &str) -> Result<PkaTable, PropkaError> {
    let mut table = PkaTable::new();

    let summary_start = content
        .find("SUMMARY OF THIS PREDICTION")
        .ok_or_else(|| PropkaError::Parse("No SUMMARY section found".to_string()))?;
    let after_header = &content[summary_start..];
    let mut lines = after_header.lines();
    lines.next(); // the "SUMMARY OF THIS PREDICTION" line itself

    for line in lines {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with("---") || trimmed.contains("Group") {
            continue;
        }
        let label: String = trimmed.chars().take(3).collect();
        let label = label.trim().to_string();
        if !ROW_GROUPS.contains(&label.as_str()) {
            break; // the first line that is not a table row ends the table
        }
        if !SIDE_CHAIN_GROUPS.contains(&label.as_str()) {
            continue; // a terminus row
        }
        let fields: Vec<String> = trimmed
            .chars()
            .skip(3)
            .collect::<String>()
            .split_whitespace()
            .map(str::to_string)
            .collect();
        let (Some(res), Some(chain), Some(pka)) = (fields.first(), fields.get(1), fields.get(2))
        else {
            return Err(PropkaError::Parse(format!("malformed SUMMARY row: {line}")));
        };
        let res_id: i32 = res
            .parse()
            .map_err(|_| PropkaError::Parse(format!("bad residue number in: {line}")))?;
        let pka: f32 = pka
            .parse()
            .ok()
            .filter(|v: &f32| v.is_finite())
            .ok_or_else(|| PropkaError::Parse(format!("bad pKa in: {line}")))?;
        let key = (chain.clone(), res_id);
        if table.contains_key(&key) {
            return Err(PropkaError::Parse(format!(
                "two SUMMARY rows for {chain} {res_id}"
            )));
        }
        table.insert(key, PkaRow { group: label, pka });
    }

    Ok(table)
}

#[cfg(test)]
pub(crate) mod test_support {
    use super::PropkaCommand;
    use std::path::{Path, PathBuf};

    fn data_dir() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/propka_sp236")
    }

    /// A stand-in for propka3 that replays the capture `name` (a file in
    /// `tests/data/propka_sp236`) and records its working directory in `marker`.
    pub(crate) fn replay(name: &str, marker: &Path) -> PropkaCommand {
        script_command("stand_in.sh", name, marker)
    }

    /// Like [`replay`], but exits non-zero after it has written its output.
    pub(crate) fn replay_then_fail(name: &str, marker: &Path) -> PropkaCommand {
        script_command("stand_in_fail.sh", name, marker)
    }

    fn script_command(script: &str, name: &str, marker: &Path) -> PropkaCommand {
        PropkaCommand {
            program: "sh".into(),
            args: vec![
                data_dir().join(script).into(),
                data_dir().join(name).into(),
                marker.into(),
            ],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::test_support;
    use super::*;

    #[test]
    fn test_parse_pka_summary_basic() {
        let pka_content = r#"
SUMMARY OF THIS PREDICTION
 Group                      pKa  model-pKa   ligand atom-type
--------------------------------------------------------------------
 ASP    12 A                3.80       3.80      0.00    OD1
 GLU    45 A                4.50       4.50      0.00    OE1
 HIS    67 B                5.20       5.20      0.00    ND1

Prediction done.
"#;

        let table = parse_pka_summary(pka_content).expect("parse failed");
        assert_eq!(table.len(), 3);
        assert_eq!(table.get(&("A".to_string(), 12)).map(|r| r.pka), Some(3.80));
        assert_eq!(table.get(&("A".to_string(), 45)).map(|r| r.pka), Some(4.50));
        assert_eq!(table.get(&("B".to_string(), 67)).map(|r| r.pka), Some(5.20));
    }

    #[test]
    fn test_parse_pka_summary_empty() {
        let pka_content = "SUMMARY OF THIS PREDICTION\n";
        let table = parse_pka_summary(pka_content).expect("parse failed");
        assert_eq!(table.len(), 0);
    }

    #[test]
    fn test_run_propka_not_installed() {
        // A program name that does not exist is "not installed", whether or not
        // propka3 is on PATH.
        let command = PropkaCommand {
            program: "proxide-no-such-propka".into(),
            args: Vec::new(),
        };
        let result = run_propka(&command, "", 7.4);
        assert!(
            matches!(result, Err(PropkaError::NotInstalled)),
            "ENOENT must map to NotInstalled (propka3 absent in CI), got {:?}",
            result
        );
    }
    /// Working-directory listing, to compare a directory before and after a run.
    fn listing(dir: &std::path::Path) -> Vec<String> {
        let mut names: Vec<String> = std::fs::read_dir(dir)
            .expect("readable directory")
            .map(|e| e.expect("entry").file_name().to_string_lossy().into_owned())
            .collect();
        names.sort();
        names
    }

    fn marker_path(tag: &str) -> std::path::PathBuf {
        std::env::temp_dir().join(format!("sp236_{tag}_{}.marker", std::process::id()))
    }

    #[test]
    fn sp236_propka_terminus_rows_are_skipped() {
        // The N+ row of residue 1 (pKa 7.77) must not become a pKa for the side
        // chain of residue 1. The parser keeps side-chain groups only.
        let text = std::fs::read_to_string(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/data/propka_sp236/1crn_res1_GLU.pka"
        ))
        .expect("fixture");
        let table = parse_pka_summary(&text).expect("parse");
        assert!(
            !table.contains_key(&("A".to_string(), 1)),
            "N+ 1 A must not be keyed as a side chain"
        );
        assert!(table.contains_key(&("A".to_string(), 43)), "ASP 43 is kept");
    }

    #[test]
    fn sp236_propka_no_files_left_on_success() {
        let cwd = std::env::current_dir().expect("cwd");
        let before = listing(&cwd);
        let marker = marker_path("success");
        let command = test_support::replay("1crn_res1_GLU.pka", &marker);
        run_propka(&command, "", 7.4).expect("replayed capture parses");
        let run_dir = std::path::PathBuf::from(
            std::fs::read_to_string(&marker)
                .expect("stand-in ran")
                .trim(),
        );
        assert!(
            !run_dir.exists(),
            "run directory {} was not removed",
            run_dir.display()
        );
        assert_eq!(
            listing(&cwd),
            before,
            "the caller's working directory changed"
        );
    }

    #[test]
    fn sp236_propka_no_files_left_on_failure() {
        let cwd = std::env::current_dir().expect("cwd");
        let before = listing(&cwd);
        let marker = marker_path("failure");
        let command = test_support::replay_then_fail("1crn_res1_GLU.pka", &marker);
        let result = run_propka(&command, "", 7.4);
        assert!(
            matches!(result, Err(PropkaError::NonZeroExit(_))),
            "got {result:?}"
        );
        let run_dir = std::path::PathBuf::from(
            std::fs::read_to_string(&marker)
                .expect("stand-in ran")
                .trim(),
        );
        assert!(
            !run_dir.exists(),
            "run directory {} was not removed",
            run_dir.display()
        );
        assert_eq!(
            listing(&cwd),
            before,
            "the caller's working directory changed"
        );
    }
}

#[cfg(test)]
mod review_tests {
    #[test]
    fn review_program_is_found_with_the_executable_suffix() {
        let run = super::RunDir::create().expect("run dir");
        std::fs::write(run.0.join("propka3.exe"), "").expect("write");
        let program = run.0.join("propka3");
        assert!(super::is_program_file(&program, ".exe"));
        assert!(!super::is_program_file(&program, ""));
    }

    #[test]
    fn review_m8_run_directory_is_absolute_for_a_relative_base() {
        // TMPDIR may be relative. PROPKA runs with the run directory as its
        // working directory, so the path it is given must not depend on that.
        let run = super::RunDir::create_in(std::path::Path::new(".")).expect("run dir");
        assert!(run.0.is_absolute(), "{}", run.0.display());
    }
}
