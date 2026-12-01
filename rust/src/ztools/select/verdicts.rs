//! The night's verdict stores, `state/unloadable.json` and
//! `state/rejected.json`: repo to its record, one JSON object each, with one
//! reader and one writer (HS.ZTOOLS).
//!
//! A store has three states, not two: absent (no verdicts yet), readable, and
//! unreadable. Unreadable used to read as absent, so a torn file lifted every
//! bar it held and the next record wrote over it with one entry. Now it is an
//! error: the readers bar every candidate and say why, and the writer refuses.

use serde::Serialize;
use serde::de::DeserializeOwned;
use std::collections::BTreeMap;
use std::path::Path;

/// The records at `path`; absent is none.
///
/// # Errors
/// When the file exists and cannot be read or is not a store, naming it.
pub fn load<T: DeserializeOwned>(path: &Path) -> Result<BTreeMap<String, T>, String> {
    match std::fs::read_to_string(path) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(BTreeMap::new()),
        Err(e) => Err(format!("{}: {e}", path.display())),
        Ok(t) => serde_json::from_str(&t).map_err(|e| format!("{}: {e}", path.display())),
    }
}

/// Add `repo`'s record to the store `name` in `dir`, written whole.
///
/// # Errors
/// When the store is unreadable (it is not overwritten) or cannot be written.
pub fn record<T: Serialize + DeserializeOwned>(
    dir: &Path,
    name: &str,
    repo: &str,
    rec: T,
) -> std::io::Result<()> {
    let path = dir.join(name);
    let mut all: BTreeMap<String, T> =
        load(&path).map_err(|why| std::io::Error::other(format!("{why}; not overwritten")))?;
    all.insert(repo.to_string(), rec);
    std::fs::create_dir_all(dir)?;
    let text = serde_json::to_string_pretty(&all).map_err(std::io::Error::other)?;
    let tmp = path.with_extension("json.tmp");
    std::fs::write(&tmp, text + "\n")?;
    std::fs::rename(tmp, path)
}

/// The bar an unreadable store puts on every candidate.
#[must_use]
pub fn unreadable(why: &str) -> String {
    format!("a verdict store is unreadable ({why}), so no candidate is loaded until it is mended")
}
