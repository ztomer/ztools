//! Load-modify-write state files (HS.ZTOOLS).
//!
//! A store read leniently (unparseable reads as empty) and then written whole
//! has a hidden third state: torn. Read as empty, the next write puts one
//! run's data over everything the file held. [`set_aside_torn`] is the one
//! move out of that state: before such a write, a file that exists and does
//! not parse is renamed beside itself as `<name>.torn`, for a human to mend.

use serde::de::DeserializeOwned;
use std::path::{Path, PathBuf};

/// Rename `path` to `<path>.torn` when it exists and does not parse as `T`,
/// saying so on stderr; the new path, or `None` when there was nothing to
/// set aside.
///
/// # Errors
/// When a torn file cannot be renamed: the caller must not write over it.
pub fn set_aside_torn<T: DeserializeOwned>(path: &Path) -> std::io::Result<Option<PathBuf>> {
    let Ok(text) = std::fs::read_to_string(path) else {
        return Ok(None);
    };
    if serde_json::from_str::<T>(&text).is_ok() {
        return Ok(None);
    }
    let mut name = path.as_os_str().to_owned();
    name.push(".torn");
    let torn = PathBuf::from(name);
    std::fs::rename(path, &torn)?;
    eprintln!(
        "\u{26a0} {} did not parse; kept as {}",
        path.display(),
        torn.display()
    );
    Ok(Some(torn))
}

#[cfg(test)]
mod tests {
    use super::set_aside_torn;
    use std::collections::BTreeMap;

    type Store = BTreeMap<String, u32>;

    #[test]
    fn only_a_file_that_exists_and_does_not_parse_is_set_aside() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("s.json");
        assert_eq!(set_aside_torn::<Store>(&path).unwrap(), None, "absent");
        std::fs::write(&path, r#"{"a": 1}"#).unwrap();
        assert_eq!(set_aside_torn::<Store>(&path).unwrap(), None, "whole");
        std::fs::write(&path, r#"{"a": "#).unwrap();
        let torn = set_aside_torn::<Store>(&path).unwrap().unwrap();
        assert_eq!(torn, tmp.path().join("s.json.torn"));
        assert!(!path.exists());
    }

    #[test]
    fn a_torn_file_that_cannot_be_moved_is_an_error() {
        use std::os::unix::fs::PermissionsExt;
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path().join("ro");
        std::fs::create_dir(&dir).unwrap();
        let path = dir.join("s.json");
        std::fs::write(&path, "{").unwrap();
        std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o555)).unwrap();
        let got = set_aside_torn::<Store>(&path);
        std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o755)).unwrap();
        assert!(got.is_err(), "{got:?}");
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "{");
    }
}
