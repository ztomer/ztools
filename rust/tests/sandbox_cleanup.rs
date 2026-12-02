//! The CLI sandbox removes itself (ZT.CLITMPLEAK).
//!
//! `support::fresh` used to hand back a bare `PathBuf` under `$TMPDIR`, named
//! `ztools-cli-<pid>-<name>`, and almost no caller removed it: one full gate run
//! left 44 of them, which the gate's temp-leak step then named and deleted. Two
//! of the callers removed theirs by hand, and only on the passing path, so a red
//! test leaked too.
//!
//! Now the sandbox is a guard that removes its tree when dropped, which is every
//! exit path a test has: falling off the end, an early return, and a failed
//! assertion unwinding through it. These tests pin both halves; delete the
//! guard's removal and both go red naming the directory left behind.

// Refuse a stale build of this file (ZT.MTIMECLASS).
ztools::built_from_disk!();

mod support;

use std::panic;
use std::path::PathBuf;
use std::sync::Mutex;
use ztools::assert_empty;
// Re-exported, as the other suites do, so the helpers this one does not call are
// not dead code in this test binary.
pub use support::*;

/// Every `ztools-cli-*` entry this process has in the temp dir.
fn leftovers() -> Vec<PathBuf> {
    let prefix = format!("ztools-cli-{}-", std::process::id());
    let mut found: Vec<PathBuf> = std::fs::read_dir(std::env::temp_dir())
        .unwrap()
        .filter_map(Result::ok)
        .filter(|e| e.file_name().to_string_lossy().starts_with(&prefix))
        .map(|e| e.path())
        .collect();
    found.sort();
    found
}

/// A sandbox that goes out of scope normally takes its tree with it, files
/// and all.
#[test]
fn a_sandbox_is_removed_when_the_test_ends() {
    let path = {
        let home = fresh("cleanup-normal");
        std::fs::write(home.join("ztools.toml"), "x = 1\n").unwrap();
        std::fs::create_dir_all(home.join("conf/nested")).unwrap();
        home.to_path_buf()
    };
    assert!(
        !path.exists(),
        "{} outlived its test: the sandbox guard did not remove it",
        path.display()
    );
}

/// A failing test unwinds through its sandbox, and the failure path cleans up
/// too: a red suite must not be the one that fills `$TMPDIR`.
#[test]
fn a_sandbox_is_removed_when_the_test_panics() {
    let seen = Mutex::new(None);
    let outcome = panic::catch_unwind(panic::AssertUnwindSafe(|| {
        let home = fresh("cleanup-panic");
        std::fs::write(home.join("ztools.toml"), "x = 1\n").unwrap();
        *take_lock(&seen) = Some(home.to_path_buf());
        panic!("a failing assertion inside a sandboxed test");
    }));
    assert!(outcome.is_err(), "the closure was meant to panic");
    let path = take_lock(&seen).take().expect("the sandbox was created");
    assert!(
        !path.exists(),
        "{} outlived a panicking test: the sandbox guard did not remove it",
        path.display()
    );
}

/// Zero leftovers, counted on disk: several sandboxes made and dropped leave no
/// `ztools-cli-<pid>-*` entry of theirs in the temp dir. Tests in one binary run
/// in parallel and in no set order, so the count is of this test's own names.
#[test]
fn no_sandbox_entry_is_left_behind() {
    for name in ["cleanup-sweep-a", "cleanup-sweep-b", "cleanup-sweep-c"] {
        let home = fresh(name);
        std::fs::write(home.join("f"), "x").unwrap();
    }
    let ours: Vec<PathBuf> = leftovers()
        .into_iter()
        .filter(|p| p.to_string_lossy().contains("cleanup-sweep-"))
        .collect();
    assert_empty!(ours, "sandboxes outlived the tests that made them");
}
