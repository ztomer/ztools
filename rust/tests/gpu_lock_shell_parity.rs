//! One lock, two implementations: the house `lib/gpu_lock/gpu_lock.sh` (bash, sourced
//! by `osaurus_one.sh` since U2 retired this repo's private copy) and `eval::gpu_lock`
//! (Rust, held by `model-eval`).
//!
//! If they disagree about the path or the owner-file format, each reads the
//! other's record as an impostor and silently grants a lock the peer is
//! holding — while both print reassuring "acquired" messages. These were the
//! `TestCrossLanguageParity` cases of the retired Python suite, re-expressed
//! against the implementation that replaced the Python half.
//!
//! Skips loudly when `gates_of_heck` (the shell lib the script sources) is not
//! checked out; never silently.

// Refuse a stale build of this file (ZT.MTIMECLASS).
ztools::built_from_disk!();

use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use ztools::eval::gpu_lock::{
    CLAIM_GRACE_ENV, DEFAULT_LOCK_DIR, DIR_ENV, GpuLockGuard, LockState, classify, foreign_holder,
    is_owner_alive, is_owner_alive_by, read_owner, start_time,
};
use ztools::test_env::TestEnv;

fn repo() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .to_path_buf()
}

fn goh_dir() -> Option<PathBuf> {
    let dir = std::env::var("GOH_DIR").map_or_else(
        |_| dirs::home_dir().unwrap().join("Projects/gates_of_heck"),
        PathBuf::from,
    );
    dir.join("tui/lib.sh").is_file().then_some(dir)
}

fn script(goh: &Path, body: &str) -> String {
    format!(
        // The HOUSE lock (U2), not the retired tools/gpu_lock.sh. Parity measured
        // against a private copy is parity with a copy nobody else holds.
        "source \"{}/tui/lib.sh\"\nsource \"{}/lib/gpu_lock/gpu_lock.sh\"\n{body}\n",
        goh.display(),
        goh.display()
    )
}

/// Run a shell snippet with the lock libs sourced, bounded so a wedged lock
/// cannot hang the suite.
fn sh(goh: &Path, body: &str, lock_dir: &Path) -> String {
    let out = Command::new("bash")
        .arg("-c")
        .arg(script(goh, body))
        .env(DIR_ENV, lock_dir)
        .env("NO_COLOR", "1")
        .env_remove("ZTOOLS_GPU_LOCK_OWNER")
        .current_dir(repo())
        .output()
        .expect("bash runs");
    String::from_utf8_lossy(&out.stdout).into_owned()
}

#[test]
fn both_halves_default_to_the_same_path() {
    let Some(goh) = goh_dir() else {
        eprintln!("SKIP: gates_of_heck not checked out; shell lock lib unavailable");
        return;
    };
    let td = tempfile::tempdir().unwrap();
    // Empty override: the shell falls back to its default, which must be Rust's.
    let out = Command::new("bash")
        .arg("-c")
        .arg(script(&goh, "printf \"%s\" \"$GPU_LOCK_DIR\""))
        .env(DIR_ENV, "")
        .env("NO_COLOR", "1")
        .current_dir(td.path())
        .output()
        .unwrap();
    assert_eq!(String::from_utf8_lossy(&out.stdout), DEFAULT_LOCK_DIR);
}

#[test]
#[serial_test::serial]
fn the_shell_half_can_read_a_rust_owner_file() {
    // The direction that matters most: an eval (Rust) holds the GPU and
    // osaurus_one.sh (bash) must see it.
    let Some(goh) = goh_dir() else {
        eprintln!("SKIP: gates_of_heck not checked out; shell lock lib unavailable");
        return;
    };
    // The sandbox already redirects `DIR_ENV` at a path that does NOT exist --
    // an existing lock directory IS a held lock, so `Point::Absent` is what
    // makes this a free one. That is the whole reason the lock path needs no
    // temp dir of its own and no `set_var`: the redirect and the "not there
    // yet" are the same fact.
    let (_env, lock) = TestEnv::new().at(DIR_ENV);
    let guard = GpuLockGuard::acquire(
        "eval from rust",
        Duration::from_secs(5),
        Duration::from_secs(600),
    )
    .expect("fresh lock acquires");
    let out = sh(&goh, "gpu_lock_holder", &lock);
    drop(guard);
    assert!(out.contains("eval from rust"), "shell saw: {out:?}");
}

#[test]
#[serial_test::serial]
fn rust_can_read_a_shell_owner_file() {
    let Some(goh) = goh_dir() else {
        eprintln!("SKIP: gates_of_heck not checked out; shell lock lib unavailable");
        return;
    };
    // Same sandbox redirect as the test above, and the bash child is handed the
    // identical path so the two halves are arguing about one directory.
    let (_env, lock) = TestEnv::new().at(DIR_ENV);
    // A live holder written by bash: keep the bash process alive while Rust
    // reads it, or the liveness check would correctly call it dead.
    let mut child = Command::new("bash")
        .arg("-c")
        .arg(script(
            &goh,
            "gpu_lock_acquire \"osaurus_one.sh --restart\" >/dev/null; read -r _",
        ))
        .env(DIR_ENV, &lock)
        .env("NO_COLOR", "1")
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .current_dir(repo())
        .spawn()
        .unwrap();
    let deadline = Instant::now() + Duration::from_secs(10);
    while !lock.join("owner").exists() && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(50));
    }
    let owner = read_owner(&lock);
    let alive = is_owner_alive(&lock);
    let foreign = foreign_holder();
    // Release the bash holder before asserting, so a failure cannot leak it.
    child.stdin.take().unwrap().write_all(b"\n").unwrap();
    let _ = child.wait();

    let (pid, _start, label) = owner.expect("owner file written by bash is readable");
    assert_eq!(pid, child.id().to_string());
    // The shell records "label (pid N)" as the label line; Rust reports it as is.
    let expected = format!("osaurus_one.sh --restart (pid {})", child.id());
    assert_eq!(label.trim(), expected);
    assert!(alive, "a live bash holder must read as alive");
    assert_eq!(foreign.as_deref(), Some(expected.as_str()));
}

/// THE house classifier's word for the lock at `dir` (`python3 gpu_lock.py state`, which the
/// shell half asks too): free, held, stale or claiming.
fn house_state(goh: &Path, dir: &Path) -> String {
    let mut cmd = Command::new("python3");
    cmd.arg(goh.join("lib/gpu_lock/gpu_lock.py"))
        .arg("state")
        .env(DIR_ENV, dir);
    match std::env::var_os(CLAIM_GRACE_ENV) {
        Some(grace) => cmd.env(CLAIM_GRACE_ENV, grace),
        None => cmd.env_remove(CLAIM_GRACE_ENV),
    };
    let out = cmd.output().expect("python3 runs");
    assert!(out.status.success(), "house classifier failed: {out:?}");
    String::from_utf8_lossy(&out.stdout).trim().to_owned()
}

/// The house classifier's default claim grace, read from its own source.
fn house_grace(goh: &Path) -> Duration {
    let out = Command::new("python3")
        .args([
            "-c",
            "import sys, runpy; print(runpy.run_path(sys.argv[1])['CLAIM_GRACE'])",
        ])
        .arg(goh.join("lib/gpu_lock/gpu_lock.py"))
        .output()
        .expect("python3 runs");
    let secs: f64 = String::from_utf8_lossy(&out.stdout)
        .trim()
        .parse()
        .expect("a number");
    Duration::from_secs_f64(secs)
}

/// Rust's state under the house's name for it. `None` idle limit: the house classifier
/// knows nothing of wedging (that is acquire's separate expiry check), so neither side
/// is asked about it here.
fn rust_state(dir: &Path) -> &'static str {
    match classify(dir, None) {
        LockState::Free => "free",
        LockState::Claiming => "claiming",
        LockState::Held { .. } | LockState::Wedged => "held",
        LockState::Dead => "stale",
    }
}

/// How a case lays its lock down.
type Plant = Box<dyn Fn(&Path)>;

fn claim_aged(dir: &Path, by: Duration) {
    std::fs::create_dir_all(dir).unwrap();
    let then = std::time::SystemTime::now()
        .checked_sub(by)
        .expect("a past time");
    std::fs::File::open(dir)
        .unwrap()
        .set_modified(then)
        .unwrap();
}

fn plant(dir: &Path, pid: u32, start: &str) {
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(dir.join("owner"), format!("{pid}\n{start}\nplanted\n")).unwrap();
}

/// ZTOOLS.GPULOCKCLASSIFY: the six states the house lock tests (goh
/// `test_both_halves_classify_every_state_the_same`), each planted once and read by both
/// classifiers, plus the claim grace's two edges. A Rust client that calls a claim stale
/// while the house still waits on it would break the mkdir winner's lock: two runs on the GPU.
#[test]
#[serial_test::serial]
fn rust_classifies_every_lock_state_as_the_house_does() {
    let Some(goh) = goh_dir() else {
        eprintln!("SKIP: gates_of_heck not checked out; house classifier unavailable");
        return;
    };
    let _env = TestEnv::new();
    let grace = house_grace(&goh);
    let second = Duration::from_secs(1);
    let inside = grace
        .checked_sub(second)
        .expect("the grace exceeds a second");
    // This test's own process is the live holder, as in the house test: nothing to reap.
    let live = std::process::id();
    let td = tempfile::tempdir().unwrap();
    let cases: Vec<(&str, &str, Plant)> = vec![
        ("free", "free", Box::new(|_| {})),
        (
            "held",
            "held",
            Box::new(move |d| plant(d, live, &start_time(live))),
        ),
        (
            "dead owner",
            "stale",
            Box::new(|d| plant(d, 2_000_000_000, "Thu Jan 1 00:00:00 1970")),
        ),
        (
            "recycled pid",
            "stale",
            Box::new(move |d| plant(d, live, "Thu Jan 1 00:00:00 1970")),
        ),
        (
            // ZTOOLS.GPULOCKOWNERPARITY: the house pads a record short of three lines
            // with blanks, so a pid alone names its owner (no start time to check).
            "short owner file",
            "held",
            Box::new(move |d| {
                std::fs::create_dir_all(d).unwrap();
                std::fs::write(d.join("owner"), format!("{live}\n")).unwrap();
            }),
        ),
        (
            "young claim",
            "claiming",
            Box::new(|d| claim_aged(d, Duration::ZERO)),
        ),
        (
            "old claim",
            "stale",
            Box::new(move |d| claim_aged(d, grace * 2)),
        ),
        (
            "claim inside the grace",
            "claiming",
            Box::new(move |d| claim_aged(d, inside)),
        ),
        (
            "claim past the grace",
            "stale",
            Box::new(move |d| claim_aged(d, grace + second)),
        ),
    ];
    let mut seen = Vec::new();
    for (i, (name, want, setup)) in cases.iter().enumerate() {
        let dir = td.path().join(format!("{i}.lock"));
        setup(&dir);
        seen.push((*name, *want, house_state(&goh, &dir), rust_state(&dir)));
    }
    for (name, want, house, rust) in &seen {
        assert_eq!(
            house, want,
            "{name}: the house classifier moved; re-read it"
        );
        assert_eq!(
            rust, want,
            "{name}: ztools says {rust}, the house says {house}"
        );
    }
}

/// Both house halves take the grace from `GPU_LOCK_CLAIM_GRACE`; a Rust client that kept its
/// default under that override would wait on a claim the house reclaims, or break one it waits on.
#[test]
#[serial_test::serial]
fn rust_reads_the_claim_grace_override_as_the_house_does() {
    let Some(goh) = goh_dir() else {
        eprintln!("SKIP: gates_of_heck not checked out; house classifier unavailable");
        return;
    };
    let td = tempfile::tempdir().unwrap();
    let dir = td.path().join("gpu.lock");
    claim_aged(&dir, Duration::from_secs(5));
    let env = TestEnv::new().with(CLAIM_GRACE_ENV, std::ffi::OsStr::new("3"));
    assert_eq!(
        house_state(&goh, &dir),
        "stale",
        "the house ignored its override"
    );
    assert_eq!(
        rust_state(&dir),
        "stale",
        "ztools ignored GPU_LOCK_CLAIM_GRACE"
    );
    // One guard: a second TestEnv while this one lives deadlocks on its lock.
    env.set_managed(CLAIM_GRACE_ENV, std::ffi::OsStr::new("30"));
    assert_eq!(house_state(&goh, &dir), "claiming");
    assert_eq!(
        rust_state(&dir),
        "claiming",
        "ztools ignored GPU_LOCK_CLAIM_GRACE"
    );
}

/// The house's liveness verdict on the owner at `dir` when `ps` reports `live_start` for
/// every pid: its own `_owner_alive`, with only its `start_time` replaced.
fn house_alive_given(goh: &Path, dir: &Path, live_start: &str) -> bool {
    let out = Command::new("python3")
        .args([
            "-c",
            "import importlib.util, sys\n\
             spec = importlib.util.spec_from_file_location('house_gpu_lock', sys.argv[1])\n\
             mod = importlib.util.module_from_spec(spec)\n\
             spec.loader.exec_module(mod)\n\
             mod.start_time = lambda pid: sys.argv[2]\n\
             print(mod._owner_alive())",
        ])
        .arg(goh.join("lib/gpu_lock/gpu_lock.py"))
        .arg(live_start)
        .env(DIR_ENV, dir)
        .output()
        .expect("python3 runs");
    assert!(out.status.success(), "house liveness failed: {out:?}");
    match String::from_utf8_lossy(&out.stdout).trim() {
        "True" => true,
        "False" => false,
        other => panic!("house liveness printed {other:?}"),
    }
}

/// ZTOOLS.GPULOCKOWNERPARITY: a live pid whose `ps` gives no start time is UNKNOWN, and
/// the house keeps an unknown held (GOH.ONEREAPER: an unknown never reclaims); a Rust
/// client calling it dead would break a lock the house still honours. The rest of the
/// table pins the recycled-pid rule.
#[test]
#[serial_test::serial]
fn rust_reads_an_owner_without_a_start_time_as_the_house_does() {
    let Some(goh) = goh_dir() else {
        eprintln!("SKIP: gates_of_heck not checked out; house liveness unavailable");
        return;
    };
    // This process is the live owner: kill(pid, 0) succeeds on both sides.
    let live = std::process::id();
    let real = start_time(live);
    let td = tempfile::tempdir().unwrap();
    let dir = td.path().join("gpu.lock");
    std::fs::create_dir_all(&dir).unwrap();
    // (recorded start, what ps reports now, the house's verdict)
    let cases = [
        ("no start time from ps", real.as_str(), "", true),
        ("matching start time", real.as_str(), real.as_str(), true),
        (
            "recycled pid",
            "Thu Jan 1 00:00:00 1970",
            real.as_str(),
            false,
        ),
        ("nothing recorded", "", "", true),
        ("blank recorded", "   ", real.as_str(), true),
    ];
    for (name, recorded, now, want) in cases {
        plant(&dir, live, recorded);
        let house = house_alive_given(&goh, &dir, now);
        assert_eq!(house, want, "{name}: the house liveness moved; re-read it");
        let now = now.to_owned();
        let rust = is_owner_alive_by(&dir, move |_| now);
        assert_eq!(
            rust, house,
            "{name}: ztools says {rust}, the house says {house}"
        );
    }
}
