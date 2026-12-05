//! The kernel reads that used to be programs found on `PATH` (ZT.SPAWNPSSTART).
//!
//! `gpu_lock::start_time` ran `ps -o lstart= -p PID` and two readers ran `sysctl -n` by
//! name: 298 process starts a coverage run, each after ~17 failed `posix_spawnp` probes
//! (`/bin` is the 18th `PATH` entry here), ~5,100 processes of 12,311 (EST.SPAWNMEASURE).
//! They are read in process now, and these tests hold both halves of that:
//!
//! - nothing is spawned: a child of this binary with a `PATH` holding no program at all
//!   still reads every value;
//! - the start time is still the HOUSE's: `ps` formats `lstart` as `strftime("%c")` under
//!   the caller's `TZ` and locale, and the house halves (`gpu_lock.py`, `gpu_lock.sh`)
//!   still run `ps`. A start time that differs from theirs in any zone or language reads
//!   as a recycled pid, and the lock is broken under its holder. Each row runs the house
//!   reader and the Rust one under the same `TZ` and locale.
//!
//! Skips the house rows loudly when `gates_of_heck` is not checked out; never silently.

// Refuse a stale build of this file (ZT.MTIMECLASS).
ztools::built_from_disk!();

use std::path::{Path, PathBuf};
use std::process::Command;

use ztools::eval::gpu_lock::start_time;
use ztools::eval::signals::parse_swap_used_gb;
use ztools::ztools::kernel::{load_averages, swap_usage};

/// Set in the child: the pid whose start time it prints.
const CHILD_ENV: &str = "ZTOOLS_KERNEL_CHILD_PID";

fn goh_dir() -> Option<PathBuf> {
    let dir = std::env::var("GOH_DIR").map_or_else(
        |_| dirs::home_dir().unwrap().join("Projects/gates_of_heck"),
        PathBuf::from,
    );
    dir.join("lib/gpu_lock/gpu_lock.py")
        .is_file()
        .then_some(dir)
}

/// The child half: a no-op in a normal run, the reader under test when re-executed.
#[test]
fn child_prints_the_kernel_reads() {
    let Ok(pid) = std::env::var(CHILD_ENV) else {
        return;
    };
    let pid: u32 = pid.parse().expect("a pid");
    println!("START={}", start_time(pid));
    println!("SWAP={}", swap_usage().unwrap_or_default());
    println!("LOAD={}", load_averages().unwrap_or_default());
}

/// What the child read for `pid` under `env`, with a `PATH` that finds nothing.
fn child_reads(pid: u32, env: &[(&str, Option<&str>)]) -> (String, String, String) {
    let empty = tempfile::tempdir().unwrap();
    let mut cmd = Command::new(std::env::current_exe().unwrap());
    cmd.args([
        "child_prints_the_kernel_reads",
        "--exact",
        "--nocapture",
        "--test-threads=1",
    ])
    .env("PATH", empty.path())
    .env(CHILD_ENV, pid.to_string());
    for (name, value) in env {
        match value {
            Some(v) => cmd.env(name, v),
            None => cmd.env_remove(name),
        };
    }
    let out = cmd.output().expect("the test binary re-runs");
    assert!(out.status.success(), "child failed: {out:?}");
    let text = String::from_utf8_lossy(&out.stdout).into_owned();
    let field = |key: &str| {
        text.lines()
            // libtest prints `test NAME ... ` ahead of the first line it captures.
            .find_map(|l| l.split_once(key).map(|(_, value)| value))
            .unwrap_or_else(|| panic!("child printed no {key}: {text}"))
            .to_owned()
    };
    (field("START="), field("SWAP="), field("LOAD="))
}

/// The house's `start_time(pid)` (its `ps -o lstart=`) under `env`.
fn house_start_time(goh: &Path, pid: u32, env: &[(&str, Option<&str>)]) -> String {
    let mut cmd = Command::new("python3");
    cmd.args([
        "-c",
        "import importlib.util, sys\n\
         spec = importlib.util.spec_from_file_location('house_gpu_lock', sys.argv[1])\n\
         mod = importlib.util.module_from_spec(spec)\n\
         spec.loader.exec_module(mod)\n\
         print(mod.start_time(int(sys.argv[2])))",
    ])
    .arg(goh.join("lib/gpu_lock/gpu_lock.py"))
    .arg(pid.to_string());
    for (name, value) in env {
        match value {
            Some(v) => cmd.env(name, v),
            None => cmd.env_remove(name),
        };
    }
    let out = cmd.output().expect("python3 runs");
    assert!(out.status.success(), "house start_time failed: {out:?}");
    String::from_utf8_lossy(&out.stdout).trim().to_owned()
}

#[test]
fn every_read_answers_with_no_program_on_path() {
    let (start, swap, load) = child_reads(std::process::id(), &[]);
    assert!(!start.is_empty(), "no start time without ps on PATH");
    assert_eq!(start, start_time(std::process::id()));
    let used = parse_swap_used_gb(&swap);
    assert!(used.is_some(), "swap usage unread without sysctl: {swap:?}");
    let fields: Vec<f64> = load
        .trim_start_matches('{')
        .trim_end_matches('}')
        .split_whitespace()
        .map(|f| f.parse().expect("a load average"))
        .collect();
    assert_eq!(
        fields.len(),
        3,
        "load averages as sysctl says them: {load:?}"
    );
}

#[test]
fn swap_usage_reads_as_sysctl_prints_it() {
    let text = swap_usage().expect("vm.swapusage");
    // total = used + free, in MiB to two places: catches a field read from the wrong
    // offset, which still parses.
    let mib: Vec<f64> = text
        .split_whitespace()
        .filter_map(|t| t.strip_suffix('M')?.parse().ok())
        .collect();
    assert_eq!(mib.len(), 3, "{text:?}");
    assert!(
        (mib[0] - mib[1] - mib[2]).abs() < 0.02,
        "total != used + free: {text:?}"
    );
    assert!(
        text.starts_with("total = ") && text.contains("  used = "),
        "{text:?}"
    );
}

#[test]
fn start_time_of_a_process_that_is_gone_is_empty() {
    assert_eq!(start_time(2_000_000_000), "");
    assert_eq!(start_time(u32::MAX), "");
}

/// The cross-language contract, per zone and language: each row reads this process's
/// start time in a child with no `PATH` and compares the house's `ps` under the same env.
#[test]
fn start_time_matches_the_house_in_every_zone_and_language() {
    let Some(goh) = goh_dir() else {
        eprintln!("SKIP: gates_of_heck not checked out; house start_time unavailable");
        return;
    };
    let pid = std::process::id();
    let rows: [&[(&str, Option<&str>)]; 10] = [
        &[],
        &[("TZ", Some("UTC")), ("LC_ALL", Some("C"))],
        &[("TZ", Some("Asia/Tokyo")), ("LC_ALL", Some("fr_FR.UTF-8"))],
        &[
            ("TZ", Some("America/St_Johns")),
            ("LC_ALL", None),
            ("LC_TIME", Some("de_DE.UTF-8")),
        ],
        // A locale this host does not have: both fall back to C.
        &[
            ("TZ", Some("Asia/Kolkata")),
            ("LC_ALL", Some("xx_YY.UTF-8")),
        ],
        // LANG alone names the language; one unknown category leaves the others standing.
        &[
            ("LC_ALL", None),
            ("LC_TIME", None),
            ("LANG", Some("fr_FR.UTF-8")),
        ],
        &[
            ("LC_ALL", None),
            ("LC_TIME", Some("de_DE.UTF-8")),
            ("LC_MESSAGES", Some("xx_YY")),
        ],
        // `/bin/ps` is setuid: libc ignores a TZ that is a path or holds a '.' and reads
        // the wall clock zone, where this process would honour it.
        &[("TZ", Some(":/usr/share/zoneinfo/Asia/Tokyo"))],
        &[("TZ", Some("Asia/Tok.yo"))],
        &[("TZ", Some("JST-9JDT,M3.2.0,M11.1.0"))],
    ];
    for env in rows {
        let house = house_start_time(&goh, pid, env);
        assert!(!house.is_empty(), "{env:?}: the house read nothing");
        let (rust, _, _) = child_reads(pid, env);
        assert_eq!(rust, house, "{env:?}: ztools and the house disagree");
    }
    // `ps -p 0` refuses though the kernel answers for kernel_task.
    assert_eq!(start_time(0), "", "the house reads no start time for pid 0");
}
