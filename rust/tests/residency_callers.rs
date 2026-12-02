//! Every Osaurus caller loads its model and leaves nothing resident
//! (ZT.OSAURUSLOAD): the eval paths, against the recording Osaurus fake.
//!
//! The fake (`ztools::ztools::residency::fake`) records each one-token load,
//! each completion and each `/health` answer, so "loaded before it was asked"
//! and "the run ended with `/health` showing nothing resident" are facts about
//! requests, not about timing.

// Refuse a stale build of this file (ZT.MTIMECLASS).
ztools::built_from_disk!();

#[path = "support/mod.rs"]
mod support;
pub use support::*;

use std::fs;
use std::path::Path;
use std::process::Output;

use ztools::ztools::residency::fake::{Call, FakeOsaurus, Spec};
use ztools::ztools::residency::{RELEASE_GRACE_ENV, Timing};

/// The release grace every spawned binary gets: a fake that keeps its model
/// loaded is waited out for the whole grace, and the production 30 s made this
/// file take a minute (CIP.ZTOOLS). The verdict is the same at one second.
const RELEASE_GRACE_SECS: u64 = 1;

const ANSWER: &str =
    r#"{"choices":[{"message":{"content":"{\"ok\": true}"},"finish_reason":"stop"}]}"#;

/// The GPU lock directory the spawned binary holds and the fake watches: ONE
/// derivation, so the two cannot name different directories.
fn gpu_lock(home: &Path) -> std::path::PathBuf {
    unclaimed_gpu_lock(home)
}

fn sandbox(name: &str, fake: &FakeOsaurus) -> std::path::PathBuf {
    // A stale build of this file is the one way the fake and the binary have
    // disagreed about the lock (ZT.RESIDFLAKE): refuse it by name.
    assert_built_from_disk(file!(), include_str!("residency_callers.rs"));
    let home = fresh(name);
    // The lock the spawned binary will hold (see `run`): the fake records any
    // request that reaches it while that lock is free (ZT.TWGPULOCK).
    fake.watching_lock(&gpu_lock(&home));
    let conf = home.join("conf");
    fs::create_dir_all(&conf).unwrap();
    let checkout = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    for file in ["eval_inputs.toml", "eval_vision.toml"] {
        fs::copy(checkout.join("conf").join(file), conf.join(file)).unwrap();
    }
    write_config(
        &home,
        &format!(
            "osaurus_url = \"{}\"\nllm_timeout_secs = 5\nllm_quick_timeout_secs = 2\n\
             eval_conf_dirs = [\"{}\"]\n",
            fake.url,
            conf.display()
        ),
    );
    home
}

/// A pinned memory reading: 64 GB available, no swap. The oversize guard
/// reads it instead of the host, so whether the eval runs does not depend on
/// the RAM of the machine the test runs on (CI run 43031264189 refused
/// `probe-model` on a runner with 4 GB reclaimable).
const MEMINFO_ROOMY: &str = "MemTotal: 67108864 kB\nMemFree: 60000000 kB\nMemAvailable: 64000000 kB\nSwapTotal: 0 kB\nSwapFree: 0 kB\n";

fn run(home: &Path, args: &[&str]) -> Output {
    let gpu = gpu_lock(home);
    let meminfo = home.join("meminfo");
    fs::write(&meminfo, MEMINFO_ROOMY).unwrap();
    std::process::Command::new(bin())
        .env("HOME", home)
        .env("ZTOOLS_MEMINFO", &meminfo)
        .env("ZTOOLS_GPU_LOCK_DIR", &gpu)
        .env("EVAL_SIGNALS_DIR", home.join("signals"))
        .env("EVAL_OUTPUT_DIR", home.join("outputs"))
        .env_remove("EVAL_ALLOW_OVERSIZE")
        .env(RELEASE_GRACE_ENV, RELEASE_GRACE_SECS.to_string())
        .arg("--config")
        .arg(home.join("ztools.toml"))
        .args(args)
        .output()
        .unwrap()
}

/// The model was loaded before its first completion, and the last `/health`
/// showed nothing resident.
fn assert_loaded_then_released(fake: &FakeOsaurus, model: &str, out: &Output) {
    let calls = fake.calls();
    let load = calls.iter().position(|c| *c == Call::Load(model.into()));
    let chat = calls.iter().position(|c| *c == Call::Chat(model.into()));
    assert!(
        matches!((load, chat), (Some(l), Some(c)) if l < c),
        "{model} must be loaded before it is asked: {calls:?}\nstderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(fake.last_health(), Some(vec![]), "left resident: {calls:?}");
    assert_eq!(
        fake.unlocked_requests(),
        Vec::<String>::new(),
        "every request is made while the GPU lock is held: {calls:?}"
    );
}

#[test]
fn the_spot_eval_loads_its_model_and_leaves_nothing_resident() {
    let fake = FakeOsaurus::start(ANSWER);
    let home = sandbox("residency-spot", &fake);
    let out = run(&home, &["model-eval", "--model", "probe-model"]);
    assert_loaded_then_released(&fake, "probe-model", &out);
}

#[test]
fn the_full_suite_loads_its_model_and_leaves_nothing_resident() {
    let fake = FakeOsaurus::serve(Spec {
        models: r#"{"data":[{"id":"probe-model"}]}"#.to_string(),
        ..Spec::chat(ANSWER)
    });
    let home = sandbox("residency-full", &fake);
    let out = run(
        &home,
        &[
            "model-eval",
            "--suite",
            "full",
            "--model",
            "probe-model",
            "--task",
            "json",
        ],
    );
    assert_loaded_then_released(&fake, "probe-model", &out);
    // The cold start is the seam's load, not a second one-token call: the
    // eval's own LOAD would have found the model already resident.
    let loads = fake
        .calls()
        .iter()
        .filter(|c| matches!(c, Call::Load(_)))
        .count();
    assert_eq!(
        loads,
        2,
        "one seam load plus the prefill probe's one-token PROBE: {:?}",
        fake.calls()
    );
}

/// A model still resident after a FINISHED run keeps its scores and its JSON
/// (ZT.EVALRESIDENT): gemma-4-12b's were written, then filed NOT MEASURED with
/// an empty JSON because the release check came after them.
#[test]
fn a_model_still_resident_after_its_run_keeps_its_scores_and_json() {
    let fake = FakeOsaurus::keeping_loaded(ANSWER);
    let home = sandbox("residency-kept", &fake);
    for args in [
        &[
            "model-eval",
            "--suite",
            "full",
            "--model",
            "probe-model",
            "--task",
            "json",
            "--json-output",
        ][..],
        &["model-eval", "--model", "probe-model", "--json-output"][..],
    ] {
        let started = std::time::Instant::now();
        let out = run(&home, args);
        // Under the production grace this run cannot end sooner: so the
        // variable reached the binary.
        assert!(
            started.elapsed() < Timing::default().release_grace,
            "{args:?} waited the production release grace ({:?}): {RELEASE_GRACE_ENV} \
             did not reach the binary",
            started.elapsed()
        );
        let (stdout, stderr) = (
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
        );
        assert!(
            stderr.contains("its scores are kept"),
            "{args:?}\nstderr: {stderr}"
        );
        assert!(
            !stderr.contains("NOT MEASURED"),
            "{args:?}\nstderr: {stderr}"
        );
        assert!(
            stdout.contains("probe-model"),
            "{args:?}: the JSON is there\nstdout: {stdout}"
        );
        assert!(out.status.success(), "{args:?}\nstderr: {stderr}");
    }
}

/// A Hebrew fixture of one labelled pair and its neighbouring story.
fn hebrew_fixture(home: &Path) -> std::path::PathBuf {
    let path = home.join("hebrew.json");
    let rows = serde_json::json!({"tweets": [
        {"group": "he_football", "text": "מכבי תל אביב גברה 2:1 על הפועל באר שבע עם שער ניצחון בדקה ה-90"},
        {"group": "he_football", "text": "איזה סיום! שער בדקה ה-90 העניק למכבי תל אביב ניצחון 2:1 על הפועל באר שבע"},
        {"group": "he_football_basket", "text": "מכבי תל אביב הפסידה 85:80 לריאל מדריד ביורוליג אחרי הארכה"},
        {"group": "latin", "text": "Rust 1.95 is out today"},
    ]});
    fs::write(&path, rows.to_string()).unwrap();
    path
}

/// A judge that says yes when both tweets name the 90th minute, or always.
fn judging(always_yes: bool) -> Spec {
    Spec {
        answer_for: Some(std::sync::Arc::new(move |body: &str| {
            let yes = always_yes || body.matches("ה-90").count() >= 2;
            let word = if yes { "yes" } else { "no" };
            format!(r#"{{"choices":[{{"message":{{"content":"{word}"}}}}]}}"#)
        })),
        ..Spec::chat(ANSWER)
    }
}

/// `ztools models hebrew-pairing` judges under the lock, records every pair,
/// and exits 0 only when the labelled pair is yes and the trap no (LM.EMBEDHE).
#[test]
fn the_hebrew_calibration_records_its_pairs_and_fails_a_judge_that_merges_neighbours() {
    for (always_yes, passes) in [(false, true), (true, false)] {
        let fake = FakeOsaurus::serve(judging(always_yes));
        let home = sandbox("residency-hebrew", &fake);
        let fixture = hebrew_fixture(&home);
        let out_path = home.join("record.json");
        let out = run(
            &home,
            &[
                "models",
                "hebrew-pairing",
                "--all-pairs",
                "--fixture",
                fixture.to_str().unwrap(),
                "--out",
                out_path.to_str().unwrap(),
            ],
        );
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert_eq!(
            out.status.success(),
            passes,
            "{stdout}\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
        let record: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(&out_path).unwrap()).unwrap();
        assert_eq!(
            record["pairs"].as_array().unwrap().len(),
            3,
            "three Hebrew pairs"
        );
        assert!(stdout.contains("same 1/1"), "{stdout}");
        let traps = if passes { "traps 2/2" } else { "traps 0/2" };
        assert!(stdout.contains(traps), "{stdout}");
        assert_loaded_then_released(&fake, "raptor-v0.5-8b-a1b-jang_6m", &out);
    }
}

/// The helper hands out a lock path whose parent exists and which is itself
/// absent, and refuses one a fixture has already claimed (ZTOOLS.GPULOCKTESTDIR).
#[test]
fn the_gpu_lock_a_fixture_hands_out_is_unclaimed() {
    let home = fresh("unclaimed-gpu-lock");
    let lock = unclaimed_gpu_lock(&home);
    assert!(lock.parent().unwrap().is_dir(), "the sandbox parent exists");
    assert!(!lock.exists(), "the lock itself is never created");
    fs::create_dir(&lock).unwrap();
    let claimed = std::panic::catch_unwind(|| unclaimed_gpu_lock(&home));
    assert!(
        claimed.is_err(),
        "a claimed lock is refused, not handed out"
    );
    fs::remove_dir_all(&home).unwrap();
}

/// No integration test creates the GPU lock it points a binary at: every file
/// that sets `ZTOOLS_GPU_LOCK_DIR` on a child takes the path from
/// `unclaimed_gpu_lock`, and none derives or creates it by hand
/// (ZTOOLS.GPULOCKTESTDIR: four fixtures did, and every run they spawned waited
/// out a claim "still being written" and refused).
#[test]
fn no_test_creates_the_gpu_lock_it_points_a_binary_at() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests");
    let sets_env = concat!(".env(\"ZTOOLS_GPU_LOCK", "_DIR\"");
    let hand_path = concat!("\"gpu", "-lock\"");
    let mut offenders = Vec::new();
    let mut checked = 0;
    for entry in fs::read_dir(&dir).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().is_none_or(|e| e != "rs") {
            continue;
        }
        let text = fs::read_to_string(&path).unwrap();
        let name = path.file_name().unwrap().to_string_lossy().into_owned();
        if text.contains(hand_path) {
            offenders.push(format!("{name}: derives the lock path by hand"));
        }
        if text.contains(sets_env) {
            checked += 1;
            if !text.contains("unclaimed_gpu_lock(") {
                offenders.push(format!(
                    "{name}: sets the lock env without unclaimed_gpu_lock"
                ));
            }
            if text.contains(concat!("create_dir_all(", "&gpu"))
                || text.contains(concat!("create_dir_all(", "gpu"))
            {
                offenders.push(format!("{name}: creates the lock it hands the binary"));
            }
        }
    }
    assert!(
        checked >= 4,
        "the scan saw {checked} lock-setting files, not the 4 known"
    );
    assert!(offenders.is_empty(), "{offenders:#?}");
}
