//! The pieces of `models` that need no process: the `[best_models]` table the
//! check reads, and how a report becomes an exit status.

use super::*;
use crate::cli::Exit;

#[test]
fn best_models_are_the_five_slots_of_the_running_config() {
    let _env = crate::test_env::TestEnv::new();
    let table = best_models(&ZtoolsConfig::default());
    assert_eq!(
        table.keys().map(String::as_str).collect::<Vec<_>>(),
        ["filename", "json", "summarize", "think", "vlm"]
    );
    assert_eq!(table["think"], ZtoolsConfig::default().think_model);
}

#[test]
fn a_report_exits_by_its_status() {
    let mut report = Report::default();
    assert!(finish(&report).is_ok());
    report.errors = 1;
    report.repaired = 1;
    let code = |r: &Report| {
        finish(r)
            .unwrap_err()
            .downcast_ref::<Exit>()
            .map(|e| e.code)
    };
    assert_eq!(code(&report), Some(3));
    report.repaired = 0;
    report.unresolved = 1;
    assert_eq!(code(&report), Some(1));
}

#[test]
fn the_scout_reads_a_recorded_directory_and_exits_3_when_a_feed_refused() {
    let _env = crate::test_env::TestEnv::new();
    let recorded = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../tests/fixtures/scout");
    let config = ZtoolsConfig::default();
    assert!(scout(&config, None, Some(&recorded)).is_ok());
    let dir = tempfile::tempdir().expect("tempdir");
    std::fs::copy(recorded.join("local.json"), dir.path().join("local.json")).expect("copy");
    std::fs::write(dir.path().join("feeds.jsonl"), "").expect("write");
    let err = scout(&config, None, Some(dir.path())).unwrap_err();
    assert_eq!(err.downcast_ref::<Exit>().map(|e| e.code), Some(3));
}

fn exit_code(r: Result<()>) -> Option<u8> {
    r.unwrap_err().downcast_ref::<Exit>().map(|e| e.code)
}

#[test]
fn a_follow_report_saves_each_rollback_document_and_exits_by_its_status() {
    let _env = crate::test_env::TestEnv::new();
    let mut report = refcheck::FollowReport {
        lines: vec!["  → model_defaults.core_model: a -> b (planned)".into()],
        rollback: vec![serde_json::json!({"k": 0}), serde_json::json!({"k": 1})],
        failed: false,
    };
    assert!(follow_finish(&report).is_ok());
    let dir = dirs::home_dir()
        .expect("the sandbox home")
        .join(".local/state/ztools/models");
    for i in 0..2 {
        let doc: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(dir.join(format!("osaurus_rollback_{i}.json")))
                .expect("each rollback document is saved"),
        )
        .expect("JSON");
        assert_eq!(doc["k"], i);
    }
    report.rollback.clear();
    report.failed = true;
    assert_eq!(exit_code(follow_finish(&report)), Some(1));
}

#[test]
fn bar_records_the_repo_under_the_sandbox_home_and_says_so() {
    let _env = crate::test_env::TestEnv::new();
    let cmd = ModelsCmd::Bar {
        repo: "OsaurusAI/Never-Loaded-4bit".into(),
        why: "hangs on load".into(),
    };
    run(&ZtoolsConfig::default(), &cmd).expect("a bar is recorded");
    let findings = dirs::home_dir()
        .expect("the sandbox home")
        .join(".local/state/ztools/models");
    let text: String = std::fs::read_dir(&findings)
        .expect("the state dir is written")
        .flatten()
        .filter(|e| e.path().is_file())
        .filter_map(|e| std::fs::read_to_string(e.path()).ok())
        .collect();
    assert!(
        text.contains("Never-Loaded-4bit barred by hand (hangs on load)"),
        "{text}"
    );
}

#[test]
fn nightly_replay_dispatches_to_the_recorded_fixture() {
    let _env = crate::test_env::TestEnv::new();
    let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../tests/fixtures/select/replay.json");
    let cmd = ModelsCmd::Nightly {
        replay: true,
        record: None,
        fixture: Some(fixture),
    };
    assert!(run(&ZtoolsConfig::default(), &cmd).is_ok());
}

#[test]
fn nightly_replay_over_an_empty_home_does_not_reproduce() {
    // No history and no installed model: the rule cannot reach the table.
    let _env = crate::test_env::TestEnv::new();
    let cmd = ModelsCmd::Nightly {
        replay: true,
        record: None,
        fixture: None,
    };
    assert_eq!(exit_code(run(&ZtoolsConfig::default(), &cmd)), Some(1));
}

#[test]
fn rollback_with_no_switch_on_record_is_refused() {
    let _env = crate::test_env::TestEnv::new();
    assert!(run(&ZtoolsConfig::default(), &ModelsCmd::Rollback).is_err());
}

#[test]
fn follow_think_against_a_dead_server_is_an_error_not_a_plan() {
    let _env = crate::test_env::TestEnv::new();
    let dead = crate::dead_endpoint::DeadEndpoint::hold();
    let config = ZtoolsConfig {
        osaurus_url: dead.url().to_string(),
        ..ZtoolsConfig::default()
    };
    let err = run(&config, &ModelsCmd::FollowThink { dry_run: true }).unwrap_err();
    assert!(format!("{err:#}").contains("export"), "{err:#}");
}

/// `ztools models nightly` beside a running night does nothing and says so
/// (LM.INCUMBENTFAIL): it builds this Mac's night, finds the claim held, and
/// returns before any read, stage or eval.
#[test]
fn a_night_beside_a_running_one_does_nothing() {
    let _env = crate::test_env::TestEnv::new();
    let state = dirs::home_dir()
        .expect("the sandbox home")
        .join(".local/state/ztools/models");
    let running = crate::ztools::select::once::claim(&state).expect("the first claim");
    assert!(matches!(
        running,
        crate::ztools::select::once::Claim::Ours(_)
    ));
    crate::cli_models_nightly::night(
        &ZtoolsConfig::default(),
        std::collections::BTreeMap::new(),
        crate::ztools::eval::task_fingerprint::TaskIdentities::new(),
    )
    .expect("a held night is not an error");
    let written: Vec<_> = std::fs::read_dir(&state)
        .unwrap()
        .flatten()
        .map(|e| e.file_name())
        .collect();
    assert_eq!(written, ["nightly.lock"], "the second night wrote nothing");
}
