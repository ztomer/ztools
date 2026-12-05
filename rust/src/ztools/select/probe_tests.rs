//! The nightly probe of an open json canary (LM.JSONCANARYFEED): an
//! observation reaches the canary with no weekend plan run.

use super::nightly_tests::{Fake, fake};
use super::probe::probe;
use crate::ztools::autoswitch::{Ledger, Paths, selection};

const CAND: &str = "cand-1b-4bit";

/// A switch `old -> cand` on `slot` with its canary open, `passed` runs in.
fn opened(home: &std::path::Path, slot: &str, passed: u32) -> Paths {
    let paths = Paths::under(home);
    std::fs::create_dir_all(&paths.state).unwrap();
    let ledger = serde_json::json!({
        "events": [{"at": 1.0, "date": "d", "slot": slot, "kind": "switch", "from": "old", "to": CAND}],
        "canary": {"slot": slot, "candidate": CAND, "incumbent": "old", "opened": 1.0, "passed": passed},
    });
    std::fs::write(paths.ledger(), ledger.to_string()).unwrap();
    selection::write(
        &paths.selection,
        Some(&format!("[best_models]\n{slot} = \"{CAND}\"\n")),
    )
    .unwrap();
    paths
}

fn canary_passed(paths: &Paths) -> Option<u32> {
    Ledger::load(paths).unwrap().canary.map(|c| c.passed)
}

fn slot(paths: &Paths, slot: &str) -> String {
    selection::slots(&std::fs::read_to_string(&paths.selection).unwrap()).unwrap()[slot].clone()
}

#[test]
fn the_night_probes_an_open_json_canary_and_counts_the_run() {
    let tmp = tempfile::tempdir().unwrap();
    let paths = opened(tmp.path(), "json", 0);
    let mut night = fake(90, 100);
    let line = probe(&mut night, &paths);
    assert_eq!(
        line.as_deref(),
        Some("→ canary json cand-1b-4bit: 1/3 passed")
    );
    assert_eq!(night.evals, vec![CAND.to_string()], "the candidate, once");
    assert_eq!(canary_passed(&paths), Some(1));
}

#[test]
fn three_nights_of_probes_confirm_the_switch() {
    let tmp = tempfile::tempdir().unwrap();
    let paths = opened(tmp.path(), "json", 0);
    let mut night = fake(90, 100);
    probe(&mut night, &paths);
    probe(&mut night, &paths);
    let line = probe(&mut night, &paths);
    assert_eq!(
        line.as_deref(),
        Some("✓ canary json: cand-1b-4bit confirmed")
    );
    assert_eq!(canary_passed(&paths), None, "closed");
    assert_eq!(slot(&paths, "json"), CAND);
}

#[test]
fn a_probe_that_scores_a_fail_rolls_the_switch_back() {
    let tmp = tempfile::tempdir().unwrap();
    let paths = opened(tmp.path(), "json", 1);
    let mut night = fake(49, 100);
    let line = probe(&mut night, &paths).unwrap();
    assert!(
        line.starts_with("✗ canary json: cand-1b-4bit failed (the json probe scored 49/100)"),
        "{line}"
    );
    assert_eq!(slot(&paths, "json"), "old");
    assert_eq!(canary_passed(&paths), None);
}

#[test]
fn a_probe_at_the_pass_score_passes() {
    let tmp = tempfile::tempdir().unwrap();
    let paths = opened(tmp.path(), "json", 0);
    let mut night = fake(super::probe::PASS_SCORE, 100);
    probe(&mut night, &paths);
    assert_eq!(canary_passed(&paths), Some(1));
}

#[test]
fn a_probe_slower_than_the_floor_rolls_back() {
    let tmp = tempfile::tempdir().unwrap();
    let paths = opened(tmp.path(), "json", 0);
    let mut night = Fake {
        took: Some(1801.0),
        ..fake(90, 100)
    };
    let line = probe(&mut night, &paths).unwrap();
    assert!(line.contains("took 1801s > 1800s floor"), "{line}");
    assert_eq!(slot(&paths, "json"), "old");
}

#[test]
fn a_probe_that_did_not_run_is_not_counted_and_rolls_nothing_back() {
    let tmp = tempfile::tempdir().unwrap();
    let paths = opened(tmp.path(), "json", 1);
    let mut night = fake(90, 100);
    night.scores.remove(CAND);
    let line = probe(&mut night, &paths).unwrap();
    assert_eq!(
        line,
        "→ canary json cand-1b-4bit: not counted (the json probe did not run: no such model)"
    );
    assert_eq!(canary_passed(&paths), Some(1));
    assert_eq!(slot(&paths, "json"), CAND);
}

#[test]
fn a_probe_with_no_complete_row_is_not_counted() {
    let tmp = tempfile::tempdir().unwrap();
    let paths = opened(tmp.path(), "json", 0);
    let mut night = fake(90, 100);
    night.incomplete = true;
    let line = probe(&mut night, &paths).unwrap();
    assert!(
        line.ends_with("not counted (the json probe left no complete row)"),
        "{line}"
    );
    assert_eq!(canary_passed(&paths), Some(0));
}

#[test]
fn a_slot_with_a_scheduled_consumer_or_no_canary_is_not_probed() {
    let tmp = tempfile::tempdir().unwrap();
    let mut night = fake(90, 100);
    let none = Paths::under(&tmp.path().join("none"));
    assert_eq!(probe(&mut night, &none), None, "no ledger");
    let closed = Paths::under(&tmp.path().join("closed"));
    Ledger::default().save(&closed).unwrap();
    assert_eq!(probe(&mut night, &closed), None, "no open canary");
    let summarize = opened(&tmp.path().join("summarize"), "summarize", 0);
    assert_eq!(probe(&mut night, &summarize), None, "its routine feeds it");
    assert!(night.evals.is_empty(), "{:?}", night.evals);
}

#[test]
fn an_unreadable_ledger_is_said_not_swallowed() {
    let tmp = tempfile::tempdir().unwrap();
    let paths = Paths::under(tmp.path());
    std::fs::create_dir_all(&paths.state).unwrap();
    std::fs::write(paths.ledger(), "{not json").unwrap();
    let line = probe(&mut fake(90, 100), &paths).unwrap();
    assert!(line.starts_with("⚠ canary probe: "), "{line}");
}

#[test]
fn the_probe_leaves_the_nights_own_measure_alone() {
    use super::nightly::{Outcome, run};
    // The json candidate under canary is also the think incumbent the night
    // measures: its probe row must not join the night's runs.
    let tmp = tempfile::tempdir().unwrap();
    let paths = Paths::under(tmp.path());
    std::fs::create_dir_all(&paths.state).unwrap();
    let ledger = serde_json::json!({
        "canary": {"slot": "json", "candidate": "inc", "incumbent": "old", "opened": 1.0, "passed": 0},
    });
    std::fs::write(paths.ledger(), ledger.to_string()).unwrap();
    let mut night = fake(90, 100);
    let line = probe(&mut night, &paths);
    assert_eq!(line.as_deref(), Some("→ canary json inc: 1/3 passed"));
    let out = run(&mut night, &super::Rule::DESIGN);
    assert!(matches!(out, Outcome::Decided { .. }), "{out:?}");
}
