//! HS.ZTOOLS: which switch a rollback undid is written on the rollback, not
//! inferred by matching names, and the previous selection is kept once (the
//! ledger), not again in a side file that the next switch overwrites.

use super::switch::{Promotion, promote, rollback};
use super::{Kind, Mode, Paths, selection};
use std::collections::BTreeMap;

const DAY: f64 = 86_400.0;
const T0: f64 = 1_800_000_000.0;

fn switch(at: f64, from: &str, to: &str) -> serde_json::Value {
    serde_json::json!({"at": at, "date": "d", "slot": "json", "kind": "switch", "from": from, "to": to})
}

fn json_slot(paths: &Paths) -> String {
    selection::slots(&std::fs::read_to_string(&paths.selection).unwrap()).unwrap()["json"].clone()
}

fn seed(paths: &Paths, events: &[serde_json::Value]) {
    std::fs::create_dir_all(&paths.state).unwrap();
    std::fs::write(
        paths.ledger(),
        serde_json::json!({ "events": events }).to_string(),
    )
    .unwrap();
    selection::write(&paths.selection, Some("[best_models]\njson = \"a\"\n")).unwrap();
}

#[test]
fn each_rollback_undoes_the_latest_switch_not_yet_undone() {
    let tmp = tempfile::tempdir().unwrap();
    let paths = Paths::under(tmp.path());
    // a -> b, b -> a, a -> b: three switches of one slot, the first and the
    // last alike.
    seed(
        &paths,
        &[
            switch(T0, "a", "b"),
            switch(DAY.mul_add(8.0, T0), "b", "a"),
            switch(DAY.mul_add(16.0, T0), "a", "b"),
        ],
    );
    let at = DAY.mul_add(17.0, T0);
    let first = rollback(&paths, (at, "d"), "one").unwrap();
    assert_eq!((first.from.as_str(), first.to.as_str()), ("b", "a"));
    assert_eq!(json_slot(&paths), "a");
    let second = rollback(&paths, (at, "d"), "two").unwrap();
    assert_eq!((second.from.as_str(), second.to.as_str()), ("a", "b"));
    let third = rollback(&paths, (at, "d"), "three")
        .expect("the first switch was never undone: the third rollback is its");
    assert_eq!((third.from.as_str(), third.to.as_str()), ("b", "a"));
    assert_eq!(json_slot(&paths), "a");
    assert!(
        rollback(&paths, (at, "d"), "four").is_err(),
        "all three undone"
    );
}

#[test]
fn a_rollback_written_before_the_link_still_counts_by_its_names() {
    let tmp = tempfile::tempdir().unwrap();
    let paths = Paths::under(tmp.path());
    let legacy = serde_json::json!({"at": T0 + 1.0, "date": "d", "slot": "json",
        "kind": "rollback", "from": "b", "to": "a"});
    seed(&paths, &[switch(T0, "a", "b"), legacy]);
    assert!(
        rollback(&paths, (T0 + 2.0, "d"), "again").is_err(),
        "the old ledger's rollback undid its switch"
    );
}

#[test]
fn a_switch_keeps_the_previous_selection_in_the_ledger_only() {
    let tmp = tempfile::tempdir().unwrap();
    let paths = Paths::under(tmp.path());
    let base: BTreeMap<String, String> = [("json".to_string(), "a".to_string())].into();
    let got = promote(&paths, &Mode::Auto, (T0, "d"), &base, "json", "b").unwrap();
    assert!(matches!(got, Promotion::Switched { .. }), "{got:?}");
    let ledger = super::Ledger::load(&paths).unwrap();
    assert_eq!(ledger.events[0].kind, Kind::Switch);
    let names: Vec<String> = std::fs::read_dir(&paths.state)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(
        names,
        ["switch_ledger.json"],
        "no second store of the previous file"
    );
}
