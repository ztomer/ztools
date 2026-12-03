//! The project manifest declares no weekend task (ZT.NOWEEKEND).
//!
//! Owner 2026-11-26: "remove the weekend planner from routines". The manifest
//! was the planner's way in -- `[run]` scheduled it every Thursday, `[tab]`
//! showed its plan and `[tab.row_action]` excluded a place from it. What
//! remains is the `[settings]` half (the Twitter retention toggle), and
//! routines refuses a manifest without a `name` and a non-blank
//! `[run] command` (`routines/src/manifest.rs::from_str`), so the `[run]`
//! stays declared and stays OUT of scheduled runs (`enabled = false`).
//!
//! A rescan turns this file into exactly one task (`Manifest::to_task`), so
//! "routines lists no weekend task" is a claim about this file's text.

// Refuse a stale build of this file (ZT.MTIMECLASS).
ztools::built_from_disk!();

fn manifest_text() -> String {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("the crate lives in <repo>/rust")
        .join("routines.toml");
    std::fs::read_to_string(&path).expect("routines.toml is tracked")
}

fn manifest() -> toml::Value {
    toml::from_str(&manifest_text()).expect("routines.toml parses")
}

/// Every string value in the document, keys' paths beside them.
fn strings(path: &str, v: &toml::Value, out: &mut Vec<(String, String)>) {
    match v {
        toml::Value::String(s) => out.push((path.to_string(), s.clone())),
        toml::Value::Table(t) => {
            for (k, v) in t {
                strings(&format!("{path}.{k}"), v, out);
            }
        }
        toml::Value::Array(a) => {
            for (i, v) in a.iter().enumerate() {
                strings(&format!("{path}[{i}]"), v, out);
            }
        }
        _ => {}
    }
}

#[test]
fn routines_discovers_no_weekend_task_tab_or_action() {
    let m = manifest();
    let mut all = Vec::new();
    strings("", &m, &mut all);
    let weekend: Vec<_> = all
        .iter()
        .filter(|(_, s)| s.to_lowercase().contains("weekend"))
        .collect();
    assert!(
        weekend.is_empty(),
        "the manifest still names the weekend planner: {weekend:?}"
    );
    assert!(m.get("tab").is_none(), "no dashboard tab is declared");
    assert!(m.get("status").is_none(), "no status command is declared");
}

/// The manifest still parses as routines would read it, so its `[settings]`
/// half keeps reaching the Settings window, and its `[run]` is never run.
#[test]
fn the_manifest_stays_valid_for_routines_and_out_of_scheduled_runs() {
    let m = manifest();
    let name = m["name"].as_str().expect("`name` is a string");
    assert!(!name.trim().is_empty(), "routines refuses a blank name");
    let run = m["run"]["command"].as_str().expect("[run] command");
    assert!(
        !run.trim().is_empty(),
        "routines refuses a blank run.command"
    );
    assert_eq!(
        m["run"].get("enabled").and_then(toml::Value::as_bool),
        Some(false),
        "the manifest joins routines for its settings alone"
    );
    assert!(m["run"].get("schedule").is_none(), "nothing is scheduled");
}

/// The Settings window lists what `[settings] command --json` prints, so the
/// command must be the installed binary's `settings` subcommand -- the same
/// binary `[run]` names, never a path the two could disagree on.
#[test]
fn the_settings_command_is_the_run_binarys_settings_subcommand() {
    let m = manifest();
    let settings = m["settings"]["command"]
        .as_str()
        .expect("[settings] command");
    let run = m["run"]["command"].as_str().expect("[run] command");
    let binary = run.split_whitespace().next().expect("a binary");
    assert_eq!(settings, format!("{binary} settings"));
    assert_eq!(m["settings"]["title"].as_str(), Some("ztools"));
}
