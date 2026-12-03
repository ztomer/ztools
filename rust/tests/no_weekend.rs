//! The weekend planner is gone from the binary (ZT.NOWEEKEND).
//!
//! Owner 2026-11-26: "remove the weekend planner from routines". Its commands
//! (`weekend-plan`, `weekend exclude`, the plan's `status`), its argv[0] alias
//! and its retention setting were the planner's whole surface; each is now an
//! unknown name the binary refuses, never a no-op that exits 0.

// Refuse a stale build of this file (ZT.MTIMECLASS).
ztools::built_from_disk!();

#[path = "support/mod.rs"]
mod support;
// See `eval_runner.rs`: the shared module's items are reachable API of this
// test binary, so one consumer not needing one is not dead code.
pub use support::*;

#[test]
fn the_planner_commands_are_unknown_subcommands() {
    let home = fresh("noweekend-cmds");
    write_config(&home, "");
    for args in [
        &["weekend-plan", "--fetch-latest"][..],
        &["weekend", "exclude", "Somewhere"][..],
        &["status"][..],
    ] {
        let out = ztool(&home).args(args).output().expect("the binary runs");
        assert_refused(
            &format!("ztools {}", args.join(" ")),
            &out,
            2,
            &["unrecognized subcommand"],
        );
    }
}

#[test]
fn the_settings_list_has_no_weekend_retention() {
    let home = fresh("noweekend-settings");
    write_config(&home, "");
    let out = ztool(&home)
        .args(["settings", "--json"])
        .output()
        .expect("the binary runs");
    assert_eq!(
        exit_code(&out),
        0,
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let json: serde_json::Value =
        serde_json::from_slice(&out.stdout).expect("settings --json is JSON");
    let keys: Vec<&str> = json
        .as_array()
        .expect("a list")
        .iter()
        .filter_map(|s| s["key"].as_str())
        .collect();
    assert_eq!(keys, ["twitter.keep_days"]);
}
