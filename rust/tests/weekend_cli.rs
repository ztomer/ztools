//! The weekend planner is a command, outside the routines dashboard
//! (ZT.WEEKENDCLI).
//!
//! Owner 2026-12-03: "The weekend planner should still be installed as a cli
//! tool, just not as part of the routines dashboard". ZT.NOWEEKEND (v4.0.0)
//! removed both halves; this pins the CLI half back: the `weekend` and
//! `weekend-plan` aliases dispatch through `argv[0]` to the planner, its
//! `weekend exclude` and `status` commands answer, and its retention setting is
//! listed. The routines half stays gone: `routines_manifest.rs` pins that the
//! manifest names no weekend task, tab or action.

// Refuse a stale build of this file (ZT.MTIMECLASS).
ztools::built_from_disk!();

#[path = "support/mod.rs"]
mod support;
// See `eval_runner.rs`: the shared module's items are reachable API of this
// test binary, so one consumer not needing one is not dead code.
pub use support::*;

use std::process::Output;

fn assert_ok(what: &str, out: &Output) {
    assert_eq!(
        exit_code(out),
        0,
        "{what}\n--- stdout ---\n{}\n--- stderr ---\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
}

/// The installed aliases are symlinks named `weekend` and `weekend-plan` that
/// point at the binary; the link itself is the subject, so it is made on disk.
#[test]
fn the_weekend_aliases_run_the_planner() {
    let home = fresh("weekendcli-alias");
    for alias in ["weekend", "weekend-plan"] {
        let link = home.join(alias);
        std::os::unix::fs::symlink(bin(), &link).expect("symlink the alias");
        let out = std::process::Command::new(&link)
            .env("HOME", &home)
            .arg("--help")
            .output()
            .expect("the alias runs");
        assert_ok(&format!("{alias} --help"), &out);
        let help = String::from_utf8_lossy(&out.stdout);
        assert!(
            help.contains("--location"),
            "{alias} --help is not the planner's help:\n{help}"
        );
    }
}

#[test]
fn the_planner_commands_answer() {
    let home = fresh("weekendcli-cmds");
    write_config(&home, "");
    for args in [
        &["weekend-plan", "--help"][..],
        &["weekend", "exclude", "--help"][..],
        &["status", "--help"][..],
    ] {
        let out = ztool(&home).args(args).output().expect("the binary runs");
        assert_ok(&format!("ztools {}", args.join(" ")), &out);
    }
}

#[test]
fn the_settings_list_has_the_weekend_retention() {
    let home = fresh("weekendcli-settings");
    write_config(&home, "");
    let out = ztool(&home)
        .args(["settings", "--json"])
        .output()
        .expect("the binary runs");
    assert_ok("ztools settings --json", &out);
    let json: serde_json::Value =
        serde_json::from_slice(&out.stdout).expect("settings --json is JSON");
    let keys: Vec<&str> = json
        .as_array()
        .expect("a list")
        .iter()
        .filter_map(|s| s["key"].as_str())
        .collect();
    assert_eq!(keys, ["twitter.keep_days", "weekend.keep_days"]);
}

/// A plan run with no `--md-out` and an empty exclusion list lands in the
/// store, and `ztools status` then reads that plan.
#[test]
fn a_plan_run_lands_in_the_store_and_status_reads_it() {
    use ztools::ztools::residency::fake::{FakeOsaurus, Spec};
    let home = fresh("weekendcli-run");
    let fake = FakeOsaurus::serve(Spec {
        models: r#"{"data":[]}"#.to_string(),
        ..Spec::chat(r#"{"choices":[{"message":{"content":"{\"transient_events\":[]}"}}]}"#)
    });
    let port = fake.url.rsplit(':').next().unwrap().to_string();
    let conf = home.join("weekend.toml");
    std::fs::write(
        &conf,
        "exclude_places = []\n\n[location]\ncity = \"Vaughan\"\nprovince = \"ON\"\n\n\
         [[children]]\nbirthday = \"2017-01-01\"\n",
    )
    .unwrap();
    let store = home.join("plans");
    write_config(
        &home,
        &format!(
            "osaurus_url = \"http://127.0.0.1:{port}\"\n\
             duckduckgo_url = \"http://127.0.0.1:{port}/\"\n\
             bing_url = \"http://127.0.0.1:{port}/\"\n\
             brave_url = \"http://127.0.0.1:{port}/\"\n\
             weather_url = \"http://127.0.0.1:{port}\"\n\
             search_record_path = \"{}\"\n\
             llm_timeout_secs = 10\n\
             weekend_region_paths = [\"{1}\"]\n\
             weekend_exclusions_paths = [\"{1}\"]\n",
            home.join("search_health.json").display(),
            conf.display()
        ),
    );
    let out = ztool(&home)
        .env("WEEKEND_OUTPUT_DIR", &store)
        .env("ZTOOLS_GPU_LOCK_DIR", unclaimed_gpu_lock(&home))
        .args(["weekend-plan", "--location", "Vaughan"])
        .output()
        .expect("the binary runs");
    assert_ok("ztools weekend-plan", &out);
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("saved to"), "{stdout}");

    let out = ztool(&home)
        .env("WEEKEND_OUTPUT_DIR", &store)
        .arg("status")
        .output()
        .expect("the binary runs");
    assert_ok("ztools status", &out);
    let status: serde_json::Value = serde_json::from_slice(&out.stdout).expect("status is JSON");
    assert_eq!(status["details"]["transient_rows"], 0, "{status}");
    assert_eq!(status["details"]["covers_upcoming"], true, "{status}");
}
