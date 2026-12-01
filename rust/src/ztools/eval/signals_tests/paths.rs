//! Where the store lives: `signals_path`, the timeout knobs, and the conf root.
//!
//! These are the tests that used to carry a local `EnvGuard` and a local
//! `Fixture`, each with its own variable list.

use serial_test::serial;

use super::super::*;
use crate::test_env::TestEnv;

#[test]
#[serial]
fn timeout_env_overrides_parse_or_fall_back_to_documented_defaults() {
    // The guard CLEARS both knobs and restores whatever they were, so the
    // documented fallbacks below are reached by the variable being genuinely
    // absent -- not by this test having removed it and forgotten to put it back.
    let env = TestEnv::new();
    assert!(std::env::var_os("EVAL_DEFAULT_TIMEOUT").is_none());
    assert!(std::env::var_os("EVAL_MAX_TIMEOUT").is_none());
    assert_eq!(default_eval_timeout(), 900);
    assert_eq!(max_eval_timeout(), 7200);

    env.set("EVAL_DEFAULT_TIMEOUT", "123");
    env.set("EVAL_MAX_TIMEOUT", "456");
    assert_eq!(default_eval_timeout(), 123);
    assert_eq!(max_eval_timeout(), 456);

    env.set("EVAL_DEFAULT_TIMEOUT", "garbage");
    env.set("EVAL_MAX_TIMEOUT", "-7");
    assert_eq!(default_eval_timeout(), 900, "unparsable falls back");
    assert_eq!(max_eval_timeout(), 7200, "unparsable falls back");
    drop(env);
}

#[test]
#[serial]
fn signals_path_honors_the_env_dir_and_the_documented_default() {
    let env = TestEnv::new();
    assert_eq!(
        signals_path(),
        env.path("EVAL_SIGNALS_DIR").join("eval_signals.json")
    );
    env.unset("EVAL_SIGNALS_DIR");
    // Without the env override the LIVE store is state under `$HOME`, never a
    // file in the checkout: a run's learned rates in a tracked config dirtied
    // the tree on every scheduled models run (ZT.EVALSIGNALS).
    assert_eq!(
        signals_path(),
        env.path("HOME")
            .join(".local/state/ztools/eval/eval_signals.json")
    );
    drop(env);
}

/// The shipped file is a read-only SEED: a machine with no live store starts
/// from it, the first save lands in state, and the seed's bytes never change.
#[test]
#[serial]
fn a_fresh_machine_starts_from_the_seed_and_saves_to_state_only() {
    let (env, conf) = TestEnv::new()
        .without("EVAL_SIGNALS_DIR")
        .fixture("ZTOOLS_CONF_DIR", "conf-seed");
    let seed_text = r#"{"seeded-model": {"task": {"timeout": 7}}}"#;
    std::fs::write(conf.join("eval_signals.json"), seed_text).unwrap();

    let first = load_signals();
    assert_eq!(first["seeded-model"]["task"]["timeout"], 7, "seed is read");

    let mut store = first;
    store.insert("run-model".to_string(), serde_json::json!({"t": {"x": 1}}));
    save_signals(&store);

    assert_eq!(
        std::fs::read_to_string(conf.join("eval_signals.json")).unwrap(),
        seed_text,
        "the seed is never written"
    );
    assert!(signals_path().is_file(), "the live store was created");
    let again = load_signals();
    assert!(again.contains_key("seeded-model") && again.contains_key("run-model"));
    drop(env);
}

/// Once a live store exists the seed no longer participates: a model pruned
/// from state does not come back from the shipped file.
#[test]
#[serial]
fn the_live_store_outranks_the_seed() {
    let (env, conf) = TestEnv::new()
        .without("EVAL_SIGNALS_DIR")
        .fixture("ZTOOLS_CONF_DIR", "conf-seed");
    std::fs::write(conf.join("eval_signals.json"), r#"{"seeded-model": {}}"#).unwrap();
    let live = signals_path();
    std::fs::create_dir_all(live.parent().unwrap()).unwrap();
    std::fs::write(&live, r#"{"live-model": {}}"#).unwrap();
    let keys: Vec<String> = load_signals().keys().cloned().collect();
    assert_eq!(keys, vec!["live-model".to_string()]);
    drop(env);
}

/// An explicit `EVAL_SIGNALS_DIR` is the whole store: no seed is mixed in.
#[test]
#[serial]
fn an_explicit_signals_dir_is_not_seeded() {
    let (env, conf) = TestEnv::new().fixture("ZTOOLS_CONF_DIR", "conf-seed");
    std::fs::write(conf.join("eval_signals.json"), r#"{"seeded-model": {}}"#).unwrap();
    assert!(seed_path().is_none());
    assert_empty!(load_signals(), "an explicit dir with no file is empty");
    drop(env);
}

#[test]
#[serial]
fn load_degrades_to_empty_and_save_roundtrips() {
    let env = TestEnv::new();
    assert_empty!(load_signals(), "missing file is an empty store");

    env.write("EVAL_SIGNALS_DIR", "eval_signals.json", "{not json at all");
    assert_empty!(load_signals(), "malformed file is an empty store");

    let mut store = SignalStore::new();
    store.insert(
        "m".to_string(),
        serde_json::json!({"task": {"timeout": 42}}),
    );
    save_signals(&store);
    let loaded = load_signals();
    assert_eq!(loaded.len(), 1, "saved entry survives the roundtrip");
    assert_eq!(loaded["m"]["task"]["timeout"], 42);
    drop(env);
}

/// HS.ZTOOLS: a live store that exists but does not parse reads as empty, so
/// the run's save would write over every learned rate with this run's alone.
/// It is kept beside the store as `eval_signals.json.torn`, and said.
#[test]
#[serial]
fn a_torn_store_is_kept_aside_not_written_over() {
    let env = TestEnv::new();
    env.write(
        "EVAL_SIGNALS_DIR",
        "eval_signals.json",
        "{\"m0\": {\"t\": 1",
    );
    let mut store = load_signals();
    store.insert("m".to_string(), serde_json::json!({"t": 2}));
    save_signals(&store);
    let dir = env.path("EVAL_SIGNALS_DIR");
    assert_eq!(
        std::fs::read_to_string(dir.join("eval_signals.json.torn")).unwrap(),
        "{\"m0\": {\"t\": 1",
        "the torn store is kept for a human"
    );
    assert_eq!(load_signals()["m"]["t"], 2, "this run's rates are saved");
    // A store that cannot be written is said, never a panic or a lost eval.
    std::fs::remove_file(dir.join("eval_signals.json")).unwrap();
    std::fs::create_dir(dir.join("eval_signals.json")).unwrap();
    save_signals(&store);
    assert!(
        dir.join("eval_signals.json").is_dir(),
        "nothing was written over it"
    );
    drop(env);
}

#[test]
#[serial]
fn the_capability_estimator_rederives_only_from_clean_samples() {
    let env = TestEnv::new();
    assert_eq!(
        derived_timeout("no-such-model", 1000, 100),
        0,
        "an unmeasured model has no estimate"
    );
    env.write(
        "EVAL_SIGNALS_DIR",
        "eval_signals.json",
        &capabilities_fixture(),
    );
    assert_eq!(
        derived_timeout("m", 1000, 100),
        13,
        "2s cold + 2s prefill + 5s decode = 9s, x1.5 = 13.5 -> 13"
    );
    drop(env);
}

#[test]
#[serial]
fn derived_timeout_is_zero_unless_all_three_terms_are_measured_clean() {
    let env = TestEnv::new();
    assert_eq!(derived_timeout("m", 1000, 100), 0, "no data at all");

    env.write(
        "EVAL_SIGNALS_DIR",
        "eval_signals.json",
        r#"{"m": {"_capabilities": {
        "prefill_chars_per_sec_samples": [{"v": 500.0, "clean": true}],
        "decode_tokens_per_sec_samples": [{"v": 20.0, "clean": true}]
    }}}"#,
    );
    assert_eq!(derived_timeout("m", 1000, 100), 0, "cold_start missing");

    env.write(
        "EVAL_SIGNALS_DIR",
        "eval_signals.json",
        r#"{"m": {"_capabilities": {
        "prefill_chars_per_sec_samples": [{"v": 500.0, "clean": false}],
        "decode_tokens_per_sec_samples": [{"v": 20.0, "clean": true}],
        "cold_start_seconds_samples": [{"v": 2.0, "clean": true}]
    }}}"#,
    );
    assert_eq!(
        derived_timeout("m", 1000, 100),
        0,
        "unclean prefill disqualifies"
    );

    env.write(
        "EVAL_SIGNALS_DIR",
        "eval_signals.json",
        r#"{"m": {"_capabilities": {
        "prefill_chars_per_sec_samples": [{"v": 0.0, "clean": true}],
        "decode_tokens_per_sec_samples": [{"v": 20.0, "clean": true}],
        "cold_start_seconds_samples": [{"v": 2.0, "clean": true}]
    }}}"#,
    );
    assert_eq!(
        derived_timeout("m", 1000, 100),
        0,
        "a zero estimate is no estimate"
    );
    drop(env);
}

#[test]
#[serial]
fn derived_timeout_caps_at_max_eval_timeout() {
    let env = TestEnv::new();
    env.write(
        "EVAL_SIGNALS_DIR",
        "eval_signals.json",
        &capabilities_fixture(),
    );
    env.set("EVAL_MAX_TIMEOUT", "10");
    assert_eq!(
        derived_timeout("m", 1000, 100),
        max_eval_timeout(),
        "the policy ceiling caps an inflated derivation"
    );
    assert_eq!(
        max_eval_timeout(),
        10,
        "and the ceiling is the knob's value"
    );
    drop(env);
}

#[test]
#[serial]
fn effective_timeout_takes_the_largest_of_learned_configured_derived_and_default() {
    let env = TestEnv::new();
    env.set("EVAL_DEFAULT_TIMEOUT", "300");
    // Empty conf root: no config.toml, so the configured term is the documented
    // 600 fallback; derived is 0 (no capability samples).
    assert_eq!(
        effective_timeout("m", "t1", 0, 0),
        600,
        "documented fallback when neither learned nor configured exists"
    );
    env.write(
        "EVAL_SIGNALS_DIR",
        "eval_signals.json",
        r#"{"m": {"t1": {"timeout": 4000}}}"#,
    );
    assert_eq!(
        effective_timeout("m", "t1", 0, 0),
        4000,
        "learned term wins"
    );

    env.set("EVAL_DEFAULT_TIMEOUT", "8001");
    assert_eq!(
        effective_timeout("m", "t1", 0, 0),
        8001,
        "the default floor participates in the max"
    );
    drop(env);
}

#[test]
#[serial]
fn effective_timeout_reads_the_configured_timeouts_table_via_conf_root() {
    let env = TestEnv::new();
    let conf = env.set_path("ZTOOLS_CONF_DIR", "fixture-conf");
    std::fs::write(
        conf.join("config.toml"),
        "[timeouts]\nmytask = 5000\nzeroed = 0\n",
    )
    .unwrap();
    env.set("EVAL_DEFAULT_TIMEOUT", "300");
    env.write(
        "EVAL_SIGNALS_DIR",
        "eval_signals.json",
        r#"{"m": {"mytask": {"timeout": 100}}}"#,
    );
    assert_eq!(
        effective_timeout("m", "mytask", 0, 0),
        5000,
        "configured table term beats learned, fallback and default"
    );
    assert_eq!(
        effective_timeout("m", "zeroed", 0, 0),
        600,
        "nonpositive table entries are ignored"
    );
    assert_eq!(
        effective_timeout("m", "absent-task", 0, 0),
        600,
        "untabled tasks use the documented fallback"
    );
    drop(env);
}

pub(super) fn capabilities_fixture() -> String {
    r#"{"m": {"_capabilities": {
        "prefill_chars_per_sec": 500,
        "prefill_chars_per_sec_samples": [{"v": 500.0, "clean": true}],
        "decode_tokens_per_sec": 20,
        "decode_tokens_per_sec_samples": [{"v": 20.0, "clean": true}],
        "cold_start_seconds": 2,
        "cold_start_seconds_samples": [{"v": 2.0, "clean": true}]
    }}}"#
        .to_string()
}
