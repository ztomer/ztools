//! The end-to-end `run_summary` path, against a loopback stub.
//!
//! Every test here used to run `ZtoolsConfig::default()`, which named three
//! paths on the developer's disk -- a cache file, the Playwright collector's
//! checkout and that checkout's `conf/twitter.toml` -- and which read the
//! `[fallback]` table from THIS CHECKOUT, so the suite only passed on a
//! developer machine with the repo in the expected place. Two tests also wrote
//! to fixed directories under the system temp dir, which collide between two
//! `cargo test` runs on the same Mac -- and several agent sessions share it.

use std::path::PathBuf;

use super::super::*;
use super::support::{CHAT_BODY, sandboxed_config, stub_server};
use crate::test_env::TestEnv;
use serial_test::serial;

fn tweet(user: &str, text: &str, at: &str, fav: u64, rt: u64) -> Tweet {
    Tweet {
        id: String::new(),
        screen_name: user.to_string(),
        text: text.to_string(),
        created_at: at.to_string(),
        favorite_count: fav,
        retweet_count: rt,
        reply_to: None,
    }
}

#[test]
#[serial]
fn test_call_osaurus_invalid_host() {
    let env = TestEnv::new();
    let cfg = sandboxed_config(&env.root().join("cfg"));
    let dead = crate::dead_endpoint::DeadEndpoint::hold();
    let res = call_osaurus(dead.url(), "model", "prompt", 5, &cfg);
    assert!(
        res.is_err(),
        "an unreachable endpoint is an error, not a document"
    );
    drop(env);
}

#[test]
#[serial]
fn test_call_osaurus_and_run_summary_success() {
    let env = TestEnv::new();
    let base_url = stub_server(CHAT_BODY);
    let output = tempfile::tempdir().unwrap();
    let cfg = sandboxed_config(&env.root().join("cfg"));

    let res = run_summary(
        &[tweet(
            "routine_user",
            "Testing twitter summarizer with mock server",
            "14:00",
            3,
            1,
        )],
        output.path(),
        Some(&base_url),
        Some("mock-model"),
        &cfg,
    );
    let path = res.expect("the stub answered, so the summary is written");
    assert!(path.exists());

    let content = std::fs::read_to_string(&path).unwrap();
    assert!(content.contains("Twitter Timeline Summary"), "{content}");
    assert!(content.contains("mock-model"), "{content}");
    // The model's body opens with its own heading, so the writer must not
    // stack an empty `## Summary` preamble on top of it.
    assert!(
        !content.contains("## Summary"),
        "a body with its own heading must not get an empty `## Summary` preamble: {content}"
    );
    assert!(content.contains("## Section"), "{content}");
    drop(env);
}

/// The summarizer summarises the tweets it is given and nothing else
/// (HS.ZTOOLS): an empty list with a populated cache on disk is a refusal,
/// never an old timeline replayed under today's date. Choosing the cache is
/// the caller's (`--use-cache`), and says which file it read.
#[test]
#[serial]
fn run_summary_never_falls_back_to_the_cache() {
    let env = TestEnv::new();
    let base_url = stub_server(
        r###"{"choices": [{"message": {"content": "## Section\n- Cached tweet summary (@cached_user | 10:00)"}}]}"###,
    );
    let cfg = sandboxed_config(&env.root().join("cfg"));
    let cache_file = PathBuf::from(&cfg.twitter_cache_path);
    std::fs::create_dir_all(cache_file.parent().unwrap()).unwrap();
    std::fs::write(
        &cache_file,
        r#"[{"screen_name":"cached_user","text":"Cached tweet content for test","created_at":"10:00","favorite_count":2,"retweet_count":0,"reply_to":null}]"#,
    )
    .unwrap();
    let output = tempfile::tempdir().unwrap();

    let res = run_summary(&[], output.path(), Some(&base_url), None, &cfg);
    let err = res.expect_err("an empty list is refused, whatever the cache holds");
    assert!(err.to_string().contains("no tweets to summarise"), "{err}");
    assert_eq!(
        std::fs::read_dir(output.path()).unwrap().count(),
        0,
        "nothing written"
    );
    drop(env);
}

#[test]
#[serial]
/// No tweets, no cache and no collector: the summarizer must fail rather than
/// write an empty document that reads as "a quiet week on the timeline".
///
/// This test used to DELETE the developer's real
/// `~/.cache/twitter/debug_tweets.json` without restoring it, then shell out to
/// their actual Playwright scraper in the home checkout -- and assert
/// `res.is_err() || res.is_ok()`, which is true of every possible outcome.
fn test_run_summary_empty_fallback() {
    let env = TestEnv::new();
    let mut cfg = sandboxed_config(&env.root().join("cfg"));
    let empty = tempfile::tempdir().unwrap();
    cfg.twitter_cache_path = empty
        .path()
        .join("no-such-cache.json")
        .to_string_lossy()
        .into_owned();
    cfg.twitter_collector_dir = empty.path().to_string_lossy().into_owned();
    let output = tempfile::tempdir().unwrap();
    let dead = crate::dead_endpoint::DeadEndpoint::hold();

    let res = run_summary(&[], output.path(), Some(dead.url()), None, &cfg);
    assert!(
        res.is_err(),
        "an unreachable LLM with nothing to summarise must fail, not produce a document"
    );
    assert_eq!(
        std::fs::read_dir(output.path()).unwrap().count(),
        0,
        "a failed run must not leave a document behind that reads as a quiet timeline"
    );
    drop(env);
}

#[test]
#[serial]
fn test_run_summary_merges_thinking_into_analysis_section() {
    let env = TestEnv::new();
    let base_url = stub_server(
        r###"{"choices": [{"message": {"content": "## Executive Summary\nKey point\n\n## Topic\n- a point (@routine_user | 14:00)<thinking>why it matters</thinking>"}}]}"###,
    );
    let output = tempfile::tempdir().unwrap();
    let cfg = sandboxed_config(&env.root().join("cfg"));

    let res = run_summary(
        &[tweet(
            "routine_user",
            "Testing thinking merge with mock server",
            "14:00",
            1,
            0,
        )],
        output.path(),
        Some(&base_url),
        Some("mock-model"),
        &cfg,
    );
    let content = std::fs::read_to_string(res.expect("the stub answered")).unwrap();
    assert!(content.contains("## Analysis"), "{content}");
    assert!(content.contains("why it matters"), "{content}");
    drop(env);
}

#[test]
#[serial]
fn test_run_summary_fails_when_model_returns_unusable_summary() {
    let env = TestEnv::new();
    let base_url =
        stub_server(r#"{"choices": [{"message": {"content": "junk with no structure"}}]}"#);
    let output = tempfile::tempdir().unwrap();
    let cfg = sandboxed_config(&env.root().join("cfg"));

    let res = run_summary(
        &[tweet(
            "routine_user",
            "Testing critical-output failure",
            "14:00",
            1,
            0,
        )],
        output.path(),
        Some(&base_url),
        Some("mock-model"),
        &cfg,
    );
    let why = format!(
        "{:#}",
        res.expect_err("a critical-quality summary must fail, not be saved")
    );
    // The refused answer is kept for diagnosis, and the reason says where.
    let kept: Vec<_> = std::fs::read_dir(output.path().join("rejected"))
        .expect("a rejected/ directory")
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|e| e == "md"))
        .collect();
    // One per model the chain tried (the fixture chain has two), each with
    // the tweets it was shown beside it.
    assert_eq!(kept.len(), 2, "{kept:?}");
    for path in &kept {
        assert!(
            path.with_extension("json").is_file(),
            "{path:?} has no input"
        );
        let body = std::fs::read_to_string(path).unwrap();
        assert!(body.contains("junk with no structure"), "{body}");
        assert!(why.contains(&path.display().to_string()), "{why}");
    }
    drop(env);
}

/// The first tier runs through the load, run, release seam (ZT.OSAURUSLOAD):
/// the model is loaded before the summary request and the run ends with
/// `/health` showing nothing resident.
#[test]
#[serial]
fn the_osaurus_tier_loads_its_model_and_leaves_nothing_resident() {
    use crate::ztools::residency::fake::{Call, FakeOsaurus};
    let env = TestEnv::new();
    let fake = FakeOsaurus::start(CHAT_BODY);
    let output = tempfile::tempdir().unwrap();
    let cfg = sandboxed_config(&env.root().join("cfg"));
    let tweets = [tweet("routine_user", "Residency seam", "14:00", 3, 1)];
    run_summary(
        &tweets,
        output.path(),
        Some(&fake.url),
        Some("mock-model"),
        &cfg,
    )
    .expect("the fake answered");
    let calls = fake.calls();
    let load = calls
        .iter()
        .position(|c| *c == Call::Load("mock-model".into()));
    let chat = calls
        .iter()
        .position(|c| *c == Call::Chat("mock-model".into()));
    assert!(
        matches!((load, chat), (Some(l), Some(c)) if l < c),
        "the model must be loaded before it is asked: {calls:?}"
    );
    assert_eq!(fake.last_health(), Some(vec![]), "left resident: {calls:?}");
    drop(env);
}

/// ZT.TWGPULOCK: the embeddings and roster requests of a summary run used to
/// reach the server with nobody holding the machine-wide GPU lock (only the
/// per-model chat was inside it), so a run could land in the middle of another
/// session's measurement.
#[test]
#[serial]
fn a_summary_run_makes_no_request_outside_the_gpu_lock() {
    let env = TestEnv::new();
    let fake = crate::ztools::residency::fake::FakeOsaurus::start(CHAT_BODY);
    let output = tempfile::tempdir().unwrap();
    let cfg = sandboxed_config(&env.root().join("cfg"));

    run_summary(
        &[tweet("routine_user", "Locked summary run", "14:00", 3, 1)],
        output.path(),
        Some(&fake.url),
        Some("mock-model"),
        &cfg,
    )
    .expect("the stub answered, so the summary is written");

    assert!(
        fake.calls().len() > 3,
        "the run must have reached the server (embeddings, roster, load, chat): {:?}",
        fake.calls()
    );
    assert_eq!(
        fake.unlocked_requests(),
        Vec::<String>::new(),
        "every request of the run is made while the GPU lock is held: {:?}",
        fake.calls()
    );
    drop(env);
}

/// ZT.CHAINRELEASE: a model still resident after it FINISHED a summary keeps
/// that summary. `Route::ask` went through `with_model`, which made the
/// release error the call's error, so the chain filed a written summary as a
/// failed call, moved on, and the run wrote nothing (Osaurus kept raptor 30 s
/// past a run while `/health` said 0 s to its idle unload). The release fault
/// is said beside the summary, in the document.
#[test]
#[serial]
fn a_model_still_resident_after_its_summary_keeps_the_summary_and_says_why() {
    use crate::ztools::residency::fake::FakeOsaurus;
    let env = TestEnv::new();
    let fake = FakeOsaurus::keeping_loaded(CHAT_BODY);
    let output = tempfile::tempdir().unwrap();
    let cfg = sandboxed_config(&env.root().join("cfg"));
    let timing = crate::ztools::residency::Timing {
        release_grace: std::time::Duration::from_millis(200),
        settle: std::time::Duration::from_secs(5),
        ..crate::ztools::residency::Timing::default()
    };

    let path = run_summary_at(
        &[tweet("routine_user", "Kept summary", "14:00", 3, 1)],
        output.path(),
        Some(&fake.url),
        Some("mock-model"),
        &cfg,
        timing,
    )
    .expect("a finished summary is kept when its model outstays it");

    let content = std::fs::read_to_string(&path).unwrap();
    assert!(content.contains("## Section"), "{content}");
    assert!(
        content.contains("**Model:** mock-model") || content.contains("mock-model"),
        "{content}"
    );
    assert!(
        content.contains("still resident") && content.contains("Keep Model Loaded"),
        "the release fault is reported beside the summary: {content}"
    );
    drop(env);
}
