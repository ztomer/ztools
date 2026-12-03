//! CLI dispatch tests for the ztools subcommands: `twitter-summarize`,
//! `image-renamer` and `model-eval`.
//!
//! These commands talk to a local LLM and a web search endpoint, so each test
//! stands up a stub HTTP server on a free port and points the `--config` TOML
//! at it. `HOME` is redirected too: the summarizer writes into `~/Documents`
//! and reads `~/.cache`, and a test must never touch either of those for real.
//!
//! Ported from `routines/tests/cli_dispatch_ztools.rs` when the ztools modules
//! moved into their own crate. The config seam changed from routines'
//! `ROUTINES_HOME` + `[ztools]` block to this binary's `--config` flag.
//!
//! The `thread::sleep` each stub used to take after `bind` was a guess about the
//! serving thread's scheduling; all three are now `support::await_stub`, which
//! waits for the condition a client actually needs -- a completed handshake --
//! under a deadline that names what never happened. The sandbox helpers are in
//! `support` because the refusal and drain suites need the same ones, and one
//! copy of "a private HOME" is one thing to get right.

// Refuse a stale build of this file (ZT.MTIMECLASS).
ztools::built_from_disk!();

#[path = "support/mod.rs"]
mod support;
// See `eval_runner.rs`: the shared module's items are reachable API of this
// test binary, so one consumer not needing one is not dead code.
pub use support::*;

use std::fs;
use std::process::Command;

/// The summarizer's `[fallback]` policy is data the binary refuses to run
/// without; a fake HOME has no checkout, so the test ships one and points the
/// config at it. Returns the config line to append.
fn write_twitter_policy(home: &std::path::Path) -> String {
    let path = home.join("twitter.toml");
    fs::write(
        &path,
        "[fallback]\nmodels = [\"foundation\"]\npreferred = [\"foundation\", \"qwen\", \"gemma\"]\n",
    )
    .unwrap();
    format!("twitter_config_paths = [\"{}\"]\n", path.display())
}

fn stdout_of(out: &std::process::Output) -> String {
    assert!(
        out.status.success(),
        "command failed — stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).into_owned()
}

/// The recording Osaurus fake answering every request with `body`, `/health`
/// and the load included.
fn osaurus_fake(body: &str) -> ztools::ztools::residency::fake::FakeOsaurus {
    use ztools::ztools::residency::fake::{FakeOsaurus, Spec};
    FakeOsaurus::serve(Spec {
        models: body.to_string(),
        embeddings: body.to_string(),
        ..Spec::chat(body)
    })
}

fn port_of(fake: &ztools::ztools::residency::fake::FakeOsaurus) -> u16 {
    fake.url.rsplit(':').next().unwrap().parse().unwrap()
}

/// Some model was loaded before the first completion that named it, and the
/// last `/health` showed nothing resident.
fn assert_loaded_then_released(fake: &ztools::ztools::residency::fake::FakeOsaurus) {
    use ztools::ztools::residency::fake::Call;
    let calls = fake.calls();
    let load = calls.iter().position(|c| matches!(c, Call::Load(_)));
    let chat = calls.iter().position(|c| matches!(c, Call::Chat(_)));
    assert!(
        matches!((load, chat), (Some(l), Some(c)) if l < c),
        "the model must be loaded before it is asked: {calls:?}"
    );
    assert_eq!(fake.last_health(), Some(vec![]), "left resident: {calls:?}");
}

const LLM_TEXT: &str = r###"{"choices":[{"message":{"content":"## Highlights\n- one thing happened\n- another thing happened\n- a third thing happened"}}]}"###;

/// The summarizer's stub answer: one bullet per input tweet, each citing its
/// tweet as `(@handle | timestamp)`, so the quality gate passes it. (`LLM_TEXT`
/// above, three uncited bullets, is what the gate exists to reject.)
const TWITTER_LLM_TEXT: &str = r###"{"choices":[{"message":{"content":"## Highlights\n- The new API launched (@john_doe | 2026-08-01)\n- Early users report it is fast (@jane_smith | 2026-08-02)"}}]}"###;

/// A `--json` run summarises and copies to `--md-out`, and does NOT write the
/// production store: only a live fetch does. A two-tweet `--json` fixture run
/// once became the summary the dashboard showed (2026-10-09).
#[test]
fn twitter_summarize_writes_a_summary_and_an_md_copy() {
    let home = fresh("twitter");
    // The Osaurus fake, not the plain stub: the summarizer's tier loads its
    // model and waits for `/health` to show it gone (ZT.OSAURUSLOAD).
    let fake = ztools::ztools::residency::fake::FakeOsaurus::start(TWITTER_LLM_TEXT);
    let port: u16 = fake.url.rsplit(':').next().unwrap().parse().unwrap();
    write_config(
        &home,
        &format!(
            "osaurus_url = \"http://127.0.0.1:{port}\"\nllm_timeout_secs = 10\n{}",
            write_twitter_policy(&home)
        ),
    );

    let tweets = home.join("tweets.json");
    fs::write(
        &tweets,
        r#"[{"screen_name":"john_doe","text":"Just launched the new API!",
             "created_at":"2026-08-01","favorite_count":10,"retweet_count":2,"reply_to":null},
           {"screen_name":"jane_smith","text":"The new API is incredibly fast.",
             "created_at":"2026-08-02","favorite_count":5,"retweet_count":1,"reply_to":null}]"#,
    )
    .unwrap();

    let md_out = home.join("summary-copy.md");
    let out = Command::new(bin())
        .env("HOME", &home)
        .arg("--config")
        .arg(home.join("ztools.toml"))
        .arg("twitter-summarize")
        .arg("--json")
        .arg(&tweets)
        .arg("--md-out")
        .arg(&md_out)
        .arg("--model")
        .arg("stub-model")
        .output()
        .unwrap();

    let stdout = stdout_of(&out);
    assert!(stdout.contains("twitter summary generated at"), "{stdout}");
    assert!(stdout.contains("copy saved to"), "{stdout}");
    assert!(
        stdout.contains("not a production summary"),
        "a --json run must say it is not a production run: {stdout}"
    );
    assert!(md_out.exists(), "--md-out copy was not written");

    let doc = fs::read_to_string(&md_out).unwrap();
    assert!(doc.contains("Twitter Timeline Summary"), "{doc}");
    assert!(doc.contains("2 fetched"), "both tweets should count: {doc}");
    assert!(doc.contains("Highlights"), "LLM body missing: {doc}");
    assert!(
        doc.contains("stub-model"),
        "the --model override should reach the document: {doc}"
    );
    assert!(
        !home.join("Documents/twitter_summaries").exists(),
        "a --json run wrote the production store, which the dashboard reads as the latest summary"
    );
    assert_eq!(
        fake.loads(),
        vec!["stub-model".to_string()],
        "{:?}",
        fake.calls()
    );
    assert_eq!(
        fake.last_health(),
        Some(vec![]),
        "left resident: {:?}",
        fake.calls()
    );
}

/// The renamer's model is loaded before it is asked and released after
/// (ZT.OSAURUSLOAD).
#[test]
fn image_renamer_loads_its_model_and_leaves_nothing_resident() {
    let home = fresh("img-residency");
    let fake = osaurus_fake(
        r#"{"choices":[{"message":{"content":"sunny_beach_holiday"},"finish_reason":"stop"}]}"#,
    );
    write_config(
        &home,
        &format!(
            "osaurus_url = \"{}\"\nimage_renamer_model = \"namer-model\"\n",
            fake.url
        ),
    );
    let pics = home.join("pics");
    fs::create_dir_all(&pics).unwrap();
    fs::write(pics.join("My Vacation Photo.PNG"), b"x").unwrap();
    let out = ztool(&home)
        .arg("image-renamer")
        .arg(&pics)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_loaded_then_released(&fake);
}

#[test]
fn image_renamer_dry_run_proposes_names_without_touching_files() {
    let home = fresh("img-dry");
    write_config(&home, "osaurus_url = \"http://127.0.0.1:1\"\n");
    let pics = home.join("pics");
    fs::create_dir_all(&pics).unwrap();
    fs::write(pics.join("My Vacation Photo.PNG"), b"x").unwrap();
    fs::write(pics.join("notes.txt"), b"not an image").unwrap();

    let stdout = stdout_of(
        &ztool(&home)
            .arg("image-renamer")
            .arg(&pics)
            .output()
            .unwrap(),
    );
    assert!(stdout.contains("DRY-RUN"), "{stdout}");
    assert!(stdout.contains("1 file processed"), "{stdout}");
    assert!(stdout.contains("my_vacation_photo.png"), "{stdout}");
    assert!(
        pics.join("My Vacation Photo.PNG").exists(),
        "a dry run must not rename anything"
    );
}

#[test]
fn image_renamer_apply_renames_the_files() {
    let home = fresh("img-apply");
    write_config(&home, "osaurus_url = \"http://127.0.0.1:1\"\n");
    let pics = home.join("pics");
    fs::create_dir_all(&pics).unwrap();
    fs::write(pics.join("Beach Day.JPG"), b"x").unwrap();

    let stdout = stdout_of(
        &ztool(&home)
            .arg("image-renamer")
            .arg(&pics)
            .arg("--apply")
            .output()
            .unwrap(),
    );
    assert!(stdout.contains("APPLIED"), "{stdout}");
    assert!(pics.join("beach_day.jpg").exists(), "file was not renamed");
    assert!(!pics.join("Beach Day.JPG").exists(), "old name still there");
}

/// An empty directory is not an error: nothing to name, so it reports the
/// no-op and exits cleanly.
#[test]
fn image_renamer_dry_run_on_empty_dir() {
    let home = fresh("img-empty");
    write_config(&home, "osaurus_url = \"http://127.0.0.1:1\"\n");
    let pics = home.join("pics");
    fs::create_dir_all(&pics).unwrap();

    let stdout = stdout_of(
        &ztool(&home)
            .arg("image-renamer")
            .arg(&pics)
            .output()
            .unwrap(),
    );
    assert!(stdout.contains("0 files processed"), "{stdout}");
    assert!(stdout.contains("DRY-RUN"), "{stdout}");
}

/// `model-eval` defaults to `all`, which goes through model discovery first.
/// Every other test passes an explicit model and skips that branch entirely.
#[test]
fn model_eval_all_evaluates_every_discovered_model() {
    let home = fresh("model-eval-all");
    let fake = {
        use ztools::ztools::residency::fake::{FakeOsaurus, Spec};
        FakeOsaurus::serve(Spec {
            models: r#"{"data":[{"id":"stub-a"},{"id":"foundation-skip"}]}"#.to_string(),
            ..Spec::chat(LLM_TEXT)
        })
    };
    let port = port_of(&fake);

    write_config(
        &home,
        &format!(
            "osaurus_url = \"http://127.0.0.1:{port}\"\n\
             llm_timeout_secs = 10\nllm_quick_timeout_secs = 5\n"
        ),
    );

    let stdout = stdout_of(&ztool(&home).arg("model-eval").output().unwrap());
    assert!(stdout.contains("Model Quality Evaluation"), "{stdout}");
    assert!(stdout.contains("stub-a"), "{stdout}");
    assert!(
        !stdout.contains("foundation-skip"),
        "foundation models must be filtered out of discovery: {stdout}"
    );
    assert_eq!(
        fake.loads(),
        vec!["stub-a".to_string()],
        "{:?}",
        fake.calls()
    );
    assert_loaded_then_released(&fake);
}

#[test]
fn all_subcommands_and_aliases_support_version_flags() {
    let subcommands = [
        "twitter-summarize",
        "image-renamer",
        "model-eval",
        "eval-signals",
    ];
    let expected_version = env!("CARGO_PKG_VERSION");

    for sub in subcommands {
        let out_long = Command::new(bin())
            .arg(sub)
            .arg("--version")
            .output()
            .unwrap();
        let stdout_long = stdout_of(&out_long);
        assert!(
            stdout_long.contains(expected_version),
            "{sub} --version failed: {stdout_long}"
        );

        let out_short = Command::new(bin()).arg(sub).arg("-V").output().unwrap();
        let stdout_short = stdout_of(&out_short);
        assert!(
            stdout_short.contains(expected_version),
            "{sub} -V failed: {stdout_short}"
        );
    }

    let top_out = Command::new(bin()).arg("--version").output().unwrap();
    let top_stdout = stdout_of(&top_out);
    assert!(
        top_stdout.contains(expected_version),
        "ztools --version failed: {top_stdout}"
    );
}
