//! LM.MEASUREINERT: the think decode floor is read from `osaurus bench`, run
//! through the health-checked door. A stub `osaurus` stands in for the CLI and a
//! stub server answers `/health`, so the three outcomes the night acts on -- a
//! parsed decode rate, a failed bench named by its last line, and JSON that is
//! not a bench -- are facts about this code, not about the installed Osaurus.

use super::live::{BENCH_PROMPT_TOKENS, LiveNight};
use super::nightly::Night;
use super::nightly_tests::live;
use crate::test_env::TestEnv;
use serial_test::serial;
use std::io::{Read, Write};
use std::path::Path;

/// A server that answers every request `200 {}`: `/health` is all the door reads.
fn healthy() -> String {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    std::thread::spawn(move || {
        for mut stream in listener.incoming().flatten() {
            let mut buf = [0u8; 4096];
            let _ = stream.read(&mut buf);
            let _ = stream.write_all(
                b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}",
            );
        }
    });
    url
}

/// A night whose `osaurus` is a stub running `body`; the stub logs its argv to
/// `argv.log`, and `$out` is the file the door hands it (its last argument).
fn night_with_stub(dir: &Path, body: &str) -> LiveNight {
    use std::os::unix::fs::PermissionsExt;
    let stub = dir.join("osaurus");
    std::fs::write(
        &stub,
        format!(
            "#!/bin/sh\necho \"$@\" > \"{}\"\nfor a; do out=$a; done\n{body}\n",
            dir.join("argv.log").display()
        ),
    )
    .unwrap();
    std::fs::set_permissions(&stub, std::fs::Permissions::from_mode(0o755)).unwrap();
    let mut night = live(dir);
    std::fs::create_dir_all(&night.state_dir).unwrap();
    night.osaurus_url = healthy();
    night.osaurus = stub;
    night
}

#[test]
#[serial]
fn a_bench_that_writes_its_json_is_read_at_the_think_prompt_size() {
    let _env = TestEnv::new();
    let dir = tempfile::tempdir().unwrap();
    let doc = format!(
        r#"{{"rows":[{{"target_prompt_tokens":512,"decode_tps":99.0}},{{"target_prompt_tokens":{BENCH_PROMPT_TOKENS},"decode_tps":42.5}}]}}"#
    );
    let mut night = night_with_stub(dir.path(), &format!("printf '%s' '{doc}' > \"$out\""));
    assert_eq!(night.bench("m-4bit"), Ok(42.5));
    let argv = std::fs::read_to_string(dir.path().join("argv.log")).unwrap();
    assert!(
        argv.starts_with(&format!(
            "bench --model m-4bit --prompt-tokens {BENCH_PROMPT_TOKENS} --runs 3 --json "
        )),
        "{argv}"
    );
}

#[test]
#[serial]
fn a_failed_bench_is_an_error_naming_its_last_line() {
    let _env = TestEnv::new();
    let dir = tempfile::tempdir().unwrap();
    let mut night = night_with_stub(
        dir.path(),
        "echo loading; echo 'model m-4bit not found' >&2; echo >&2; exit 3",
    );
    assert_eq!(
        night.bench("m-4bit"),
        Err("osaurus bench exited 3: model m-4bit not found".to_string())
    );
    let mut silent = night_with_stub(dir.path(), "exit 4");
    assert_eq!(
        silent.bench("m-4bit"),
        Err("osaurus bench exited 4: no output".to_string())
    );
}

#[test]
#[serial]
fn a_bench_whose_file_is_not_json_is_an_error_not_a_rate() {
    let _env = TestEnv::new();
    let dir = tempfile::tempdir().unwrap();
    let mut night = night_with_stub(dir.path(), "printf 'not json' > \"$out\"");
    let err = night.bench("m-4bit").unwrap_err();
    assert!(err.starts_with("bench JSON: "), "{err}");
}

#[test]
#[serial]
fn a_bench_the_door_refuses_is_an_error_not_a_rate() {
    let _env = TestEnv::new();
    let dir = tempfile::tempdir().unwrap();
    let mut night = night_with_stub(dir.path(), "exit 0");
    night.osaurus_url = "http://127.0.0.1:9".into();
    let err = night.bench("m-4bit").unwrap_err();
    assert!(err.contains("does not answer /health"), "{err}");
    assert!(!dir.path().join("argv.log").exists(), "the stub ran");
}

#[test]
#[serial]
fn a_bench_with_nowhere_to_write_its_json_is_an_error_and_never_runs() {
    let _env = TestEnv::new();
    let dir = tempfile::tempdir().unwrap();
    let mut night = night_with_stub(dir.path(), "exit 0");
    std::fs::remove_dir(&night.state_dir).unwrap();
    std::fs::write(&night.state_dir, "a file, not the state directory").unwrap();
    let err = night.bench("m-4bit").unwrap_err();
    assert!(err.starts_with("bench file in "), "{err}");
    assert!(!dir.path().join("argv.log").exists(), "the stub ran");
}
