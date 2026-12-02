//! How refcheck talks to Osaurus: HTTP reads, and the one door to the CLI.
//!
//! The `osaurus` CLI probes the server for 0.5 s. When the server is busy and
//! misses that, the CLI decides the app is not running and has `LaunchServices`
//! open a SECOND Osaurus (`--launched-by-cli`); the 30-minute `models-refcheck`
//! did exactly that (ZT-4, 2026-11-12). So nothing here runs the CLI to READ:
//! the export and the model list are HTTP, and the verbs with no HTTP form
//! (`config plan`, `config apply`) go through [`run`], which refuses unless
//! `/health` answers within [`HEALTH_TIMEOUT`], ten times the CLI's own probe.
//!
//! Every request in this file is made under the GPU lock like every other ztools
//! request to the server (ZT.TWGPULOCK): each public function takes it.

use super::CmdOut;
use crate::ztools::residency::{self, Timing};
use anyhow::{Context, Result, bail};
use serde_json::Value;
use std::io::Read;
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// How long `/health` may take before the server counts as not answering.
const HEALTH_TIMEOUT: Duration = Duration::from_secs(5);
const READ_TIMEOUT: Duration = Duration::from_secs(30);
/// How long one osaurus CLI run may hold the GPU lock before it is killed
/// (ZT.DOORTIMEOUT): a hung `osaurus bench` held the lock for every other user
/// until killed by hand. A 3-run bench takes minutes, never this long.
pub const CLI_CEILING: Duration = Duration::from_mins(20);

fn get(url: &str, timeout: Duration) -> Result<reqwest::blocking::Response> {
    let resp = reqwest::blocking::Client::builder()
        .timeout(timeout)
        .build()?
        .get(url)
        .send()
        .with_context(|| format!("GET {url}"))?;
    if !resp.status().is_success() {
        bail!("GET {url} answered {}", resp.status());
    }
    Ok(resp)
}

/// Run `body` under the GPU lock; a lock another session holds past the wait is
/// an error, and `body` has not run.
fn under_lock<T>(label: &str, body: impl FnOnce() -> Result<T>) -> Result<T> {
    residency::locked(label, Timing::from_env(), body)?
}

fn url(base: &str, path: &str) -> String {
    format!("{}{path}", base.trim_end_matches('/'))
}

/// The Osaurus config export: `GET /admin/config/export?format=json` answers
/// `{"json": "<document>"}`, the document as text.
///
/// # Errors
///
/// When the server does not answer or the document is not JSON.
pub fn export(base: &str) -> Result<Value> {
    under_lock("ztools models refcheck: export", || export_now(base))
}

fn export_now(base: &str) -> Result<Value> {
    let u = url(base, "/admin/config/export?format=json");
    let wrapper: Value = get(&u, READ_TIMEOUT)?
        .json()
        .with_context(|| format!("{u} is not JSON"))?;
    let text = wrapper
        .get("json")
        .and_then(Value::as_str)
        .with_context(|| format!("{u} has no \"json\" field"))?;
    serde_json::from_str(text).context("osaurus config export is not JSON")
}

/// The ids of the installed models: `GET /v1/models`.
///
/// # Errors
///
/// When the server does not answer or the list has no `data` array.
pub fn models(base: &str) -> Result<Vec<String>> {
    under_lock("ztools models refcheck: model list", || models_now(base))
}

fn models_now(base: &str) -> Result<Vec<String>> {
    let u = url(base, "/v1/models");
    let body: Value = get(&u, READ_TIMEOUT)?
        .json()
        .with_context(|| format!("{u} is not JSON"))?;
    let data = body
        .get("data")
        .and_then(Value::as_array)
        .with_context(|| format!("{u} has no \"data\" list"))?;
    Ok(data
        .iter()
        .filter_map(|m| m.get("id").and_then(Value::as_str))
        .map(str::to_string)
        .collect())
}

/// Refuse, with the reason, unless `GET /health` answers 2xx in time. Taken only
/// inside [`run`], which holds the lock.
fn require_healthy(base: &str) -> Result<()> {
    get(&url(base, "/health"), HEALTH_TIMEOUT)
        .map(drop)
        .map_err(|e| {
            e.context(format!(
                "not running the osaurus CLI: the server at {base} does not answer /health within \
             {} s, and the CLI would open a second Osaurus app",
                HEALTH_TIMEOUT.as_secs()
            ))
        })
}

/// THE door to the `osaurus` CLI: check `/health`, then run `program args [file]`.
///
/// # Errors
///
/// When `/health` does not answer (the CLI is not run), or the program cannot be run.
pub fn run(base: &str, program: &Path, args: &[&str], file: Option<&Path>) -> Result<CmdOut> {
    run_as(
        "ztools models refcheck: osaurus CLI",
        base,
        program,
        args,
        file,
    )
}

/// [`run`], its GPU lock claim labelled `label` (the caller, as the lock's
/// holder line names it).
///
/// # Errors
///
/// As [`run`].
pub fn run_as(
    label: &str,
    base: &str,
    program: &Path,
    args: &[&str],
    file: Option<&Path>,
) -> Result<CmdOut> {
    run_as_within(label, base, program, args, file, CLI_CEILING)
}

/// [`run_as`] with the CLI's ceiling `ceiling` instead of [`CLI_CEILING`].
///
/// # Errors
///
/// As [`run`], and when the CLI outlives `ceiling`.
pub fn run_as_within(
    label: &str,
    base: &str,
    program: &Path,
    args: &[&str],
    file: Option<&Path>,
    ceiling: Duration,
) -> Result<CmdOut> {
    under_lock(label, || {
        require_healthy(base)?;
        run_now(program, args, file, ceiling)
    })
}

/// Run the CLI, killing it at `ceiling`; the error names the ceiling and the
/// command, so the caller's lock is released with a reason.
fn run_now(
    program: &Path,
    args: &[&str],
    file: Option<&Path>,
    ceiling: Duration,
) -> Result<CmdOut> {
    let mut cmd = Command::new(program);
    cmd.args(args);
    if let Some(f) = file {
        cmd.arg(f);
    }
    let line = std::iter::once(program.display().to_string())
        .chain(args.iter().map(|a| (*a).to_string()))
        .chain(file.map(|f| f.display().to_string()))
        .collect::<Vec<_>>()
        .join(" ");
    let mut child = cmd
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .with_context(|| format!("cannot run {}", program.display()))?;
    let stdout = drain(child.stdout.take());
    let stderr = drain(child.stderr.take());
    let deadline = Instant::now() + ceiling;
    let status = loop {
        if let Some(status) = child
            .try_wait()
            .with_context(|| format!("waiting for {line}"))?
        {
            break status;
        }
        if Instant::now() >= deadline {
            // Kill and reap; the readers end with the pipes and are not joined.
            let _ = child.kill();
            let _ = child.wait();
            bail!(
                "osaurus CLI timed out after {} s and was killed: {line}",
                ceiling.as_secs()
            );
        }
        std::thread::sleep(Duration::from_millis(50));
    };
    let mut text = stdout.join().unwrap_or_default();
    text.push_str(&stderr.join().unwrap_or_default());
    Ok(CmdOut {
        code: status.code().unwrap_or(-1),
        text,
    })
}

/// Read a pipe to its end on its own thread, so a chatty CLI never blocks on a
/// full pipe while the ceiling is watched.
pub(super) fn drain(pipe: Option<impl Read + Send + 'static>) -> std::thread::JoinHandle<String> {
    std::thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(mut p) = pipe {
            let _ = p.read_to_end(&mut buf);
        }
        String::from_utf8_lossy(&buf).into_owned()
    })
}
