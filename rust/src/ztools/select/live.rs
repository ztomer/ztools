//! The real machine behind [`Night`].
//!
//! The scout over the HF Hub and Osaurus's HTTP `/health`, downloads over HTTPS (never the Osaurus CLI), the eval as
//! `ztools model-eval` (which takes the GPU lock and loads through the
//! residency seam), and a ledger that names every directory this job staged.

use super::nightly::{Night, Nominee, Staged};
use crate::ztools::eval::report::{HistoryEntry, load_history_entries};
use crate::ztools::eval::task_fingerprint::TaskIdentities;
use crate::ztools::scout::rules::File;
use crate::ztools::scout::{self, Feed, Live, Local};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// This Mac.
pub struct LiveNight {
    /// The HF Hub base, `https://huggingface.co` live.
    pub hf: String,
    pub osaurus_url: String,
    pub slots: BTreeMap<String, String>,
    pub current: TaskIdentities,
    /// `~/MLXModels`.
    pub models_root: PathBuf,
    /// `~/.local/state/ztools/models`.
    pub state_dir: PathBuf,
    /// The `ztools` binary that runs the eval.
    pub exe: PathBuf,
    /// The installed Osaurus version: a candidate recorded unloadable on it
    /// is not loaded again until it changes.
    pub osaurus_version: Option<String>,
    /// The `osaurus` CLI, run only through the health-checked door
    /// ([`crate::ztools::refcheck::door`]) for `osaurus bench`.
    pub osaurus: PathBuf,
}

/// The prompt size the think floor is read at (LM.DESIGN D4: decode at 8k).
pub const BENCH_PROMPT_TOKENS: u64 = 8192;

/// The decode rate `osaurus bench --json` recorded at `prompt_tokens`: the
/// first object anywhere in `doc` that names that prompt size (as
/// `target_prompt_tokens` or `prompt_tokens`) and carries `decode_tps`.
///
/// # Errors
/// When no such row is in `doc`, or its rate is not a finite positive number:
/// an unread floor must never read as a pass.
pub fn decode_tps_at(doc: &serde_json::Value, prompt_tokens: u64) -> Result<f64, String> {
    use serde_json::Value;
    fn find(v: &Value, want: u64) -> Option<&Value> {
        match v {
            Value::Object(o) => {
                let size = o
                    .get("target_prompt_tokens")
                    .or_else(|| o.get("prompt_tokens"))
                    .and_then(Value::as_u64);
                if size == Some(want)
                    && let Some(d) = o.get("decode_tps")
                {
                    return Some(d);
                }
                o.values().find_map(|c| find(c, want))
            }
            Value::Array(a) => a.iter().find_map(|c| find(c, want)),
            _ => None,
        }
    }
    let d = find(doc, prompt_tokens)
        .ok_or_else(|| format!("no decode_tps row at {prompt_tokens} prompt tokens"))?;
    match d.as_f64() {
        Some(t) if t.is_finite() && t > 0.0 => Ok(t),
        _ => Err(format!("decode_tps at {prompt_tokens} reads {d}")),
    }
}

impl LiveNight {
    /// The ledger directory of one staged repo.
    #[must_use]
    pub fn ledger_dir(&self, repo: &str) -> PathBuf {
        self.state_dir.join("staged").join(repo.replace('/', "--"))
    }

    /// Where a repo's weights go.
    #[must_use]
    pub fn model_dir(&self, repo: &str) -> PathBuf {
        self.models_root.join(repo)
    }

    /// The autoswitch paths whose state is this night's.
    #[must_use]
    pub fn switch_paths(&self) -> crate::ztools::autoswitch::Paths {
        crate::ztools::autoswitch::Paths {
            state: self.state_dir.clone(),
            ..crate::ztools::autoswitch::Paths::under(&self.home())
        }
    }

    /// The home the models root hangs off (`~/MLXModels`).
    fn home(&self) -> PathBuf {
        self.models_root
            .parent()
            .map_or_else(|| PathBuf::from("."), Path::to_path_buf)
    }

    /// A switched-in candidate is no longer staged: its ledger moves to
    /// `switched/`, so the next night neither re-evaluates nor deletes it,
    /// and it stays this job's own directory.
    ///
    /// # Errors
    /// When the ledger cannot be moved.
    pub fn unstage(&self, repo: &str) -> std::io::Result<()> {
        let from = self.ledger_dir(repo);
        let to = self
            .state_dir
            .join("switched")
            .join(repo.replace('/', "--"));
        std::fs::create_dir_all(self.state_dir.join("switched"))?;
        std::fs::rename(from, to)
    }

    /// Why `name` (a repo id or its short name) is not to be loaded: it
    /// failed to load on this Osaurus, the rule rejected it and nothing that
    /// rested on has changed, or its canary bar is still running.
    #[must_use]
    pub fn excluded(&self, name: &str) -> Option<String> {
        if let Some(why) =
            super::unloadable::why(&self.state_dir, name, self.osaurus_version.as_deref())
        {
            return Some(why);
        }
        let now = super::rejected::Now {
            revision: &|repo| self.hub_revision(repo),
            osaurus: self.osaurus_version.as_deref(),
            slots: &self.slots,
            current: &self.current,
        };
        if let Some(why) = super::rejected::why(&self.state_dir, name, &now) {
            return Some(why);
        }
        let (now, _) = crate::ztools::autoswitch::clock();
        let short = crate::ztools::refcheck::short_name(name);
        match crate::ztools::autoswitch::Ledger::load(&self.switch_paths()) {
            Ok(ledger) => ledger.bar(&short, now),
            Err(e) => Some(super::verdicts::unreadable(&e.to_string())),
        }
    }

    /// The directories this job staged for `model` and then switched in:
    /// its weights and its ledger. `None` when it staged none of them.
    #[must_use]
    pub fn owned_dirs(&self, model: &str) -> Option<Vec<PathBuf>> {
        let switched = self.state_dir.join("switched");
        read_ledgers(&switched)
            .into_iter()
            .find(|s| s.model == model)
            .map(|s| {
                vec![
                    self.model_dir(&s.repo),
                    switched.join(s.repo.replace('/', "--")),
                ]
            })
    }

    /// The repo's current commit on the Hub, from its model card.
    #[must_use]
    pub fn hub_revision(&self, repo: &str) -> Option<String> {
        let card = self.feed().get(&scout::feeds::model_key(repo)).ok()?;
        Some(card.get("sha")?.as_str()?.to_string())
    }

    fn partial(&self, repo: &str) -> PathBuf {
        self.models_root.join(format!("{repo}.partial"))
    }

    fn feed(&self) -> Live {
        Live {
            hf: self.hf.clone(),
            osaurus_url: self.osaurus_url.clone(),
            record: None,
        }
    }

    /// Record `staged` before any byte lands, so a crashed night's directory
    /// is still this job's to delete.
    ///
    /// # Errors
    /// When the ledger cannot be written.
    pub fn write_ledger(&self, staged: &Staged) -> std::io::Result<()> {
        let dir = self.ledger_dir(&staged.repo);
        std::fs::create_dir_all(&dir)?;
        let text = serde_json::to_string_pretty(staged).map_err(std::io::Error::other)?;
        std::fs::write(dir.join("ledger.json"), text + "\n")
    }
}

/// The first candidate that passes every filter but disk and is not
/// `excluded` (unloadable here, or barred), and the slots it is a candidate for.
#[must_use]
pub fn first_nominee(p: &scout::Proposal, excluded: &dyn Fn(&str) -> bool) -> Option<Nominee> {
    let ok = |c: &&scout::Candidate| {
        !excluded(&c.repo)
            && c.provenance.passed()
            && c.format.as_ref().is_some_and(scout::Check::passed)
            && c.fit.as_ref().is_some_and(scout::Check::passed)
    };
    let repo = p
        .incumbents
        .iter()
        .flat_map(|i| &i.candidates)
        .find(ok)?
        .repo
        .clone();
    let slots = p
        .incumbents
        .iter()
        .filter(|i| i.candidates.iter().any(|c| c.repo == repo))
        .flat_map(|i| i.slots.clone())
        .collect();
    Some(Nominee { repo, slots })
}

fn fetch_to(url: &str, dest: &Path) -> Result<(), String> {
    if let Some(dir) = dest.parent() {
        std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    }
    let client = reqwest::blocking::Client::builder()
        .timeout(None)
        .build()
        .map_err(|e| e.to_string())?;
    let mut resp = client
        .get(url)
        .send()
        .and_then(reqwest::blocking::Response::error_for_status)
        .map_err(|e| e.to_string())?;
    let mut out = std::fs::File::create(dest).map_err(|e| e.to_string())?;
    resp.copy_to(&mut out).map_err(|e| e.to_string())?;
    Ok(())
}

impl Night for LiveNight {
    fn now(&self) -> f64 {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0.0, |d| d.as_secs_f64())
    }

    fn date(&self) -> String {
        jiff::ZonedDateTime::now().strftime("%Y-%m-%d").to_string()
    }

    fn free_bytes(&self) -> Option<u64> {
        scout::local::free_bytes(&self.models_root)
    }

    fn staged(&self) -> Vec<Staged> {
        read_ledgers(&self.state_dir.join("staged"))
    }

    fn nominate(&mut self) -> Result<Option<Nominee>, String> {
        let p = scout::scout(&self.feed(), &Local::from_home(self.slots.clone()));
        Ok(first_nominee(&p, &|repo| self.excluded(repo).is_some()))
    }

    fn files(&mut self, repo: &str) -> Result<Vec<File>, String> {
        let rows = self.feed().get(&scout::feeds::tree_key(repo))?;
        Ok(rows
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|f| {
                Some(File {
                    path: f.get("path")?.as_str()?.to_string(),
                    size: f.get("size")?.as_u64()?,
                })
            })
            .collect())
    }

    fn download(&mut self, staged: &Staged, files: &[File]) -> Result<(), String> {
        self.write_ledger(staged).map_err(|e| e.to_string())?;
        let partial = self.partial(&staged.repo);
        for f in files {
            let url = format!("{}/{}/resolve/main/{}", self.hf, staged.repo, f.path);
            fetch_to(&url, &partial.join(&f.path))?;
        }
        std::fs::rename(&partial, self.model_dir(&staged.repo)).map_err(|e| e.to_string())
    }

    fn eval(&mut self, model: &str, tasks: &[String]) -> Result<(), String> {
        use std::io::BufRead as _;
        let mut child = std::process::Command::new(&self.exe)
            .args(["model-eval", "--model", model, "--suite", "full", "--task"])
            .arg(tasks.join(","))
            .stdin(std::process::Stdio::null())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .map_err(|e| e.to_string())?;
        // Its stderr still reaches ours, and its last line is the reason a
        // failed eval gives: "exited 1" alone named nothing (LM.INCUMBENTFAIL).
        let mut last = String::new();
        if let Some(err) = child.stderr.take() {
            for line in std::io::BufReader::new(err).lines().map_while(Result::ok) {
                eprintln!("{line}");
                if !line.trim().is_empty() {
                    last = line.trim().to_string();
                }
            }
        }
        let status = child.wait().map_err(|e| e.to_string())?;
        if status.success() {
            Ok(())
        } else if last.is_empty() {
            Err(format!("model-eval exited {status}"))
        } else {
            Err(format!("model-eval exited {status}: {last}"))
        }
    }

    fn bench(&mut self, model: &str) -> Result<f64, String> {
        let file = tempfile::Builder::new()
            .prefix("ztools-bench-")
            .suffix(".json")
            .tempfile_in(&self.state_dir)
            .map_err(|e| format!("bench file in {}: {e}", self.state_dir.display()))?;
        let tokens = BENCH_PROMPT_TOKENS.to_string();
        let out = crate::ztools::refcheck::door::run_as(
            "ztools models nightly: osaurus bench",
            &self.osaurus_url,
            &self.osaurus,
            &[
                "bench",
                "--model",
                model,
                "--prompt-tokens",
                &tokens,
                "--runs",
                "3",
                "--json",
            ],
            Some(file.path()),
        )
        .map_err(|e| format!("{e:#}"))?;
        if out.code != 0 {
            let last = out.text.lines().rev().find(|l| !l.trim().is_empty());
            return Err(format!(
                "osaurus bench exited {}: {}",
                out.code,
                last.unwrap_or("no output").trim()
            ));
        }
        let text = std::fs::read_to_string(file.path()).map_err(|e| e.to_string())?;
        let doc: serde_json::Value =
            serde_json::from_str(&text).map_err(|e| format!("bench JSON: {e}"))?;
        decode_tps_at(&doc, BENCH_PROMPT_TOKENS)
    }

    fn history(&self) -> BTreeMap<String, Vec<HistoryEntry>> {
        load_history_entries(None)
    }

    fn current(&self) -> TaskIdentities {
        self.current.clone()
    }

    fn slots(&self) -> BTreeMap<String, String> {
        self.slots.clone()
    }

    fn delete(&mut self, staged: &Staged) -> Result<(), String> {
        delete_staged(self, staged)
    }

    fn barred(&self, model: &str) -> Option<String> {
        self.excluded(model)
    }

    fn reject(&mut self, staged: &Staged, why: &str) -> Result<(), String> {
        let rec = super::unloadable::Unloadable {
            model: staged.model.clone(),
            osaurus: self.osaurus_version.clone(),
            date: self.date(),
            why: why.to_string(),
        };
        super::unloadable::record(&self.state_dir, &staged.repo, rec).map_err(|e| e.to_string())
    }

    fn reject_by_rule(&mut self, staged: &Staged, why: &str) -> Result<(), String> {
        let rec = super::rejected::Rejected {
            model: staged.model.clone(),
            revision: staged.revision.clone(),
            osaurus: self.osaurus_version.clone(),
            slots: super::rejected::basis(&self.current, &self.slots, &staged.slots),
            date: self.date(),
            why: why.to_string(),
        };
        super::rejected::record(&self.state_dir, &staged.repo, rec).map_err(|e| e.to_string())
    }

    fn revision(&mut self, repo: &str) -> Option<String> {
        self.hub_revision(repo)
    }

    fn osaurus_answers(&self) -> Result<(), String> {
        // The scout's own /health read, which takes the GPU lock itself.
        self.feed().get(scout::feeds::HEALTH).map(|_| ())
    }
}

/// Every ledger under `dir`.
#[must_use]
pub fn read_ledgers(dir: &Path) -> Vec<Staged> {
    let mut out: Vec<Staged> = std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|e| std::fs::read_to_string(e.path().join("ledger.json")).ok())
        .filter_map(|t| serde_json::from_str(&t).ok())
        .collect();
    out.sort_by(|a: &Staged, b| a.repo.cmp(&b.repo));
    out
}

/// `rm -rf` a staged candidate: only when its ledger is on disk, so a model
/// the owner installed is never this job's to delete.
///
/// # Errors
/// When there is no ledger for it, or a removal fails.
pub fn delete_staged(night: &LiveNight, staged: &Staged) -> Result<(), String> {
    let ledger = night.ledger_dir(&staged.repo);
    if !ledger.join("ledger.json").is_file() {
        return Err(format!(
            "{}: no ledger, not staged by this job",
            staged.repo
        ));
    }
    for dir in [night.model_dir(&staged.repo), night.partial(&staged.repo)] {
        if dir.exists() {
            std::fs::remove_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        }
    }
    std::fs::remove_dir_all(&ledger).map_err(|e| format!("{}: {e}", ledger.display()))
}
