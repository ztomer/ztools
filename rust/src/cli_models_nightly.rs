//! `ztools models nightly [--replay]` (LM.SELECT).

use anyhow::Result;
use std::collections::BTreeMap;
use std::path::Path;

use crate::cli::Exit;
use crate::config::ZtoolsConfig;
use crate::ztools::eval::task_fingerprint::TaskIdentities;
use crate::ztools::select::live::LiveNight;
use crate::ztools::select::nightly::{self, Outcome, findings_line};
use crate::ztools::select::{ReplayInput, Rule, replay as run_replay};

fn home() -> std::path::PathBuf {
    dirs::home_dir().unwrap_or_else(|| ".".into())
}

/// The installed models by short name, plus `foundation`, which Osaurus serves
/// without a directory.
fn installed_names(root: &Path) -> Vec<String> {
    let mut out: Vec<String> = crate::ztools::scout::local::installed(root)
        .iter()
        .map(|i| crate::ztools::refcheck::short_name(&i.repo))
        .collect();
    out.push("foundation".into());
    out.sort();
    out.dedup();
    out
}

/// Replay the rule; exit 1 unless it reproduces `[best_models]`.
///
/// It prints each slot's decision, every alternative the rule admits or
/// rejects, and how many models (and whole tables) it admits per slot; an
/// ambiguous slot is reported, not fatal.
///
/// # Errors
/// An [`Exit`] when the replay does not reproduce, or a fixture is unreadable.
pub fn replay(
    record: Option<&Path>,
    fixture: Option<&Path>,
    best: &BTreeMap<String, String>,
    current: &TaskIdentities,
) -> Result<()> {
    let input: ReplayInput = if let Some(path) = fixture {
        serde_json::from_str(&std::fs::read_to_string(path)?)?
    } else {
        ReplayInput {
            history: crate::ztools::eval::report::load_history_entries(None),
            current: current.clone(),
            installed: installed_names(&home().join("MLXModels")),
            best_models: best.clone(),
        }
    };
    if let Some(path) = record {
        std::fs::write(path, serde_json::to_string_pretty(&input)? + "\n")?;
    }
    let r = run_replay(&input, &Rule::DESIGN);
    for line in r.lines() {
        println!("{line}");
    }
    if r.reproduces(&input.best_models) {
        println!("✓ the replay reproduces [best_models]");
        Ok(())
    } else {
        Err(Exit {
            code: 1,
            reason: "the replay does not reproduce [best_models]".into(),
        }
        .into())
    }
}

/// Run one night and append its findings line.
///
/// # Errors
/// An [`Exit`] when the night failed.
pub fn night(
    config: &ZtoolsConfig,
    slots: BTreeMap<String, String>,
    current: TaskIdentities,
) -> Result<()> {
    let state_dir = home().join(".local/state/ztools/models");
    let mut live = live_night(config, slots, current, state_dir.clone())?;
    finish_night(&mut live, &state_dir)
}

/// This Mac's night: the live HF Hub, this config's Osaurus, `~/MLXModels`,
/// and the `osaurus` CLI on the PATH. One construction for `night` and `bar`.
fn live_night(
    config: &ZtoolsConfig,
    slots: BTreeMap<String, String>,
    current: TaskIdentities,
    state_dir: std::path::PathBuf,
) -> Result<LiveNight> {
    Ok(LiveNight {
        hf: crate::ztools::scout::feeds::HF.to_string(),
        osaurus_url: config.osaurus_url.clone(),
        slots,
        current,
        models_root: home().join("MLXModels"),
        state_dir,
        exe: std::env::current_exe()?,
        osaurus_version: crate::ztools::scout::local::osaurus_version(),
        osaurus: std::path::PathBuf::from("osaurus"),
    })
}

/// Run `live`'s night: probe an open canary that has no scheduled consumer
/// ([`probe`](crate::ztools::select::probe::probe)), act on the slots the rule
/// switched (by the mode: propose-only unless the owner turned the automatic
/// mode on), and append its findings line under `state_dir`.
///
/// # Errors
/// An [`Exit`] when the night failed, or the findings cannot be written.
pub fn finish_night(live: &mut LiveNight, state_dir: &Path) -> Result<()> {
    // One night at a time: a second start beside a running night failed its
    // incumbent's eval on the GPU lock three times (LM.INCUMBENTFAIL).
    let _night = match crate::ztools::select::once::claim(state_dir)? {
        crate::ztools::select::once::Claim::Ours(lock) => lock,
        crate::ztools::select::once::Claim::Held(by) => {
            println!("· {by} is running; this start does nothing");
            return Ok(());
        }
    };
    // An open canary whose consumer runs on no schedule is probed first, so
    // its rows predate the night's own `since` (LM.JSONCANARYFEED).
    let canary_paths = live.switch_paths();
    let probed = crate::ztools::select::probe::probe(live, &canary_paths);
    let outcome = nightly::run(live, &Rule::DESIGN);
    let clock = crate::ztools::autoswitch::clock();
    let mut finding = act_on(live, &outcome, (clock.0, &clock.1));
    if let Some(line) = probed {
        finding.push_str("; ");
        finding.push_str(&line);
    }
    sweep_retired(live, clock.0, &mut finding);
    println!("{finding}");
    let paths = crate::ztools::autoswitch::Paths {
        state: state_dir.to_path_buf(),
        ..live.switch_paths()
    };
    paths.append_finding(&finding)?;
    match outcome {
        Outcome::Failed(why) => Err(Exit {
            code: 1,
            reason: why,
        }
        .into()),
        _ => Ok(()),
    }
}

/// Delete the weights of incumbents replaced [`RETIRE_DAYS`] days ago that
/// this job staged, and say each on the findings line.
///
/// [`RETIRE_DAYS`]: crate::ztools::autoswitch::RETIRE_DAYS
pub fn sweep_retired(live: &LiveNight, now: f64, finding: &mut String) {
    let in_use = live.slots.values().cloned().collect();
    match crate::ztools::autoswitch::retire::sweep(&live.switch_paths(), now, &in_use, &|m| {
        live.owned_dirs(m)
    }) {
        Ok(swept) => {
            for s in swept {
                finding.push_str("; ");
                finding.push_str(&s.line());
            }
        }
        Err(e) => {
            use std::fmt::Write as _;
            let _ = write!(finding, "; ⚠ retired weights not swept: {e:#}");
        }
    }
}

/// The night's findings line, after acting on every slot the rule switched:
/// promoted (auto mode) or proposed, and a switched-in candidate unstaged.
#[must_use]
pub fn act_on(live: &LiveNight, outcome: &Outcome, (now, date): (f64, &str)) -> String {
    use crate::ztools::autoswitch::{self, night as act};
    use crate::ztools::select::nightly::Night as _;
    use std::fmt::Write as _;
    let mut finding = findings_line(date, outcome);
    if let Outcome::Decided {
        candidate,
        decisions,
        ..
    } = outcome
    {
        let paths = live.switch_paths();
        let mode = autoswitch::mode(&paths);
        let acts = act::act(&paths, &mode, (now, date), &live.slots, decisions);
        for (_, line) in &acts {
            finding.push_str("; ");
            finding.push_str(line);
        }
        if act::switched_to(&acts, candidate)
            && let Some(s) = live.staged().into_iter().find(|s| &s.model == candidate)
            && let Err(e) = live.unstage(&s.repo)
        {
            let _ = write!(finding, "; ⚠ {} still staged: {e}", s.repo);
        }
    }
    finding
}

/// `ztools models bar <repo> --why <text>`: record `repo` as unloadable on
/// this Osaurus (the nightly's own record, LM.RAPTOR07HANG) and delete its
/// staged copy when this job staged it. Nothing is loaded.
///
/// # Errors
/// When the record, the deletion or the findings line cannot be written.
pub fn bar(config: &ZtoolsConfig, repo: &str, why: &str) -> Result<()> {
    let state_dir = home().join(".local/state/ztools/models");
    let mut live = live_night(config, BTreeMap::new(), BTreeMap::new(), state_dir)?;
    println!("✓ {}", bar_with(&mut live, repo, why)?);
    Ok(())
}

/// [`bar`] on `live`: the findings line it wrote.
///
/// # Errors
/// When the record, the deletion or the findings line cannot be written.
pub fn bar_with(live: &mut LiveNight, repo: &str, why: &str) -> Result<String> {
    use crate::ztools::select::nightly::{Night as _, Staged};
    let date = live.date();
    let staged = live
        .staged()
        .into_iter()
        .find(|s| s.repo.eq_ignore_ascii_case(repo));
    let target = staged.clone().unwrap_or_else(|| Staged {
        repo: repo.to_string(),
        model: crate::ztools::refcheck::short_name(repo),
        slots: vec![],
        bytes: 0,
        date: date.clone(),
        revision: None,
    });
    live.reject(&target, why).map_err(anyhow::Error::msg)?;
    let mut finding = format!(
        "LM {date}: {} barred by hand ({why}): recorded unloadable on Osaurus {}",
        target.repo,
        live.osaurus_version
            .as_deref()
            .unwrap_or("of unknown version")
    );
    if let Some(s) = staged {
        live.delete(&s).map_err(anyhow::Error::msg)?;
        finding.push_str("; its staged copy deleted");
    }
    live.switch_paths().append_finding(&finding)?;
    Ok(finding)
}

/// `ztools models rollback`: restore the selection before the latest switch.
///
/// # Errors
/// When the ledger records no switch, or a file cannot be written.
pub fn rollback() -> Result<()> {
    use crate::ztools::autoswitch;
    let paths = autoswitch::Paths::from_home();
    let (now, date) = autoswitch::clock();
    let ev = autoswitch::switch::rollback(&paths, (now, &date), "ztools models rollback")?;
    let line = format!(
        "LM {date}: {} rolled back {} -> {} (by hand)",
        ev.slot, ev.from, ev.to
    );
    paths.append_finding(&line)?;
    println!("✓ {line}");
    Ok(())
}

#[cfg(test)]
#[path = "cli_models_nightly_tests.rs"]
mod tests;
