//! Dispatch for the ztools subcommands: the Twitter summarizer, the image
//! renamer and the model benchmark.
//!
//! Ported from `routines/src/cli_ztools.rs` when the ztools modules moved into
//! their own crate; the functions now take `&ZtoolsConfig` directly instead of
//! the routines `Config` wrapper they used to be handed.

use anyhow::Result;
use std::path::Path;

use crate::config::ZtoolsConfig;

/// Whether a task name is selected by a `--task` filter.
///
/// The filter is a comma-separated list; each entry matches the FULL name or
/// its trailing segment, so `--task taxes` picks up `weekend.taxes` without
/// the caller having to know the namespace. Entries are trimmed, because
/// `--task a, b` is what a human types.
///
/// Extracted from the run path so the matching rule is provable on its own.
/// A filter that quietly matches nothing is the failure worth catching here:
/// the caller turns that into a refusal rather than running the full suite as
/// though no filter had been given.
pub(crate) fn task_matches_filter(task_name: &str, filter: &str) -> bool {
    filter
        .split(',')
        .map(str::trim)
        .filter(|n| !n.is_empty())
        .any(|n| task_name == n || task_name.ends_with(n))
}

pub(crate) fn image_renamer(config: &ZtoolsConfig, dir: &Path, apply: bool) -> Result<()> {
    let max_len = config.max_image_filename_len;
    let candidates =
        crate::ztools::image_renamer::scan_and_rename(dir, "*", apply, max_len, config)?;
    let mode = if apply { "APPLIED" } else { "DRY-RUN" };
    println!(
        "image-renamer ({mode}): {} processed",
        crate::plural::counted(candidates.len(), "file")
    );
    for c in candidates {
        if c.changed {
            println!("  {} -> {}", c.original.display(), c.proposed_name);
        }
    }
    Ok(())
}

// The `--capabilities` probe lives in its own file for the house 500-line cap,
// along a seam that was already there: it reports what a model IS without
// running a single task, while everything below runs them.
#[path = "cli_ztools_capabilities.rs"]
mod capabilities;
use capabilities::print_capabilities;

// The other half of that split: what a run PRINTS once it has run them. Kept
// next to the dispatch that decides whether a run happened, because the two are
// one change — a table that renders scores for a run which measured nothing is
// the defect, and it is fixed in both places or in neither.
#[path = "cli_ztools_eval_report.rs"]
pub(crate) mod eval_report;

#[path = "cli_ztools_eval_runner.rs"]
mod eval_runner;
use eval_runner::run_full_suite;

/// The action to perform for `ztools model-eval`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum EvalAction {
    Run,
    Capabilities,
    Leaderboard,
}

/// `ztools model-eval`: a native-Rust quality benchmark.
///
/// The `model-eval` switches that are not the model: which suite, where the
/// tasks are, which of them, how to print, and under which regime.
pub(crate) struct EvalOptions<'a> {
    pub suite: &'a str,
    pub tasks_dir: Option<&'a std::path::Path>,
    pub task_filter: Option<&'a str>,
    pub json_output: bool,
    pub thinking: bool,
    pub action: EvalAction,
    pub leaderboard_opts: crate::ztools::eval::LeaderboardOptions<'a>,
}

pub(crate) fn model_eval(config: &ZtoolsConfig, model: &str, opts: &EvalOptions<'_>) -> Result<()> {
    match opts.action {
        EvalAction::Leaderboard => {
            // The roster as it stands now, for its fingerprints: a row is
            // scored only if it was taken on the current task (M17).
            let default_tasks_dir = config.eval_tasks_dir();
            let tasks_dir = opts.tasks_dir.or(default_tasks_dir.as_deref());
            let tasks =
                crate::ztools::eval::load_all_eval_tasks(&config.eval_roster_inputs()?, tasks_dir)?;
            let current: crate::ztools::eval::TaskIdentities = tasks
                .iter()
                .map(|t| (t.name.clone(), crate::ztools::eval::task_fingerprint(t)))
                .collect();
            crate::ztools::eval::cli_leaderboard(None, &opts.leaderboard_opts, &current)
        }
        EvalAction::Capabilities => print_capabilities(&config.osaurus_url, model),
        EvalAction::Run => {
            if opts.suite == "full" {
                run_full_suite(config, model, opts)
            } else {
                run_spot_eval(config, model)
            }
        }
    }
}

fn run_spot_eval(config: &ZtoolsConfig, model: &str) -> Result<()> {
    let url = &config.osaurus_url;
    let results = if model == "all" {
        crate::ztools::model_eval::eval_all_models(url, config)?
    } else {
        crate::ztools::model_eval::eval_model(url, model, config)?
    };
    println!(
        "{}",
        crate::ztools::model_eval::render_eval_report(&results)
    );
    // Print the table FIRST, then fail: the rows carry the URL and the error for
    // every task that was not measured, and discarding them to save an exit code
    // would throw away the diagnosis the operator needs to fix the server.
    if let Some(reason) = crate::ztools::model_eval::unmeasured_reason(&results) {
        anyhow::bail!(reason);
    }
    Ok(())
}

pub(super) fn resolve_models(url: &str, model: &str, config: &ZtoolsConfig) -> Result<Vec<String>> {
    if model != "all" {
        return Ok(vec![model.to_string()]);
    }
    crate::ztools::model_eval::get_available_models(url, config)
}

#[cfg(test)]
#[path = "cli_ztools_tests.rs"]
mod tests;
