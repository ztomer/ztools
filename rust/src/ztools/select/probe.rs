//! The nightly job's probe of an open canary whose slot's consumer runs on no
//! schedule (LM.JSONCANARYFEED).
//!
//! The canary counts real consumer runs ([`canary::observe`]). The json slot's
//! consumer, the weekend planner, is a hand-run command since ZT.WEEKENDCLI,
//! so a json canary could wait months for its three runs while a json
//! regression in the switched-in model went unseen. Once a night, before the
//! night's own candidate work, this asks the candidate the slot's probe task
//! ([`canary::probe_task`]) through the night's eval and counts the answer as
//! one canary run. A hand run of the planner still counts as well.
//!
//! The verdict: the row's score below [`PASS_SCORE`] fails (the eval's own
//! `fail` status, the same "nothing usable" the planner's gate fails on), and
//! its time is judged against the slot's floor. An eval that did not run, or
//! left no fresh complete row, is not counted: a fault of the machine is not a
//! verdict on the model, and it must not roll a switch back.

use super::nightly::Night;
use crate::ztools::autoswitch::canary::{self, Run, Verdict};
use crate::ztools::autoswitch::{Ledger, Paths};

/// The lowest probe score that passes: below it the eval calls the answer a
/// `fail` (`eval/runner.rs` `status_for`).
pub const PASS_SCORE: i64 = 50;

/// Probe the open canary when its slot has a probe task: the line for the
/// night's findings, or `None` when there is nothing to probe.
pub fn probe(night: &mut dyn Night, paths: &Paths) -> Option<String> {
    if !paths.ledger().exists() {
        return None;
    }
    let open = match Ledger::load(paths) {
        Ok(ledger) => ledger.canary?,
        Err(e) => return Some(format!("⚠ canary probe: {e:#}")),
    };
    let task = canary::probe_task(&open.slot)?;
    let since = night.now();
    let (verdict, seconds) = match night.eval(&open.candidate, &[task.to_string()]) {
        Err(why) => (
            Verdict::Inconclusive(format!("the {task} probe did not run: {why}")),
            0.0,
        ),
        Ok(()) => judge(night, &open.candidate, task, since),
    };
    let run = Run {
        slot: open.slot,
        model: open.candidate,
        verdict,
        seconds,
    };
    let step = canary::observe(paths, (night.now(), &night.date()), &run);
    canary::said(&run, &step)
}

/// The verdict on the candidate's latest complete `task` row since `since`.
fn judge(night: &dyn Night, model: &str, task: &str, since: f64) -> (Verdict, f64) {
    let history = night.history();
    let row = history
        .get(model)
        .into_iter()
        .flatten()
        .filter(|e| e.task == task && e.complete && e.timestamp >= since)
        .max_by(|a, b| a.timestamp.total_cmp(&b.timestamp));
    let Some(row) = row else {
        return (
            Verdict::Inconclusive(format!("the {task} probe left no complete row")),
            0.0,
        );
    };
    let seconds = row.time.unwrap_or(0.0);
    if row.score < PASS_SCORE {
        let why = format!("the {task} probe scored {}/100", row.score);
        (Verdict::Failed(why), seconds)
    } else {
        (Verdict::Passed, seconds)
    }
}
