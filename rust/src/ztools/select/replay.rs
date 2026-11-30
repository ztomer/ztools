//! The replay: the decision rule over `eval_history.json` must reproduce
//! today's `[best_models]` exactly before the nightly is trusted (LM.DESIGN
//! section 4, phase 4's check).
//!
//! Each slot's incumbent is today's `[best_models]` model; every other
//! INSTALLED model with rows on the slot is a candidate (a model that is not
//! installed cannot be switched to, which is why muse-glimmer and the plain
//! `jang_6d` are out). The rule must keep every slot. The replay is not vacuous:
//! `gemma-4-e4b-it-8bit` leads the think incumbent by 1.0 and is faster, so only
//! the 3.0 margin keeps think (`a_zero_margin_switches_think`).
//!
//! Reproducing today's table proves it is stable, not that it is the only
//! table the rule allows. So the replay also seats every other measured
//! installed model in each slot as a hypothetical incumbent and runs the rule
//! again: a model the rule would keep there is an alternative the rule ADMITS,
//! and the slot is reported ambiguous with it; every other alternative is
//! listed with the challenger that unseats it (LM.RULEGAPS part 2). Slots are
//! decided independently, so the admitted tables are the product of the
//! per-slot admitted sets ([`Replay::admitted`]).

use super::measure::replay_measure;
use super::rule::{Decision, Rule, decide};
use crate::ztools::eval::report::HistoryEntry;
use crate::ztools::eval::task_fingerprint::TaskIdentities;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Everything a replay reads, recordable as one fixture.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReplayInput {
    /// `eval_history.json`: model to rows.
    pub history: BTreeMap<String, Vec<HistoryEntry>>,
    /// The roster's task fingerprints now.
    pub current: TaskIdentities,
    /// Installed models by short name (`foundation` included when served).
    pub installed: Vec<String>,
    /// Today's `[best_models]`: slot to short name.
    pub best_models: BTreeMap<String, String>,
}

/// What the replay derived.
#[derive(Debug, Clone)]
pub struct Replay {
    pub decisions: Vec<Decision>,
    /// Slots whose incumbent has no rows to measure.
    pub unmeasured: Vec<String>,
    /// Each measured slot's other installed models, each seated as the
    /// incumbent in turn, with today's incumbent among the candidates.
    pub alternatives: Vec<Decision>,
}

impl Replay {
    /// Slot to the model the rule leaves in it.
    #[must_use]
    pub fn derived(&self) -> BTreeMap<String, String> {
        self.decisions
            .iter()
            .map(|d| (d.slot.clone(), d.chosen.clone()))
            .collect()
    }

    /// The derivation equals `best` and every slot was measured.
    #[must_use]
    pub fn reproduces(&self, best: &BTreeMap<String, String>) -> bool {
        self.unmeasured.is_empty() && &self.derived() == best
    }

    /// Slot to every model the rule would keep there, today's table's first
    /// when the rule keeps it; a slot with one entry is unambiguous.
    #[must_use]
    pub fn admitted(&self) -> BTreeMap<String, Vec<String>> {
        let mut out: BTreeMap<String, Vec<String>> = BTreeMap::new();
        for d in &self.decisions {
            let kept = out.entry(d.slot.clone()).or_default();
            if !d.switched() {
                kept.push(d.incumbent.clone());
            }
        }
        for a in self.alternatives.iter().filter(|a| !a.switched()) {
            out.entry(a.slot.clone())
                .or_default()
                .push(a.incumbent.clone());
        }
        out
    }

    /// Slot to the alternatives the rule admits beside today's incumbent.
    #[must_use]
    pub fn ambiguous(&self) -> BTreeMap<String, Vec<String>> {
        self.alternatives
            .iter()
            .filter(|a| !a.switched())
            .fold(BTreeMap::new(), |mut out, a| {
                out.entry(a.slot.clone())
                    .or_insert_with(Vec::new)
                    .push(a.incumbent.clone());
                out
            })
    }

    /// How many whole tables the rule admits: the product of the per-slot
    /// admitted sets (0 when some slot admits nothing).
    #[must_use]
    pub fn table_count(&self) -> usize {
        self.admitted().values().map(Vec::len).product()
    }

    /// One line a slot: kept or switched, with the closest candidate's margin.
    #[must_use]
    pub fn lines(&self) -> Vec<String> {
        let mut out = Vec::new();
        for d in &self.decisions {
            let verb = if d.switched() { "->" } else { "kept" };
            let head = if d.switched() {
                format!("{}: {} {verb} {}", d.slot, d.incumbent, d.chosen)
            } else {
                format!("{}: {verb} {}", d.slot, d.incumbent)
            };
            out.push(head);
            for j in &d.judged {
                out.push(format!("  {} {:.1}: {}", j.model, j.score, j.why));
            }
        }
        for a in &self.alternatives {
            if a.switched() {
                out.push(format!(
                    "{}: alt {} fails: {} unseats it",
                    a.slot, a.incumbent, a.chosen
                ));
            } else {
                // One line: today's incumbent is every alternative's rival,
                // so `judged` is never empty.
                for j in a.judged.iter().take(1) {
                    out.push(format!(
                        "{}: ⚠ ambiguous: the rule also admits {} (closest: {} {})",
                        a.slot, a.incumbent, j.model, j.why
                    ));
                }
            }
        }
        for (slot, models) in self.admitted() {
            out.push(format!(
                "{slot}: the rule admits {} ({})",
                models.len(),
                models.join(", ")
            ));
        }
        let tables = self.table_count();
        if tables == 1 {
            out.push("✓ today's table is the only one the rule admits".into());
        } else {
            out.push(format!(
                "⚠ the rule admits {tables} tables, not one: it cannot tell today's from the rest"
            ));
        }
        for s in &self.unmeasured {
            out.push(format!("{s}: ✗ the incumbent has no rows to replay"));
        }
        out
    }
}

/// Replay the rule over `input`.
#[must_use]
pub fn replay(input: &ReplayInput, rule: &Rule) -> Replay {
    let mut decisions = Vec::new();
    let mut unmeasured = Vec::new();
    let mut alternatives = Vec::new();
    let rows = |m: &str| input.history.get(m).map_or(&[][..], Vec::as_slice);
    for (slot, incumbent) in &input.best_models {
        let Some(inc) = replay_measure(incumbent, rows(incumbent), &input.current, slot) else {
            unmeasured.push(slot.clone());
            continue;
        };
        let candidates: Vec<_> = input
            .installed
            .iter()
            .filter(|m| *m != incumbent)
            .filter_map(|m| replay_measure(m, rows(m), &input.current, slot))
            .collect();
        decisions.push(decide(slot, &inc, &candidates, rule));
        for alt in &candidates {
            let rivals: Vec<_> = candidates
                .iter()
                .filter(|c| c.model != alt.model)
                .chain(std::iter::once(&inc))
                .cloned()
                .collect();
            alternatives.push(decide(slot, alt, &rivals, rule));
        }
    }
    Replay {
        decisions,
        unmeasured,
        alternatives,
    }
}
