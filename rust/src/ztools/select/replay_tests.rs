//! The replay over today's recorded `eval_history.json`
//! (`ztools models nightly --replay --record tests/fixtures/select/replay.json`).

use super::replay::{ReplayInput, replay};
use super::rule::Rule;
use std::collections::BTreeMap;

fn input() -> ReplayInput {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../tests/fixtures/select/replay.json"
    );
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

/// `[best_models]` as the shipped `conf/config.toml` states it.
fn shipped_best_models() -> BTreeMap<String, String> {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../conf/config.toml");
    let conf: toml::Value = toml::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    conf["best_models"]
        .as_table()
        .unwrap()
        .iter()
        .map(|(k, v)| (k.clone(), v.as_str().unwrap().to_string()))
        .collect()
}

#[test]
fn replaying_history_reproduces_todays_best_models_exactly() {
    let input = input();
    assert_eq!(
        input.best_models,
        shipped_best_models(),
        "the fixture is today's table"
    );
    let r = replay(&input, &Rule::DESIGN);
    assert_eq!(
        r.derived(),
        shipped_best_models(),
        "{}",
        r.lines().join("\n")
    );
    assert!(r.reproduces(&input.best_models));
    assert_eq!(r.decisions.len(), 5, "every slot was measured");
}

#[test]
fn a_zero_margin_switches_think_so_the_replay_can_go_red() {
    let rule = Rule {
        margin_floor: 0.0,
        ..Rule::DESIGN
    };
    let r = replay(&input(), &rule);
    assert_eq!(r.derived()["think"], "gemma-4-e4b-it-8bit");
    assert!(!r.reproduces(&shipped_best_models()));
}

#[test]
fn the_json_keep_rests_on_the_second_measure() {
    let r = replay(&input(), &Rule::DESIGN);
    let json = r.decisions.iter().find(|d| d.slot == "json").unwrap();
    let crack = json
        .judged
        .iter()
        .find(|j| j.model == "qwen3.8-27b-jang_6d-crack")
        .unwrap();
    assert!(
        crack.band && crack.gates.is_empty() && crack.second.is_none(),
        "{crack:?}"
    );
    assert!(!json.switched());
}

#[test]
fn an_incumbent_with_no_rows_never_reproduces() {
    let mut input = input();
    input
        .best_models
        .insert("think".into(), "not-a-model".into());
    let r = replay(&input, &Rule::DESIGN);
    assert_eq!(r.unmeasured, vec!["think".to_string()]);
    assert!(!r.reproduces(&input.best_models));
    assert!(r.lines().iter().any(|l| l.contains("no rows to replay")));
}

fn names(v: &[&str]) -> Vec<String> {
    v.iter().map(|s| (*s).to_string()).collect()
}

/// Every table the rule admits over today's history, slot by slot. Today's is
/// NOT the only one: with speed the only second measure history supplies, no
/// slower model can unseat a faster incumbent however much better it scores
/// (LM.RULEGAPS part 1, an owner question), so a fast weak model holds a slot
/// once seated. Pinned in full, so a rule change that shifts any admission
/// goes red here even when today's table still reproduces.
#[test]
fn the_replay_lists_every_table_the_rule_admits() {
    let r = replay(&input(), &Rule::DESIGN);
    let want: BTreeMap<String, Vec<String>> = [
        (
            "filename",
            names(&[
                "qwen3.8-27b-jang_6d-crack",
                "gemma-4-e4b-it-8bit",
                "lfm2.5-350m-optiq-4bit",
                "raptor-v0.5-8b-a1b-jang_6m",
            ]),
        ),
        (
            "json",
            names(&[
                "raptor-v0.5-8b-a1b-jang_6m",
                "lfm2.5-350m-optiq-4bit",
                "qwen3.8-27b-jang_6d-crack",
            ]),
        ),
        (
            "summarize",
            names(&[
                "raptor-v0.5-8b-a1b-jang_6m",
                "foundation",
                "lfm2.5-350m-optiq-4bit",
            ]),
        ),
        (
            "think",
            names(&[
                "qwen3.8-27b-jang_6d-crack",
                "gemma-4-e4b-it-8bit",
                "lfm2.5-350m-optiq-4bit",
            ]),
        ),
        (
            "vlm",
            names(&[
                "qwen3.8-27b-jang_6d-crack",
                "foundation",
                "gemma-4-12b-it-mxfp8",
                "gemma-4-e4b-it-8bit",
                "lfm2.5-350m-optiq-4bit",
                "raptor-v0.5-8b-a1b-jang_6m",
            ]),
        ),
    ]
    .into_iter()
    .map(|(k, v)| (k.to_string(), v))
    .collect();
    assert_eq!(r.admitted(), want, "{}", r.lines().join("\n"));
    assert_eq!(r.table_count(), 4 * 3 * 3 * 3 * 6);
    let lines = r.lines();
    for (slot, models) in &want {
        for m in &models[1..] {
            let tag = format!("{slot}: ⚠ ambiguous: the rule also admits {m} ");
            assert!(lines.iter().any(|l| l.starts_with(&tag)), "{tag}");
        }
    }
    assert!(
        lines
            .iter()
            .any(|l| l.contains("the rule admits 648 tables"))
    );
}

/// Every alternative the rule does not admit is listed with the model that
/// unseats it, and every installed model with rows is weighed in every slot.
#[test]
fn every_rejected_alternative_is_listed_with_its_challenger() {
    let input = input();
    let r = replay(&input, &Rule::DESIGN);
    let lines = r.lines();
    let admitted = r.admitted();
    for (slot, today) in &input.best_models {
        let alts: Vec<_> = r.alternatives.iter().filter(|a| &a.slot == slot).collect();
        assert_eq!(alts.len(), input.installed.len() - 1, "{slot}");
        assert!(alts.iter().all(|a| &a.incumbent != today), "{slot}");
        for a in alts.iter().filter(|a| a.switched()) {
            assert!(!admitted[slot].contains(&a.incumbent));
            let tag = format!("{slot}: alt {} fails: {} unseats it", a.incumbent, a.chosen);
            assert!(lines.contains(&tag), "{tag}");
        }
    }
    let think = |m: &str| {
        r.alternatives
            .iter()
            .find(|a| a.slot == "think" && a.incumbent == m)
            .unwrap()
    };
    assert_eq!(
        think("raptor-v0.5-8b-a1b-jang_6m").chosen,
        "gemma-4-e4b-it-8bit"
    );
    assert!(
        !think("gemma-4-e4b-it-8bit").switched(),
        "the item's own example"
    );
}

/// With no rival installed, today's table is the only one and reads so.
#[test]
fn one_admitted_table_reads_as_the_only_one() {
    let mut input = input();
    input.installed.clear();
    let r = replay(&input, &Rule::DESIGN);
    assert_eq!(r.alternatives, []);
    assert_eq!(r.table_count(), 1);
    assert_eq!(r.ambiguous(), BTreeMap::new());
    assert!(
        r.lines()
            .contains(&"✓ today's table is the only one the rule admits".to_string())
    );
}
