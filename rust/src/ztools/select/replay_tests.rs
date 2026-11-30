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
/// one of 24: what is left are ties inside the noise margin that no second
/// measure breaks (think: gemma-4-e4b +1.0 and faster; vlm: two models level
/// at 100; json: the crack level in the cracked band; summarize: foundation,
/// faster, which raptor's `summarize_factual_accuracy` gate cannot unseat).
/// Before the owner's ruling on the grader score (LM.RULEGAPS part 1) it was
/// 648: a fast weak model, once seated, held any slot. Pinned in full, so a
/// rule change that shifts any admission goes red even when today's table
/// still reproduces.
#[test]
fn the_replay_lists_every_table_the_rule_admits() {
    let r = replay(&input(), &Rule::DESIGN);
    let want: BTreeMap<String, Vec<String>> = [
        ("filename", names(&["qwen3.8-27b-jang_6d-crack"])),
        (
            "json",
            names(&["raptor-v0.5-8b-a1b-jang_6m", "qwen3.8-27b-jang_6d-crack"]),
        ),
        (
            "summarize",
            names(&["raptor-v0.5-8b-a1b-jang_6m", "foundation"]),
        ),
        (
            "think",
            names(&["qwen3.8-27b-jang_6d-crack", "gemma-4-e4b-it-8bit"]),
        ),
        (
            "vlm",
            names(&[
                "qwen3.8-27b-jang_6d-crack",
                "gemma-4-12b-it-mxfp8",
                "gemma-4-e4b-it-8bit",
            ]),
        ),
    ]
    .into_iter()
    .map(|(k, v)| (k.to_string(), v))
    .collect();
    assert_eq!(r.admitted(), want, "{}", r.lines().join("\n"));
    assert_eq!(r.table_count(), 2 * 2 * 2 * 3);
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
            .any(|l| l.contains("the rule admits 24 tables"))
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
        "qwen3.8-27b-jang_6d-crack",
        "slower, and the grader score unseats raptor"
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

/// The ambiguous slots are the admitted sets less today's incumbent, and a
/// slot whose incumbent the rule switches admits only the alternatives it keeps.
#[test]
fn ambiguity_is_reported_per_slot_and_a_switched_incumbent_is_not_admitted() {
    let r = replay(&input(), &Rule::DESIGN);
    let want: BTreeMap<String, Vec<String>> = r
        .admitted()
        .into_iter()
        .filter(|(_, v)| v.len() > 1)
        .map(|(k, v)| (k, v[1..].to_vec()))
        .collect();
    assert_eq!(r.ambiguous(), want);
    assert_eq!(
        r.ambiguous()["think"],
        names(&["gemma-4-e4b-it-8bit"]),
        "{}",
        r.lines().join("\n")
    );
    assert!(
        r.lines()
            .iter()
            .any(|l| l.starts_with("think: ⚠ ambiguous: the rule also admits gemma-4-e4b-it-8bit (closest: qwen3.8-27b-jang_6d-crack "))
    );
    let zero = Rule {
        margin_floor: 0.0,
        grader_noise: 0.0,
        ..Rule::DESIGN
    };
    let r = replay(&input(), &zero);
    let think = r.admitted()["think"].clone();
    assert!(
        !think.contains(&"qwen3.8-27b-jang_6d-crack".to_string()),
        "{think:?}"
    );
    assert_eq!(think, names(&["gemma-4-e4b-it-8bit"]));
    assert!(
        r.lines()
            .contains(&"think: qwen3.8-27b-jang_6d-crack -> gemma-4-e4b-it-8bit".to_string())
    );
}
