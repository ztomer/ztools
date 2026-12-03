//! Tests for which eval tasks a `--task` filter selects.
//!
//! In a sibling file for the house 500-line cap. The rule exists as its own
//! function because it was previously inlined in an entry point that needs a
//! live model to reach.

use super::*;
#[test]
fn a_full_name_matches_itself() {
    assert!(task_matches_filter("weekend.taxes", "weekend.taxes"));
}

#[test]
fn a_trailing_segment_matches_without_the_namespace() {
    assert!(task_matches_filter("weekend.taxes", "taxes"));
    assert!(task_matches_filter("twitter.summarize", "summarize"));
}

#[test]
fn a_comma_list_matches_any_entry_and_tolerates_spaces() {
    assert!(task_matches_filter("weekend.taxes", "summarize, taxes"));
    assert!(task_matches_filter(
        "twitter.summarize",
        "summarize , taxes"
    ));
    assert!(!task_matches_filter("eval.other", "summarize, taxes"));
}

/// The case the caller turns into a refusal. If this ever returned true
/// for everything, `--task nonsense` would silently run the whole suite.
#[test]
fn a_filter_matching_nothing_matches_nothing() {
    assert!(!task_matches_filter("weekend.taxes", "nonsense"));
    assert!(
        !task_matches_filter("weekend.taxes", "TAXES"),
        "match is case-sensitive"
    );
}

/// An empty entry must not become a wildcard -- every name ends with "".
#[test]
fn an_empty_entry_is_ignored_rather_than_matching_everything() {
    assert!(!task_matches_filter("weekend.taxes", ""));
    assert!(!task_matches_filter("weekend.taxes", ",,"));
    assert!(!task_matches_filter("weekend.taxes", "   "));
    assert!(
        task_matches_filter("weekend.taxes", "taxes,,"),
        "a real entry beside empty ones still selects"
    );
}

/// A prefix is NOT a match: `--task week` must not pull in
/// `weekend.taxes`, or a narrow filter silently widens.
#[test]
fn a_leading_fragment_does_not_match() {
    assert!(!task_matches_filter("weekend.taxes", "week"));
    assert!(!task_matches_filter("weekend.taxes", "weekend"));
}

#[test]
fn weekend_fetch_latest_reads_the_store_and_runs_nothing() {
    let env = crate::test_env::TestEnv::new();
    let config = ZtoolsConfig::default();
    let store = env.path("WEEKEND_OUTPUT_DIR");
    std::fs::create_dir_all(&store).unwrap();
    assert!(weekend_plan(&config, "Toronto", None, true, false).is_err());
    std::fs::write(store.join("plan.md"), "# plan\n").unwrap();
    assert!(weekend_plan(&config, "Toronto", None, false, true).is_ok());
    drop(env);
}

#[test]
fn status_prints_without_running_anything() {
    let env = crate::test_env::TestEnv::new();
    let config = ZtoolsConfig {
        weekend_region_paths: vec![env.root().join("absent.toml").display().to_string()],
        ..ZtoolsConfig::default()
    };
    assert!(status(&config).is_ok());
    drop(env);
}

/// One transient row for the gate tests below.
fn row(
    name: &str,
    location: &str,
    start: &str,
    weather: &str,
    price: &str,
) -> crate::ztools::weekend::WeekendEvent {
    crate::ztools::weekend::WeekendEvent {
        name: name.to_string(),
        location: location.to_string(),
        price: price.to_string(),
        target_ages: String::new(),
        day: String::new(),
        dates: String::new(),
        description: String::new(),
        is_transient: true,
        score: 0.0,
        start_date: start.to_string(),
        end_date: String::new(),
        weather: weather.to_string(),
        duration: String::new(),
        for_families: String::new(),
    }
}

/// ZT.WEEKENDCLI: every row gate counts its drops into the plan's ledger, in
/// order: an unnamed row and an unsourced price, a merged twin, an excluded
/// place, a dated row outside the weekend; and an inverted weather label is
/// corrected on the survivor.
#[test]
fn the_row_gates_count_each_drop_into_the_ledger() {
    let env = crate::test_env::TestEnv::new();
    let conf = env.root().join("weekend.toml");
    std::fs::write(
        &conf,
        "exclude_places = [\"Ghost Manor\"]\n\n[location]\ncity = \"Vaughan\"\nprovince = \"ON\"\n",
    )
    .unwrap();
    let conf = conf.display().to_string();
    let config = ZtoolsConfig {
        weekend_exclusions_paths: vec![conf.clone()],
        weekend_region_paths: vec![conf],
        ..ZtoolsConfig::default()
    };
    let corpus = "Rib Fest at Vaughan Park, free. Ghost Manor tours. \
                  Pumpkin Patch in January. High Park Walk this weekend.";
    let transient = vec![
        row("", "Vaughan", "", "", ""),
        row("Rib Fest", "Vaughan Park", "", "", "$40"),
        row("Rib Fest", "Vaughan Park", "", "", ""),
        row("Ghost Manor", "Toronto", "", "", ""),
        row("Pumpkin Patch", "Vaughan", "2026-01-10", "", ""),
        row("High Park Walk", "Toronto", "", "indoor", ""),
    ];
    let mut health = crate::ztools::weekend::PlanHealth::nominal();
    let friday = jiff::civil::date(2026, 12, 4);
    let sunday = jiff::civil::date(2026, 12, 6);
    let (_, kept) = gate_rows(
        transient,
        corpus,
        &config,
        (friday, sunday),
        &[9],
        &mut health,
    );
    let p = &health.provenance;
    assert_eq!(
        (
            p.extracted,
            p.unsourced,
            p.duplicate,
            p.excluded,
            p.outside_window
        ),
        (6, 1, 1, 1, 1)
    );
    let walk = kept
        .iter()
        .find(|e| e.name == "High Park Walk")
        .expect("kept");
    assert_eq!(walk.weather, "outdoor");
    let fest = kept.iter().find(|e| e.name == "Rib Fest").expect("kept");
    assert!(
        !fest.price.contains("$40"),
        "an unsourced price is cleared: {fest:?}"
    );
    drop(env);
}

/// ZT.WEEKENDCLI: a column every row answers with the configured ages is
/// reported (and nothing is changed).
#[test]
fn a_column_answered_from_the_question_is_reported() {
    let mut a = row("Rib Fest", "Vaughan Park", "", "", "");
    let mut b = row("High Park Walk", "Toronto", "", "", "");
    a.target_ages = "9".to_string();
    b.target_ages = "9".to_string();
    let rows = vec![a, b];
    report_constant_columns(&rows, &rows, "9");
    assert_eq!(rows[0].target_ages, "9");
}
