//! Tests for the weekend planner's search-result filters and its display
//! formatting. Split from `weekend_tests.rs` for the house 400-line cap.
//!
//! These are the rules that decide what a live web search is allowed to put in
//! front of the family: a directory page, a foreign city, or a realtor listing
//! must never reach the plan, and a search title has to survive cleaning with
//! its meaning intact.

use crate::test_env::TestEnv;
use crate::ztools::weekend::{
    WeekendEvent, flag_constant_columns, format_weather_display, render_weekend_plan_gorgeous,
};
use crate::ztools::weekend_cache::{
    RegionLists, clean_venue_or_event_title, has_region_evidence, is_directory_or_list_page,
    load_exclusions, load_region_lists,
};

/// Region lists for filter tests: inline test data mirroring the shipped
/// `conf/weekend.toml [region]` shape (whitelist + foreign veto, no bare
/// "york"). The real file's contents are pinned separately by
/// `region_lists_load_from_the_shipped_config`.
fn test_region() -> RegionLists {
    RegionLists {
        cities: vec!["vaughan".to_string(), "toronto".to_string()],
        in_region: vec![
            "mississauga".to_string(),
            "york region".to_string(),
            "york university".to_string(),
            "ontario".to_string(),
        ],
        foreign: vec![
            "new york".to_string(),
            "chicago".to_string(),
            "london".to_string(),
        ],
    }
}

fn event(name: &str, location: &str, description: &str) -> WeekendEvent {
    WeekendEvent {
        name: name.into(),
        location: location.into(),
        price: "$10".into(),
        target_ages: "6-12".into(),
        day: "Sat".into(),
        dates: "Aug 8".into(),
        description: description.into(),
        is_transient: true,
        score: 4.0,
        start_date: String::new(),
        end_date: String::new(),
        weather: String::new(),
        duration: String::new(),
        for_families: String::new(),
    }
}

/// A title in a script the plan cannot render is not a GTA venue — it is a
/// scraped result from somewhere else entirely.
#[test]
fn a_non_latin_title_is_treated_as_a_directory_page() {
    assert!(is_directory_or_list_page("Достопримечательности Торонто"));
    assert!(!is_directory_or_list_page("Kortright Centre"));
}

/// A bare city name is a place, not something to do in it.
#[test]
fn a_bare_city_name_is_not_an_activity() {
    for bare in [
        "Toronto",
        "vaughan",
        "Ontario",
        "Canada",
        "Toronto, Ontario",
    ] {
        assert!(
            is_directory_or_list_page(bare),
            "{bare} should be filtered out"
        );
    }
}

/// Real-estate and hotel listings match the same searches family events do.
#[test]
fn address_and_listing_shapes_are_filtered_out() {
    assert!(is_directory_or_list_page(
        "123 Maple Road Suite 400, Vaughan"
    ));
    assert!(is_directory_or_list_page("3 bedroom rental in Vaughan"));
}

/// Listicles ("10 Best Things To Do…") are directories of other pages, not
/// events with a time and a place.
#[test]
fn a_numbered_listicle_is_filtered_out() {
    assert!(is_directory_or_list_page("10 Best Things To Do in Vaughan"));
    assert!(is_directory_or_list_page("25 top attractions"));
    // A number that is not the start of a listicle must survive.
    assert!(!is_directory_or_list_page("5 Pin Bowling at Woodbridge"));
}

/// A result naming a foreign city is rejected outright, however many GTA words
/// it also contains — the wrong continent is not a partial match.
#[test]
fn a_foreign_city_beats_any_local_token() {
    let region = test_region();
    assert!(!has_region_evidence("New York street festival", &region));
    assert!(!has_region_evidence(
        "Toronto Blue Jays play in Chicago",
        &region
    ));
    assert!(has_region_evidence("Family day at Vaughan Mills", &region));
}

/// Bare "york" is not region evidence: measured 2026-09-13, every
/// bare-york-only live hit was York-UK/York-PA junk. Compounds keep working.
#[test]
fn bare_york_is_not_region_evidence_but_compounds_are() {
    let region = test_region();
    assert!(!has_region_evidence(
        "Things to Do in York County, PA",
        &region
    ));
    assert!(!has_region_evidence(
        "Family Friendly | Visit York",
        &region
    ));
    assert!(has_region_evidence(
        "York University open house Toronto",
        &region
    ));
}

/// The shipped config is the single source of region truth: both
/// implementations read `conf/weekend.toml [region]`, so this pins what the
/// file must contain rather than what the matcher does with it.
#[test]
fn region_lists_load_from_the_shipped_config() {
    let manifest = env!("CARGO_MANIFEST_DIR");
    let path = std::path::Path::new(manifest)
        .parent()
        .unwrap()
        .join("conf/weekend.toml");
    let region = load_region_lists(&[path.to_string_lossy().into_owned()]);
    assert!(region.cities.contains(&"vaughan".to_string()));
    assert!(region.cities.contains(&"toronto".to_string()));
    assert!(region.in_region.contains(&"mississauga".to_string()));
    assert!(region.in_region.contains(&"york region".to_string()));
    assert!(region.in_region.contains(&"york university".to_string()));
    assert!(
        !region.in_region.iter().any(|t| t == "york"),
        "bare 'york' must not be region evidence: {:?}",
        region.in_region
    );
    assert!(region.foreign.contains(&"new york".to_string()));
    assert!(region.foreign.contains(&"london".to_string()));
}

/// Aggregator suffixes get stripped so the venue keeps its own name rather
/// than being titled after the site that listed it.
#[test]
fn aggregator_suffixes_are_stripped_from_titles() {
    for site in [
        "Yelp",
        "Narcity",
        "Realtor.ca",
        "HotelsByDay",
        "Medium",
        "Tripadvisor",
        "TikTok",
        "YouTube",
    ] {
        let raw = format!("**Kortright Centre Vaughan** - {site}");
        assert_eq!(
            clean_venue_or_event_title(&raw, &test_region()).as_deref(),
            Some("Kortright Centre Vaughan"),
            "suffix {site} was not stripped"
        );
    }
}

/// A title that cleans down to nothing usable is dropped rather than shown.
#[test]
fn a_title_that_cleans_down_to_nothing_is_dropped() {
    // Stripping the aggregator suffix leaves a fragment with no region
    // evidence, so there is nothing left to trust.
    assert_eq!(
        clean_venue_or_event_title("Some Cafe - Yelp Toronto", &test_region()),
        None
    );
    // No region evidence at all.
    assert_eq!(
        clean_venue_or_event_title("Some Random Cafe", &test_region()),
        None
    );
    // A directory page.
    assert_eq!(clean_venue_or_event_title("Toronto", &test_region()), None);
}

/// With no exclusion file present the built-in defaults still apply. An empty
/// list would silently disable the filter, letting the venues the operator
/// deliberately excluded back into the plan.
#[test]
fn exclusions_fall_back_to_the_built_in_defaults() {
    let env = TestEnv::new();
    let config = crate::config::ZtoolsConfig {
        weekend_exclusions_paths: vec!["/definitely/not/a/file.toml".to_string()],
        ..crate::config::ZtoolsConfig::default()
    };
    let excl = load_exclusions(&config);
    assert_nonempty!(&excl);
    assert!(excl.iter().any(|e| e.contains("Wonderland")), "{excl:?}");
    drop(env);
}

/// The first configured file whose TOP-LEVEL `exclude_places` is a non-empty
/// list wins; a file where the key is not a list, or is empty, is skipped
/// rather than read as an exclusion (ZT.NOWEEKEND moved this reader out of the
/// retired `weekend exclude` writer, whose tests pinned it until then).
#[test]
fn exclusions_come_from_the_first_file_with_a_top_level_list() {
    let env = TestEnv::new();
    let not_a_list = env.root().join("scalar.toml");
    std::fs::write(&not_a_list, "exclude_places = \"Kortright\"\n").unwrap();
    let empty = env.root().join("empty.toml");
    std::fs::write(&empty, "exclude_places = []\n").unwrap();
    let listed = env.root().join("listed.toml");
    std::fs::write(&listed, "exclude_places = [\"Kortright\", 3]\n").unwrap();
    let config = crate::config::ZtoolsConfig {
        weekend_exclusions_paths: [&not_a_list, &empty, &listed]
            .iter()
            .map(|p| p.display().to_string())
            .collect(),
        ..crate::config::ZtoolsConfig::default()
    };
    assert_eq!(load_exclusions(&config), vec!["Kortright".to_string()]);
    drop(env);
}

/// An event with no location is titled by its name alone — "Rib Fest ()" would
/// read as missing data rather than as an event with nowhere stated.
#[test]
fn an_event_without_a_location_renders_as_its_name_alone() {
    let out = render_weekend_plan_gorgeous(
        "Aug 7-9",
        "Sunny",
        &[event("Nameless Venue", "", "fixed thing")],
        &[event("Nameless Event", "", "transient thing")],
    );
    assert!(out.contains("Nameless Venue"), "{out}");
    assert!(out.contains("Nameless Event"), "{out}");
    assert!(!out.contains("()"), "an empty location was rendered: {out}");
}

/// Flagging a constant column needs at least two rows to compare; one row is
/// not evidence that a column never varies.
#[test]
fn a_single_row_flags_no_constant_columns() {
    let suspects =
        std::collections::HashMap::from([("Target Ages".to_string(), vec!["6-12".to_string()])]);
    assert_empty!(flag_constant_columns(&[], &suspects));
    assert_empty!(flag_constant_columns(
        &[event("Solo", "Vaughan", "d")],
        &suspects
    ));
}

#[test]
fn identical_columns_across_rows_are_flagged_only_when_a_suspect_value() {
    let suspects =
        std::collections::HashMap::from([("Target Ages".to_string(), vec!["6-12".to_string()])]);
    // target_ages = "6-12" on both rows AND it is the configured suspect -> flagged.
    let flags = flag_constant_columns(
        &[event("A", "Vaughan", "d"), event("B", "Markham", "d")],
        &suspects,
    );
    assert!(flags.iter().any(|f| f.contains("Target Ages")), "{flags:?}");
    // Same constant but no suspect configured -> NOT the C4 defect.
    let none: std::collections::HashMap<String, Vec<String>> = std::collections::HashMap::new();
    assert_empty!(flag_constant_columns(
        &[event("A", "Vaughan", "d"), event("B", "Markham", "d")],
        &none
    ));
}

/// A forecast line the parser cannot decompose is passed through verbatim
/// rather than dropped — a half-understood forecast still beats no forecast.
#[test]
fn an_unparseable_forecast_line_is_passed_through() {
    let out = format_weather_display("Daily Forecast:\n2026-08-07: hot and humid");
    assert_eq!(out, "2026-08-07: hot and humid");

    // A line whose date is not a date is passed through too.
    let out = format_weather_display("Saturday: 28.2°C, Clear (0.0mm)");
    assert_eq!(out, "Saturday: 28.2°C, Clear (0.0mm)");
}

/// With nothing parseable at all the display states that the forecast is
/// MISSING, naming the cause.
///
/// THIS ASSERTION WAS WRONG AND HAS BEEN REVERSED (2026-10-05, the
/// "a failure that hides" audit). It required the empty forecast to render
/// "Fri" and "Sun" — the fabricated `"Fri 28.2°C (clear), Sat 32.0°C
/// (precipitation), Sun 29.7°C (clear)"` that `format_weather_display` carried
/// as a hardcoded fallback. So the defect was pinned as a requirement: a
/// planner with no weather invented a weekend's temperatures, and this test
/// said that was correct. The fabricated forecast is gone; the failure now
/// renders as `WEATHER_UNAVAILABLE` plus its cause (see
/// `tests/weather_failure.rs` for the end-to-end document and the anti-drift
/// guard against `weekend/fetch.rs`'s own fallback literal).
#[test]
fn an_empty_forecast_states_that_the_forecast_is_missing() {
    let out = format_weather_display("Daily Forecast:\n\n");
    assert!(
        out.starts_with(crate::ztools::weekend::WEATHER_UNAVAILABLE),
        "an empty forecast must render the failure value, not an invented one: {out}"
    );
    assert!(
        out.contains(crate::ztools::weekend::WEATHER_FAILURE_CAUSE),
        "the failure must name its cause: {out}"
    );
    assert!(
        !out.contains("°C"),
        "no temperature may be invented for a forecast that was never fetched: {out}"
    );
}

#[test]
fn test_format_weather_display() {
    let raw = "Daily Forecast:\n2026-08-07: 28.2°C, Clear (0.0mm)\n2026-08-08: 32.0°C, Precipitation (1.2mm)\n2026-08-09: 29.7°C, Clear (0.1mm)";
    let formatted = format_weather_display(raw);
    assert!(formatted.contains("Fri 28.2°C (clear)"));
    assert!(formatted.contains("Sat 32.0°C (precipitation)"));
    assert!(formatted.contains("Sun 29.7°C (clear)"));
}
