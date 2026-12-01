//! HS.ZTOOLS: a verdict store the night cannot read is a fault, never "no
//! verdicts". Read as empty, an unreadable `unloadable.json` let a model that
//! wedged Osaurus be loaded again, and the next record overwrote the file
//! with that one entry, erasing every bar it held.

use super::nightly_tests::live;
use super::{rejected, unloadable};

const RAPTOR: &str = "OsaurusAI/Raptor-0.7-4B-JANG_6M";

fn raptor() -> unloadable::Unloadable {
    unloadable::Unloadable {
        model: "raptor".into(),
        osaurus: Some("1.0.3".into()),
        date: "d".into(),
        why: "wedged".into(),
    }
}

#[test]
fn an_unreadable_store_bars_everything_and_is_never_overwritten() {
    let tmp = tempfile::tempdir().unwrap();
    let night = live(tmp.path());
    std::fs::create_dir_all(&night.state_dir).unwrap();
    for store in [
        unloadable::path(&night.state_dir),
        rejected::path(&night.state_dir),
    ] {
        std::fs::write(&store, "{ torn").unwrap();
        let why = night
            .excluded("any/model")
            .expect("an unreadable store bars");
        assert!(why.contains("unreadable"), "{why}");
        std::fs::remove_file(&store).unwrap();
    }
    std::fs::write(unloadable::path(&night.state_dir), "{ torn").unwrap();
    let err = unloadable::record(&night.state_dir, RAPTOR, raptor()).unwrap_err();
    assert!(err.to_string().contains("not overwritten"), "{err}");
    assert_eq!(
        std::fs::read_to_string(unloadable::path(&night.state_dir)).unwrap(),
        "{ torn",
        "the store is left for a human to mend"
    );
    assert!(unloadable::load(&night.state_dir).is_err());
    crate::assert_empty!(&rejected::load(&night.state_dir).unwrap());
    std::fs::create_dir(rejected::path(&night.state_dir)).unwrap();
    let why = rejected::load(&night.state_dir).unwrap_err();
    assert!(
        why.contains("rejected.json"),
        "a store that cannot be read names itself: {why}"
    );
}

#[test]
fn an_unreadable_switch_ledger_bars_too() {
    let tmp = tempfile::tempdir().unwrap();
    let night = live(tmp.path());
    std::fs::create_dir_all(&night.state_dir).unwrap();
    std::fs::write(night.switch_paths().ledger(), "[").unwrap();
    let why = night
        .excluded("any/model")
        .expect("an unreadable ledger bars");
    assert!(why.contains("unreadable"), "{why}");
}
