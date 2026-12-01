//! The lock's states, each read from the directory and its owner file
//! (HS.ZTOOLS): free, being claimed, held, dead, wedged. A claim whose owner
//! is not written yet is another start between its `mkdir` and its write, and
//! taking it would put two runs on the GPU.

use super::*;
use crate::test_env::TestEnv;

fn aged(dir: &Path, by: Duration) {
    let then = SystemTime::now() - by;
    fs::File::open(dir).unwrap().set_modified(then).unwrap();
}

fn own(dir: &Path, label: &str) {
    let me = std::process::id();
    fs::write(
        dir.join("owner"),
        format!("{me}\n{}\n{label}\n", start_time(me)),
    )
    .unwrap();
}

#[test]
fn every_lock_state_is_read_from_the_directory() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("gpu.lock");
    let idle = Some(Duration::from_secs(60));
    assert_eq!(classify(&dir, idle), LockState::Free);

    fs::create_dir(&dir).unwrap();
    assert_eq!(classify(&dir, idle), LockState::Claiming);
    assert!(
        !classify(&dir, idle).takeable(),
        "a claim being written is not taken"
    );
    aged(&dir, CLAIM_GRACE + Duration::from_secs(1));
    assert_eq!(
        classify(&dir, idle),
        LockState::Dead,
        "an ownerless claim past its grace"
    );

    fs::write(
        dir.join("owner"),
        "9999999\nSun Aug 18 10:00:00 2026\nghost\n",
    )
    .unwrap();
    assert_eq!(classify(&dir, idle), LockState::Dead);

    own(&dir, "eval run");
    aged(&dir, Duration::ZERO);
    assert_eq!(
        classify(&dir, idle),
        LockState::Held {
            label: "eval run".into()
        }
    );
    aged(&dir, Duration::from_secs(120));
    assert_eq!(classify(&dir, idle), LockState::Wedged);
    assert!(
        matches!(classify(&dir, None), LockState::Held { .. }),
        "no idle limit, no wedged owner"
    );
    for (state, takeable) in [
        (LockState::Free, true),
        (LockState::Dead, true),
        (LockState::Wedged, true),
        (LockState::Claiming, false),
        (
            LockState::Held {
                label: String::new(),
            },
            false,
        ),
    ] {
        assert_eq!(state.takeable(), takeable, "{state:?}");
    }
}

#[test]
#[serial_test::serial]
fn a_claim_whose_owner_is_not_written_yet_is_waited_for_not_taken() {
    let env = TestEnv::new();
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("gpu.lock");
    fs::create_dir(&dir).unwrap();

    let got = GpuLockGuard::acquire_at(
        &dir,
        "second run",
        Duration::from_millis(200),
        Duration::from_secs(60),
    );
    let err = got.err().expect("a claim mid-write must not be taken");
    assert!(
        err.to_string().contains("a run still writing its claim"),
        "{err}"
    );
    assert!(
        read_owner(&dir).is_none(),
        "the claimant's directory was left alone"
    );
    drop(env);
}
