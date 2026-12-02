//! The guard's acquire, reclaim and `OWNER_ENV` round trip, moved out of `gpu_lock.rs`
//! (500-line cap) unchanged when ZTOOLS.GPULOCKOWNERPARITY grew it.

use super::*;
use crate::test_env::TestEnv;

/// `OWNER_ENV` is MUTATED by production code -- set at
/// [`GpuLockGuard::acquire_at`], removed in [`GpuLockGuard::drop`] -- so
/// these tests had the same leak every other env-mutating test had: a
/// panic between the two leaves the variable set for the rest of the
/// binary, and `foreign_holder()` then reports every later lock as
/// inherited rather than foreign. The guard clears it on the way in and
/// restores it on the way out, and the last test here proves the round trip.
#[test]
#[serial_test::serial]
fn test_lock_acquire_and_release() {
    let env = TestEnv::new();
    let temp = tempfile::tempdir().unwrap();
    let lock_path = temp.path().join("test_gpu.lock");

    {
        let guard = GpuLockGuard::acquire_at(
            &lock_path,
            "test-run",
            Duration::from_secs(2),
            Duration::from_secs(60),
        )
        .unwrap();
        assert!(lock_path.exists());
        assert!(lock_path.join("owner").exists());
        // Production SET the owner env on acquire.
        assert_eq!(
            std::env::var(OWNER_ENV).ok(),
            Some(std::process::id().to_string()),
            "acquiring records the holder for inheritance"
        );
        guard.heartbeat();
        assert!(!is_expired(&lock_path, Duration::from_secs(60)));
    }

    assert!(
        !lock_path.exists(),
        "lock directory should be cleaned up on drop"
    );
    assert!(
        std::env::var_os(OWNER_ENV).is_none(),
        "releasing clears the inherited owner, or every later test reads this \
         process as its own holder"
    );
    drop(env);
}

#[test]
#[serial_test::serial]
fn test_lock_reclaims_dead_owner() {
    let env = TestEnv::new();
    let temp = tempfile::tempdir().unwrap();
    let lock_path = temp.path().join("stale_gpu.lock");
    fs::create_dir_all(&lock_path).unwrap();
    // A fake dead PID (9999999)
    fs::write(
        lock_path.join("owner"),
        "9999999\nSun Aug 18 10:00:00 2026\nfake (pid 9999999)\n",
    )
    .unwrap();

    let guard = GpuLockGuard::acquire_at(
        &lock_path,
        "fresh-run",
        Duration::from_secs(2),
        Duration::from_secs(60),
    )
    .unwrap();
    assert!(guard.acquired);
    assert!(lock_path.exists());
    let owner = read_owner(&lock_path).unwrap();
    assert_eq!(owner.0, std::process::id().to_string());
    assert!(
        !is_owner_alive(&temp.path().join("never-locked")),
        "a directory with no owner file is nobody's lock"
    );
    drop(guard);
    drop(env);
}

/// The machine-wide lock path is unreachable from inside the sandbox, which
/// is the whole reason `ZTOOLS_GPU_LOCK_DIR` is redirected and not cleared.
#[test]
#[serial_test::serial]
fn the_sandboxed_lock_dir_is_not_the_machine_wide_one() {
    let env = TestEnv::new();
    assert_eq!(lock_dir(), env.path(DIR_ENV));
    assert_ne!(lock_dir(), PathBuf::from(DEFAULT_LOCK_DIR));
    assert!(
        !lock_dir().exists(),
        "an absent lock directory is a FREE lock, not a held one"
    );
    drop(env);
}

#[test]
#[serial_test::serial]
fn the_owner_env_survives_a_test_that_panics_mid_acquire() {
    // The property the guard buys: `OWNER_ENV` is process-global and a
    // panic between acquire and drop used to leave it set forever. Here it
    // is unwound through `catch_unwind` while the guard is alive, and the
    // value must be gone afterwards.
    crate::test_env::with_env_lock(|_lock| {
        let env = TestEnv::redirected();
        let temp = tempfile::tempdir().unwrap();
        let lock_path = temp.path().join("panicking.lock");
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _guard = GpuLockGuard::acquire_at(
                &lock_path,
                "panicking-run",
                Duration::from_secs(2),
                Duration::from_secs(60),
            )
            .unwrap();
            assert!(std::env::var(OWNER_ENV).is_ok(), "acquire set the owner");
            panic!("unwind with the lock held");
        }));
        assert!(result.is_err(), "the closure must have panicked");
        assert!(
            std::env::var_os(OWNER_ENV).is_none(),
            "dropping the guard through an unwind must clear the inherited \
             owner; this is the leak that made a later test see its own pid \
             as a foreign holder"
        );
        drop(env);
    });
}
