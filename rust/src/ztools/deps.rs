//! ztools' runtime dependency table, with its pinned versions.
//!
//! The ONE place every external binary, browser and Python module ztools
//! shells out to or loads is declared, with its install command. The shape that probes and
//! installs is [`house_lib::selfheal`], and the rows several tools share (brew,
//! python3, the Camoufox package and browser, with their pins and the fetch
//! script) are [`house_lib::rows`]; this file is only the table and the real
//! [`Host`].
//!
//! Homebrew cannot pin a formula to an exact version, so a brew row's `pin` is
//! the version ztools was verified against and `brew install` takes the
//! current bottle; the pip and Camoufox rows install exactly their pin.

use std::path::PathBuf;
use std::process::{Command, Stdio};

use house_lib::rows;
use house_lib::selfheal::{Dependency, Health, Host, Probe, ensure, switched_off};

/// The switch that turns installing off (`0`/`off`/`no`/`false`).
pub const SWITCH: &str = "ZTOOLS_SELF_HEAL";

/// Every runtime dependency, prerequisites before the rows that need them.
pub const TABLE: &[Dependency] = &[
    rows::BREW,
    rows::PYTHON3,
    rows::CAMOUFOX_PACKAGE,
    Dependency {
        needed_for: "the twitter timeline collector",
        ..rows::CAMOUFOX_BROWSER
    },
    Dependency {
        name: "bat",
        pin: "0.26.1",
        needed_for: "rendering markdown in a terminal",
        probe: Probe::Command("bat"),
        install: &["brew", "install", "bat"],
        requires: &["brew"],
        manual: "",
    },
    Dependency {
        name: "fm",
        pin: "macOS 27",
        needed_for: "the on-device model fallback",
        probe: Probe::Command("/usr/bin/fm"),
        install: &[],
        requires: &[],
        manual: "it ships with macOS 27 and nothing else installs it; the fallback is off without it",
    },
];

/// The real machine: `PATH`, `python3`, the Camoufox cache, stderr.
pub struct SystemHost;

impl Host for SystemHost {
    fn probe(&self, dep: &Dependency) -> Option<String> {
        match dep.probe {
            Probe::Command(cmd) => on_path(cmd).map(|p| p.display().to_string()),
            Probe::PythonModule(module) => Command::new("python3")
                .args(["-c", &format!("import {module}")])
                .stdin(Stdio::null())
                .output()
                .ok()
                .filter(|o| o.status.success())
                .map(|_| format!("python module {module}")),
            Probe::Located(_) => crate::ztools::twitter::browser_bin::resolve()
                .ok()
                .map(|p| p.display().to_string()),
        }
    }

    fn install(&self, argv: &[&str]) -> Result<(), String> {
        if switched_off(std::env::var(SWITCH).ok().as_deref()) {
            return Err(format!("self-heal is off ({SWITCH})"));
        }
        let (program, rest) = argv.split_first().ok_or("empty install command")?;
        let mut child = Command::new(program)
            .args(rest)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| format!("cannot run {program}: {e}"))?;

        let stdout = child.stdout.take();
        let stderr_reader = {
            let mut stderr = child.stderr.take();
            std::thread::spawn(move || {
                let mut buf = Vec::new();
                if let Some(ref mut s) = stderr {
                    let _ = std::io::Read::read_to_end(s, &mut buf);
                }
                buf
            })
        };

        if let Some(out) = stdout {
            use std::io::BufRead;
            for line in std::io::BufReader::new(out).lines().map_while(Result::ok) {
                let trimmed = line.trim();
                if !trimmed.is_empty() {
                    self.say(trimmed);
                }
            }
        }

        let status = child
            .wait()
            .map_err(|e| format!("cannot wait for {program}: {e}"))?;
        let stderr_bytes = stderr_reader.join().unwrap_or_default();

        if status.success() {
            return Ok(());
        }
        let stderr = String::from_utf8_lossy(&stderr_bytes);
        let last = stderr.lines().rev().find(|l| !l.trim().is_empty());
        Err(last.map_or_else(
            || status.to_string(),
            |line| format!("{status}: {}", line.trim()),
        ))
    }

    fn say(&self, line: &str) {
        eprintln!("{line}");
    }
}

/// An executable named `cmd`: a path with a `/` is checked as is, a bare name
/// is resolved by the shell's own `command -v` (the lookup every spawn makes,
/// so the probe and the use cannot disagree about `PATH`).
#[must_use]
pub fn on_path(cmd: &str) -> Option<PathBuf> {
    use std::os::unix::fs::PermissionsExt;
    let resolved = if cmd.contains('/') {
        PathBuf::from(cmd)
    } else {
        let out = Command::new("/bin/sh")
            .args(["-c", "command -v \"$1\"", "sh", cmd])
            .stdin(Stdio::null())
            .output()
            .ok()?;
        PathBuf::from(String::from_utf8_lossy(&out.stdout).trim())
    };
    std::fs::metadata(&resolved)
        .is_ok_and(|m| m.is_file() && m.permissions().mode() & 0o111 != 0)
        .then_some(resolved)
}

/// Ensure one row on the real machine.
#[must_use]
pub fn ensure_system(name: &str) -> Health {
    ensure(TABLE, name, &SystemHost)
}

/// `ztools deps`: ensure every row, print the table.
///
/// # Errors
///
/// When any row stays unavailable — the table says which, and why.
pub fn cli() -> anyhow::Result<()> {
    let rows = house_lib::selfheal::ensure_all(TABLE, &SystemHost);
    print!("{}", house_lib::selfheal::render(&rows));
    let down: Vec<&str> = rows
        .iter()
        .filter(|(_, h)| h.location().is_none())
        .map(|(d, _)| d.name)
        .collect();
    if down.is_empty() {
        Ok(())
    } else {
        anyhow::bail!("unavailable: {}", down.join(", "))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use house_lib::selfheal::lookup;

    #[test]
    fn every_prerequisite_names_a_row_declared_before_it() {
        for (i, dep) in TABLE.iter().enumerate() {
            for req in dep.requires {
                let at = TABLE.iter().position(|d| d.name == *req);
                assert!(at.is_some_and(|a| a < i), "{} needs {req}", dep.name);
            }
            assert!(
                !dep.install.is_empty() || !dep.manual.is_empty(),
                "{}: a row with no install command must say why",
                dep.name
            );
        }
    }

    #[test]
    fn the_browser_row_installs_exactly_its_pin() {
        let row = lookup(TABLE, "camoufox-browser").unwrap();
        assert!(row.install.last().unwrap().ends_with(row.pin));
        let pkg = lookup(TABLE, "camoufox-python").unwrap();
        assert!(pkg.install.last().unwrap().ends_with(pkg.pin));
    }

    #[test]
    fn the_system_probe_sees_a_real_command_and_not_a_fake_one() {
        let sh = Dependency {
            probe: Probe::Command("sh"),
            ..TABLE[0]
        };
        assert!(SystemHost.probe(&sh).is_some());
        let none = Dependency {
            probe: Probe::Command("/nonexistent/ztools-no-such-tool"),
            ..TABLE[0]
        };
        assert!(SystemHost.probe(&none).is_none());
        let module = Dependency {
            probe: Probe::PythonModule("ztools_no_such_module_xyz"),
            ..TABLE[0]
        };
        assert!(SystemHost.probe(&module).is_none());
    }

    #[test]
    fn the_system_installer_reports_failure_with_its_reason() {
        let err = SystemHost.install(&["/bin/sh", "-c", "echo boom >&2; exit 3"]);
        let err = err.unwrap_err();
        assert!(err.contains("boom"), "{err}");
        assert!(SystemHost.install(&["/bin/sh", "-c", "exit 0"]).is_ok());
        assert!(
            SystemHost
                .install(&["/nonexistent/ztools-installer"])
                .is_err()
        );
        assert!(SystemHost.install(&[]).is_err());
    }

    #[test]
    fn the_installer_relays_every_nonblank_output_line_and_heeds_the_switch() {
        let env = crate::test_env::TestEnv::new();
        assert!(
            SystemHost
                .install(&["/bin/sh", "-c", "echo fetching; echo; echo done"])
                .is_ok()
        );
        env.set(SWITCH, "off");
        let err = SystemHost
            .install(&["/bin/sh", "-c", "exit 0"])
            .unwrap_err();
        assert!(err.contains("self-heal is off"), "{err}");
        drop(env);
    }

    #[test]
    fn a_located_row_is_probed_by_its_resolver_and_a_manual_row_never_installs() {
        // The sandbox unsets CAMOUFOX_BIN and empties HOME: no browser to find.
        let _env = crate::test_env::TestEnv::new();
        let browser = lookup(TABLE, "camoufox-browser").unwrap();
        assert_eq!(
            SystemHost.probe(browser).is_some(),
            crate::ztools::twitter::browser_bin::resolve().is_ok()
        );
        // `fm` has no install command, so ensuring it only probes.
        let fm = ensure_system("fm");
        assert_eq!(
            fm.location().is_some(),
            std::path::Path::new("/usr/bin/fm").exists()
        );
    }
}
