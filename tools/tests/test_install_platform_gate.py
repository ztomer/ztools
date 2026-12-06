"""install.sh's platform gate: 64-bit only, macOS Apple silicon only.

House rule (operator standing rules): every unsupported OS/arch combination is a
HARD FAILURE in the build/install script, never an `arch` `case` whose `*)`
warns and builds anyway -- that silently ships a binary nobody tested on that
platform. "Drop Intel" is macOS-SPECIFIC: Linux x86_64 and aarch64 stay
supported, so an x86_64 code path may never be deleted without checking whether
it still serves Linux.

install.sh had no gate at all: it read `uname` nowhere, called `brew --prefix`
unconditionally and built whatever it happened to be standing on. On an Intel
Mac that installed a binary nobody has ever tested; on Linux with no Homebrew it
died with "brew: command not found", which names a missing package rather than
the unsupported platform that caused it.

BOTH DIRECTIONS ON ONE MACHINE. The gate derives its verdict from ZTOOLS_OS and
ZTOOLS_ARCH and returns at ZTOOLS_PLATFORM_CHECK_ONLY=1, which fires AFTER the
gate and BEFORE the dependency check, the build and the install -- so the accept
path is testable here on this Apple silicon Mac, and no test in this file can
install a binary as a side effect of checking the gate. The discovery test (accept)
and the Intel row (reject) prove that rather than assuming it.

THE DECISION IS THE LIBRARY'S (LIB.1). install.sh no longer carries its own
case statements: it finds house-lib's `platform.sh` through `cargo metadata` and
calls `house_platform_check`, the same decision as `house_lib::platform::check`
(the library's own tests hold the two forms to each other). So the gate needs a
REAL cargo and jq on PATH to read the dependency graph -- `cargo metadata`
fetches house-lib and builds nothing -- and the messages asserted here are the
library's text.

ONE REAL READ PER SESSION (ZT.INSTALLGATEROWS). That read is a real toolchain
call, and every row used to pay it: 35 rows, 12.1 s with the brew-ownership
file. `test_the_real_dependency_graph_finds_the_gate` keeps the read unmocked
(conftest's `install_discovery` runs install.sh once with the real cargo);
every other row answers `cargo metadata` from what that real cargo printed, so
install.sh's own query still picks house-lib out of the real graph, and every
other cargo call is caught. One row per verdict: the spellings (Darwin/macOS,
arm64/aarch64, i386/i686/armv7l/armhf, the unknown OSes) are house-lib's
aliases, held by its own tests; install.sh has no OS/arch branch of its own
(`test_the_gate_is_the_librarys_not_a_copy`).

ONE BASH FOR EVERY ROW (ZT.SPAWNINSTALLROWS). A run of the whole script per
row started install.sh, the house TUI and the stubs a dozen times. Sourced,
install.sh only defines its steps and returns; `ROW_RUNNER` sources it once and
runs each row through `ztools_main`, the flow the script itself runs, in a
subshell of its own, and each row is asserted from what it left. The discovery
run stays the one unsourced run of the gate.

Modelled on the sibling gates (app_updates and sys_updater each drive their
build.sh through the same shape of seam, sourcing the same platform.sh).
"""

import json
import os
import stat
import subprocess
from dataclasses import dataclass
from pathlib import Path

import pytest
from conftest import REAL_JQ

REPO = Path(__file__).resolve().parent.parent.parent  # tools/tests/ -> repo root
INSTALL = REPO / "install.sh"

#: The gate settles in milliseconds. Bounded, because a lock/gate test that can
#: block indefinitely is not a test -- it is a hang with no indication of where.
TIMEOUT = 30

#: Everything install.sh needs a real toolchain for. Stubbed at the FRONT of PATH
#: so a build or a `brew --prefix` is CAUGHT rather than performed.
TOOL_COMMANDS = ("cargo", "jq", "brew")


#: The library's accept set, quoted verbatim from the message it prints on a
#: reject. Asserted on every rejection: a gate that stops naming what IS
#: supported is a gate nobody can act on the message of.
SUPPORTED = "macOS/arm64, Linux/x86_64, Linux/aarch64"


def _goh() -> str:
    """The house TUI checkout, as the script itself resolves it."""
    return os.environ.get("GOH_DIR", str(Path.home() / "Projects" / "gates_of_heck"))


@pytest.fixture(scope="module")
def stub_bin(tmp_path_factory, install_discovery):
    """A PATH whose cargo replays the session's real graph and records the rest.

    `cargo metadata` prints what the real cargo printed for this tree
    (conftest's `install_discovery`); every other cargo call (a build) and every
    brew call is recorded in $ZTOOLS_TEST_REACHED and fails. That makes "nothing
    was built and nothing was installed" an assertion, not a hope.

    One directory for the module, and one HOME beside it: the house TUI caches
    its python probe keyed by PATH and HOME, so a stub dir or HOME per test
    re-ran the probe per test (+0.05 s each, measured).
    """
    root = tmp_path_factory.mktemp("gate-stubs")
    binroot = root / "bin"
    binroot.mkdir()
    record = 'echo "$(basename "$0") $*" >> "$ZTOOLS_TEST_REACHED"\nexit 1\n'
    scripts = {
        "cargo": f"#!/bin/sh\n{install_discovery.metadata_replay()}{record}",
        "jq": f'#!/bin/sh\nexec "{REAL_JQ}" "$@"\n',
        "brew": f"#!/bin/sh\n{record}",
    }
    for name in TOOL_COMMANDS:
        path = binroot / name
        path.write_text(scripts[name])
        path.chmod(path.stat().st_mode | stat.S_IEXEC)
    home = root / "home"
    home.mkdir()
    return binroot, home


def _env(binroot, home, **overrides):
    """install.sh's environment, built from scratch rather than inherited, so a
    ZTOOLS_OS or ZTOOLS_ARCH in the caller's shell cannot mask the combination
    under test -- an inherited override that silently won is a test that proves
    nothing. The row runner sets the seam per row."""
    env = {
        "PATH": f"{binroot}:/usr/bin:/bin:/usr/sbin:/sbin",
        "HOME": str(home),
        "NO_COLOR": "1",
        "GOH_DIR": _goh(),
    }
    env.update(overrides)
    return env


#: One bash for every row (ZT.SPAWNINSTALLROWS). Sourced, install.sh only
#: defines its steps and returns; each row runs `ztools_main`, the flow the
#: script itself runs, in a subshell of its own with the row's seam values, and
#: leaves its output, status, what it reached and whether it made the install
#: dir in files named after it, so each row is asserted on its own.
#:
#: The runner sets no shell option of its own: every row runs under exactly the
#: options install.sh sets (a row's status is read with `wait`, so its subshell
#: is never in a context where `set -e` is ignored). The rows without the house
#: TUI (`bare`) run FIRST, before anything of install.sh or the TUI exists in
#: this bash, so their subshell sources install.sh as a fresh bash would, with
#: GOH_DIR pointing nowhere and every seam value (and the empty PATH) in place
#: before its first line. Then the runner sources install.sh with the TUI, which
#: must print nothing, and runs the rest.
ROW_RUNNER = r"""
RUNNER_INSTALL=$1 RUNNER_OUT=$2 RUNNER_EMPTY=$3
row() {
    local name=$1
    shift
    (
        export ZTOOLS_TEST_REACHED="$RUNNER_OUT/$name.reached"
        ZTOOLS_INSTALL_DIR="$RUNNER_OUT/$name.install-bin"
        "$@"
    ) >"$RUNNER_OUT/$name.out" 2>&1 &
    if wait "$!"; then echo 0; else echo "$?"; fi >"$RUNNER_OUT/$name.rc"
}
seam() {
    export ZTOOLS_OS=$1 ZTOOLS_ARCH=$2 ZTOOLS_PLATFORM_CHECK_ONLY=$3
    shift 3
    "$@"
}
bare() {
    GOH_DIR=$1
    shift
    . "$RUNNER_INSTALL"
    "$@"
}
no_path() {
    PATH=$RUNNER_EMPTY
    local c
    for c in @TOOLS@; do
        if command -v "$c"; then
            echo "PRECONDITION: $c resolves under the empty PATH; this row would build for real"
            exit 3
        fi
    done
    "$@"
}
"""

#: name -> the row's command line in the runner, run before the runner sources
#: install.sh: a fresh bash with no house TUI.
BARE_ROWS = {
    "no-tui": 'seam Darwin x86_64 1 bare "$RUNNER_OUT/no-tui-here" ztools_main',
    # The check-only exit is off, as on a real install.
    "missing-dependencies": 'seam Linux x86_64 "" no_path bare "$RUNNER_OUT/nope" ztools_main',
}

#: name -> the row's command line, run after the runner sourced install.sh with
#: the house TUI. The accept set (this Mac is the discovery test), every
#: reject rule once, and the argument parse before the gate.
ROWS = {
    # Linux x86_64 is the row "drop Intel" must never take with it; aarch64 is
    # Linux's other half.
    "Linux/x86_64": "seam Linux x86_64 1 ztools_main",
    "Linux/aarch64": "seam Linux aarch64 1 ztools_main",
    "Darwin/x86_64": "seam Darwin x86_64 1 ztools_main",
    "Darwin/i386": "seam Darwin i386 1 ztools_main",
    "Linux/i686": "seam Linux i686 1 ztools_main",
    "FreeBSD/x86_64": "seam FreeBSD x86_64 1 ztools_main",
    "unknown-argument": 'seam Linux x86_64 "" ztools_main --bogus',
}


@dataclass(frozen=True)
class Row:
    """What one row of the runner left behind."""

    returncode: int
    out: str
    #: The toolchain calls it reached (the stub's record), "" for none.
    reached: str
    #: Whether its ZTOOLS_INSTALL_DIR exists afterwards.
    made_install_dir: bool


@pytest.fixture(scope="module")
def rows(tmp_path_factory, stub_bin, install_discovery):
    """Every row, from ONE bash that sources install.sh (see ROW_RUNNER).

    Every row is held, by the test that asserts it, to having started no build
    or brew call and created no install dir: the gate stops before all of them
    on both verdicts. Proven two independent ways, because they fail
    differently: the sentinel catches a command being RUN, the install dir
    anything landing on disk.
    """
    binroot, home = stub_bin
    out = tmp_path_factory.mktemp("gate-rows")
    empty = out / "empty-path"
    empty.mkdir()
    keys = {name: f"r{i}" for i, name in enumerate([*BARE_ROWS, *ROWS])}

    def lines(rows):
        return "".join(f"row {keys[name]} {cmd}\n" for name, cmd in rows.items())

    script = (
        ROW_RUNNER.replace("@TOOLS@", " ".join(TOOL_COMMANDS))
        + lines(BARE_ROWS)
        + '. "$RUNNER_INSTALL"\n'
        + lines(ROWS)
    )
    env = _env(binroot, home, **install_discovery.cache_env)
    runner = subprocess.run(
        ["/bin/bash", "-c", script, "gate-rows", str(INSTALL), str(out), str(empty)],
        capture_output=True,
        text=True,
        env=env,
        cwd=str(REPO),
        check=False,
        timeout=TIMEOUT,
        stdin=subprocess.DEVNULL,
    )
    assert runner.returncode == 0, _out(runner)
    # Sourced with the house TUI, install.sh prints nothing: what a row says is its own.
    assert _out(runner) == "", _out(runner)
    result = {}
    for name, key in keys.items():
        rc = out / f"{key}.rc"
        assert rc.is_file(), f"row {name} never ran: {_out(runner)}"
        reached = out / f"{key}.reached"
        result[name] = Row(
            returncode=int(rc.read_text()),
            out=(out / f"{key}.out").read_text(),
            reached=reached.read_text() if reached.exists() else "",
            made_install_dir=(out / f"{key}.install-bin").exists(),
        )
    return result


def _row(rows, name):
    """The row, held to the gate stopping before every toolchain call and write."""
    r = rows[name]
    assert not r.reached, f"{name}: install.sh reached a toolchain before stopping: {r.reached}"
    assert not r.made_install_dir, f"{name}: install.sh created the install dir"
    return r


def _out(result):
    """stdout and stderr together.

    Which stream carries what depends on whether the house TUI was found: its
    `ok` prints to stdout, the plain-text fallback `ok` in install.sh prints to
    stderr. A test that pinned one stream would be asserting which of the two
    degraded modes the machine happens to be in.
    """
    return result.stdout + result.stderr


# ── the one real dependency-graph read ────────────────────────────────────────


def test_the_real_dependency_graph_finds_the_gate(install_discovery):
    """The discovery itself, unmocked, on the accept path of this Mac's platform.

    The real `cargo metadata` over rust/Cargo.toml names house-lib, its
    platform.sh is beside the manifest, and install.sh accepts this Mac
    (macOS/aarch64, the library's alias spellings) through it. Every other row
    replays this read, so this is the test that sees install.sh's query drift
    from what cargo really prints. It is also the one
    run of the whole script, unsourced, on the accept path.

    And the accept path touched no toolchain. Proven two independent ways,
    because they fail differently: the sentinel catches a command being RUN, and
    the install dir catches anything landing on disk. Either alone is a single
    point of failure -- a build that never invoked cargo through PATH, or an
    install whose commands all resolved elsewhere.
    """
    r = install_discovery.result
    assert r.returncode == 0, _out(r)
    assert "gate ok: macOS/aarch64" in _out(r)
    graph = json.loads(install_discovery.graph.read_text())
    manifests = [p["manifest_path"] for p in graph["packages"] if p["name"] == "house-lib"]
    assert len(manifests) == 1, f"the real graph names house-lib {len(manifests)} times"
    assert (Path(manifests[0]).parent / "platform.sh").is_file()
    assert not install_discovery.reached.exists(), (
        "install.sh reached a toolchain before the check-only exit: "
        + install_discovery.reached.read_text()
    )
    assert not install_discovery.install_dir.exists(), "install.sh created the install dir"


# ── accept ────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("platform", ["Linux/x86_64", "Linux/aarch64"])
def test_supported_platforms_pass_the_gate(rows, platform):
    r = _row(rows, platform)
    assert r.returncode == 0, f"{platform} must pass: {r.out}"
    assert f"gate ok: {platform}" in r.out


# ── reject: macOS Intel ───────────────────────────────────────────────────────


def test_macos_intel_is_rejected_before_any_build(rows):
    """The specific loss, so the message can say WHY rather than only what.

    And the reject fails BEFORE the build, not after it (`_row`): this is the
    direction that used to ship a binary nobody tested, and a warn-and-build
    fallback cannot be caught by anything the script does afterwards.
    """
    r = _row(rows, "Darwin/x86_64")
    assert r.returncode == 1, f"Darwin/x86_64 must hard-fail, got {r.returncode}"
    # What uname (or the seam) actually reported, so an alias cannot hide the host.
    assert "unsupported platform Darwin/x86_64" in r.out
    assert "Intel Macs are dropped" in r.out
    # Linux x86_64 must NOT be collateral: "drop Intel" is macOS-specific, and a
    # message implying otherwise would push someone to delete the Linux path.
    assert "Linux x86_64 remains supported" in r.out
    assert SUPPORTED in r.out


# ── reject: 32-bit ────────────────────────────────────────────────────────────


@pytest.mark.parametrize("platform", ["Darwin/i386", "Linux/i686"])
def test_32bit_is_rejected_on_every_os(rows, platform):
    """64-bit first, on every OS: a Mac, and Linux's one reject row.

    Ordering is the point on the Mac: if the macOS-Intel branch ran first, a
    32-bit Mac would be told Intel Macs are dropped -- true, and the wrong
    diagnosis for `uname -m` reporting i386, which is not an Intel Mac at all.
    The Linux row is what catches a gate skipped for Linux, whose other rows all
    accept.
    """
    r = _row(rows, platform)
    assert r.returncode == 1, f"{platform} must hard-fail"
    assert f"unsupported platform {platform}" in r.out
    assert "64-bit only" in r.out
    assert "32-bit is never supported" in r.out
    assert "Intel Macs are dropped" not in r.out
    assert SUPPORTED in r.out


# ── reject: unknown OS ────────────────────────────────────────────────────────


def test_unknown_os_is_rejected(rows):
    r = _row(rows, "FreeBSD/x86_64")
    assert r.returncode == 1, f"FreeBSD must hard-fail, got {r.returncode}"
    assert "unsupported platform FreeBSD/x86_64" in r.out
    assert "neither macOS nor Linux" in r.out
    assert SUPPORTED in r.out


# ── the gate is early, and it is a gate and not a warning ─────────────────────


def test_an_unknown_argument_is_refused_before_anything_runs(rows):
    """Refused at the argument parse, on a platform that passes, before the gate's
    graph read and before any build or write (`_row`)."""
    r = _row(rows, "unknown-argument")
    assert r.returncode == 1, r.out
    assert "unknown argument: --bogus" in r.out
    assert "gate ok" not in r.out


def test_missing_dependencies_are_named(rows):
    """ "brew: command not found" is not a diagnosis.

    An empty PATH means none of cargo, jq or brew can possibly resolve, so this
    reaches require_commands and nothing else -- no build, no install. The
    precondition is asserted rather than assumed, in the row itself
    (`no_path`): macOS ships jq in /usr/bin, and a PATH that happened to contain
    cargo would have this row invoke a real release build. The check-only exit
    is off, as on a real install, and there is no house TUI.
    """
    r = _row(rows, "missing-dependencies")
    assert "PRECONDITION" not in r.out, r.out
    assert r.returncode == 1, r.out
    out = r.out.lower()
    assert "missing required command" in out
    assert "cargo" in out
    assert "jq" in out
    # The point of the fix: no 127, and nothing blaming a package that is only
    # missing because the platform was wrong.
    assert "command not found" not in out
    assert "installing binaries" not in out


def test_the_gate_hard_fails_without_the_house_tui(rows):
    """A missing tui/lib.sh must not turn `die` into "die: command not found".

    tui/lib.sh was once deleted while scripts still sourced it, and `die` became
    a 127 with no message -- so install.sh's helpers are DEFINED before the
    source, not merely checked for. Under `set -e` a `return` from a sourced file
    also returns from the SOURCE and the caller carries on, which is why the
    fallback is a definition.
    """
    r = _row(rows, "no-tui")
    assert r.returncode == 1, r.out
    assert "Darwin/x86_64" in r.out
    assert "command not found" not in r.out
    assert "no tui/lib.sh" in r.out


# ── the fix is not silently reverted ──────────────────────────────────────────


def test_the_seam_is_documented_in_the_header():
    """The override is the escape hatch a developer needs, so it is documented --
    in the header, where someone reading the script looks first."""
    lines = INSTALL.read_text().splitlines()
    end = next((i for i, line in enumerate(lines) if not line.startswith("#")), 0)
    header = "\n".join(lines[:end])
    for var in ("ZTOOLS_OS", "ZTOOLS_ARCH", "ZTOOLS_PLATFORM_CHECK_ONLY"):
        assert var in header, f"{var} is not documented in install.sh's header"
    assert "uname" in header


def test_the_retired_target_dir_fallback_is_gone():
    """The second defect: `cargo metadata ... || echo "$HOME/.cache/cargo-target"`.

    Unreachable, because `set -e` cannot see a failure inside `$( ... || ... )` --
    and WRONG, because ~/.cargo/config.toml sets a machine-wide `build-dir`
    namespaced per workspace by path hash, so nothing is built under that path
    at all. A failure therefore pointed at a directory that cannot hold the
    artifact. The resolution is now loud and named.
    """
    source = INSTALL.read_text()
    # The executable lines only. The path is quoted in the comment explaining WHY
    # it was retired, and a test that greps the whole file cannot tell the
    # narration from the code -- it would fail on the fix that documents the
    # defect, and pass on any file that merely mentioned the old path.
    code = "\n".join(line for line in source.splitlines() if not line.lstrip().startswith("#"))
    assert ".cache/cargo-target" not in code
    # `-e` as well as `-r`: without it a missing key yields the string "null",
    # which is a path that does not exist and looks like an answer.
    assert "jq -er" in code


def test_the_gate_is_the_librarys_not_a_copy():
    """install.sh carried a third copy of the policy, whose spellings had drifted
    from sys_updater's and app_updates' (house-lib README, "Drift found"). The
    decision now lives in house-lib's platform.sh; this file may hold the seam and
    the call, and no accept set of its own."""
    code = "\n".join(
        line for line in INSTALL.read_text().splitlines() if not line.lstrip().startswith("#")
    )
    assert "house_platform_check" in code
    assert 'select(.name == "house-lib")' in code
    for copy in ("SUPPORTED_PLATFORMS=", "i686", "amd64)", "aarch64)", "x86_64 |"):
        assert copy not in code, f"install.sh still carries its own platform policy: {copy!r}"
