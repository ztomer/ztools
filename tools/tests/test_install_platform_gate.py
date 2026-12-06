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

Modelled on the sibling gates (app_updates and sys_updater each drive their
build.sh through the same shape of seam, sourcing the same platform.sh).
"""

import json
import os
import stat
import subprocess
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


def _env(binroot, home, os_name, arch, **overrides):
    """install.sh's environment, built from scratch rather than inherited, so a
    ZTOOLS_OS or ZTOOLS_ARCH in the caller's shell cannot mask the combination
    under test -- an inherited override that silently won is a test that proves
    nothing."""
    env = {
        "PATH": f"{binroot}:/usr/bin:/bin:/usr/sbin:/sbin",
        "HOME": str(home),
        "NO_COLOR": "1",
        "GOH_DIR": _goh(),
        "ZTOOLS_OS": os_name,
        "ZTOOLS_ARCH": arch,
        "ZTOOLS_PLATFORM_CHECK_ONLY": "1",
    }
    env.update(overrides)
    return env


def _install_sh(env):
    return subprocess.run(
        ["/bin/bash", str(INSTALL)],
        capture_output=True,
        text=True,
        env=env,
        cwd=str(REPO),
        # Not an exception path: a reject IS a result here, and the tests assert
        # on the code and the message.
        check=False,
        timeout=TIMEOUT,
        stdin=subprocess.DEVNULL,
    )


@pytest.fixture
def run(tmp_path, stub_bin, install_discovery):
    """Run the REAL install.sh through the OS/ARCH seam, stopping after the gate.

    Every test that runs the gate is held, at teardown, to having started no
    build or brew call and created no install dir: the gate stops before all of
    them on both verdicts. Proven two independent ways, because they fail
    differently: the sentinel catches a command being RUN, the install dir
    anything landing on disk.
    """
    binroot, home = stub_bin
    sentinel = tmp_path / "reached"
    install_dir = tmp_path / "install-bin"

    def _run(os_name, arch, **overrides):
        env = _env(
            binroot,
            home,
            os_name,
            arch,
            **install_discovery.cache_env,
            ZTOOLS_TEST_REACHED=str(sentinel),
            ZTOOLS_INSTALL_DIR=str(install_dir),
        )
        env.update(overrides)
        return _install_sh(env)

    yield _run
    assert not sentinel.exists(), (
        "install.sh reached a toolchain before the gate stopped it: " + sentinel.read_text()
    )
    assert not install_dir.exists(), "install.sh created the install dir"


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
    platform.sh is beside the manifest, and install.sh accepts Darwin/arm64
    through it. Every other row replays this read, so this is the test that sees
    install.sh's query drift from what cargo really prints.

    And the accept path touched no toolchain. Proven two independent ways,
    because they fail differently: the sentinel catches a command being RUN, and
    the install dir catches anything landing on disk. Either alone is a single
    point of failure -- a build that never invoked cargo through PATH, or an
    install whose commands all resolved elsewhere.
    """
    r = install_discovery.result
    assert r.returncode == 0, _out(r)
    assert "gate ok: Darwin/arm64" in _out(r)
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


@pytest.mark.parametrize(
    "os_name,arch",
    # The library's accept set (Darwin/arm64 is the discovery test above).
    # Linux x86_64 is the row "drop Intel" must never take with it; aarch64 is
    # Linux's other half.
    [("Linux", "x86_64"), ("Linux", "aarch64")],
)
def test_supported_platforms_pass_the_gate(run, os_name, arch):
    r = run(os_name, arch)
    assert r.returncode == 0, f"{os_name}/{arch} must pass: {_out(r)}"
    assert f"gate ok: {os_name}/{arch}" in _out(r)


# ── reject: macOS Intel ───────────────────────────────────────────────────────


def test_macos_intel_is_rejected_before_any_build(run):
    """The specific loss, so the message can say WHY rather than only what.

    And the reject fails BEFORE the build, not after it (the `run` fixture's
    teardown): this is the direction that used to ship a binary nobody tested,
    and a warn-and-build fallback cannot be caught by anything the script does
    afterwards.
    """
    r = run("Darwin", "x86_64")
    assert r.returncode == 1, f"Darwin/x86_64 must hard-fail, got {r.returncode}"
    out = _out(r)
    # What uname (or the seam) actually reported, so an alias cannot hide the host.
    assert "unsupported platform Darwin/x86_64" in out
    assert "Intel Macs are dropped" in out
    # Linux x86_64 must NOT be collateral: "drop Intel" is macOS-specific, and a
    # message implying otherwise would push someone to delete the Linux path.
    assert "Linux x86_64 remains supported" in out
    assert SUPPORTED in out


# ── reject: 32-bit ────────────────────────────────────────────────────────────


@pytest.mark.parametrize("os_name,arch", [("Darwin", "i386"), ("Linux", "i686")])
def test_32bit_is_rejected_on_every_os(run, os_name, arch):
    """64-bit first, on every OS: a Mac, and Linux's one reject row.

    Ordering is the point on the Mac: if the macOS-Intel branch ran first, a
    32-bit Mac would be told Intel Macs are dropped -- true, and the wrong
    diagnosis for `uname -m` reporting i386, which is not an Intel Mac at all.
    The Linux row is what catches a gate skipped for Linux, whose other rows all
    accept.
    """
    r = run(os_name, arch)
    assert r.returncode == 1, f"{os_name}/{arch} must hard-fail"
    out = _out(r)
    assert f"unsupported platform {os_name}/{arch}" in out
    assert "64-bit only" in out
    assert "32-bit is never supported" in out
    assert "Intel Macs are dropped" not in out
    assert SUPPORTED in out


# ── reject: unknown OS ────────────────────────────────────────────────────────


def test_unknown_os_is_rejected(run):
    r = run("FreeBSD", "x86_64")
    assert r.returncode == 1, f"FreeBSD must hard-fail, got {r.returncode}"
    out = _out(r)
    assert "unsupported platform FreeBSD/x86_64" in out
    assert "neither macOS nor Linux" in out
    assert SUPPORTED in out


# ── the gate is early, and it is a gate and not a warning ─────────────────────


def test_missing_dependencies_are_named(tmp_path):
    """ "brew: command not found" is not a diagnosis.

    An empty PATH plus an absolute /bin/bash means none of cargo, jq or brew can
    possibly resolve, so this reaches require_commands and nothing else -- no
    build, no install. The precondition is asserted rather than assumed: macOS
    ships jq in /usr/bin, and a PATH that happened to contain cargo would have
    this test invoke a real release build.
    """
    empty = tmp_path / "empty-path"
    empty.mkdir()
    for name in TOOL_COMMANDS:
        found = subprocess.run(
            ["/bin/bash", "-c", f"command -v {name}"],
            capture_output=True,
            text=True,
            env={"PATH": str(empty)},
            check=False,
            timeout=TIMEOUT,
            stdin=subprocess.DEVNULL,
        )
        assert found.returncode != 0, (
            f"{name} resolves under the empty PATH; this test would build for real"
        )

    env = _env(empty, tmp_path, "Linux", "x86_64", ZTOOLS_PLATFORM_CHECK_ONLY="")
    env.update(PATH=str(empty), GOH_DIR=str(tmp_path / "nope"))
    r = _install_sh(env)
    assert r.returncode == 1, _out(r)
    out = _out(r).lower()
    assert "missing required command" in out
    assert "cargo" in out
    assert "jq" in out
    # The point of the fix: no 127, and nothing blaming a package that is only
    # missing because the platform was wrong.
    assert "command not found" not in out
    assert "installing binaries" not in out.lower()


def test_the_gate_hard_fails_without_the_house_tui(run, tmp_path):
    """A missing tui/lib.sh must not turn `die` into "die: command not found".

    tui/lib.sh was once deleted while scripts still sourced it, and `die` became
    a 127 with no message -- so install.sh's helpers are DEFINED before the
    source, not merely checked for. Under `set -e` a `return` from a sourced file
    also returns from the SOURCE and the caller carries on, which is why the
    fallback is a definition.
    """
    r = run("Darwin", "x86_64", GOH_DIR=str(tmp_path / "no-tui-here"))
    assert r.returncode == 1, _out(r)
    out = _out(r)
    assert "Darwin/x86_64" in out
    assert "command not found" not in out
    assert "no tui/lib.sh" in out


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
