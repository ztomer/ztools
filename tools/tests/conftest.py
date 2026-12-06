"""Guards for the pytest suite over the shell tooling.

WHY THIS FILE EXISTS. `tools/osaurus_one.sh` exists to stop, start and SIGKILL a
4-35GB osaurus server: `stop_all` reads PIDs out of `pgrep` and `lsof` and then
kills them (osaurus_one.sh:145). A test that drives that script without stubbing
those commands does not merely measure the wrong thing -- it kills the server
another agent session is mid-measurement against, and that run's numbers get
filed as CLEAN, because the sample guard reads swap and compressor and never the
GPU. Several sessions run on this machine concurrently; that is the entire reason
the GPU lock exists.

`tools/tests/test_gpu_lock_shell.py` declares
`pytestmark = pytest.mark.sandboxed_server_script`, and until this file existed
that marker opted out of NOTHING: there was no conftest.py in the repo, so every
run printed `PytestUnknownMarkWarning` for it and the comment claiming a guard was
enforcing something was fiction. The tests WERE sandboxed -- by PATH-stubbing --
but nothing checked that they were.

So the guard is real now, and the marker is what makes it checkable instead of
assumed. A test carrying `sandboxed_server_script` DECLARES "this drives a script
that mutates the real server", and in exchange this fixture proves it.

WHAT IS PROVEN, and by what mechanism:

  * The machine is unreachable. `osaurus`, `pgrep`, `lsof` (the three
    `osaurus_one.sh:96` requires) and `curl` (its liveness probe) are shadowed
    ahead of the real ones on PATH by a tripwire that records the invocation and
    exits 97. A test that forgot its own stub therefore cannot reach the real
    server, AND the log is asserted EMPTY at teardown, so forgetting is a failure
    rather than a quietly machine-dependent result.

  * The machine-wide lock cannot come into existence. the house `gpu_lock.sh` takes the
    lock with `mkdir "$GPU_LOCK_DIR"` -- an ordinary PATH-resolved command, not a
    shell builtin -- so a `mkdir` interposer redirects that one path into this
    test's tmp_path and forwards every other mkdir. This is a seam, not a
    sampler: the wrong state is unrepresentable while a marked test runs, with no
    race and nothing to tune. (`ZTOOLS_GPU_LOCK_DIR` is also pointed at tmp_path
    by default, so a test that forgets to redirect it lands in tmp anyway. Only
    the mkdir moves; the owner write, the heartbeat and the release still name
    the real path, so such a test fails on its next write rather than quietly
    working.)

  * The lock is not otherwise disturbed. Its existence, the owner file's bytes and
    the directory's mtime are compared across the test. That catches the changes
    the interposer does not cover (a direct owner write, an `rm -rf`), and it is
    the one check that can report a FALSE positive: a peer eval that starts or
    finishes while a marked test runs moves the same bytes. The message says so.

RESIDUAL, stated rather than papered over. A read of the real lock changes none of
the three fields above, and a read is not the damage this guard prevents -- but it
does mean `--check` run against the real path is invisible here. `ZTOOLS_GPU_LOCK_DIR`
is the seam that prevents that, and the marked tests use it.

CALIBRATION, both directions. A deliberately unsandboxed test goes RED on this
fixture's teardown, and the sandboxed suite goes green. The real lock path is
injected as a fixture (`real_gpu_lock`) precisely so calibration can be proven
against a stand-in rather than against the path a live eval may be holding -- an
unchecked guard is a guard nobody has watched fail.

SCOPE, and why it is the marker rather than every test. `sweep_models.sh` and
`rerun_truncated.sh` also shell out to real `pgrep`/`kill`, and their tests
legitimately exercise those scripts; forcing the sandbox on every test in the
package would change the behaviour under test for scripts that are not the danger
this guard is about. A test that drives a server-mutating script therefore has to
say so with the marker -- which is the seam the original comment claimed and did
not have.
"""

import os
import shlex
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import pytest

#: The machine-wide GPU lock the house `gpu_lock.sh` falls back to when
#: `ZTOOLS_GPU_LOCK_DIR` is unset. A fixture, not a bare constant, so a test that
#: needs to watch the guard fire can substitute a stand-in path.
DEFAULT_REAL_GPU_LOCK = Path("/tmp/mac-osaurus-gpu.lock")

#: The commands through which the real machine is reachable from a test that
#: drives `osaurus_one.sh`, and which the test must therefore stub ITSELF:
#: `osaurus` starts a server, `pgrep` and `lsof` are what hand `stop_all` real
#: PIDs to SIGKILL, and `curl` is the liveness probe that decides whether the
#: script believes a server is up. Reached unstubbed, they measure -- or kill --
#: whatever the machine happens to be doing at that moment.
MACHINE_REACHING_COMMANDS = ("osaurus", "pgrep", "lsof", "curl")

#: Exit status of every refusal here. Distinct from any status the scripts under
#: test produce, so a swallowed non-zero cannot read as a normal result.
REFUSAL_EXIT = 97


@pytest.fixture
def real_gpu_lock():
    """The path whose being untouched this guard proves. Overridable for calibration."""
    return DEFAULT_REAL_GPU_LOCK


def _refusal_message(text):
    return f"REFUSING: a sandboxed_server_script test reached {text}. "


def _write_refuser(directory, name, log):
    """Shadow one real command with a stub that records the call and refuses it."""
    path = directory / name
    path.write_text(
        "#!/usr/bin/env bash\n"
        f'printf "%s\\n" "{name} $*" >> "{log}"\n'
        f'printf "%s\\n" "{_refusal_message(f"the REAL {name}")}" >&2\n'
        f"exit {REFUSAL_EXIT}\n"
    )
    path.chmod(0o755)
    return path


def _write_mkdir_interposer(directory, log, real_lock, redirect_to):
    """Point `mkdir` of the machine-wide lock somewhere harmless, forward the rest.

    This is the load-bearing piece. the house `gpu_lock.sh` takes the lock with a plain
    `mkdir` (line 260), which PATH resolves -- so intercepting the one path makes
    the real lock un-creatable while a marked test runs, deterministically. A
    comparison of the path before and after the test cannot do that: the script
    acquires on entry and releases on its EXIT trap, so a test that took the real
    lock and let the script finish left it byte-identical and the comparison
    reported "untouched". That blind spot was found by running the calibration,
    not by reasoning about it.

    REDIRECTED rather than refused, and the distinction is load-bearing too.
    `gpu_lock_acquire` loops `while ! mkdir ...` and reaches its timeout only if
    the holder looks ALIVE; a permanently-refused mkdir with no owner file reads
    as a stale lock forever, so a refusal would spin in that `while` loop until
    someone killed the run -- a hang instead of a failure.

    Only the mkdir is redirected, and that is enough. Everything downstream --
    `> "$GPU_LOCK_DIR/owner"` (gpu_lock.sh:281), the heartbeat `touch`, the
    release `rm -rf` -- still names the real path, so the script fails on its very
    next write with `No such file or directory` and stops. A test that aimed at
    the real lock therefore gets a loud failure and an untouched machine, which
    is the outcome; it does NOT get a working redirected lock, and nothing here
    pretends otherwise.
    """
    path = directory / "mkdir"
    path.write_text(
        "#!/usr/bin/env bash\n"
        "# The target of a mkdir is its LAST argument, whatever the flags are.\n"
        'for _ztools_target in "$@"; do :; done\n'
        f'if [ "$_ztools_target" = "{real_lock}" ]; then\n'
        # The doubled braces below are Python escaping; the script gets ${...}.
        f'  printf "%s\\n" "{real_lock}" >> "{log}"\n'
        f'  printf "%s\\n" "{_refusal_message(f"the machine-wide GPU lock at {real_lock}")}'
        f' -> {redirect_to}" >&2\n'
        f'  set -- "${{@:1:$#-1}}" "{redirect_to}"\n'
        "fi\n"
        'exec /bin/mkdir "$@"\n'
    )
    path.chmod(0o755)
    return path


def _fingerprint(path):
    """Every field of the real lock that touching it changes.

    Existence, the owner file's bytes, and the directory's mtime (which moves when
    a lock is taken, reclaimed or released).
    """
    try:
        mtime = path.stat().st_mtime_ns
    except OSError:
        return (False, None, None)
    try:
        owner = (path / "owner").read_bytes()
    except OSError:
        owner = None
    return (True, owner, mtime)


def _in_our_tree(pid):
    """Whether PID is this process or one of its descendants (walked up by ppid)."""
    me = os.getpid()
    seen = set()
    while pid > 1 and pid not in seen:
        if pid == me:
            return True
        seen.add(pid)
        try:
            out = subprocess.run(
                ["ps", "-o", "ppid=", "-p", str(pid)],
                capture_output=True,
                text=True,
                check=False,
                stdin=subprocess.DEVNULL,
            ).stdout.strip()
            pid = int(out)
        except ValueError:
            return False
    return False


def _lock_change_fault(before, after):
    """The fault to report when the real lock changed, or None when the change is a peer's.

    A peer eval may take or release the machine-wide lock while a test runs; that is
    not this suite's doing, and reading it as one sent push gates red on a peer's
    release. The suite is blamed when the lock is left held by this process or a
    process it started. A take-and-release by the suite leaves the fingerprint
    unchanged; the mkdir interposer catches that one.
    """
    if after == before or not after[0] or after[1] is None:
        return None
    try:
        pid = int(after[1].split(b"\n", 1)[0])
    except ValueError:
        return None
    if not _in_our_tree(pid):
        return None
    return f"the lock is held by this test process or its child (pid {pid}): {before} -> {after}"


@pytest.fixture(autouse=True)
def no_real_server_restart(request, tmp_path, monkeypatch, real_gpu_lock):
    """Prove a `sandboxed_server_script` test really is sandboxed, or fail it.

    Autouse, because the failure it prevents is not a wrong number in one test --
    it is a killed server on a machine several sessions share. Scoped to the
    marker for the reason in the module docstring.
    """
    if "sandboxed_server_script" not in request.keywords:
        yield
        return

    shadow = tmp_path / "the-machine-is-not-reachable-from-here"
    shadow.mkdir()
    commands_log = tmp_path / "reached-the-real-machine.log"
    lock_log = tmp_path / "redirected-the-machine-gpu-lock.log"
    for command in MACHINE_REACHING_COMMANDS:
        _write_refuser(shadow, command, commands_log)
    _write_mkdir_interposer(shadow, lock_log, real_gpu_lock, tmp_path / "redirected-gpu.lock")

    before = _fingerprint(real_gpu_lock)

    # The seam, made the default: a test that forgets to redirect the lock lands
    # in tmp_path rather than on the machine-wide lock. the house `gpu_lock.sh` reads this
    # variable once, at source time (line 114).
    monkeypatch.setenv("PATH", os.pathsep.join([str(shadow), os.environ["PATH"]]))
    monkeypatch.setenv("ZTOOLS_GPU_LOCK_DIR", str(tmp_path / "gpu.lock"))
    # A stray `nohup osaurus serve > $LOG` must not land on the shared TMPDIR.
    monkeypatch.setenv("OSAURUS_LOG", str(tmp_path / "osaurus.log"))

    yield

    failures = []
    if commands_log.exists():
        failures.append(
            f"{request.node.name} reached the real machine:\n"
            f"{commands_log.read_text().strip()}\n"
            f"Stub every one of {', '.join(MACHINE_REACHING_COMMANDS)} on PATH in "
            "the test itself -- see the stubbed_tools fixture."
        )
    if lock_log.exists():
        failures.append(
            f"{request.node.name} asked for the machine-wide GPU lock at "
            f"{real_gpu_lock} (redirected, so nothing was taken):\n"
            f"{lock_log.read_text().strip()}\n"
            "Point ZTOOLS_GPU_LOCK_DIR at tmp_path in the test itself."
        )
    fault = _lock_change_fault(before, _fingerprint(real_gpu_lock))
    if fault:
        failures.append(
            f"{request.node.name} took the machine-wide GPU lock at {real_gpu_lock}: "
            f"{fault}. Point ZTOOLS_GPU_LOCK_DIR at tmp_path in the test itself."
        )
    assert not failures, "\n\n".join(failures)


# ── install.sh's dependency-graph read, paid once per session (ZT.INSTALLGATEROWS) ──
#
# install.sh finds house-lib's platform.sh through `cargo metadata`, a real
# toolchain read (~0.3 s, more under load). Every install.sh test used to pay it
# per row: 35 rows, 12.1 s, for one path that cannot change within a session.
# The read now happens ONCE, unmocked: install.sh itself runs with the real
# cargo behind a wrapper that keeps a copy of what cargo printed. Every other
# install.sh test answers `cargo metadata` from that copy, byte for byte, so
# install.sh's own jq query still selects house-lib out of the real graph.

#: The real cargo and jq, resolved from the caller's PATH once.
REAL_CARGO = shutil.which("cargo")
REAL_JQ = shutil.which("jq")

#: The environment rustup and cargo read, passed through when the caller set it.
CARGO_PASSTHROUGH = ("CARGO_HOME", "RUSTUP_HOME", "RUSTUP_TOOLCHAIN", "CARGO_NET_OFFLINE")

INSTALL_SH = Path(__file__).resolve().parent.parent.parent / "install.sh"


def install_cache_env(root):
    """XDG_CACHE_HOME under the session's root; goh's HEAD exports where they are.

    The house TUI install.sh sources loads goh's HEAD export, building it under
    GOH_HEAD_CACHE when it is missing (26 MB, 1 to 23 s measured under load).
    Its default follows XDG_CACHE_HOME, so a test HOME of its own built a fresh
    export per test. The exports are goh's documented shared store, one
    immutable directory per commit that goh prunes itself, so the caller's is
    named here; every other cache install.sh's helpers keep stays under `root`,
    shared by the session on purpose: the TUI's python-probe cache is keyed by
    PATH and HOME, so a row never reads an answer probed for another.
    """
    xdg = root / "xdg-cache"
    xdg.mkdir(exist_ok=True)
    head = os.environ.get("GOH_HEAD_CACHE") or str(
        Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "goh" / "head"
    )
    return {"XDG_CACHE_HOME": str(xdg), "GOH_HEAD_CACHE": head}


@dataclass(frozen=True)
class InstallDiscovery:
    """The one unmocked run of install.sh's platform gate."""

    #: install.sh at ZTOOLS_PLATFORM_CHECK_ONLY=1 for macOS/aarch64, real cargo.
    result: subprocess.CompletedProcess
    #: Exists once install.sh ran any cargo command but `metadata`, or any brew.
    reached: Path
    #: The ZTOOLS_INSTALL_DIR it was given: the check-only exit must not create it.
    install_dir: Path
    #: What the real `cargo metadata` printed: the stubs replay this file.
    graph: Path
    #: The arguments install.sh gave that `cargo metadata`, one line.
    argv: Path
    #: The cache environment of every install.sh run of the session; see
    #: `install_cache_env`.
    cache_env: dict

    def metadata_replay(self) -> str:
        """The /bin/sh lines a stub cargo answers `cargo metadata` with.

        The saved graph, for the arguments the real read was given and no
        others: an install.sh that changed its read on some other path (a flag
        added after the check-only exit, or only on Linux) is refused here,
        not served the graph it never asked for. Refuses up front when the
        real read left nothing to replay, with install.sh's own words, rather
        than letting every row fail on a symptom.
        """
        r = self.result
        assert self.argv.is_file() and self.graph.is_file() and self.graph.stat().st_size, (
            f"the real `cargo metadata` read left nothing to replay:\n{r.stdout}{r.stderr}"
        )
        argv = shlex.quote(self.argv.read_text().rstrip("\n"))
        return (
            'if [ "$1" = metadata ]; then\n'
            f'  [ "$*" = {argv} ] && exec cat {shlex.quote(str(self.graph))}\n'
            '  echo "stub cargo: metadata asked with other arguments than the real read: $*" >&2\n'
            "  exit 1\n"
            "fi\n"
        )


@pytest.fixture(scope="session")
def install_discovery(tmp_path_factory):
    """Run install.sh's dependency-graph discovery for real, once per session."""
    assert REAL_CARGO and REAL_JQ, "the install.sh tests need cargo and jq on PATH"
    root = tmp_path_factory.mktemp("install-discovery")
    graph = root / "cargo-metadata.json"
    argv = root / "cargo-metadata.argv"
    cache_env = install_cache_env(root)
    wrap = root / "bin"
    wrap.mkdir()
    reached = root / "reached"
    install_dir = root / "install-bin"
    # The first `cargo metadata` passes through: the real cargo answers, and its
    # output and arguments are kept (the status is cargo's own, no pipe to lose
    # it in; the graph appears only whole). A second read, any other cargo call
    # and any brew call is recorded and fails: a broken check-only exit must not
    # build or install for real, nor overwrite the graph every row replays.
    q = {
        k: shlex.quote(str(v))
        for k, v in (("cargo", REAL_CARGO), ("graph", graph), ("argv", argv), ("reached", reached))
    }
    (wrap / "cargo").write_text(
        "#!/bin/sh\n"
        f'if [ "$1" = metadata ] && [ ! -e {q["argv"]} ]; then\n'
        f"  printf '%s\\n' \"$*\" > {q['argv']}\n"
        f'  {q["cargo"]} "$@" > {q["graph"]}.part || exit $?\n'
        f"  mv {q['graph']}.part {q['graph']} && exec cat {q['graph']}\n"
        "fi\n"
        f'echo "cargo $*" >> {q["reached"]}\nexit 1\n'
    )
    (wrap / "brew").write_text(f'#!/bin/sh\necho "brew $*" >> {q["reached"]}\nexit 1\n')
    for name in ("cargo", "brew"):
        (wrap / name).chmod(0o755)
    (wrap / "jq").symlink_to(REAL_JQ)
    env = {
        # The real cargo's directory follows the wrapper: cargo metadata runs
        # `rustc -vV`, and on a rustup install that rustc is the proxy beside cargo.
        "PATH": f"{wrap}:{Path(REAL_CARGO).parent}:/usr/bin:/bin:/usr/sbin:/sbin",
        "HOME": str(Path.home()),
        **cache_env,
        "NO_COLOR": "1",
        "GOH_DIR": os.environ.get("GOH_DIR", str(Path.home() / "Projects" / "gates_of_heck")),
        # This Mac's accept row in the library's alias spellings, which `uname` never
        # prints: "gate ok: macOS/aarch64" proves the seam reaches the gate through
        # the unsourced entry point, where the other rows call `ztools_main` sourced.
        "ZTOOLS_OS": "macOS",
        "ZTOOLS_ARCH": "aarch64",
        "ZTOOLS_PLATFORM_CHECK_ONLY": "1",
        "ZTOOLS_INSTALL_DIR": str(install_dir),
        # ~/.cargo/config.toml names sccache as the wrapper; nothing is compiled.
        "RUSTC_WRAPPER": "",
    }
    env.update({k: os.environ[k] for k in CARGO_PASSTHROUGH if k in os.environ})
    # spawn-ok(SP5 subject=test_the_real_dependency_graph_finds_the_gate): the one unsourced
    # run of the gate, with the real cargo; every other row replays its read in one bash.
    result = subprocess.run(
        ["/bin/bash", str(INSTALL_SH)],
        capture_output=True,
        text=True,
        env=env,
        cwd=str(INSTALL_SH.parent),
        check=False,
        timeout=60,
        stdin=subprocess.DEVNULL,
    )
    return InstallDiscovery(
        result=result,
        reached=reached,
        install_dir=install_dir,
        graph=graph,
        argv=argv,
        cache_env=cache_env,
    )
