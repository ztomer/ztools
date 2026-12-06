"""The stub harness of the shell-script suites (test_sweep_models.py, test_rerun_truncated.py).

A stub is ONE body reached two ways: an exported bash function the script under test
inherits (no process a call) and a file on the prepended PATH for any caller that is
not bash. The house tui/lib.sh is sourced only where a test asks for it; elsewhere a
stand-in carries the output helpers (ZT.SPAWNSHELLSTUBS).
"""

import os
import shutil
import stat
from pathlib import Path

#: The bash a stub file names directly: no `env` hop per call.
BASH = shutil.which("bash") or "/bin/bash"


def stub(root, name, body, fns=None):
    """A stub, reached two ways from ONE body (ZT.SPAWNSHELLSTUBS).

    As an exported bash function (added to FNS, which `run` puts in the environment):
    the script under test and its re-exec inherit it, so a call costs no process where
    a stub file cost a fork, an `env` and a bash. And as a file on the prepended PATH
    (or reached by its absolute path), for any caller that is not bash, so the real
    command stays unreachable either way. The body ends in `return`, never `exit`: an
    `exit` in a function would end the script under test. Its names are `local` so
    nothing leaks into the script's variables."""
    path = Path(root) / name
    path.write_text(f'#!{BASH}\nstub() {{\n{body}\n}}\nstub "$@"\n')
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    if fns is not None:
        fns[f"BASH_FUNC_{name}%%"] = f"() {{\n{body}\n}}"
    return path


def stand_in_tui(goh):
    """A tui/ that exists, so the script's missing-tui path is not what gets tested."""
    tui = Path(goh) / "tui"
    tui.mkdir(parents=True, exist_ok=True)
    (tui / "lib.sh").write_text(
        "#!/usr/bin/env bash\n"
        "info() { printf '%s\\n' \"$*\" >&2; }\n"
        "ok() { printf '%s\\n' \"$*\" >&2; }\n"
        "warn() { printf '%s\\n' \"$*\" >&2; }\n"
        "err() { printf '%s\\n' \"$*\" >&2; }\n"
        'die() { err "$1"; exit "${2:-1}"; }\n'
        "section() { printf '\\n-- %s --\\n' \"$*\" >&2; }\n"
    )
    return goh


def tui_dir(tmp_path, real_tui=False):
    """The stand-in tui/, or with REAL_TUI the house one when it is present.

    The house lib is the real output path, and one test per behaviour family drives
    it; every other run takes the stand-in, because sourcing the house lib starts its
    own resolver (git, ps, awk, stat: ~17 processes a run) that these state-machine
    assertions never read (ZT.SPAWNSHELLSTUBS)."""
    real = Path(os.environ.get("GOH_DIR", Path.home() / "Projects" / "gates_of_heck"))
    if real_tui and (real / "tui" / "lib.sh").is_file():
        return str(real)
    return str(stand_in_tui(tmp_path / "gates_of_heck"))


def recording(stub_root, fns, programs):
    """Each of PROGRAMS as a stub that logs `exec NAME` to $FAKE_MARKER and then runs the
    real program by its absolute path: what a run spends in external programs, counted."""
    for prog in programs:
        real = shutil.which(prog)
        assert real, f"{prog} is not on PATH"
        stub(stub_root, prog, f'printf "exec {prog}\\n" >> "$FAKE_MARKER"\n"{real}" "$@"', fns)
