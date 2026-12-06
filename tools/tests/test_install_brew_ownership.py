"""install.sh never writes into the Homebrew prefix bin (queue item ZT.BREWLINK).

ONE OWNER PER PATH. `$(brew --prefix)/bin/ztools` and its alias links belong to
the tap formula (`brew link` creates them as links into the Cellar). install.sh
used to copy a REAL file there, so the next `brew reinstall ztomer/tap/ztools`
failed at `brew link` ("Target ... already exists") until someone ran
`brew link --overwrite`. install.sh now installs into ~/.local/bin by default and
REFUSES the brew prefix bin, before it builds anything.

Hermetic: brew and cargo are stubs (a fake prefix under tmp_path; `cargo build`
is a no-op and `cargo metadata --no-deps` names a fake target dir holding a fake
release binary). The platform gate's dependency-graph read replays what the
real cargo printed for this tree, once per session (conftest's
`install_discovery`, ZT.INSTALLGATEROWS); the read itself is held unmocked by
test_install_platform_gate.py.

One full install.sh run per behaviour; the unknown-argument refusal is a row of
test_install_platform_gate.py's one bash (ZT.SPAWNINSTALLROWS).

`brew link` is simulated the way brew decides a conflict: a target that
exists and is not already a link into the Cellar.
"""

import os
import subprocess
from pathlib import Path

import pytest
from conftest import REAL_JQ

REPO = Path(__file__).resolve().parent.parent.parent
INSTALL = REPO / "install.sh"
TIMEOUT = 60

#: What the tap formula links into the prefix bin (Formula/ztools.rb).
FORMULA_LINKS = (
    "ztools",
    "weekend",
    "weekend-plan",
    "twitter",
    "twitter-summarize",
    "oeval",
    "model-eval",
    "rename_images",
    "image-renamer",
)


@pytest.fixture(scope="module")
def brew_stubs(tmp_path_factory, install_discovery):
    """The stub toolchain, written once for the module.

    Each test names its own prefix and target through the environment
    (ZTOOLS_TEST_BREW_PREFIX, ZTOOLS_TEST_TARGET): the house TUI caches its
    python probe keyed by PATH, so a stub dir per test re-ran the probe per test
    (+0.05 s each, measured).
    """
    stubs = tmp_path_factory.mktemp("brew-stubs")
    (stubs / "brew").write_text(
        '#!/bin/sh\n[ "$1" = --prefix ] && echo "$ZTOOLS_TEST_BREW_PREFIX" && exit 0\nexit 1\n'
    )
    (stubs / "cargo").write_text(
        "#!/bin/sh\n"
        '[ "$1" = build ] && exit 0\n'
        'case " $* " in *" metadata "*" --no-deps "*)\n'
        '  printf \'{"target_directory":"%s"}\\n\' "$ZTOOLS_TEST_TARGET"; exit 0 ;;\n'
        "esac\n"
        f"{install_discovery.metadata_replay()}"
        "exit 1\n"
    )
    for s in ("brew", "cargo"):
        (stubs / s).chmod(0o755)
    (stubs / "jq").symlink_to(REAL_JQ)
    return stubs, install_discovery.cache_env


def _setup(tmp_path, brew_stubs):
    """A fake brew prefix and release target of this test's own."""
    stubs, cache_env = brew_stubs
    prefix = tmp_path / "brew"
    (prefix / "bin").mkdir(parents=True)
    target = tmp_path / "target"
    (target / "release").mkdir(parents=True)
    fake = target / "release" / "ztools"
    fake.write_text("#!/bin/sh\necho fake-ztools\n")
    fake.chmod(0o755)
    env = {
        **cache_env,
        "ZTOOLS_TEST_BREW_PREFIX": str(prefix),
        "ZTOOLS_TEST_TARGET": str(target),
    }
    return prefix, (stubs, env)


def _run(tmp_path, toolchain, args=(), **extra):
    stubs, stub_env = toolchain
    home = tmp_path / "home"
    home.mkdir(exist_ok=True)
    env = {
        "PATH": f"{stubs}:/usr/bin:/bin:/usr/sbin:/sbin",
        "HOME": str(home),
        **stub_env,
        "NO_COLOR": "1",
        "GOH_DIR": os.environ.get("GOH_DIR", str(Path.home() / "Projects" / "gates_of_heck")),
    }
    env.update(extra)
    # spawn-ok(SP5 subject=test_default_install_leaves_the_brew_bin_to_brew): the whole install.sh
    # is the subject, one run per brew-ownership behaviour; the platform rows share one bash
    # (test_install_platform_gate.py, ZT.SPAWNINSTALLROWS).
    r = subprocess.run(
        ["/bin/bash", str(INSTALL), *args],
        capture_output=True,
        text=True,
        env=env,
        cwd=str(REPO),
        check=False,
        timeout=TIMEOUT,
        stdin=subprocess.DEVNULL,
    )
    return r, home


def _brew_link_conflicts(prefix):
    """The targets `brew link` would refuse: present and not a link into the Cellar."""
    out = []
    for name in FORMULA_LINKS:
        p = prefix / "bin" / name
        if p.is_symlink() and "Cellar/ztools/" in os.readlink(p):
            continue
        if p.exists() or p.is_symlink():
            out.append(name)
    return out


def test_default_install_leaves_the_brew_bin_to_brew(tmp_path, brew_stubs):
    prefix, stubs = _setup(tmp_path, brew_stubs)
    r, home = _run(tmp_path, stubs)
    assert r.returncode == 0, r.stdout + r.stderr
    assert _brew_link_conflicts(prefix) == [], "install.sh wrote into the brew prefix bin"
    assert (home / ".local" / "bin" / "ztools").is_file()
    assert os.readlink(home / ".local" / "bin" / "twitter") == "ztools"
    # ZT.WEEKENDCLI: the planner's aliases are installed again.
    assert os.readlink(home / ".local" / "bin" / "weekend") == "ztools"
    assert os.readlink(home / ".local" / "bin" / "weekend-plan") == "ztools"


def test_explicit_brew_bin_is_refused_before_any_write(tmp_path, brew_stubs):
    prefix, stubs = _setup(tmp_path, brew_stubs)
    r, _ = _run(tmp_path, stubs, ZTOOLS_INSTALL_DIR=str(prefix / "bin"))
    assert r.returncode != 0
    assert "Homebrew" in r.stdout + r.stderr
    assert list((prefix / "bin").iterdir()) == []


# ── ZT.SHADOW: two installs on one PATH shadow each other silently ──────────────
# A stale ~/.local/bin/ztools (install.sh) came before /opt/homebrew/bin in PATH and
# ran for every bare `ztools` after the tap shipped a newer one; brew only warned.
# install.sh now refuses when the tap's ztools is installed (the keg's `opt` link in
# the brew prefix is the seam: the test fakes the prefix), unless --dev-copy says the
# shadowing is deliberate.


def _tap_installed(prefix):
    (prefix / "opt").mkdir(exist_ok=True)
    (prefix / "opt" / "ztools").mkdir()


def test_refuses_when_the_tap_owns_ztools(tmp_path, brew_stubs):
    prefix, stubs = _setup(tmp_path, brew_stubs)
    _tap_installed(prefix)
    r, home = _run(tmp_path, stubs)
    out = r.stdout + r.stderr
    assert r.returncode != 0, out
    assert "brew upgrade ztools" in out
    assert "--dev-copy" in out
    assert not (home / ".local" / "bin" / "ztools").exists(), "wrote before refusing"


def test_dev_copy_installs_and_says_it_shadows(tmp_path, brew_stubs):
    prefix, stubs = _setup(tmp_path, brew_stubs)
    _tap_installed(prefix)
    r, home = _run(tmp_path, stubs, ["--dev-copy"])
    out = r.stdout + r.stderr
    assert r.returncode == 0, out
    assert "shadow" in out.lower()
    assert (home / ".local" / "bin" / "ztools").is_file()
