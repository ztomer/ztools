"""The push gate judges every tracked .py whole, through goh's own Python layer.

goh's commit gate lints each STAGED .py (`gates/py_staged.sh`); a commit only ever sees the files
it touches, so the push must judge them all. Until ZT.GATEPYLAYER (2026-12-01) ztools' full gate ran
`ruff check tools/` and `ruff format --check tools/`: a repo-local lint under its own scope, which
left `conf/__init__.py` unjudged at push, skipped goh's house floor (PLW1510), and was not the layer
`goh layer-parity` reads for, so every push warned that 28 tracked .py files were "judged whole by
nothing" and the repo carried a GOH.LAYERPARITY seed entry for it.

These tests read the declared gate, never run it: they pin that the step list names goh's push half
(`py_staged.sh --all`, the layer for a repo whose pytest suite runs as its own step) and that the
seed no longer excuses the gap (an entry for a closed gap is stale, which goh reports red).
"""

from __future__ import annotations

import json
import shlex
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _steps() -> list[str]:
    for line in (ROOT / ".gatesrc").read_text(encoding="utf-8").splitlines():
        if line.startswith("GOH_CI_STEPS="):
            return shlex.split(line.removeprefix("GOH_CI_STEPS="))[0].split(":")
    raise AssertionError("no GOH_CI_STEPS line in .gatesrc")


def test_the_full_gate_runs_gohs_python_layer_over_the_whole_tree():
    layer = [s for s in _steps() if '/gates/py_staged.sh"' in s or "/gates/py_gate.sh" in s]
    assert layer == ['"$GOH_DIR/gates/py_staged.sh" --all .'], layer


def test_no_repo_local_ruff_step_stands_beside_it():
    """A second, narrower lint is a second config for one judgement: the layer's ruff is the one."""
    assert not [s for s in _steps() if s.startswith("ruff ")]


def test_the_layer_parity_seed_excuses_no_python_gap():
    seed = json.loads((ROOT / "layer_parity_seed.json").read_text(encoding="utf-8"))
    assert [e["path"] for e in seed["entries"] if e["path"] == "tools/gate.sh:python"] == []
