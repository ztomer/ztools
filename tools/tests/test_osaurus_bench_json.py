"""docs/osaurus_bench.json's own method, as a gate (ZT.BENCHINKLING2).

The file's `about` states its method: medians of `runs` uncached requests, and
`quiet` true only when the 1-minute load average was under 4 at both the start
and the end of that model's run, with a loaded row saying so in `note`. The rows
are written by hand from tools/bench.sh's output, so nothing kept a row honest to
that sentence: a row could claim quiet at load 4.77, or carry a decode rate that
is not the median of its own samples, and every reader would trust it.

Each rule is a pure function over one row, run against every real row and
against a synthetic violation it must reject, so a rule that inspects nothing
cannot pass.
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / "docs" / "osaurus_bench.json"
QUIET_BELOW = 4.0


def _rows() -> list[dict]:
    return json.loads(BENCH.read_text(encoding="utf-8"))["rows"]


def quiet_matches_load(row: dict) -> str | None:
    load = row["load_1m"]
    if len(load) != 2:
        return f"load_1m holds {len(load)} readings, not start and end"
    want = all(x < QUIET_BELOW for x in load)
    if row["quiet"] is not want:
        return f"quiet={row['quiet']} but load_1m={load} (quiet only when both < {QUIET_BELOW})"
    return None


def loaded_row_says_so(row: dict) -> str | None:
    if not row["quiet"] and not row.get("note", "").strip():
        return f"not quiet at load_1m={row['load_1m']} and no note says so"
    return None


def decode_is_median_of_samples(row: dict) -> str | None:
    samples = row["decode_tps_samples"]
    if len(samples) != row["runs"]:
        return f"{len(samples)} decode samples for runs={row['runs']}"
    if abs(statistics.median(samples) - row["decode_tps"]) > 0.05:
        return f"decode_tps={row['decode_tps']} is not the median of {samples}"
    return None


RULES = (quiet_matches_load, loaded_row_says_so, decode_is_median_of_samples)

GOOD = {
    "model": "m",
    "prompt_tokens": 1024,
    "runs": 3,
    "decode_tps": 50.0,
    "decode_tps_samples": [49.0, 50.0, 51.0],
    "load_1m": [3.1, 3.4],
    "quiet": True,
}
VIOLATIONS = {
    quiet_matches_load: {**GOOD, "load_1m": [4.77, 3.2]},
    loaded_row_says_so: {**GOOD, "load_1m": [4.77, 4.33], "quiet": False},
    decode_is_median_of_samples: {**GOOD, "decode_tps": 51.0},
}


@pytest.mark.parametrize("rule", RULES, ids=lambda r: r.__name__)
def test_every_row_keeps_the_rule(rule) -> None:
    rows = _rows()
    assert rows, "osaurus_bench.json has no rows"
    bad = [f"{r['model']}@{r['prompt_tokens']}: {msg}" for r in rows if (msg := rule(r))]
    assert not bad, "\n".join(bad)


@pytest.mark.parametrize("rule", RULES, ids=lambda r: r.__name__)
def test_rule_rejects_its_violation(rule) -> None:
    assert rule(GOOD) is None
    assert rule(VIOLATIONS[rule]) is not None
