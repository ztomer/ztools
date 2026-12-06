"""What sweep_models.sh and rerun_truncated.sh spend in external programs, per model.

A sweep runs for hours, but its tests run on every push: the scripts' own bookkeeping
per model is in-process bash or one program, never a pipeline of them, and the clock
and their own directory are read without a process (ZT.SPAWNSHELLSTUBS). Each program
below is a recording stub that logs its name and then runs the real one, so the count
is of what the REAL scripts start; the per-model figure is the difference between a
three-model and a one-model run, halved, so start-up costs cancel.
"""

import pytest
from shellstubs import recording
from test_rerun_truncated import Rerun
from test_rerun_truncated import _row as rerun_row
from test_sweep_models import Sweep
from test_sweep_models import _row as sweep_row


@pytest.fixture
def sweep(tmp_path):
    return Sweep(tmp_path)


@pytest.fixture
def rerun(tmp_path):
    return Rerun(tmp_path)


class TestWhatASweepSpends:
    """A sweep runs for hours, but its tests run on every push: the script's own
    bookkeeping per model is in-process bash or one program, never a pipeline of
    them, and the clock and its own directory are read without a process
    (ZT.SPAWNSHELLSTUBS)."""

    PROGRAMS = ("date", "dirname", "awk", "grep", "sed", "sort", "wc", "tr", "cut")

    def _execs(self, sweep, models):
        sweep.models = "".join(m + "\n" for m in models)
        for m in models:
            sweep.plan(m, rows=3)
        # A row already in the status file, so every model (the first too) takes the
        # prior-row removal and the count is the same per model.
        sweep.install([sweep_row("DONE", "elsewhere")])
        sweep.marker.unlink(missing_ok=True)
        r = sweep.run()
        assert r.returncode == 0, sweep.all_output(r)
        assert sweep.ran() == models, "a model was skipped, so its spend went uncounted"
        return [
            c.split(" ", 1)[1]
            for c in sweep.marker.read_text().splitlines()
            if c.startswith("exec ")
        ]

    def test_each_model_costs_at_most_two_programs_and_no_clock_reads(self, sweep):
        recording(sweep.bin, sweep.fns, self.PROGRAMS)
        one = self._execs(sweep, ["bonsai"])
        three = self._execs(sweep, ["bonsai", "nemotron", "qwen"])
        assert "date" not in three and "dirname" not in three, three
        # Not vacuous: the recording stubs are reached (each model's count is one awk).
        assert three.count("awk") >= 3, three
        per_model = (len(three) - len(one)) / 2
        assert per_model <= 2, f"{per_model} programs a model: {three}"


class TestWhatARerunSpends:
    """The pressure read, the eval's task count and the clock: per model, in-process
    bash or one program each, never a pipeline of them (ZT.SPAWNSHELLSTUBS)."""

    PROGRAMS = ("date", "dirname", "awk", "grep", "sed", "sort", "wc", "tr", "cut")

    def _execs(self, rerun, models):
        rerun.install([rerun_row("TRUNCATED", m) for m in models])
        for m in models:
            rerun.plan(m)
        rerun.marker.unlink(missing_ok=True)
        r = rerun.run()
        assert r.returncode == 0, rerun.all_output(r)
        assert sorted(rerun.evaluated()) == sorted(models), (
            "a model was skipped, so its spend went uncounted"
        )
        return [c.split(" ", 1)[1] for c in rerun.calls() if c.startswith("exec ")]

    def test_each_model_costs_at_most_three_programs_and_no_clock_reads(self, rerun):
        recording(rerun.bin, rerun.fns, self.PROGRAMS)
        one = self._execs(rerun, ["bonsai"])
        three = self._execs(rerun, ["bonsai", "nemotron", "qwen"])
        assert "date" not in three and "dirname" not in three, three
        # Not vacuous: the recording stubs are reached (each model's count is one awk).
        assert three.count("awk") >= 3, three
        per_model = (len(three) - len(one)) / 2
        assert per_model <= 3, f"{per_model} programs a model: {three}"
