"""Tests for the no-experiment stop in session_loop (src/claude_code.py).

Run:  python3 src/test_session_loop.py
  or: python3 -m pytest src/test_session_loop.py -q

Pure stdlib — no torch, no GPU, no network. session_loop is exercised with
stubbed run_claude / push_safe / progress_mark / training_active against a
temporary Runtime tree, so nothing touches the real lab.

The behaviour under test (the endless-loop fix):
  * `progress_mark()` counts doc edits (NEXT.md / facts.md / ...) as progress,
    so a round that only rewrites docs resets `stale` forever. The session must
    still stop after NO_EXP_STOP_ROUNDS consecutive rounds with no new
    experiment (no probe_started/probe/confirm/promote ledger record and no
    training activity).
  * Any new experiment record, or active training, resets the counter.
  * Before stopping, the loop waits for active training to finish (drain), so
    the finally-block `kill --all` never hits a running job.
"""
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import claude_code as cc  # noqa: E402  (path set up above)


# ---------------------------------------------------------------- doubles

class FakeTime:
    """time.time()/time.sleep stand-in: sleep advances the clock instantly."""

    def __init__(self):
        self.t = 1000.0

    def time(self):
        return self.t

    def sleep(self, s):
        self.t += s


class ScriptedTraining:
    """training_active() stand-in: returns scripted answers, then False."""

    def __init__(self, script=()):
        self.script = list(script)
        self.n_calls = 0

    def __call__(self):
        self.n_calls += 1
        if self.n_calls <= len(self.script):
            return self.script[self.n_calls - 1]
        return False


class Env:
    """Temporary Runtime tree + stubbed claude_code globals."""

    def __init__(self, no_exp_stop_rounds=3):
        self._tmp = tempfile.TemporaryDirectory()
        root = Path(self._tmp.name)
        self.lab = root / "lab"
        self.state = root / "agent_state"
        self.lab.mkdir()
        self.state.mkdir()
        for name in ("NEXT.md", "facts.md", "CODE_MAP.md"):
            (self.lab / name).write_text("# seed\n")
        self.ledger = self.state / "ledger.jsonl"
        self.ledger.write_text("")
        (self.state / "hypotheses.json").write_text("[]\n")
        self.no_exp_stop_rounds = no_exp_stop_rounds
        # filled by patch():
        self.rounds, self.i, self.edits = [], 0, []
        self.ft, self.ta = None, None
        self.pushed, self.stop_records = [], []

    def patch(self, rounds, training=None):
        """Patch cc globals. `rounds` = list of (edit_doc, ledger_kind|None)."""
        self.rounds = list(rounds)
        self.i = 0
        self.ft = FakeTime()
        self.ta = training if training is not None else ScriptedTraining()

        def progress_mark():
            p = self.lab / "NEXT.md"
            return (p.stat().st_size, p.stat().st_mtime) if p.exists() else (0, 0)

        def run_claude(cmd, deadline, max_tools=None, wall_s=None):
            if self.i >= len(self.rounds):
                raise AssertionError("session_loop ran more rounds than scripted")
            edit_doc, kind = self.rounds[self.i]
            self.i += 1
            if edit_doc:                      # a doc-only round: always "productive"
                with open(self.lab / "NEXT.md", "a") as f:
                    f.write(f"round {self.i}: health check only\n")
            if kind:                          # an experiment record in the ledger
                with open(self.ledger, "a") as f:
                    f.write(json.dumps({"kind": kind, "ts": 1}) + "\n")
            self.edits.append((edit_doc, kind))
            return SimpleNamespace(rc=0, killed_for=None, turns=3,
                                   session_id=None, subtype="", last_ctx=100)

        def ledger(rec):
            self.stop_records.append(rec)
            with open(self.ledger, "a") as f:
                f.write(json.dumps(rec) + "\n")

        cc.ROOT = self.lab
        cc.STATE = self.state
        cc.LEDGER = self.ledger
        cc.NEXT = self.lab / "NEXT.md"
        cc.FACTS = self.lab / "facts.md"
        cc.HYP = self.state / "hypotheses.json"
        cc.CODE_MAP = self.lab / "CODE_MAP.md"
        cc.NO_EXP_STOP_ROUNDS = self.no_exp_stop_rounds
        cc.N_ROUNDS_BEFORE_RESET = 1
        cc.ROUND_MAX_STALE = 99               # isolate: stale must not fire
        cc.single_session = lambda: False
        cc.ensure_llama_ready = lambda deadline: None
        cc.reconcile_probes = lambda: None
        cc.push_safe = lambda **kw: self.pushed.append(kw.get("reason"))
        cc.load_sid = lambda: None
        cc.save_sid = lambda sid: None
        cc.prompt = SimpleNamespace(build_brief=lambda *a: "brief")
        cc.claude_cmd = lambda *a: ["fake"]
        cc.run_claude = run_claude
        cc.progress_mark = progress_mark
        cc.training_active = self.ta
        cc.time = self.ft
        cc.ledger = ledger
        return self

    def cleanup(self):
        self._tmp.cleanup()

    @property
    def deadline(self):
        return self.ft.t + 3600


# ---------------------------------------------------------------- tests

def test_stops_after_n_doc_only_rounds():
    """Doc edits every round (stale stays 0) but no experiment: stop at N."""
    env = Env(no_exp_stop_rounds=3).patch([(True, None)] * 8)
    try:
        cc.session_loop(env.deadline, "settings")   # must return, not loop forever
        assert env.i == 3, f"expected 3 rounds, ran {env.i}"
        assert all(k is None for _, k in env.edits), "no experiment should have run"
        assert len(env.stop_records) == 1 and env.stop_records[0]["kind"] == "no_exp_stop"
        assert env.stop_records[0]["noexp"] == 3
        assert env.pushed == ["round_1", "round_2", "round_3"], env.pushed
    finally:
        env.cleanup()


def test_experiment_record_resets_counter():
    """A confirm in round 3 resets noexp; stop 3 doc-only rounds later."""
    env = Env(no_exp_stop_rounds=3).patch(
        [(True, None), (True, None), (True, "confirm"),
         (True, None), (True, None), (True, None), (True, None)])
    try:
        cc.session_loop(env.deadline, "settings")
        assert env.i == 6, f"expected 6 rounds (stop after 3rd doc-only post-confirm), ran {env.i}"
        assert env.edits[2] == (True, "confirm")
    finally:
        env.cleanup()


def test_training_active_resets_counter_and_drains_before_stop():
    """Training at round end resets the counter; a training job that starts
    after the stop decision is waited for (drain) before the loop breaks."""
    # Rounds 1-3 doc-only -> noexp hits 3 at round 3. training_active() is
    # scripted True only during the drain (calls after the 3 round-end checks).
    env = Env(no_exp_stop_rounds=3).patch(
        [(True, None)] * 4, training=ScriptedTraining([False, False, False, True, False]))
    try:
        cc.session_loop(env.deadline, "settings")
        assert env.i == 3, f"expected stop after round 3, ran {env.i}"
        # 3 round-end checks + >=1 drain call: the drain really ran.
        assert env.ta.n_calls > 3, f"drain never called training_active ({env.ta.n_calls})"
        assert env.ft.t > 1000.0, "drain should have slept (FakeTime advanced)"
    finally:
        env.cleanup()


def test_exp_mark_counts_only_experiment_kinds():
    """exp_mark() counts probe_started/probe/confirm/promote only."""
    env = Env()
    try:
        kinds = ["new", "probe_started", "probe", "confirm", "promote",
                 "reset", "no_exp_stop", "smoke", "garbage"]
        with open(env.ledger, "w") as f:
            for k in kinds:
                f.write(json.dumps({"kind": k}) + "\n")
            f.write("{not json\n")           # corrupt line must be skipped
        cc.LEDGER = env.ledger
        assert cc.exp_mark() == 4, cc.exp_mark()
        cc.LEDGER = env.state / "missing.jsonl"
        assert cc.exp_mark() == 0            # missing ledger -> 0, no crash
    finally:
        env.cleanup()


def test_no_stop_when_experiment_every_round():
    """A session that experiments every round never trips the no-exp stop."""
    env = Env(no_exp_stop_rounds=3).patch(
        [(True, "probe")] * 10, training=ScriptedTraining())
    try:
        # Only the scripted 10 rounds exist; the loop must end by exhausting
        # them (run_claude raises if asked for an 11th) — i.e. no early stop.
        try:
            cc.session_loop(env.deadline, "settings")
            ran = env.i
        except AssertionError:
            ran = env.i
        assert ran == 10, f"expected all 10 rounds to run, stopped after {ran}"
        assert not env.stop_records, "no_exp_stop must not fire when experiments happen"
    finally:
        env.cleanup()


TESTS = [test_stops_after_n_doc_only_rounds,
         test_experiment_record_resets_counter,
         test_training_active_resets_counter_and_drains_before_stop,
         test_exp_mark_counts_only_experiment_kinds,
         test_no_stop_when_experiment_every_round]


if __name__ == "__main__":
    failed = 0
    for t in TESTS:
        try:
            t()
            print(f"PASS  {t.__name__}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            import traceback
            print(f"FAIL  {t.__name__}: {exc}")
            traceback.print_exc()
    print(f"\n{len(TESTS) - failed}/{len(TESTS)} passed")
    sys.exit(1 if failed else 0)