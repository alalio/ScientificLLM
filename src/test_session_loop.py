"""Tests for the diagnosis-first session loop (src/claude_code.py).

Run:  python3 src/test_session_loop.py
   or: python3 -m pytest src/test_session_loop.py -q

Pure stdlib — no torch, no GPU, no network. session_loop is exercised with
stubbed run_claude / push_safe / training_active against a temporary Runtime
tree, so nothing touches the real lab.

Behaviour under test:
  * Doc-only rounds are NOT scientific progress: MAX_DOC_ONLY_ROUNDS (1)
    consecutive doc-only round ends the loop, and doc edits reset `stale` but
    increment `doc_only`.
  * `substantive_mark()` hashes substantive ledger records + Mechanism Cards;
    any diagnosis/calibration/probe/confirm/promote/belief reset `doc_only`
    and `noexp`.
  * NO_EXP_STOP_ROUNDS consecutive rounds with no substantive activity and no
    training end the loop; active training is drained before the finally-block
    `kill --all` can hit a running job.
  * Durable STOP (`session_done()`) stops the loop before the next round.
"""
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import claude_code as cc  # noqa: E402  (path set up above)
import utils  # noqa: E402
from utils import SUBSTANTIVE_KINDS  # noqa: E402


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

    def __init__(self, no_exp_stop_rounds=3, max_doc_only_rounds=1):
        self._tmp = tempfile.TemporaryDirectory()
        root = Path(self._tmp.name)
        self.lab = root / "lab"
        self.state = root / "agent_state"
        self.diagnostics = self.state / "diagnostics"
        self.lab.mkdir()
        self.state.mkdir()
        self.diagnostics.mkdir()
        for name in ("NEXT.md", "facts.md", "CODE_MAP.md"):
            (self.lab / name).write_text("# seed\n")
        self.ledger = self.state / "ledger.jsonl"
        self.ledger.write_text("")
        (self.state / "hypotheses.json").write_text("[]\n")
        self.no_exp_stop_rounds = no_exp_stop_rounds
        self.max_doc_only_rounds = max_doc_only_rounds
        # filled by patch():
        self.rounds, self.i = [], 0
        self.ft, self.ta = None, None
        self.pushed, self.stop_records = [], []
        self.done_after = None       # if int, set session_done after this round

    def patch(self, rounds, training=None):
        """Patch cc globals. `rounds` = list of (edit_doc, ledger_kind|None, card_id|None)."""
        self.rounds = [tuple(r) + (None,) * (3 - len(r)) for r in rounds]
        self.i = 0
        self.ft = FakeTime()
        self.ta = training if training is not None else ScriptedTraining()

        def doc_mark():
            p = self.lab / "NEXT.md"
            return (p.stat().st_size, p.stat().st_mtime) if p.exists() else (0, 0)

        def run_claude(cmd, deadline, max_tools=None, wall_s=None):
            if self.i >= len(self.rounds):
                raise AssertionError("session_loop ran more rounds than scripted")
            edit_doc, kind, card = self.rounds[self.i]
            self.i += 1
            if edit_doc:                      # a doc-only edit
                with open(self.lab / "NEXT.md", "a") as f:
                    f.write(f"round {self.i}: notes\n")
            if kind:                          # a substantive ledger record
                with open(self.ledger, "a") as f:
                    f.write(json.dumps({"kind": kind, "ts": 1}) + "\n")
            if card:                          # a Mechanism Card
                (self.diagnostics / f"{card}.json").write_text("{}\n")
            if self.done_after == self.i:
                (self.state / "session_done").write_text('{"why": "done"}\n')
            return SimpleNamespace(rc=0, killed_for=None, turns=3,
                                   session_id=None, subtype="", last_ctx=100)

        def ledger(rec):
            self.stop_records.append(rec)
            with open(self.ledger, "a") as f:
                f.write(json.dumps(rec) + "\n")

        cc.ROOT = self.lab
        cc.STATE = self.state
        cc.LEDGER = utils.LEDGER = self.ledger
        cc.DIAGNOSTICS = utils.DIAGNOSTICS = self.diagnostics
        cc.NEXT = utils.NEXT = self.lab / "NEXT.md"
        cc.FACTS = utils.FACTS = self.lab / "facts.md"
        cc.HYP = utils.HYP = self.state / "hypotheses.json"
        cc.CODE_MAP = utils.CODE_MAP = self.lab / "CODE_MAP.md"
        cc.MEMORY = utils.MEMORY = self.lab / "memory.md"
        cc.DONE = utils.DONE = self.state / "session_done"
        # utils.substantive_mark / session_done were imported by name into
        # claude_code; bind the real functions so they see patched globals.
        cc.session_done = utils.session_done
        cc.substantive_mark = utils.substantive_mark
        cc.NO_EXP_STOP_ROUNDS = self.no_exp_stop_rounds
        cc.MAX_DOC_ONLY_ROUNDS = self.max_doc_only_rounds
        cc.N_ROUNDS_BEFORE_RESET = 1
        cc.ROUND_MAX_STALE = 99               # isolate: stale must not fire
        cc.single_session = lambda: False
        cc.ensure_llama_ready = lambda deadline: None
        cc.reconcile_probes = lambda: None
        cc.reconcile_confirms = lambda: None
        cc.push_safe = lambda **kw: self.pushed.append(kw.get("reason"))
        cc.load_sid = lambda: None
        cc.save_sid = lambda sid: None
        cc.prompt = SimpleNamespace(build_brief=lambda *a: "brief")
        cc.claude_cmd = lambda *a: ["fake"]
        cc.run_claude = run_claude
        cc.doc_mark = doc_mark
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

def test_stops_after_one_doc_only_round():
    """Doc edit with no diagnosis/probe/confirm/belief: doc_only_stop at 1."""
    env = Env().patch([(True, None)] * 8)
    try:
        cc.session_loop(env.deadline, "settings")
        assert env.i == 1, f"expected 1 round, ran {env.i}"
        assert len(env.stop_records) == 1 and env.stop_records[0]["kind"] == "doc_only_stop"
        assert env.pushed == ["round_1"], env.pushed
    finally:
        env.cleanup()


def test_substantive_mark_resets_doc_only():
    """A Mechanism Card or substantive ledger entry resets doc_only.
    With max_doc_only_rounds=2, two doc-only rounds in a row stop; substantive
    rounds in between keep the session alive."""
    env = Env(max_doc_only_rounds=2).patch(
        [(True, None), (True, "diagnosis", "D123456"),
         (True, None), (True, "calibration"), (True, None), (True, None)])
    try:
        cc.session_loop(env.deadline, "settings")
        assert env.i == 6, f"expected stop after the 6th round, ran {env.i}"
        assert env.stop_records[0]["kind"] == "doc_only_stop"
    finally:
        env.cleanup()


def test_no_exp_stop_after_n_empty_rounds():
    """No doc edits and no substantive work: no_exp_stop at NO_EXP_STOP_ROUNDS."""
    env = Env(no_exp_stop_rounds=3).patch([(False, None)] * 8)
    try:
        cc.session_loop(env.deadline, "settings")
        assert env.i == 3, f"expected 3 rounds, ran {env.i}"
        assert len(env.stop_records) == 1 and env.stop_records[0]["kind"] == "no_exp_stop"
        assert env.stop_records[0]["noexp"] == 3
    finally:
        env.cleanup()


def test_training_active_resets_counter_and_drains_before_stop():
    """Training at round end resets noexp; training that starts after the stop
    decision is waited for (drain) before the loop breaks."""
    env = Env(no_exp_stop_rounds=3).patch(
        [(False, None)] * 4, training=ScriptedTraining([False, False, False, True, False]))
    try:
        cc.session_loop(env.deadline, "settings")
        assert env.i == 3, f"expected stop after round 3, ran {env.i}"
        assert env.ta.n_calls > 3, f"drain never called training_active ({env.ta.n_calls})"
        assert env.ft.t > 1000.0, "drain should have slept (FakeTime advanced)"
    finally:
        env.cleanup()


def test_exp_mark_counts_only_substantive_kinds():
    """exp_mark() counts SUBSTANTIVE_KINDS only."""
    env = Env()
    try:
        kinds = ["new", "probe_started", "probe", "confirm", "confirm_summary",
                 "promote", "diagnosis", "calibration", "belief_new", "belief_test",
                 "reset", "session_done", "doc_only_stop", "no_exp_stop", "smoke", "garbage"]
        with open(env.ledger, "w") as f:
            for k in kinds:
                f.write(json.dumps({"kind": k}) + "\n")
            f.write("{not json\n")           # corrupt line must be skipped
        cc.LEDGER = env.ledger
        assert cc.exp_mark() == sum(k in SUBSTANTIVE_KINDS for k in kinds), cc.exp_mark()
        cc.LEDGER = env.state / "missing.jsonl"
        assert cc.exp_mark() == 0            # missing ledger -> 0, no crash
    finally:
        env.cleanup()


def test_durable_stop_prevents_next_round():
    """session_done() is checked before starting each round."""
    env = Env().patch([(False, "probe"), (False, "probe")])
    env.done_after = 1
    try:
        cc.session_loop(env.deadline, "settings")
        assert env.i == 1, f"expected 1 round before STOP took effect, ran {env.i}"
    finally:
        env.cleanup()


def test_no_stop_when_substantive_every_round():
    """A session with substantive activity every round never trips a stop."""
    env = Env().patch([(True, "probe")] * 10, training=ScriptedTraining())
    try:
        try:
            cc.session_loop(env.deadline, "settings")
            ran = env.i
        except AssertionError:
            ran = env.i
        assert ran == 10, f"expected all 10 rounds to run, stopped after {ran}"
        assert not env.stop_records, "no stop must fire when substantive work happens"
    finally:
        env.cleanup()


TESTS = [test_stops_after_one_doc_only_round,
         test_substantive_mark_resets_doc_only,
         test_no_exp_stop_after_n_empty_rounds,
         test_training_active_resets_counter_and_drains_before_stop,
         test_exp_mark_counts_only_substantive_kinds,
         test_durable_stop_prevents_next_round,
         test_no_stop_when_substantive_every_round]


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
