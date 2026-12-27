"""Stream profiling and live view for the Claude Code JSON stream."""

import json, sys, time
from pathlib import Path

from utils import W

RED, RESET = "\033[91m", "\033[0m"


class Profiler:
    """Parses the stream-json events: turn count, context size, tool totals."""

    def __init__(self, train_log):
        self.t0 = self.last = time.time()
        self.turn = 0
        self.train_log = train_log
        self.sum_in = self.sum_out = self.sum_think = self.sum_tools = 0
        self.last_ctx = 0
        self.result_subtype = ""
        self.session_id = None

    def feed(self, line):
        try:
            ev = json.loads(line)
        except Exception:
            return
        if isinstance(ev, dict) and ev.get("session_id"):
            self.session_id = ev["session_id"]
        if ev.get("type") == "assistant":
            msg = ev.get("message", {}) or {}
            usage, content = msg.get("usage", {}) or {}, msg.get("content", []) or []
            in_tok = int(usage.get("input_tokens", 0) or 0)
            cache_r = int(usage.get("cache_read_input_tokens", 0) or 0)
            cache_c = int(usage.get("cache_creation_input_tokens", 0) or 0)
            ctx = in_tok + cache_r + cache_c
            out_tok = int(usage.get("output_tokens", 0) or 0)
            if not content and not ctx and not out_tok:
                return
            n_think = sum(1 for c in content if isinstance(c, dict)
                          and c.get("type") in ("thinking", "redacted_thinking"))
            n_tool = sum(1 for c in content if isinstance(c, dict)
                         and c.get("type") == "tool_use")
            now = time.time()
            step, self.last = now - self.last, now
            self.turn += 1
            self.sum_in += ctx
            self.sum_out += out_tok
            self.sum_think += n_think
            self.sum_tools += n_tool
            self.last_ctx = ctx
            print(f"{RED}[turn {self.turn}] step={step:5.1f}s run={now - self.t0:6.1f}s "
                  f"ctx={ctx:6d} tools={n_tool} (total {self.sum_tools}){RESET}", flush=True)
        elif ev.get("type") == "result":
            self.result_subtype = ev.get("subtype", "")
            print(f"{RED}[claude-done] subtype={self.result_subtype} turns={self.turn} "
                  f"tools={self.sum_tools} sum_in={self.sum_in} sum_out={self.sum_out}{RESET}",
                  flush=True)


def make_view():
    """Live human-readable view. Uses pretty.py if present; otherwise plain lines."""
    try:
        sys.path.insert(0, str(Path(__file__).parent))
        sys.path.insert(0, str(W))
        from pretty import Pretty
        return Pretty()
    except Exception as exc:
        print(f"pretty.py unavailable ({exc}); showing plain lines", flush=True)

        class Plain:
            def feed(self, line):
                print(line.rstrip()[:200], flush=True)
            def finish(self):
                pass
        return Plain()


def pump(stream, prof, view, raw_file, max_tools=None, wall_s=None, on_kill=None,
         max_ctx=None):
    """Consume the Claude stream, feed profiler + view, enforce caps.
    Returns the killed_for reason if a cap was hit, else None."""
    killed_for = None
    running = set()          # ids of tool calls that have no result yet
    for line in stream:
        raw_file.write(line)
        raw_file.flush()
        prof.feed(line)
        try:
            view.feed(line)
        except Exception as exc:
            print(f"[view error: {exc}] {line.rstrip()[:200]}", flush=True)
        # Context cap: stop only right after a tool result, when nothing is
        # running, so a training job is never killed half way.
        got_result = False
        try:
            for c in json.loads(line)["message"]["content"]:
                if c.get("type") == "tool_use":
                    running.add(c["id"])
                elif c.get("type") == "tool_result":
                    running.discard(c["tool_use_id"])
                    got_result = True
        except (ValueError, KeyError, TypeError, AttributeError):
            pass
        if max_ctx and got_result and not running and prof.last_ctx > max_ctx:
            killed_for = f"context_cap {prof.last_ctx}>{max_ctx}"
            if on_kill:
                on_kill()
            break
        if max_tools and prof.sum_tools >= max_tools:
            killed_for = f"tool_cap {prof.sum_tools}"
            if on_kill:
                on_kill()
            break
        if wall_s and time.time() - prof.t0 > wall_s:
            killed_for = f"wall_cap {wall_s}s"
            if on_kill:
                on_kill()
            break
    return killed_for
