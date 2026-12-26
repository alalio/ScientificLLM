#!/usr/bin/env python3
"""Compact view of Claude Code --output-format stream-json.

  python pretty.py claude.jsonl        render a finished log + summary
  python pretty.py claude.jsonl -f     follow a live log
  python pretty.py claude.jsonl -s     summary only

Env: PRETTY_WIDTH=140  PRETTY_LINES=4 (result groups shown)  PRETTY_THINK=0 (hide thinking)
"""
import collections, json, os, re, sys, time

NUM = re.compile(r"-?\d+(?:\.\d+)?(?:e[-+]?\d+)?", re.I)


def norm(s):
    return NUM.sub("#", s)


def text_of(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            c.get("text", "") if isinstance(c, dict) and c.get("type") == "text"
            else f"[{c.get('type')}]" if isinstance(c, dict) else str(c)
            for c in content)
    return json.dumps(content, ensure_ascii=False)


def groups(lines):
    """Merge consecutive lines that differ only in numbers -> [(first, count, last)]."""
    out = []
    for ln in lines:
        k = norm(ln.strip())
        if out and out[-1][0] == k:
            out[-1][2] += 1
            out[-1][3] = ln
        else:
            out.append([k, ln, 1, ln])
    return [(g[1], g[2], g[3]) for g in out]


class Pretty:
    def __init__(self, out=None, quiet=False):
        self.out = out or sys.stdout
        self.quiet = quiet
        self.width = int(os.environ.get("PRETTY_WIDTH", 140))
        self.lines = int(os.environ.get("PRETTY_LINES", 4))
        self.think = os.environ.get("PRETTY_THINK", "1") != "0"
        self.prev_key, self.dups, self.last = None, 0, None
        self.pending = {}
        self.tools = collections.Counter()
        self.errors, self.turns, self.last_text = [], 0, ""
        self.t0 = time.time()

    # ---------------------------------------------------------- output
    def clip(self, s, n=None):
        n = n or self.width
        s = s.replace("\n", " ⏎ ").replace("\t", " ")
        return s if len(s) <= n else s[: n - 1] + "…"

    def _w(self, s, force=False):
        if force or not self.quiet:
            print(s, file=self.out, flush=True)

    def block(self, lines):
        """Print a block; consecutive blocks identical up to numbers are collapsed."""
        key = norm("\n".join(lines))
        if key == self.prev_key:
            self.dups += 1
            self.last = " / ".join(lines[:2])
            return
        self.flush()
        self.prev_key = key
        self._w(f"{time.strftime('%H:%M:%S')} {lines[0]}")
        for ln in lines[1:]:
            self._w(" " * 9 + ln)

    def flush(self):
        if self.dups:
            self._w(" " * 9 + self.clip(f"⟳ +{self.dups} identical │ last: {self.last}"))
        self.dups, self.last = 0, None

    # ---------------------------------------------------------- events
    def feed(self, raw):
        raw = raw.strip()
        if not raw:
            return
        try:
            ev = json.loads(raw)
        except ValueError:
            return self.block([self.clip("⚠ " + raw)])
        t = ev.get("type")
        if t == "system":
            if ev.get("subtype") == "init":
                self.block([f"● session  model={ev.get('model')}  "
                            f"tools={len(ev.get('tools', []))}  cwd={ev.get('cwd')}"])
            else:
                self.block([f"· system/{ev.get('subtype')}"])
        elif t == "assistant":
            self.assistant(ev.get("message", {}))
        elif t == "user":
            self.user(ev.get("message", {}))
        elif t == "result":
            self.result(ev)
        else:
            self.block([f"· {t}"])

    def describe(self, name, inp):
        if name == "Bash":
            d = inp.get("command", "")
        elif name == "Read":
            d = inp.get("file_path", "")
        elif name == "Write":
            d = f"{inp.get('file_path', '')}  ({len(inp.get('content', ''))} chars)"
        elif name == "Edit":
            d = (f"{inp.get('file_path', '')}  "
                 f"-{len(inp.get('old_string', '').splitlines())}/"
                 f"+{len(inp.get('new_string', '').splitlines())} lines")
        elif name in ("Glob", "Grep"):
            d = inp.get("pattern", "") + (f"  in {inp['path']}" if inp.get("path") else "")
        else:
            d = json.dumps(inp, ensure_ascii=False)
        return f"▶ {name}  {self.clip(d, self.width - 12)}"

    def assistant(self, msg):
        self.turns += 1
        content = msg.get("content", [])
        if isinstance(content, str):
            content = [{"type": "text", "text": content}]
        for c in content:
            k = c.get("type")
            if k == "text" and c.get("text", "").strip():
                self.last_text = c["text"]
                ls = [l for l in c["text"].strip().splitlines() if l.strip()]
                body = [self.clip(l) for l in ls[: self.lines]]
                if len(ls) > self.lines:
                    body.append(f"… +{len(ls) - self.lines} lines")
                self.block(["💬 " + body[0]] + ["   " + b for b in body[1:]])
            elif k == "thinking" and self.think:
                th = c.get("thinking", "").strip()
                if th:
                    self.block([self.clip(f"💭 {th}", self.width - 18) + f"  ({len(th)} chars)"])
            elif k == "tool_use":
                self.tools[c["name"]] += 1
                self.pending[c["id"]] = self.describe(c["name"], c.get("input", {}))

    def user(self, msg):
        content = msg.get("content", [])
        if isinstance(content, str):
            return self.block([self.clip("👤 " + content)])
        for c in content:
            if c.get("type") != "tool_result":
                continue
            head = self.pending.pop(c.get("tool_use_id"), "▶ (call not seen)")
            body = text_of(c.get("content", ""))
            ls = [l for l in body.splitlines() if l.strip()]
            bad = bool(c.get("is_error"))
            if bad:
                self.errors.append(self.clip(head + " → " + (ls[0] if ls else ""), 200))
            out = [head, f"{'✗ error' if bad else '◀ ok'} · {len(ls)} lines · {len(body)} chars"]
            gs = groups(ls)
            limit = self.lines * 2 if bad else self.lines
            shown = gs if len(gs) <= limit else gs[: limit - 1] + [None] + gs[-1:]
            for g in shown:
                if g is None:
                    out.append(f"   … +{len(gs) - limit} more groups")
                    continue
                first, n, last = g
                line = "   " + self.clip(first.strip(), self.width // 2)
                if n > 1:
                    line += f"   ⋮ +{n - 1} similar │ last: {self.clip(last.strip(), self.width // 2 - 20)}"
                out.append(line)
            self.block(out)

    def result(self, ev):
        dur = (ev.get("duration_ms") or 0) / 1000
        self.block([f"■ {'ERROR ' if ev.get('is_error') else ''}done  {ev.get('subtype')}  "
                    f"turns={ev.get('num_turns')}  {dur:.0f}s"])

    # ---------------------------------------------------------- summary
    def finish(self):
        for head in self.pending.values():
            self.block([head, "… no result (interrupted?)"])
        self.pending.clear()
        self.flush()
        n = sum(self.tools.values())
        tl = ", ".join(f"{k} {v}" for k, v in self.tools.most_common())
        self._w(f"Σ {self.turns} assistant msgs · {n} tool calls ({tl or 'none'}) · "
                f"{len(self.errors)} errors · {time.time() - self.t0:.0f}s", True)
        for e in self.errors[-5:]:
            self._w("   ✗ " + e, True)
        if self.last_text:
            self._w("   last said: " + self.clip(self.last_text, self.width - 15), True)
        self.prev_key = None


def main():
    args = sys.argv[1:]
    follow, only = "-f" in args, "-s" in args
    paths = [a for a in args if not a.startswith("-")]
    src = open(paths[0], errors="replace") if paths else sys.stdin
    view, buf = Pretty(quiet=only), ""
    try:
        while True:
            line = src.readline()
            if line:
                buf += line
                if buf.endswith("\n"):
                    view.feed(buf)
                    buf = ""
            elif follow:
                time.sleep(1)
            else:
                break
    except KeyboardInterrupt:
        pass
    if buf:
        view.feed(buf)
    view.finish()


if __name__ == "__main__":
    main()
