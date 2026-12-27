"""AutoHar engine: direct llama-server API, 4 tools, episodes (DECIDE/PREPARE/FINAL).
Adapted from autohar.py to the ScientificLLM lab design."""

import json, os, re, signal, subprocess, sys, time, urllib.error, urllib.request
from pathlib import Path
from utils import *
import prompt
import sync                          # ← add

from bootstrap import (ensure_master, ensure_baseline, init_memory, ensure_noise,
                   ensure_lab_wrapper, ensure_belief_script,
                   reset_if_harness_changed, ensure_state_symlink)
from tools import reconcile_probes, reconcile_confirms


PY = sys.executable
PORT = os.environ.get("PORT", "8001")
URL = f"http://127.0.0.1:{PORT}"
MODEL = "qwen-local"
CTX = int(os.environ.get("CTX", "262144"))
HOURS = float(os.environ.get("HARNESS_HOURS", "11.3"))
MEM_MAX = int(os.environ.get("NOTES_MAX_LINES", "150"))
OUT_MAX = 6000
EP_MIN = {"decide": 35, "prepare": 25, "final": 15}
EP_TURNS = {"decide": 80, "prepare": 60, "final": 25}


def log(*a):
    s = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a)
    print(s, flush=True)
    with open(STATE / "harness.log", "a") as f:
        f.write(s + "\n")


# ============================== llama-server ==============================
def healthy():
    try:
        with urllib.request.urlopen(URL + "/health", timeout=5) as r:
            return b"ok" in r.read()
    except Exception:
        return False


def start_llama():
    log(f"starting llama-server with CTX={CTX}")
    setup_sh = next((p for p in (SRC / "setup_claude_qwen.sh",
                                 REPO / "setup_claude_qwen.sh") if p.exists()), None)
    if setup_sh is None:
        raise RuntimeError("setup_claude_qwen.sh not found in src/ or repo root")
    with open(STATE / "setup.log", "a") as f:
        rc = subprocess.run(["bash", str(setup_sh)],
                            env=dict(os.environ, CTX=str(CTX), PORT=PORT,
                                     SKIP_HARNESS="1"),     # ← add this
                            stdout=f, stderr=f, stdin=subprocess.DEVNULL).returncode
    if rc != 0 or not healthy():
        raise RuntimeError(f"setup failed (rc={rc}); see {STATE / 'setup.log'}")


def ensure_llama():
    while training_active():   # never bring llama up beside GPU training
        time.sleep(10)
    if not healthy():
        start_llama()


# ============================== 4 tools ==============================
ALLOWED = (W, Path("/tmp"))
BLOCKED = [
    (re.compile(r"\b(pkill|killall|kill)\b[^|;&]*llama"), "never touch llama-server"),
    (re.compile(r"\btorchrun\b"), "train only through `lab confirm`"),
    (re.compile(r"\brm\s+-\S*r\S*\s+[^;&|]*\bmaster\b"), "master/ is read-only"),
]


def _inside(p, roots):
    return any(p == r or r in p.parents for r in roots)


DENY_READ = (SRC, REPO / "lol-baseline")

def _path(path, write=False):
    p = Path(path)
    p = (p if p.is_absolute() else ROOT / p).resolve()
    if not _inside(p, ALLOWED):
        raise ValueError(f"path outside {W} and /tmp: {p}")
    if write and _inside(p, (MASTER,)):
        raise ValueError(f"{p} is read-only (master/ changes only through `lab promote`)")
    for d in DENY_READ:
        if _inside(p, (d,)):
            raise ValueError(f"{p} is harness source; use `lab ...` commands instead")
    return p


def clip(s):
    s = str(s)
    return s if len(s) <= OUT_MAX else s[:2000] + f"\n...[{len(s) - OUT_MAX} cut]...\n" + s[-(OUT_MAX - 2000):]


def t_bash(command, timeout=300):
    for rx, why in BLOCKED:
        if rx.search(command):
            return f"refused: {why}"
    timeout = max(5, min(int(timeout), 900))
    env = dict(os.environ, HARNESS_IN_SESSION="1")
    if not re.search(r"(^|[;&|(]\s*|nohup\s+)lab\b", command):
        env["CUDA_VISIBLE_DEVICES"] = ""
    p = subprocess.Popen(["bash", "-c", command], cwd=ROOT,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         stdin=subprocess.DEVNULL, text=True, errors="replace",
                         start_new_session=True, env=env)
    try:
        out, _ = p.communicate(timeout=timeout)
        return f"[exit {p.returncode}]\n{out}"
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL)
        out, _ = p.communicate()
        return f"[timed out after {timeout}s]\n{out or ''}"


def t_read(path, start=1, end=None):
    lines = _path(path).read_text(errors="replace").splitlines()
    start = max(1, int(start))
    end = min(int(end) if end else start + 299, start + 299, len(lines))
    body = "\n".join(f"{i:5d} {lines[i - 1]}" for i in range(start, end + 1))
    return body + f"\n[lines {start}-{end} of {len(lines)}]"


def t_write(path, content):
    p = _path(path, write=True)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content)
    return f"wrote {len(content)} chars, {content.count(chr(10)) + 1} lines to {p}"


def t_edit(path, old, new):
    p = _path(path, write=True)
    text = p.read_text()
    n = text.count(old)
    if n != 1:
        return f"error: old text occurs {n} times; must occur exactly once (include more context)"
    p.write_text(text.replace(old, new))
    return f"edited {p}"


FUNCS = {"bash": t_bash, "read": t_read, "write": t_write, "edit": t_edit}


def _spec(name, desc, props, req):
    return {"type": "function", "function": {"name": name, "description": desc,
            "parameters": {"type": "object", "properties": props, "required": req}}}


S, I = {"type": "string"}, {"type": "integer"}
TOOL_SPECS = [
    _spec("bash", "Run a shell command in the lab directory (timeout in seconds, max 900).",
          {"command": S, "timeout": I}, ["command"]),
    _spec("read", "Read lines start..end of a text file (at most 300 lines).",
          {"path": S, "start": I, "end": I}, ["path"]),
    _spec("write", "Create or overwrite a file.", {"path": S, "content": S},
          ["path", "content"]),
    _spec("edit", "Replace a piece of text that occurs exactly once.",
          {"path": S, "old": S, "new": S}, ["path", "old", "new"]),
]


# ============================== LLM call ==============================
class ContextFull(Exception):
    pass


def chat(messages, max_tokens=8192):
    body = json.dumps({"model": MODEL, "messages": messages, "tools": TOOL_SPECS,
                       "max_tokens": max_tokens}).encode()
    for attempt in range(4):
        try:
            req = urllib.request.Request(URL + "/v1/chat/completions", body,
                                         {"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=3600) as r:
                d = json.loads(r.read())
            return d["choices"][0], d.get("usage") or {}
        except urllib.error.HTTPError as e:
            msg = e.read().decode(errors="replace")[:500]
            if e.code == 400 and re.search(r"context|exceed|too long", msg, re.I):
                raise ContextFull(msg)
            log(f"LLM HTTP {e.code}: {msg}")
            time.sleep(10)
        except Exception as e:
            log(f"LLM call failed ({e}); checking server")
            ensure_llama()
    raise RuntimeError("LLM unreachable after 4 attempts")


def est_tokens(messages):
    return sum(len(m.get("content") or "") + len(json.dumps(m.get("tool_calls") or ""))
               for m in messages) // 3


def trim(messages, target):
    n = 0
    for m in messages[2:-6]:
        if est_tokens(messages) <= target:
            break
        if m["role"] == "tool" and len(m.get("content") or "") > 200:
            m["content"] = "[old output removed to save context]"
            n += 1
        elif m["role"] == "assistant":
            for c in m.get("tool_calls") or []:
                if len(c["function"].get("arguments") or "") > 400:
                    c["function"]["arguments"] = json.dumps({"note": "removed"})
                    n += 1
    return n


class Stats:
    def __init__(self):
        self.t0 = time.time()
        self.turns = self.tools = self.reason = self.trims = self.ctx_peak = 0
        self.cmds, self.final = [], ""


def run_agent(system, task, budget_s, max_turns, ep_file):
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": task}]
    st, t_end, warned = Stats(), time.time() + budget_s, False
    try:
        while st.turns < max_turns:
            if time.time() > t_end:
                if warned:
                    break
                msgs.append({"role": "user", "content": "Time is up. Update facts.md and "
                             "memory.md in at most 3 tool calls, then reply one line."})
                warned, t_end = True, time.time() + 300
            if est_tokens(msgs) > 0.7 * CTX:
                st.trims += trim(msgs, int(0.5 * CTX))
            try:
                choice, usage = chat(msgs)
            except ContextFull:
                n = trim(msgs, int(0.3 * CTX))
                st.trims += n
                if n == 0:
                    log("context full, ending episode")
                    break
                continue
            st.turns += 1
            st.ctx_peak = max(st.ctx_peak, int(usage.get("prompt_tokens") or 0))
            msg = choice.get("message") or {}
            st.reason += len(msg.get("reasoning_content") or "")
            text = msg.get("content") or ""
            calls = msg.get("tool_calls") or []
            if text.strip():
                print(f"  💬 {text.strip()[:400]}", flush=True)
            entry = {"role": "assistant", "content": text}
            if calls:
                entry["tool_calls"] = calls
            msgs.append(entry)
            if not calls:
                if choice.get("finish_reason") == "length":
                    msgs.append({"role": "user", "content": "Reply cut off. Be brief, use a tool."})
                    continue
                st.final = text.strip()
                break
            for c in calls:
                fn = c.get("function") or {}
                name, raw = fn.get("name", "?"), fn.get("arguments") or "{}"
                try:
                    args = json.loads(raw) if isinstance(raw, str) else dict(raw)
                    res = FUNCS[name](**args) if name in FUNCS else f"error: unknown tool {name}"
                except Exception as e:
                    res = f"error: {type(e).__name__}: {e}"
                st.tools += 1
                st.cmds.append(f"{name} {str(raw)[:300]}")
                print(f"  ▶ {name} {str(raw)[:160]}", flush=True)
                msgs.append({"role": "tool", "tool_call_id": c.get("id", ""),
                             "content": clip(res)})
    finally:
        ep_file.write_text(json.dumps(msgs, indent=1))
    return st


# ============================== lab helpers ==============================
def lab_status():
    """Run `lab status`, capture text + per-run metadata for episode prompts."""
    try:
        out = subprocess.run([PY, str(SRC / "harness.py"), "status"],
                             cwd=ROOT, capture_output=True, text=True, timeout=120).stdout
    except Exception as e:
        return f"(lab status failed: {e})"
    return out.strip()


def finished_runs():
    """Finished confirm records from the ledger."""
    out = []
    for r in ledger_tail(200):
        if r.get("kind") == "confirm" and r.get("status") == "done":
            out.append(f"exp_{r.get('target')}_s{r.get('seed')}")
    return out


def wait_run(target, deadline):
    """Wait until training for `target` is done or deadline. Harness-side, not agent."""
    t_end = min(deadline, time.time() + 7200)
    while time.time() < t_end and training_active():
        d = read_json(GPU_BUSY_JSON) or {}
        if target and d.get("target") and str(d["target"]) != str(target):
            return  # different target
        time.sleep(10)


def snapshot():
    return {
        "facts": (ROOT / "facts.md").read_text() if (ROOT / "facts.md").exists() else "",
        "memory": (ROOT / "memory.md").stat().st_size if (ROOT / "memory.md").exists() else 0,
        "master": {p.name: p.read_text() for p in MASTER.glob("*.py")},
        "active": training_active(),
        "substantive": substantive_mark(),
    }


def check(kind, snap, st):
    fb = []
    facts = ROOT / "facts.md"
    text = facts.read_text() if facts.exists() else ""
    n = len(text.splitlines())
    if n > MEM_MAX:
        fb.append(f"facts.md has {n} lines (limit {MEM_MAX}). Compress it.")
    # Doc edits alone are not scientific progress; only mention if no diagnosis,
    # calibration, probe, confirm or belief update happened during the episode.
    if substantive_mark() == snap["substantive"] and not st.cmds:
        fb.append("No tool calls and no registered diagnosis/probe/confirm/belief this episode.")
    # master integrity
    current_master = {p.name: p.read_text() for p in MASTER.glob("*.py")}
    if current_master != snap["master"] and not any("lab promote" in c for c in st.cmds):
        for name, src in snap["master"].items():
            (MASTER / name).write_text(src)
        fb.append("master/ changed outside `lab promote`; restored.")
    # launch check
    # launch check. A `nohup lab confirm ... &` may not have written GPU_BUSY
    # yet when the episode ends, so wait briefly before declaring failure.
    if kind == "decide" and not session_done():
        launched = training_active()
        if not launched:
            for _ in range(10):
                time.sleep(1)
                if training_active():
                    launched = True
                    break
        if not launched:
            # also treat "created a new exp_N with code != master" as intent to launch?
            # no — require an actual launch.
            fb.append("No run launched although GPUs free.")
    if kind == "prepare" and snap["active"] and not training_active():
        fb.append("PREPARE must not launch runs (or the training it was preparing for died).")
    if st.trims:
        fb.append(f"Old tool output removed {st.trims}x: read smaller slices.")
    # Deliberate diagnosis and theory-building require long reasoning; never
    # penalise it ("think less, act more" was a root cause of knob sweeping).
    return "\n".join("- " + x for x in fb) or "- none, good episode."


# ============================== episode ==============================
EP_N = [0]


def episode(kind, deadline, feedback, **ctx):
    left = deadline - time.time()
    budget = max(60, min(EP_MIN[kind] * 60, left - 120))
    facts = ROOT / "facts.md"
    mem = ROOT / "memory.md"
    status = lab_status()
    new_runs = ctx.get("new_runs", "none")
    task = prompt.build_qwen_task(
        kind,
        new_runs=new_runs, run_min=ctx.get("run_min", 25),
        mem_max=MEM_MAX,
        run=ctx.get("run", "?"), seed=ctx.get("seed", 0),
        eta=ctx.get("eta", "?"),
    )
    full_task = prompt.build_qwen_episode(
        minutes_left=int(left / 60), budget=int(budget / 60),
        memory=facts.read_text() if facts.exists() else "(empty)",
        log_tail="\n".join(mem.read_text().splitlines()[-40:]) if mem.exists() else "(empty)",
        status=status, feedback=feedback or "- none (first episode).",
        task=task,
    )
    system = prompt.build_qwen_system(str(ROOT), OUT_MAX, MEM_MAX)
    EP_N[0] += 1
    ep_file = STATE / "episodes" / f"ep{EP_N[0]:03d}_{kind}.json"
    snap = snapshot()
    log(f"=== episode {EP_N[0]} {kind.upper()} ({int(budget / 60)} min cap) ===")
    st = run_agent(system, full_task, budget, EP_TURNS[kind], ep_file)
    fb = check(kind, snap, st)
    log(f"episode done in {(time.time() - st.t0) / 60:.1f} min | turns {st.turns} "
        f"tools {st.tools} | reasoning {st.reason // 1000}k | trims {st.trims} | "
        f"last: {st.final[:150]!r}")
    log("feedback:\n" + fb)
    return fb


# ============================== main ==============================
def main():
    (STATE / "episodes").mkdir(parents=True, exist_ok=True)

    deadline = time.time() + HOURS * 3600
    (STATE / "deadline.json").write_text(json.dumps({"deadline": deadline}))
    # Pull durable state BEFORE ensure_master / ensure_baseline so they see it
    # and skip baseline retraining + noise measurement.
    try:
        sync.ensure_repo()
        sync.pull_state()
    except Exception as exc:
        print(f"  initial sync failed: {exc}", flush=True)

    ensure_master()
    ensure_lab_wrapper()          # ← add
    ensure_belief_script()
    ensure_state_symlink()
    seal_existing()
    reset_if_harness_changed()
    ensure_baseline()
    ensure_noise()
    init_memory()
    ensure_llama()

    log(f"qwen engine: train GPUs={TRAIN_GPUS} ctx={CTX}")

    if session_done():
        log("STOP is set (durable); nothing to run. Operator: `lab resume`")
        return

    seen_f = STATE / "seen.json"
    seen = set(json.loads(seen_f.read_text())) if seen_f.exists() else set()
    # Drop ids that are no longer in the ledger (harness reset / repo reset).
    live = set(finished_runs())
    seen &= live
    prepared = set()
    feedback = ""
    noexp = 0
    last_mark = substantive_mark()

    try:
        while not session_done():
            left = deadline - time.time()
            if left < 8 * 60:
                break
            ensure_llama()
            reconcile_probes()
            reconcile_confirms()

            if training_active():
                d = read_json(GPU_BUSY_JSON) or {}
                if not d.get("target"):
                    # baseline or noise job in flight — no episode to prep
                    wait_run("any", deadline - 5 * 60)
                    continue
                target = d["target"]
                seed = d.get("seed", 0)
                run_id = f"exp_{target}_s{seed}"
                if run_id not in prepared and left > 25 * 60:
                    prepared.add(run_id)
                    feedback = episode("prepare", deadline, feedback,
                                       run=target, seed=seed, eta="?")
                    push_safe(reason=f"episode_{EP_N[0]}_prepare")
                else:
                    wait_run(str(target), deadline - 5 * 60)
                continue

            # nothing running → decide
            new = [r for r in finished_runs() if r not in seen]
            run_min = 25 if len(TRAIN_GPUS.split(",")) >= 2 else 45 
            if left < (run_min + 12) * 60:
                episode("final", deadline, feedback,
                        new_runs=", ".join(new) or "none")
                push_safe(reason="session_end")
                break

            feedback = episode("decide", deadline, feedback,
                               new_runs=", ".join(new) or "none",
                               run_min=run_min)
            push_safe(reason=f"episode_{EP_N[0]}_decide")
            seen.update(new)
            seen_f.write_text(json.dumps(sorted(seen)))
            now = substantive_mark()
            noexp = 0 if now != last_mark else noexp + 1
            last_mark = now
            if noexp >= NO_EXP_STOP_ROUNDS:
                log(f"stopping: {noexp} consecutive decide episodes with no "
                    "diagnosis/probe/confirm/belief/promote")
                ledger({"kind": "no_exp_stop", "noexp": noexp})
                mark_done("no substantive scientific progress across consecutive episodes")
                break
        log("session finished")
    finally:
        # kill any dangling training
        try:
            subprocess.run([PY, str(SRC / "harness.py"), "kill", "--all"],
                           cwd=ROOT, timeout=30)
            push_safe(reason="session_end")            # ← even on crash/timeout
        except Exception:
            pass


if __name__ == "__main__":
    main()
