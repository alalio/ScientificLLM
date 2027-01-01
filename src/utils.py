"""Low-level helpers: constants, paths, file I/O, hashing, sealing,
process/GPU management, llama-server control, config parsing."""

import hashlib, json, os, re, shutil, signal, subprocess, sys, time
import urllib.request
from pathlib import Path


# ============================== paths ==============================
W = Path("/kaggle/working")
REPO = W / "ScientificLLM"                       # the cloned repo
SRC = REPO / "src"                               # harness code lives here
MASTER_SRC = REPO / "lol-baseline"               # master template (never edited)
RUNTIME = REPO / "Runtime"                       # all session state



# Runtime subdirs (mirror the old /kaggle/working/* layout, now under Runtime/)
ROOT = RUNTIME / "lab"                           # master, exp_N, probes, controls, noise
MASTER = ROOT / "master"
STATE = RUNTIME / "agent_state"
KEEP = RUNTIME / "claude-qwen"                   # claude-config, binaries
KEEP_BIN = KEEP / "bin"
LAUNCHER = KEEP_BIN / "claude-qwen"              # matches setup script
# ============================== engine selection ==============================
HARNESS_ENGINE = os.environ.get("HARNESS_ENGINE", "claude-code")

# GPU_BUSY metadata (target/seed/gpus/started) — lets `lab status`/`lab wait`/
# `lab kill` identify the current job across processes.
GPU_BUSY_JSON = STATE / "gpu_busy.json"
# Model GGUF — outside the repo (too big for git)
WORK = Path("/kaggle/tmp/claude-qwen")

SELF = SRC / "harness.py"

# ---- leaf paths (unchanged)
SLOTS = STATE / "slots"
LLAMA_SPEC = STATE / "llama.json"
NOISE_FILE = STATE / "noise.json"
LEDGER = STATE / "ledger.jsonl"
HYP = STATE / "hypotheses.json"
BELIEFS = STATE / "beliefs.json"          # pre-registered beliefs (src/belief.py)
FINDINGS = STATE / "findings.json"        # v2: measured observations; the only legal
                                          # parent of a hypothesis (diagnosis->intervention)
UNFROZEN = STATE / "unfrozen.json"        # v2: knobs the operator has approved for change
                                          # (an answered `lab propose-unfreeze` request)
KNOWLEDGE = STATE / "knowledge.json"      # v2: the canonical knowledge state K (the "weights");
                                          # theory.md is a rendered view of it (src/knowledge.py)
HARNESS_ISSUES = STATE / "harness_issues.jsonl"  # v2: harness crashes/bugs, so they get fixed
TRAJECTORY = STATE / "trajectory.jsonl"   # v2: the full 12h arc — one file to reconstruct the run
FACTS = ROOT / "facts.md"
NEXT = ROOT / "NEXT.md"
THEORY = ROOT / "theory.md"               # v2: the current causal model of the bottleneck
CODE_MAP = ROOT / "CODE_MAP.md"
# Session-start ritual: on a fresh conversation the agent reads the WHOLE
# memory.md and compresses it into MEMORY_DIGEST.md (hard cap below), then
# reads the digest + facts/NEXT/status/beliefs before starting work. The
# digest is the agent's knowledge of past experiments — what it uses to
# shape the next hypothesis.
MEMORY_DIGEST = ROOT / "MEMORY_DIGEST.md"
MEMORY_DIGEST_LINES = int(os.environ.get("MEMORY_DIGEST_LINES", "300"))
HARNESS_STAMP = STATE / "harness.json"
GPU_BUSY = STATE / "GPU_BUSY"
SEALED = STATE / ".sealed"

# HARNESS_FILES is used by write_settings() and harness_hash() — update the
# base dir. These are the .py files the agent must not edit.
# src/utils.py
HARNESS_FILES = (
    "harness.py",
    "utils.py",
    "prompt.py",
    "profiler.py",
    "claude_code.py",
    "qwen_engine.py",
    "bootstrap.py",
    "tools.py",
    "sync.py",
    "promote.py",
    "belief.py",
    "setup_claude_qwen.sh",
    "common.sh",
    "setup_client.sh",
    "build_mistral_strata.sh",
)

# ====================== hyperparameters ======================
EPOCHS = 40
BRANCH_EPOCHS = (20, 30)
MAX_PROBE_EPOCHS = 10
NOISE_SEEDS = 6
SIGMA_UB80 = {3: 2.5, 4: 2.0, 5: 1.7, 6: 1.5, 7: 1.4, 8: 1.3, 10: 1.2}

# ====================== experiment mgmt ======================
TRAIN_GPUS = os.environ.get("HARNESS_GPUS", "0,1")
if len(TRAIN_GPUS.split(",")) != 2:
    raise SystemExit(
        f"this lab trains on exactly 2 GPUs (DDP); HARNESS_GPUS={TRAIN_GPUS!r} has "
        f"{len(TRAIN_GPUS.split(','))} entries. Set HARNESS_GPUS=0,1 (or unset it).")

EDITABLE = ("config.py", "model.py", "engine.py", "data.py")
FROZEN = {
    "DATA_DIR", "IMAGE_SIZE", "NUM_CLASSES", "TRAIN_IMAGES_PER_CLASS",
    "VAL_IMAGES_PER_CLASS", "BATCH_SIZE", "EPOCHS", "WEIGHT_DECAY",
    "JITTER", "MIXUP_ALPHA", "CUTMIX_ALPHA", "MIXUP_PROB", "MIXUP_SWITCH_PROB",
    "LABEL_SMOOTHING", "STOCHASTIC_DEPTH", "MLP_DROPOUT", "ATTENTION_DROPOUT",
    "DECAY_NORM_WEIGHTS",
}


# ====================== promotion / kill ======================
GAP_TOL = 0.5
KILL_FROM_EPOCH = 20
KILL_PATIENCE = 3
KILL_MARGIN = 1.0
JOB_LIMIT_S = 7200
HOURS = float(os.environ.get("HARNESS_HOURS", "12"))

# ====================== session / round budget ======================
N_ROUNDS_BEFORE_RESET = int(os.environ.get("HARNESS_N_ROUNDS_BEFORE_RESET", "1"))
# FIX 1 — was 32 / 20 / 900 / 32. A context reset costs ~4–6 tool calls of
# orientation (status, facts, NEXT, ledger path). 20 tools is too tight for
# edit + verify + launch. Qwen4 is 256k context — we can afford ~10x.
# Round budget: the local serving models are slow (single reasoning steps can run
# minutes), so a 1h wall cut rounds off mid-work. Give a round 3h and scale the
# tool/turn caps up so the WALL is the binding limit, not tools/turns. Override
# via env if needed.
ROUND_TURNS = int(os.environ.get("HARNESS_ROUND_TURNS", "400"))
ROUND_TOOLS = int(os.environ.get("HARNESS_ROUND_TOOLS", "200"))
ROUND_WALL_S = int(os.environ.get("HARNESS_ROUND_WALL_S", "10800"))   # 3h (was 3600)
ROUND_MAX_STALE = 3
# Stop the session after this many consecutive rounds with NO new experiment.
# An "experiment" = a ledger record of kind probe_started / probe / confirm /
# promote, or training activity (GPU_BUSY alive). Doc-only rounds (facts.md /
# NEXT.md / memory.md edits) do NOT count, even though they reset `stale` via
# progress_mark() — that is exactly the endless-loop failure this fixes.
NO_EXP_STOP_ROUNDS = 3
SESSION_MAX_TURNS = 200
# FIX 4 — only reset a productive conversation near the window (76% of 256k).
# Mistral is served by Strata, not llama-server.
MISTRAL = os.environ.get("PRESET") == "mistral"
CTX = int(os.environ.get("CTX") or (65536 if MISTRAL else 262144))
OUTPUT_PCT = float(os.environ.get("HARNESS_OUTPUT_PCT", "12"))
RESET_PCT = float(os.environ.get("HARNESS_CTX_RESET_PCT", "60"))
# output reservation: percent of CTX, kept between 6,000 and 20,000
MAX_OUTPUT = int(os.environ.get("CLAUDE_CODE_MAX_OUTPUT_TOKENS")
                 or max(6000, min(20000, CTX * OUTPUT_PCT / 100)))
os.environ["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] = str(MAX_OUTPUT)   # inherited by claude
# estimated point where Claude Code refuses the prompt; stay 12k or more below it
CTX_BLOCK = CTX - min(MAX_OUTPUT, 20000) - 3000
CTX_RESET_THRESHOLD = min(int(CTX * RESET_PCT / 100), CTX_BLOCK - 12000)
# stop after this many consecutive rounds cut short by the context window
MAX_CUT_ROUNDS = 8


# ============================== file I/O ==============================
def read_json(p):
    p = Path(p)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text())
    except Exception:
        return None


def ledger(rec):
    STATE.mkdir(parents=True, exist_ok=True)
    rec = dict(rec, ts=int(time.time()))
    with open(LEDGER, "a") as f:
        f.write(json.dumps(rec) + "\n")


def ledger_tail(n=50):
    if not LEDGER.exists():
        return []
    rows = []
    for line in LEDGER.read_text().splitlines()[-n:]:
        try:
            rows.append(json.loads(line))
        except Exception:
            pass
    return rows


# ============================== v2: trajectory logging ==============================
# trajectory.jsonl is the hand-off file: after a 12h run it holds the full arc so a
# fresh session can reconstruct exactly what happened and pick the next step. It is
# NOT read into the agent's own context during the run (unlike ledger.jsonl), so it
# can be rich. ledger.jsonl stays the agent-facing structured stream; the two together
# are the complete record.
def jlog(rec):
    try:
        STATE.mkdir(parents=True, exist_ok=True)
        with open(TRAJECTORY, "a") as f:
            f.write(json.dumps(dict(rec, ts=int(time.time()))) + "\n")
    except OSError:
        pass


def trajectory_round(phase, **meta):
    """Snapshot a round boundary into trajectory.jsonl. On 'end' it embeds the causal
    state (theory.md, NEXT.md, belief/finding status, master accuracy) so the arc is
    self-contained without git archaeology."""
    snap = {"event": "round", "phase": phase, **meta}
    if phase == "end":
        snap["theory"] = THEORY.read_text()[:4000] if THEORY.exists() else ""
        snap["next"] = NEXT.read_text()[:1500] if NEXT.exists() else ""
        bs = read_json(BELIEFS) or []
        snap["beliefs"] = {"total": len(bs),
                           "established": [b["id"] for b in bs if b.get("status") == "ESTABLISHED"],
                           "refuted": [b["id"] for b in bs if b.get("status") == "REFUTED"]}
        snap["findings"] = len(read_json(FINDINGS) or [])
        snap["master_final_val_acc"] = (read_json(MASTER / "run" / "metrics.json") or {}).get("final_val_acc")
    jlog(snap)


# ============================== v2: robustness helpers ==============================
def log_harness_issue(context, detail):
    """Record a harness failure (an uncaught exception in a lab command, or a bug
    the agent flagged) so it can be fixed later, instead of being swallowed. The
    harness is NOT infallible; these are first-class, reviewable records."""
    try:
        STATE.mkdir(parents=True, exist_ok=True)
        with open(HARNESS_ISSUES, "a") as f:
            f.write(json.dumps({"ts": int(time.time()), "context": context,
                                "detail": str(detail)[:4000], "status": "open"}) + "\n")
    except OSError:
        pass


def open_harness_issues():
    if not HARNESS_ISSUES.exists():
        return []
    out = []
    for line in HARNESS_ISSUES.read_text().splitlines():
        try:
            r = json.loads(line)
            if r.get("status", "open") == "open":
                out.append(r)
        except Exception:
            pass
    return out


def unfrozen_knobs():
    """Knobs the operator has approved for change (answered propose-unfreeze requests)."""
    data = read_json(UNFROZEN) or {}
    return set(data.get("approved", []))


def log_tail_text(out, n=40):
    p = Path(out) / "train.log"
    if p.exists():
        return "\n".join(p.read_text(errors="replace").splitlines()[-n:])
    return ""


def tail_ewma(curve, span=5):
    """Lower-variance point estimate of the converged value: an exponentially
    weighted mean over the last `span` epochs (recent epochs weighted more).
    Denoises the single-epoch jitter of one run WITHOUT pretending epochs are
    independent samples — it is an estimator, never used as a significance test."""
    if not curve:
        return None
    tail = curve[-span:]
    alpha = 2.0 / (len(tail) + 1)
    w = 1.0
    num = den = 0.0
    for v in reversed(tail):            # most recent gets weight 1, older decay
        num += w * v
        den += w
        w *= (1 - alpha)
    return round(num / den, 3) if den else None


# 80%-central (0.90 one-sided) quantiles. Normal for a KNOWN external sigma;
# Student-t by degrees of freedom when sigma is estimated from the sample itself
# (this is the fix for the old z=1.28-on-2-samples bug: at k=2, df=1 -> 3.078,
# not 1.28, so a 2-seed CI is no longer ~2.4x too narrow).
_Z80 = 1.2816
_T80 = {1: 3.078, 2: 1.886, 3: 1.638, 4: 1.533, 5: 1.476,
        6: 1.440, 7: 1.415, 8: 1.397, 9: 1.383, 10: 1.372}


def _mult80(df=None):
    return _Z80 if df is None else _T80.get(df, 1.30)


def delta_ci(deltas, floor=None, sigma=None):
    """80% CI for the mean paired delta. Builds whichever intervals the evidence
    supports and is CONSERVATIVE: reports the widest, and calls the effect
    significant only if EVERY interval excludes 0.

    * k>=2 -> a sample-SD Student-t interval (k-1 dof) — captures the observed
      seed disagreement, so sign-flipping seeds cannot be called significant;
    * sigma given (reliable external SD, e.g. the 6-seed noise estimate) -> a
      normal interval — adds power when the seeds are consistent;
    * neither, one seed -> the noise floor as a ~2-sigma proxy.
    Requiring both (when both exist) means an optimistic external sigma cannot
    rescue a high-variance candidate. Returns (mean, lo, hi, excludes_zero)."""
    if not deltas:
        return (None, None, None, False)
    k = len(deltas)
    mean = sum(deltas) / k
    intervals = []
    if k >= 2:
        var = sum((d - mean) ** 2 for d in deltas) / (k - 1)
        se = (var / k) ** 0.5
        m = _mult80(k - 1)
        intervals.append((mean - m * se, mean + m * se))
    if sigma is not None:
        se = sigma / k ** 0.5
        intervals.append((mean - _Z80 * se, mean + _Z80 * se))
    if not intervals:
        if not floor:
            return (round(mean, 2), None, None, False)
        se = (floor / 2.0) / k ** 0.5
        intervals.append((mean - _Z80 * se, mean + _Z80 * se))
    lo = min(i[0] for i in intervals)          # widest interval
    hi = max(i[1] for i in intervals)
    excl = all((l > 0 or h < 0) for l, h in intervals)   # all must exclude 0
    return (round(mean, 2), round(lo, 2), round(hi, 2), excl)


def noise_sigma(full=True):
    """Reliable external SD of a paired per-seed delta, from noise.json. Prefer the
    full-run seed spread for a full-run election; else the branch paired rms. None
    if unmeasured."""
    n = read_json(NOISE_FILE) or {}
    if full and n.get("full_run_seed_delta") is not None:
        return float(n["full_run_seed_delta"])
    if n.get("paired_rms") is not None:
        return float(n["paired_rms"])
    return None


def master_run_for_seed(s):
    """master full-run metrics dir for seed s: master/run is seed 0; seed k>0 uses
    the cached noise/full_s{k} baseline (see bootstrap.ensure_noise)."""
    return (MASTER / "run") if int(s) == 0 else (ROOT / "noise" / f"full_s{int(s)}")


# ============================== hashing ==============================
def code_hash(d):
    h = hashlib.sha256()
    for f in EDITABLE:
        p = Path(d) / f
        if p.exists():
            h.update(p.read_bytes())
    return h.hexdigest()[:12]


def harness_hash():
    h = hashlib.sha256()
    for f in HARNESS_FILES:
        p = SRC / f                                  # was W / f
        if p.exists():
            h.update(p.read_bytes())
    return h.hexdigest()[:12]


# ============================== config parsing ==============================
def frozen_values(config_py):
    p = Path(config_py)
    if not p.exists():
        return {}
    text = p.read_text()
    m = re.search(r"# ---- FROZEN.*?\n(.*?)(?:\n# ----|\Z)", text, re.S)
    if not m:
        return {}
    out = {}
    for line in m.group(1).splitlines():
        line = line.split("#", 1)[0].strip()
        if "=" in line:
            k, _, v = line.partition("=")
            k = k.strip()
            if k.isupper():
                try:
                    out[k] = eval(v.strip())
                except Exception:
                    out[k] = v.strip()
    return out


def code_dir_of(target):
    if str(target) == "master":
        return MASTER
    return ROOT / f"exp_{target}"


def gen_code_map(code_dir):
    lines = ["# CODE MAP", ""]
    for f in EDITABLE:
        p = Path(code_dir) / f
        if not p.exists():
            continue
        lines.append(f"## {f}")
        for i, line in enumerate(p.read_text().splitlines(), 1):
            m = re.match(r"^(?:class |def )(\w+)", line)
            if m:
                lines.append(f"| {m.group(0).strip()} | {f}:{i} | |")
        lines.append("")
    return "\n".join(lines)


# ============================== precheck / diff / restore ==============================
def precheck(d):
    d = Path(d)
    errors = []
    for f in EDITABLE:
        if not (d / f).exists():
            errors.append(f"missing {f}")
    if errors:
        return errors
    for f in EDITABLE:
        p = d / f
        try:
            compile(p.read_text(), str(p), "exec")
        except SyntaxError as e:
            errors.append(f"{f}: {e}")
    return errors


def code_diff(d):
    import difflib
    out = []
    for f in EDITABLE:
        a = (MASTER / f).read_text().splitlines(keepends=True) if (MASTER / f).exists() else []
        b = (Path(d) / f).read_text().splitlines(keepends=True) if (Path(d) / f).exists() else []
        out.extend(difflib.unified_diff(a, b, fromfile=f"master/{f}", tofile=f"{Path(d).name}/{f}"))
    return "".join(out)


def restore_owned(d):
    d = Path(d)
    for f in ("train.py", "analyze.py"):
        src = MASTER / f
        if src.exists() and not (d / f).exists():
            shutil.copy(src, d / f)


# ============================== sealing ==============================
def seal_test(out):
    out = Path(out)
    if out.exists():
        (out / ".sealed").write_text("sealed\n")
        seal_append({"out": str(out.resolve())})


def seal_existing():
    SEALED.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(SEALED.parent, 0o700)
    except OSError:
        pass


# ============================== process / GPU ==============================
def kill_tree(pid):
    try:
        os.killpg(os.getpgid(pid), signal.SIGTERM)
        time.sleep(0.5)
    except (ProcessLookupError, OSError):
        return
    try:
        os.killpg(os.getpgid(pid), signal.SIGKILL)
    except (ProcessLookupError, OSError):
        pass


class gpus_free:
    """Save KV cache, kill llama, run training, restart llama, restore KV cache.

    Mistral (Strata): always stopped for training, in both engines, and started
    again afterwards. There is no KV cache to save.

    The swap is skipped in qwen mode — the LLM there IS llama, so it must stay
    up (qwen trains with a smaller batch and 32k context instead of swapping).
    """
    def __enter__(self):
        if MISTRAL:
            self.swap = True      # restart afterwards even if it had crashed
        else:
            self.swap = (HARNESS_ENGINE != "qwen"
                         and bool(pids()) and LLAMA_SPEC.exists())
        if self.swap:
            if not MISTRAL:
                slot("save")
            stop()
            time.sleep(5)
        return self

    def __exit__(self, *exc):
        if getattr(self, "swap", False):
            try:
                start()
                if not MISTRAL:
                    slot("restore")
            except Exception as exc:
                print(f"  llama restart/restore failed: {exc}", flush=True)


def training_active():
    if not GPU_BUSY.exists():
        return False
    try:
        pid = int(GPU_BUSY.read_text().strip())
        os.kill(pid, 0)
        return True
    except (ValueError, ProcessLookupError, OSError):
        return False


def tail_log(out, n=30):
    p = Path(out) / "train.log"
    if p.exists():
        lines = p.read_text(errors="replace").splitlines()[-n:]
        print("\n".join("    " + l for l in lines), flush=True)


# ============================== llama server ==============================
def pids():
    """PIDs of running llama-server processes (via /proc/*/exe, exact match).

    Avoids pgrep's -f substring match (which false-positives on `bash
    setup_claude_qwen.sh` whose argv contains 'llama-server')."""
    out = []
    for p in Path("/proc").glob("[0-9]*"):
        try:
            if os.readlink(p / "exe").endswith("llama-server"):
                out.append(int(p.name))
        except OSError:
            pass
    return out


def stop():
    """SIGTERM, wait up to 30s, then SIGKILL."""
    if MISTRAL:
        # free_gpus also waits until the GPU memory is really released
        subprocess.run(["bash", "-c", 'source "$1"; free_gpus', "_", str(SRC / "common.sh")])
        return
    for sig in (signal.SIGTERM, signal.SIGKILL):
        for pid in pids():
            try:
                os.kill(pid, sig)
            except ProcessLookupError:
                pass
        end = time.time() + 30
        while pids() and time.time() < end:
            time.sleep(1)


def spec_valid():
    """llama.json points to existing binaries and an existing model."""
    try:
        cmd = json.loads(LLAMA_SPEC.read_text())["cmd"]
        if not Path(cmd[0]).exists():
            return False
        return "--model" not in cmd or Path(cmd[cmd.index("--model") + 1]).exists()
    except Exception:
        return False


def llama_port():
    try:
        cmd = json.loads(LLAMA_SPEC.read_text())["cmd"]
        if "--port" in cmd:
            return cmd[cmd.index("--port") + 1]
    except Exception:
        pass
    return "8001"


def healthy():
    """True if the model server is up and answering /health."""
    if MISTRAL:
        try:
            with urllib.request.urlopen(
                    f"http://127.0.0.1:{os.environ.get('PORT', '8001')}/health", timeout=5) as r:
                return json.load(r).get("loaded") is True
        except Exception:
            return False
    try:
        with urllib.request.urlopen(
                f"http://127.0.0.1:{llama_port()}/health", timeout=5) as r:
            return b"ok" in r.read()
    except Exception:
        return False


def run_setup():
    """Run the server script of the current backend."""
    setup_sh = SRC / ("build_mistral_strata.sh" if MISTRAL else "setup_claude_qwen.sh")
    if not setup_sh.exists():
        raise FileNotFoundError(f"setup script not found: {setup_sh}")
    STATE.mkdir(parents=True, exist_ok=True)
    with open(STATE / "setup.log", "a") as f:
        rc = subprocess.run(
            ["bash", str(setup_sh)],
            env=dict(os.environ, SKIP_HARNESS="1"),
            stdout=f, stderr=f, stdin=subprocess.DEVNULL,
        ).returncode
    if rc != 0:
        raise RuntimeError(f"setup failed (rc={rc}); see {STATE / 'setup.log'}")


def capture():
    """Save the running llama-server's cmdline + cwd + env to llama.json so
    start() can restart it in seconds without re-running the whole setup."""
    if MISTRAL:          # nothing to capture: restarts go through the Strata script
        return
    if LLAMA_SPEC.exists() and spec_valid():
        return
    LLAMA_SPEC.unlink(missing_ok=True)
    if not pids():
        run_setup()
        end = time.time() + 600
        while not pids() and time.time() < end:
            time.sleep(2)
    if not pids():
        raise RuntimeError("llama-server is not running after setup")
    proc = Path(f"/proc/{pids()[0]}")
    cmd = [a.decode() for a in (proc / "cmdline").read_bytes().split(b"\0") if a]
    cwd = os.readlink(proc / "cwd")
    if "/" in cmd[0] and not os.path.isabs(cmd[0]):
        cmd[0] = str(Path(cwd) / cmd[0])
    env = dict(x.split("=", 1) for x in
               (proc / "environ").read_bytes().decode(errors="ignore").split("\0")
               if "=" in x)
    LLAMA_SPEC.write_text(json.dumps({
        "cmd": cmd, "cwd": cwd,
        "env": {k: v for k, v in env.items()
                if k in ("LD_LIBRARY_PATH", "CUDA_VISIBLE_DEVICES")},
    }))


def server():
    """Load llama.json and inject the slot-related flags if missing."""
    spec = json.loads(LLAMA_SPEC.read_text())
    cmd = list(spec["cmd"])
    for name, value in (("--slot-save-path", str(SLOTS)),
                        ("--cache-ram", "8192"),
                        ("--parallel", "1")):
        if not any(a.split("=")[0] == name for a in cmd):
            cmd += [name, value]
    port = cmd[cmd.index("--port") + 1] if "--port" in cmd else "8001"
    return spec, cmd, f"http://127.0.0.1:{port}"


def slot(action):
    """Save or restore the KV cache via llama's /slots/0 endpoint."""
    try:
        _, _, url = server()
        req = urllib.request.Request(
            f"{url}/slots/0?action={action}",
            data=b'{"filename":"agent.bin"}',
            headers={"Content-Type": "application/json"})
        urllib.request.urlopen(req, timeout=120).read()
        print(f"  slot {action}: ok", flush=True)
    except Exception as exc:
        print(f"  slot {action} failed: {exc}", flush=True)


def start():
    """Restart llama-server from llama.json — fast, preserves all flags.

    Falls back to run_setup() + capture() if llama.json is missing."""
    if MISTRAL:
        if not healthy():
            run_setup()
        return
    if not LLAMA_SPEC.exists() or not spec_valid():
        run_setup()
        capture()
    stop()
    spec, cmd, url = server()
    SLOTS.mkdir(parents=True, exist_ok=True)
    STATE.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, **spec["env"])
    with open(STATE / "llama.log", "a") as f:
        p = subprocess.Popen(cmd, cwd=spec["cwd"], env=env,
                             stdin=subprocess.DEVNULL, stdout=f, stderr=f,
                             start_new_session=True)
    end = time.time() + 900
    while time.time() < end and p.poll() is None:
        try:
            urllib.request.urlopen(url + "/health", timeout=2).read()
            print(f"  llama-server started (pid {p.pid})", flush=True)
            return
        except Exception:
            time.sleep(2)
    raise RuntimeError(f"llama-server failed to start, see {STATE / 'llama.log'}")


def report_test():
    pass


# ============================== small helpers ==============================
def noise_floor():
    n = read_json(NOISE_FILE) or {}
    return n.get("floor")


def predicted_value(s):
    try:
        return float(str(s).strip())
    except (ValueError, TypeError):
        return None


def fmt(x, nd=2):
    return "n/a" if x is None else f"{x:.{nd}f}"


def tail_gap(m):
    if not m:
        return None
    tv = m.get("curve_train_clean_acc") or []
    vv = m.get("curve_val_acc") or []
    if not tv or not vv:
        return None
    n = min(len(tv), len(vv), 3)
    return sum(tv[-i] - vv[-i] for i in range(1, n + 1)) / n


def full_run_threshold():
    n = read_json(NOISE_FILE) or {}
    return max(0.6, 2 * (n.get("full_run_seed_delta") or 0.0))


def single_session():
    return N_ROUNDS_BEFORE_RESET == -1


def progress_mark():
    files = [LEDGER, NEXT, HYP, FACTS, CODE_MAP]
    present = [p for p in files if p.exists()]
    return (sum(p.stat().st_size for p in present),
            max((p.stat().st_mtime for p in present), default=0))


# src/utils.py — add at the bottom
def load_sid():
    p = STATE / "session.json"
    if p.exists():
        try:
            return json.loads(p.read_text()).get("sid")
        except Exception:
            return None
    return None

def save_sid(sid):
    if sid:
        (STATE / "session.json").write_text(
            json.dumps({"sid": sid, "ts": int(time.time())}))

def push_safe(reason):
    try:
        import sync
        sync.push_state(reason=reason)
    except Exception as exc:
        print(f"  sync: {exc}", flush=True)


# ============================== sealed records ==============================
# `seal_test(out)` writes a `.sealed` marker file inside each finished run dir.
# `seal_append` / `sealed_records` maintain a global JSONL log used by
# promote.py to redirect paths when a run becomes the new master.
SEALED_LOG = SEALED / "records.jsonl"


def sealed_records():
    """Return the list of sealed-path records. Each is a dict with at least
    an 'out' key (path to a run dir). Used by promote.py to redirect paths."""
    if not SEALED_LOG.exists():
        return []
    out = []
    for line in SEALED_LOG.read_text().splitlines():
        try:
            out.append(json.loads(line))
        except Exception:
            pass
    return out


def seal_append(rec):
    """Append a sealed-path record. Creates STATE/.sealed/ on first use."""
    SEALED.mkdir(parents=True, exist_ok=True)
    with open(SEALED_LOG, "a") as f:
        f.write(json.dumps({**rec, "ts": int(time.time())}) + "\n")