"""Low-level helpers: constants, paths, file I/O, hashing, sealing,
process/GPU management, llama-server control, config parsing."""

import hashlib, json, os, re, shutil, signal, subprocess, sys, time
import urllib.request
from pathlib import Path


# ============================== paths ==============================
W = Path(os.environ.get("HARNESS_WORK", "/kaggle/working"))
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
DIAGNOSTICS = STATE / "diagnostics"       # Mechanism Cards (lab diagnose)
ANALYSIS = STATE / "analysis"             # full CPU diagnostic JSON
DONE = STATE / "session_done"             # explicit, durable session-done marker
FACTS = ROOT / "facts.md"
MEMORY = ROOT / "memory.md"
NEXT = ROOT / "NEXT.md"
CODE_MAP = ROOT / "CODE_MAP.md"
# The Mechanism Card replaces the old "read all of memory.md and rewrite
# MEMORY_DIGEST.md" ritual, which turned fresh sessions into doc-churn loops.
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
    "diagnose.py",
    "setup_claude_qwen.sh",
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
OWNED = ("train.py", "analyze.py")
FROZEN = {
    "DATA_DIR", "IMAGE_SIZE", "NUM_CLASSES", "TRAIN_IMAGES_PER_CLASS",
    "VAL_IMAGES_PER_CLASS", "BATCH_SIZE", "EPOCHS", "WEIGHT_DECAY",
    "JITTER", "MIXUP_ALPHA", "CUTMIX_ALPHA", "MIXUP_PROB", "MIXUP_SWITCH_PROB",
    "LABEL_SMOOTHING", "STOCHASTIC_DEPTH", "MLP_DROPOUT", "ATTENTION_DROPOUT",
    "DECAY_NORM_WEIGHTS",
}
# Operator-only unfreeze: EPOCHS is the one frozen axis with strong theory-backed
# expected gain (dynamics.still_climbing). Any other unfreeze is refused.
UNFREEZABLE = {"EPOCHS"}
_UNFREEZE = {k.strip().upper() for k in
             os.environ.get("HARNESS_UNFREEZE", "").split(",") if k.strip()}
if _UNFREEZE - UNFREEZABLE:
    raise SystemExit(f"HARNESS_UNFREEZE may only contain {sorted(UNFREEZABLE)}, got {_UNFREEZE}")


def frozen_keys():
    """Frozen config keys for this session (operator unfreeze applied)."""
    return FROZEN - _UNFREEZE


def unfrozen():
    return set(_UNFREEZE)


# Harness-owned mechanism hooks. Set by `lab probe` / `lab confirm --hook`;
# never editable by the agent. All hooks are recorded in metrics.json and in
# the control-cache key so hooked and unhooked runs are never compared.
HOOK_KEYS = ("EMA_DECAY", "SWA_START", "TTA", "LOGIT_ADJUST")
HOOK_ENV = {k: f"HARNESS_{k}" for k in HOOK_KEYS}


def master_hooks():
    """Hooks adopted into master by a promotion (MASTER/HOOKS, harness-owned)."""
    return read_json(MASTER / "HOOKS") or {}


def effective_hooks(extra=None):
    """Adopted master hooks plus per-run overrides (short KEY -> value)."""
    return {**master_hooks(), **(extra or {})}


def hook_env(hooks=None):
    """Effective hooks as environment variables for train.py."""
    return {HOOK_ENV[k]: v for k, v in effective_hooks(hooks).items() if v}


def run_hooks(env=None):
    """Mechanism hooks present in an env dict (or os.environ)."""
    src = os.environ if env is None else env
    return {k: src[v] for k, v in HOOK_ENV.items() if src.get(v)}


def hook_signature(hooks=None):
    h = effective_hooks() if hooks is None else hooks
    return "_".join(f"{k.lower()}{h[k]}" for k in HOOK_KEYS if h.get(k)) or "plain"


# ====================== promotion / kill ======================
GAP_TOL = 0.5
MIN_CONFIRM_SEEDS = 2
KILL_FROM_EPOCH = 30          # never kill a slow-burning run before late training
KILL_PATIENCE = 4
KILL_MARGIN = 1.5
# Early kill is OFF for confirm by default: a killed run cannot refute a
# mechanism. Enable only for cheap probes with HARNESS_KILL_PROBES=1.
KILL_CONFIRM = os.environ.get("HARNESS_KILL_CONFIRM", "0") == "1"
KILL_PROBES = os.environ.get("HARNESS_KILL_PROBES", "0") == "1"
JOB_LIMIT_S = 7200
HOURS = float(os.environ.get("HARNESS_HOURS", "12"))

# ====================== session / round budget ======================
N_ROUNDS_BEFORE_RESET = int(os.environ.get("HARNESS_N_ROUNDS_BEFORE_RESET", "1"))
ROUND_TURNS = 150
ROUND_TOOLS = 60
ROUND_WALL_S = 3 * 3600   # must exceed a long foreground confirm
ROUND_MAX_STALE = 3
# Stop after this many consecutive rounds with no *substantive* scientific
# activity (a distinct diagnosis card, probe, confirm, promote, or belief test).
# Doc-only rounds do NOT count and are capped separately by MAX_DOC_ONLY_ROUNDS.
NO_EXP_STOP_ROUNDS = int(os.environ.get("HARNESS_NO_EXP_STOP_ROUNDS", "3"))
MAX_DOC_ONLY_ROUNDS = int(os.environ.get("HARNESS_MAX_DOC_ONLY_ROUNDS", "1"))
SESSION_MAX_TURNS = 200
# 76% of the server's context window (262144 unless CTX says otherwise)
CTX_RESET_THRESHOLD = int(os.environ.get("HARNESS_CTX_RESET")
                          or 0.76 * int(os.environ.get("CTX", "262144")))
CARD_MAX_CHARS = 2600

# Ledger kinds that represent real information gain (not doc churn).
SUBSTANTIVE_KINDS = frozenset({
    "diagnosis", "probe_started", "probe", "confirm", "confirm_summary",
    "promote", "belief_new", "belief_test", "calibration", "reset",
})
EXP_KINDS = SUBSTANTIVE_KINDS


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


def link_hyp(hyp, record_id):
    """Auto-populate hypotheses.json[].ledger so H# always points at its evidence."""
    if not hyp or not record_id or not HYP.exists():
        return
    try:
        hs = json.loads(HYP.read_text() or "[]")
    except Exception:
        return
    changed = False
    for h in hs:
        if h.get("id") == hyp:
            led = h.setdefault("ledger", [])
            if record_id not in led:
                led.append(record_id)
                changed = True
    if changed:
        HYP.write_text(json.dumps(hs, indent=1))


# ============================== hashing ==============================
def _owned_bytes(name, d):
    """Harness-owned file content: from the code dir if present, else template."""
    p = Path(d) / name
    if p.exists():
        return p.read_bytes()
    p = MASTER_SRC / name
    return p.read_bytes() if p.exists() else b""


def code_hash(d):
    """Recipe hash: EDITABLE files + harness-owned training/analysis code.

    Including train.py/analyze.py makes hook or training-loop changes invalidate
    cached controls and noise instead of silently comparing incompatible runs.
    """
    h = hashlib.sha256()
    for f in EDITABLE:
        p = Path(d) / f
        if p.exists():
            h.update(p.read_bytes())
    for f in OWNED:
        h.update(_owned_bytes(f, d))
    h.update(json.dumps(sorted(frozen_keys())).encode())
    return h.hexdigest()[:12]


def train_hash():
    """Hash of the parts that determine measurement validity (training loop,
    frozen policy, harness-owned analysis). Diagnostic-card-only edits do NOT
    change this, so cached master checkpoints stay valid."""
    h = hashlib.sha256()
    for f in ("train.py", "analyze.py"):
        h.update(_owned_bytes(f, MASTER_SRC))
    h.update(json.dumps(sorted(frozen_keys())).encode())
    h.update(json.dumps(sorted(HOOK_KEYS)).encode())
    return h.hexdigest()[:12]


def harness_hash():
    h = hashlib.sha256()
    for f in HARNESS_FILES:
        p = SRC / f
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
    """Restore harness-owned files from the immutable template (never from
    master/, which may itself have been promoted from an experiment)."""
    d = Path(d)
    d.mkdir(parents=True, exist_ok=True)
    for f in OWNED:
        src = MASTER_SRC / f
        if src.exists():
            shutil.copy(src, d / f)
        else:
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

    Both engines: GPU training never runs while llama-server is alive.
    """
    def __enter__(self):
        self.swap = bool(pids())
        if self.swap:
            capture()           # remember how to restart it before killing it
            slot("save")
            stop()
            time.sleep(5)
            if pids():
                raise RuntimeError("llama-server is still alive; not training")
        return self

    def __exit__(self, *exc):
        if getattr(self, "swap", False):
            try:
                start()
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
    """PIDs of running llama-server processes (exact executable match).

    Linux/Kaggle uses /proc/*/exe; macOS has no /proc, so fall back to `ps`.
    Avoids pgrep -f, which false-positives on scripts mentioning 'llama-server'.
    """
    out = []
    if Path("/proc").is_dir():
        for p in Path("/proc").glob("[0-9]*"):
            try:
                if os.readlink(p / "exe").endswith("llama-server"):
                    out.append(int(p.name))
            except OSError:
                pass
        return out
    try:
        lines = subprocess.check_output(
            ["ps", "-axo", "pid=,comm="], text=True).splitlines()
        return [int(pid) for pid, comm in (l.split(None, 1) for l in lines)
                if comm.strip().endswith("llama-server")]
    except Exception:
        return out


def stop():
    """SIGTERM, wait up to 30s, then SIGKILL."""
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
    """True if llama-server is up and answering /health."""
    try:
        with urllib.request.urlopen(
                f"http://127.0.0.1:{llama_port()}/health", timeout=5) as r:
            return b"ok" in r.read()
    except Exception:
        return False


def run_setup():
    """Run setup_claude_qwen.sh. SKIP_HARNESS=1 prevents it exec'ing harness.py."""
    setup_sh = SRC / "setup_claude_qwen.sh"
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
    if not LLAMA_SPEC.exists() or not spec_valid():
        run_setup()
        capture()
    stop()
    spec, cmd, url = server()
    SLOTS.mkdir(parents=True, exist_ok=True)
    STATE.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env.pop("CUDA_VISIBLE_DEVICES", None)   # never inherit the agent's CPU-only guard
    env.update(spec["env"])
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
def noise_floor(frm=None, epochs=None, hooks=None):
    """Paired probe noise floor for a branch/horizon/hook signature.

    `hooks` may be a short-key dict or a hook signature string. A hooked probe
    requires its own calibration; the plain floor is never reused for hooked runs.
    The legacy top-level floor is returned only for the exact (frm, epochs).
    """
    n = read_json(NOISE_FILE) or {}
    key = None if frm is None or epochs is None else f"f{frm}_e{epochs}"
    sig = None
    if hooks:
        sig = hooks if isinstance(hooks, str) else hook_signature(hooks)
    if key:
        cals = n.get("calibrations") or {}
        ckey = f"{key}_{sig}" if sig and sig != "plain" else key
        cal = cals.get(ckey)
        if cal and cal.get("floor") is not None:
            return cal["floor"]
        if sig and sig != "plain":
            return None
        if n.get("from") == frm and n.get("epochs") == epochs:
            return n.get("floor")
        return None
    return n.get("floor")


def full_run_sigma():
    """Per-seed standard deviation of final_val_acc on master. Conservative
    until >= 4 reference seeds have been measured via `lab calibrate`."""
    n = read_json(NOISE_FILE) or {}
    sig = n.get("full_run_sigma")
    if sig is None:
        # Legacy estimate from a single seed pair: delta/sqrt(2), floored.
        sig = max(0.35, abs(n.get("full_run_seed_delta") or 0.31) / 2 ** 0.5)
    return float(sig)


def tests_since_reset():
    """Number of distinct hypotheses tested since the last reset/promote —
    used for multiplicity adjustment of the promotion bar."""
    n = 0
    hyps = set()
    for r in ledger_tail(2000):
        k = r.get("kind")
        if k in ("reset", "promote"):
            hyps.clear()
        elif k in ("probe_started", "confirm") and r.get("hyp"):
            hyps.add(str(r["hyp"]))
    return len(hyps)


def full_run_threshold(n_tests=None, k_seeds=MIN_CONFIRM_SEEDS):
    """Variance-derived, multiplicity-adjusted promotion threshold.

    thr = max(0.35, 2.5 * sigma / sqrt(k) * (1 + 0.25 * log2(1 + n_tests)))
    A 2-seed effect must clear measurement noise *and* the number of looks.
    """
    if n_tests is None:
        n_tests = tests_since_reset()
    import math
    mult = 1 + 0.25 * math.log2(1 + max(0, n_tests))
    return round(max(0.35, 2.5 * full_run_sigma() / max(1, k_seeds) ** 0.5 * mult), 2)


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


def single_session():
    return N_ROUNDS_BEFORE_RESET == -1


def substantive_mark():
    """Fingerprint of substantive scientific progress: substantive ledger
    records + distinct Mechanism Cards. Doc edits never move this."""
    recs = []
    if LEDGER.exists():
        for line in LEDGER.read_text().splitlines():
            try:
                r = json.loads(line)
                if r.get("kind") in SUBSTANTIVE_KINDS:
                    recs.append(json.dumps(r, sort_keys=True))
            except Exception:
                pass
    cards = []
    if DIAGNOSTICS.is_dir():
        cards = sorted(p.name for p in DIAGNOSTICS.glob("*.json"))
    import hashlib as _h
    return _h.sha256(("\n".join(recs) + "\n" + "\n".join(cards)).encode()).hexdigest()


def doc_mark():
    files = [NEXT, FACTS, MEMORY, HYP, CODE_MAP]
    present = [p for p in files if p.exists()]
    return (sum(p.stat().st_size for p in present),
            max((p.stat().st_mtime for p in present), default=0))


def progress_mark():
    """Backward-compatible alias: substantive progress only."""
    return substantive_mark()


# ============================== durable done state ==============================
def session_done(master_hash=None):
    """True when the agent explicitly declared the research question closed.
    STOP is never deleted at session start; an operator clears it with
    `HARNESS_CLEAR_STOP=1` or `lab resume`."""
    if DONE.exists():
        return True
    if (ROOT / "STOP").exists():
        return True
    h = master_hash or code_hash(MASTER)
    for r in reversed(ledger_tail(500)):
        if r.get("kind") == "session_done" and r.get("code_hash") == h:
            return True
    return False


def mark_done(why="research question closed"):
    DONE.parent.mkdir(parents=True, exist_ok=True)
    DONE.write_text(json.dumps({"why": why, "code_hash": code_hash(MASTER),
                                "ts": int(time.time())}))
    (ROOT / "STOP").write_text(why + "\n")
    ledger({"kind": "session_done", "why": why, "code_hash": code_hash(MASTER)})


def clear_done():
    DONE.unlink(missing_ok=True)
    (ROOT / "STOP").unlink(missing_ok=True)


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