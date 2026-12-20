"""Low-level helpers: constants, paths, file I/O, hashing, sealing,
process/GPU management, llama-server control, config parsing."""

import hashlib, json, os, re, shutil, signal, subprocess, sys, time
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
NOISE_FILE = STATE / "noise.json"
LEDGER = STATE / "ledger.jsonl"
HYP = STATE / "hypotheses.json"
FACTS = ROOT / "facts.md"
NEXT = ROOT / "NEXT.md"
CODE_MAP = ROOT / "CODE_MAP.md"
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
ROUND_TURNS = 150
ROUND_TOOLS = 60
ROUND_WALL_S = 3600
ROUND_MAX_STALE = 3
SESSION_MAX_TURNS = 200
# FIX 4 — only reset a productive conversation near the window (76% of 256k).
CTX_RESET_THRESHOLD = 200_000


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
    """Stop llama-server to free GPU memory for training, wait until memory
    is actually released, then restart llama-server on exit."""
    def __enter__(self):
        stop()
        # Killing the process is not enough — the driver holds the memory
        # for a few seconds. Wait until nvidia-smi reports it free.
        for _ in range(90):
            r = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.used",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True)
            used = [int(x) for x in r.stdout.split() if x.strip().isdigit()]
            if used and all(u < 500 for u in used):
                return self
            time.sleep(2)
        print("  WARNING: GPU memory not freed within 180s", flush=True)
        return self

    def __exit__(self, *exc):
        try:
            start()
        except Exception as exc:
            print(f"  llama restart failed: {exc}", flush=True)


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
    try:
        out = subprocess.check_output(["pgrep", "-f", "llama-server"], text=True)
        return [int(x) for x in out.split()]
    except (subprocess.CalledProcessError, FileNotFoundError):
        return []


def start():
    """Start llama-server if not running. The setup script leaves it running;
    this is a fallback for when it died between rounds."""
    if pids():
        return
    print("  (llama-server not running; setup_claude_qwen.sh can restart it)", flush=True)


def stop():
    for pid in pids():
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass


def run_setup():
    if not LAUNCHER.exists():
        print(f"  WARNING: launcher {LAUNCHER} missing; run setup_claude_qwen.sh first",
              flush=True)


def capture():
    pass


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