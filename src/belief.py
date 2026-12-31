#!/usr/bin/env python3
"""belief.py — the pre-registered belief registry. Harness-owned; the harness
copies this file to Runtime/lab/belief.py at session start so the agent can run
`python3 belief.py ...` from the lab root.

Only belief.py sets belief status. A belief is a claim registered BEFORE the
result is seen, with:
  * two priors: P(pass | claim true) and P(pass | claim false),
  * one criterion: `metric OP threshold` evaluated on a per-seed result JSON.

Each `test` records one seed's result, updates the posterior by Bayes' rule,
and derives the status:
  open          — registered, no result yet
  inconclusive  — results in, posterior between the bounds (OR probe-only, see below)
  ESTABLISHED   — posterior >= 0.95 AND >=1 non-probe PASS (a fact: cite code+settings)
  REFUTED       — posterior <= 0.05

Evidence is weighted by source (v2): a 5-epoch branch probe contributes half its
log-odds and can never, on its own, reach ESTABLISHED — it caps at inconclusive
until a full run confirms it. This is because branch probes have inverted on full
runs on this problem (a +3 probe became a killed full run). Diagnostic measurements
(errors/curves/frontier) count as full-weight facts about what they measured.

Usage:
  python3 belief.py new ID "claim" prior P_TRUE P_FALSE METRIC OP THRESHOLD
                   [--note "one-line justification of each probability"]
  python3 belief.py test ID SEED RESULT_JSON [--source probe|full|diagnostic]
  python3 belief.py show [ID]

Standalone: stdlib only, no imports from the harness package.
"""

import hashlib
import json
import re
import sys
import time
from pathlib import Path

ESTABLISH_T = 0.95          # posterior >= this  -> ESTABLISHED
REFUTE_T = 0.05             # posterior <= this  -> REFUTED
# Evidence weighting (v2): a 5-epoch branch probe is a hint, not a fact. It
# contributes only PROBE_WEIGHT of its log-odds, and ESTABLISHED additionally
# requires at least one non-probe PASS. This kills the pathway where a cheap
# probe mints a 0.99 belief that the full run then refutes (mistral B7/B8).
PROBE_WEIGHT = 0.5
FULL_SOURCES = ("full", "diagnostic")
OPS = {
    ">":  lambda v, t: v > t,
    ">=": lambda v, t: v >= t,
    "<":  lambda v, t: v < t,
    "<=": lambda v, t: v <= t,
}
EDITABLE = ("config.py", "model.py", "engine.py", "data.py")


# ------------------------------ locations ------------------------------
def state_dir():
    """Find Runtime/agent_state whether run from src/ or from the lab-root copy
    (where it is reached through the Runtime/lab/agent_state symlink)."""
    here = Path(__file__).resolve().parent
    for cand in (here.parent, here, Path.cwd()):
        for sub in ("Runtime/agent_state", "agent_state"):
            p = cand / sub
            if p.is_dir():
                return p.resolve()
    return (here.parent / "Runtime" / "agent_state").resolve()


def beliefs_path():
    return state_dir() / "beliefs.json"


def ledger_path():
    return state_dir() / "ledger.jsonl"


def code_version():
    """(harness hash, master code hash) — what a fact was measured on."""
    sd = state_dir()
    harness = (json.loads((sd / "harness.json").read_text())
               if (sd / "harness.json").exists() else {})
    h = hashlib.sha256()
    master = sd.parent / "lab" / "master"          # Runtime/agent_state -> Runtime/lab/master
    for f in EDITABLE:
        p = master / f
        if p.exists():
            h.update(p.read_bytes())
    return harness.get("hash", "?"), h.hexdigest()[:12]


# ------------------------------ storage ------------------------------
def load(path=None):
    p = Path(path) if path else beliefs_path()
    if not p.exists():
        return []
    try:
        return json.loads(p.read_text())
    except Exception:
        raise SystemExit(f"corrupt beliefs file: {p}")


def save(beliefs, path=None):
    p = Path(path) if path else beliefs_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(beliefs, indent=1))


def ledger(rec):
    try:
        with open(ledger_path(), "a") as f:
            f.write(json.dumps(dict(rec, ts=int(time.time()))) + "\n")
    except OSError:
        pass


# ------------------------------ statistics ------------------------------
def posterior(b):
    """P(claim true | all results), by sequential Bayes with the registered priors.

    A probe result contributes only PROBE_WEIGHT of its log-odds, so cheap branch
    evidence cannot drive the posterior to certainty on its own."""
    p_t = b["prior"]["p_pass_if_true"]
    p_f = b["prior"]["p_pass_if_false"]
    odds = p_t / p_f
    for r in b.get("results", []):
        base = (p_t / p_f) if r["pass"] else ((1.0 - p_t) / (1.0 - p_f))
        w = 1.0 if r.get("source", "probe") in FULL_SOURCES else PROBE_WEIGHT
        odds *= base ** w
    return odds / (1.0 + odds)


def has_full_pass(b):
    """True if at least one PASS came from a full run or a diagnostic measurement."""
    return any(r.get("pass") and r.get("source", "probe") in FULL_SOURCES
               for r in b.get("results", []))


def compute_status(b):
    if not b.get("results"):
        return "open"
    post = posterior(b)
    if post <= REFUTE_T:
        return "REFUTED"
    # ESTABLISHED needs both: high posterior AND at least one non-probe PASS.
    # Probe-only evidence caps at inconclusive, however high the posterior.
    if post >= ESTABLISH_T and has_full_pass(b):
        return "ESTABLISHED"
    return "inconclusive"


def extract_metric(data, metric):
    """Pull `metric` out of a result JSON: top level, or one nesting level deep."""
    if isinstance(data, dict):
        v = data.get(metric)
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return float(v)
        for k, val in data.items():
            if isinstance(val, dict):
                v = val.get(metric)
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    return float(v)
    keys = sorted(data.keys()) if isinstance(data, dict) else ["<not a JSON object>"]
    raise SystemExit(f"metric '{metric}' not found in result JSON (has: {', '.join(map(str, keys))})")


# ------------------------------ subcommands ------------------------------
def cmd_new(argv):
    if len(argv) < 8:
        sys.exit('usage: belief.py new ID "claim" prior P_TRUE P_FALSE METRIC OP THRESHOLD '
                 '[--note "..."]')
    bid, claim, kw, p_t_s, p_f_s, metric, op, thr_s = argv[:8]
    if kw != "prior":
        sys.exit(f"expected the literal keyword 'prior' after the claim (got {kw!r})")
    note = ""
    if "--note" in argv:
        i = argv.index("--note")
        if i + 1 < len(argv):
            note = argv[i + 1]
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", bid):
        sys.exit(f"bad id {bid!r} (use letters/digits/_-., e.g. B1)")
    if not claim.strip():
        sys.exit("empty claim")
    try:
        p_t, p_f, thr = float(p_t_s), float(p_f_s), float(thr_s)
    except ValueError:
        sys.exit("priors and threshold must be numbers")
    if not (0.0 < p_t <= 1.0 and 0.0 < p_f <= 1.0):
        sys.exit("priors must be in (0, 1]")
    if op not in OPS:
        sys.exit(f"op must be one of {sorted(OPS)}")
    beliefs = load()
    if any(b.get("id") == bid for b in beliefs):
        sys.exit(f"{bid} already exists")
    b = {
        "id": bid, "claim": claim.strip(), "status": "open",
        "prior": {"p_pass_if_true": p_t, "p_pass_if_false": p_f},
        "metric": metric, "op": op, "threshold": thr,
        "note": note.strip(), "created": int(time.time()), "results": [],
    }
    beliefs.append(b)
    save(beliefs)
    ledger({"kind": "belief_new", "id": bid, "claim": b["claim"],
            "prior": b["prior"], "criterion": f"{metric} {op} {thr}", "note": note})
    print(f"{bid} registered: {b['claim']}")
    print(f"  criterion: {metric} {op} {thr}   priors: P(pass|true)={p_t}, P(pass|false)={p_f}")
    if p_t <= p_f:
        print("  WARNING: p_pass_if_true <= p_pass_if_false — this test cannot "
              "discriminate the claim in the expected direction.")
    if note:
        print(f"  justification: {note}")
    print("  Register BEFORE looking at the result. Then, per seed: "
          f"python3 belief.py test {bid} SEED result.json")


def infer_source(data):
    """A full run reports epochs_done == EPOCHS; a branch probe stops earlier.
    Diagnostic JSONs (errors/curves/frontier) have no epochs_done → 'diagnostic'."""
    if not isinstance(data, dict):
        return "probe"
    ed = data.get("epochs_done")
    if ed is None:
        return "diagnostic"
    return "full" if ed >= 40 else "probe"


def cmd_test(argv):
    source = None
    if "--source" in argv:
        i = argv.index("--source")
        if i + 1 >= len(argv):
            sys.exit("--source needs a value: probe | full | diagnostic")
        source = argv[i + 1]
        if source not in ("probe",) + FULL_SOURCES:
            sys.exit("--source must be one of: probe, full, diagnostic")
        argv = argv[:i] + argv[i + 2:]
    if len(argv) != 3:
        sys.exit("usage: belief.py test ID SEED RESULT_JSON [--source probe|full|diagnostic]")
    bid, seed_s, result_s = argv
    try:
        seed = int(seed_s)
    except ValueError:
        sys.exit(f"seed must be an integer, got {seed_s!r}")
    rpath = Path(result_s)
    if not rpath.exists():
        sys.exit(f"result file not found: {rpath}")
    try:
        data = json.loads(rpath.read_text())
    except Exception as exc:
        sys.exit(f"result file is not valid JSON: {exc}")
    beliefs = load()
    b = next((x for x in beliefs if x.get("id") == bid), None)
    if b is None:
        sys.exit(f"{bid} not registered (run: belief.py new {bid} ...) — "
                 "REGISTER before you look at the result")
    value = extract_metric(data, b["metric"])
    passed = OPS[b["op"]](value, b["threshold"])
    if source is None:
        source = infer_source(data)
    hv, mc = code_version()
    rec = {"seed": seed, "value": value, "pass": passed, "source": source,
           "ts": int(time.time()), "code_version": f"harness {hv} / master {mc}",
           "result_file": str(rpath)}
    old_status = b.get("status", "open")
    b.setdefault("results", []).append(rec)
    b["posterior"] = round(posterior(b), 4)
    b["status"] = compute_status(b)
    save(beliefs)
    ledger({"kind": "belief_test", "id": bid, "seed": seed, "value": value,
            "pass": passed, "source": source, "posterior": b["posterior"],
            "status": b["status"], "code_version": rec["code_version"]})
    wnote = " (probe = half weight)" if source not in FULL_SOURCES else ""
    print(f"{bid} seed {seed}: {b['metric']}={value:g} {b['op']} {b['threshold']:g} "
          f"-> {'PASS' if passed else 'fail'}   [{source}{wnote}]   posterior "
          f"{b['posterior']:.3f} ({len(b['results'])} result(s))")
    print(f"  status: {old_status} -> {b['status']}   measured on: {rec['code_version']}")
    if b["status"] == "ESTABLISHED":
        print("  ESTABLISHED: this is now a fact. In facts.md, state the claim with "
              "the code version and the settings it was measured on.")
    elif b["status"] == "REFUTED":
        print("  REFUTED: drop this explanation; do not cite it as a fact.")
    elif b["status"] == "inconclusive":
        if b["posterior"] >= ESTABLISH_T and not has_full_pass(b):
            print("  inconclusive (probe-only): the posterior is high but every PASS is a "
                  "branch probe. Run a FULL confirm and `belief.py test ... --source full` "
                  "before calling this a fact — branch probes have inverted on full runs here.")
        else:
            print("  inconclusive: the priors do not separate yet — register a sharper "
                  "criterion or a new belief; do not call this a fact.")


def cmd_show(argv):
    beliefs = load()
    only = argv[0] if argv else None
    if only:
        beliefs = [b for b in beliefs if b.get("id") == only]
        if not beliefs:
            sys.exit(f"{only} not found")
    if not beliefs:
        print("no beliefs registered yet "
              "(belief.py new ID \"claim\" prior P_TRUE P_FALSE METRIC OP THRESHOLD)")
        return
    for b in beliefs:
        res = b.get("results", [])
        last = f"; last: seed {res[-1]['seed']} {b['metric']}={res[-1]['value']:g} " \
               f"{'PASS' if res[-1]['pass'] else 'fail'}" if res else ""
        post = f" posterior {b['posterior']:.3f}" if res and b.get("posterior") is not None else ""
        print(f"{b['id']:8} {b.get('status', 'open'):12}{post}{last}")
        print(f"         claim: {b['claim']}")
        print(f"         criterion: {b['metric']} {b['op']} {b['threshold']:g}   "
              f"priors: P(pass|true)={b['prior']['p_pass_if_true']}, "
              f"P(pass|false)={b['prior']['p_pass_if_false']}")
        if b.get("note"):
            print(f"         justification: {b['note']}")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] in ("-h", "--help", "help"):
        print(__doc__)
        return
    cmd, rest = argv[0], argv[1:]
    {"new": cmd_new, "test": cmd_test, "show": cmd_show}.get(
        cmd, lambda _: sys.exit(f"unknown subcommand: {cmd} (new | test | show)"))(rest)


if __name__ == "__main__":
    main()
