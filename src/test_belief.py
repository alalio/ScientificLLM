"""Stdlib-only tests for src/belief.py (the pre-registered belief registry).

Run:  python3 src/test_belief.py
No third-party deps, no GPU, no writes outside a temp dir.
"""

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import belief  # noqa: E402

FAILS = []


def check(name, cond):
    if cond:
        print(f"  ok   {name}")
    else:
        FAILS.append(name)
        print(f"  FAIL {name}")


def mk(p_t, p_f):
    return {"id": "B1", "claim": "c", "status": "open",
            "prior": {"p_pass_if_true": p_t, "p_pass_if_false": p_f},
            "metric": "m", "op": ">", "threshold": 0.0,
            "results": []}


def res(b, passed):
    b["results"].append({"seed": 0, "value": 1.0, "pass": passed})
    b["posterior"] = round(belief.posterior(b), 4)
    b["status"] = belief.compute_status(b)
    return b


def main():
    # --- posterior math -------------------------------------------------
    # p_t=0.9, p_f=0.2, one pass: odds = (0.9/0.2) * (0.9/0.2) = 20.25 -> 0.9529
    b = res(mk(0.9, 0.2), True)
    check("posterior after 1 pass (0.9/0.2 prior)", abs(b["posterior"] - 0.952941) < 1e-3)
    check("strong prior + pass -> ESTABLISHED", b["status"] == "ESTABLISHED")

    # p_t=0.9, p_f=0.2, one fail: odds = 4.5 * (0.1/0.8) = 0.5625 -> 0.36
    b = res(mk(0.9, 0.2), False)
    check("posterior after 1 fail", abs(b["posterior"] - 0.36) < 1e-3)
    check("weak evidence -> inconclusive", b["status"] == "inconclusive")

    # no results -> open, posterior defaults handled by show
    b = mk(0.9, 0.2)
    check("no results -> open", belief.compute_status(b) == "open")

    # one fail with a strong prior -> REFUTED (odds 1.98 * 0.02 = 0.0396 -> 0.038)
    b = res(mk(0.99, 0.5), False)
    check("strong prior + fail -> REFUTED", b["status"] == "REFUTED")

    # --- ops -------------------------------------------------------------
    for op, v, t, want in (("> ", 1.0, 0.5, True), (">=", 0.5, 0.5, True),
                           ("<", 0.4, 0.5, True), ("<=", 0.5, 0.5, True)):
        check(f"op {op.strip()} {v} vs {t}", belief.OPS[op.strip()](v, t) is want)

    # --- metric extraction ----------------------------------------------
    check("top-level metric", belief.extract_metric({"d_val": 0.8}, "d_val") == 0.8)
    check("nested metric", belief.extract_metric({"probe": {"d_val": 0.8}}, "d_val") == 0.8)
    try:
        belief.extract_metric({"other": 1}, "d_val")
        check("missing metric raises", False)
    except SystemExit:
        check("missing metric raises", True)

    # --- CLI end-to-end in a temp dir ------------------------------------
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        bp = td / "beliefs.json"
        # new: duplicate id refused, bad prior refused
        belief.save([], bp)
        argv = ["B1", "claim", "prior", "0.9", "0.2", "d_val", ">", "0.6"]
        orig_load, orig_save, orig_ledger = belief.load, belief.save, belief.ledger
        belief.load = lambda path=None: orig_load(bp)
        belief.save = lambda beliefs, path=None: orig_save(beliefs, bp)
        belief.ledger = lambda rec: None
        try:
            belief.cmd_new(argv)
            check("new registers", json.loads(bp.read_text())[0]["id"] == "B1")
            try:
                belief.cmd_new(argv)
                check("duplicate id refused", False)
            except SystemExit:
                check("duplicate id refused", True)
            try:
                belief.cmd_new(["B2", "c", "prior", "1.5", "0.2", "m", ">", "0.0"])
                check("bad prior refused", False)
            except SystemExit:
                check("bad prior refused", True)
            # test: unregistered id refused
            rj = td / "r.json"
            rj.write_text(json.dumps({"d_val": 0.8}))
            try:
                belief.cmd_test(["B9", "0", str(rj)])
                check("test on unregistered id refused", False)
            except SystemExit:
                check("test on unregistered id refused", True)
            # test: pass -> ESTABLISHED (0.9/0.2 prior, one pass)
            belief.cmd_test(["B1", "0", str(rj)])
            b1 = json.loads(bp.read_text())[0]
            check("CLI test -> ESTABLISHED", b1["status"] == "ESTABLISHED")
            check("CLI test stamps code_version", "code_version" in b1["results"][0])
        finally:
            belief.load, belief.save, belief.ledger = orig_load, orig_save, orig_ledger

        # 'prior' keyword is validated (mis-typed command fails loudly)
        belief.load = lambda path=None: []
        belief.save = lambda beliefs, path=None: None
        belief.ledger = lambda rec: None
        try:
            belief.cmd_new(["B2", "c", "PRIOR", "0.9", "0.2", "m", ">", "0.0"])
            check("missing 'prior' keyword refused", False)
        except SystemExit:
            check("missing 'prior' keyword refused", True)

    print(f"\n{len(FAILS)} failure(s)" if FAILS else "\nall belief tests passed")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
