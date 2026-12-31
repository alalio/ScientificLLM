#!/usr/bin/env python3
"""knowledge.py — the canonical knowledge state K (the harness's "weights").

The project learns by updating the CONTEXT, not the weights: K is the learned
model, each round is a learning step that refines it, and the next decision is
DERIVED from it. K integrates on top of the evidence stores (beliefs.json =
Bayesian posteriors, findings.json = measured observations) by referencing their
ids, and adds the structural layer a scientist reasons over:

  model_biases       what the architecture / loss / aug ASSUME
  problem_structure  what CIFAR-100 actually demands (superclasses, fine-grained...)
  mechanisms         the MISMATCH claims — each tied to a belief id; its status is
                     DERIVED from that belief (ESTABLISHED belief = confirmed mechanism)
  ruled_out          MONOTONE — claims killed by evidence; never shrinks
  open_questions     the ignorance frontier; rank_next() orders them (the policy)
  loss_history       unexplained-error-fraction per round — the learning curve

theory.md / facts.md / the digest are RENDERED VIEWS of K (render_theory), never
the source of truth, so a context reset cannot lossily recompress the weights.

The pure functions (loss, rank_next, mechanism_status, rule_out, render_theory,
the add_* validators) take plain dict/list args and touch no disk — they are the
update rule and the policy, unit-testable in isolation. load()/save()/cmd() are
the thin IO layer. Standalone stdlib, like belief.py.
"""
import json
import sys
import time


# ------------------------------ schema ------------------------------
def empty():
    return {"model_biases": [], "problem_structure": [], "mechanisms": [],
            "ruled_out": [], "open_questions": [], "loss_history": [], "updated": 0}


def _next_id(items, prefix):
    n = 1
    have = {it.get("id") for it in items}
    while f"{prefix}{n}" in have:
        n += 1
    return f"{prefix}{n}"


# ------------------------------ update rule (pure) ------------------------------
def add_structural(k, kind, text, finding_ids, known_findings):
    """kind in {'model_biases','problem_structure'}. Findings must exist."""
    missing = [f for f in finding_ids if f not in known_findings]
    if missing:
        raise ValueError(f"unknown finding(s) {missing}; register with `lab finding new` first")
    if not text.strip():
        raise ValueError("empty claim")
    prefix = "MB" if kind == "model_biases" else "PS"
    item = {"id": _next_id(k[kind], prefix), "text": text.strip(),
            "finding_ids": finding_ids, "created": int(time.time())}
    k[kind].append(item)
    return item


def add_mechanism(k, claim, belief_id, finding_ids, explains, known_beliefs, known_findings):
    """A mismatch claim tied to a belief (its status is derived from that belief)."""
    if belief_id not in known_beliefs:
        raise ValueError(f"belief {belief_id} not registered (python3 belief.py new ...)")
    missing = [f for f in finding_ids if f not in known_findings]
    if missing:
        raise ValueError(f"unknown finding(s) {missing}")
    if not 0.0 <= float(explains) <= 1.0:
        raise ValueError("explains_error_frac must be in [0, 1]")
    item = {"id": _next_id(k["mechanisms"], "M"), "claim": claim.strip(),
            "belief_id": belief_id, "finding_ids": finding_ids,
            "explains_error_frac": float(explains), "created": int(time.time())}
    k["mechanisms"].append(item)
    return item


def rule_out(k, claim, killed_by):
    """MONOTONE append — a ruled-out direction is recorded forever; there is no
    removal op, so a dead idea cannot come back."""
    claim = claim.strip()
    if not claim:
        raise ValueError("empty claim")
    if any(r["claim"].strip().lower() == claim.lower() for r in k["ruled_out"]):
        return None
    item = {"claim": claim, "killed_by": killed_by, "created": int(time.time())}
    k["ruled_out"].append(item)
    return item


def ask(k, question, metric, info_value):
    if not question.strip():
        raise ValueError("empty question")
    item = {"id": _next_id(k["open_questions"], "Q"), "question": question.strip(),
            "metric": metric, "info_value": float(info_value), "created": int(time.time())}
    k["open_questions"].append(item)
    return item


def resolve(k, qid):
    before = len(k["open_questions"])
    k["open_questions"] = [q for q in k["open_questions"] if q.get("id") != qid]
    if len(k["open_questions"]) == before:
        raise ValueError(f"{qid} not an open question")


# ------------------------------ derived quantities (pure) ------------------------------
def established_belief_ids(beliefs):
    return {b.get("id") for b in beliefs if b.get("status") == "ESTABLISHED"}


def mechanism_status(k, beliefs):
    """Each mechanism's status is DERIVED from its belief's status."""
    st = {b.get("id"): b.get("status", "open") for b in beliefs}
    return [(m, st.get(m.get("belief_id"), "open (belief missing)")) for m in k["mechanisms"]]


def loss(k, beliefs):
    """The knowledge loss: fraction of error structure NOT yet explained by an
    ESTABLISHED mechanism. Falls as confirmed mechanisms accumulate -> the learning
    curve. churn (structural edits since the last logged round) → 0 at convergence."""
    est = established_belief_ids(beliefs)
    explained = sum(float(m.get("explains_error_frac", 0))
                    for m in k["mechanisms"] if m.get("belief_id") in est)
    unexplained = max(0.0, 1.0 - min(1.0, explained))
    total_items = (len(k["mechanisms"]) + len(k["model_biases"])
                   + len(k["problem_structure"]) + len(k["ruled_out"]))
    prev = k["loss_history"][-1]["_items"] if k["loss_history"] else 0
    return {"unexplained": round(unexplained, 3),
            "n_established": sum(1 for m in k["mechanisms"] if m.get("belief_id") in est),
            "n_mechanisms": len(k["mechanisms"]), "n_open": len(k["open_questions"]),
            "churn": abs(total_items - prev), "_items": total_items}


def rank_next(k):
    """policy(K): the open questions NOT already ruled out, ordered by info value
    (× the unexplained share is applied by the caller if desired). Deterministic."""
    ruled = {r["claim"].strip().lower() for r in k["ruled_out"]}
    cands = [q for q in k["open_questions"]
             if q.get("question", "").strip().lower() not in ruled]
    return sorted(cands, key=lambda q: -float(q.get("info_value", 0) or 0))


def render_theory(k, beliefs):
    """Deterministic view of K as theory.md — never drifts from the state."""
    out = ["# theory.md — rendered from knowledge.json (do NOT hand-edit; use `lab know`)\n"]
    def sec(title, items, fmt):
        out.append(f"## {title}")
        out.extend("- " + fmt(it) for it in items) if items else out.append("(none yet)")
        out.append("")
    sec("Model inductive biases", k["model_biases"],
        lambda it: f"[{it['id']}] {it['text']}  (findings {it.get('finding_ids')})")
    sec("Problem structure", k["problem_structure"],
        lambda it: f"[{it['id']}] {it['text']}  (findings {it.get('finding_ids')})")
    out.append("## Mechanisms (the mismatch; status derived from its belief)")
    ms = mechanism_status(k, beliefs)
    out.extend(f"- [{m['id']}] {m['claim']}  (belief {m['belief_id']}={st}, "
               f"explains {m.get('explains_error_frac')})" for m, st in ms) \
        if ms else out.append("(none yet)")
    out.append("")
    sec("Ruled out (monotone)", k["ruled_out"],
        lambda it: f"{it['claim']}  (killed by {it.get('killed_by')})")
    out.append("## Open questions (the ignorance frontier — `lab next` ranks these)")
    out.extend(f"- [{q['id']}] {q['question']}  (metric {q.get('metric')}, "
               f"info {q.get('info_value')})" for q in rank_next(k)) \
        if k["open_questions"] else out.append("(none yet — measure, register findings)")
    out.append("")
    if k["loss_history"]:
        last = k["loss_history"][-1]
        out.append(f"## Loss (learning curve): unexplained={last.get('unexplained')} "
                   f"established={last.get('n_established')} open={last.get('n_open')}")
    return "\n".join(out) + "\n"


# ------------------------------ IO layer ------------------------------
def _paths():
    from utils import KNOWLEDGE, BELIEFS, FINDINGS, read_json
    return KNOWLEDGE, BELIEFS, FINDINGS, read_json


def load():
    KNOWLEDGE, _, _, read_json = _paths()
    k = read_json(KNOWLEDGE)
    if not k:
        return empty()
    for key, default in empty().items():
        k.setdefault(key, default)
    return k


def save(k):
    from utils import KNOWLEDGE, ROOT, THEORY
    k["updated"] = int(time.time())
    KNOWLEDGE.parent.mkdir(parents=True, exist_ok=True)
    KNOWLEDGE.write_text(json.dumps(k, indent=1))
    # keep the rendered view in lockstep
    _, BELIEFS, _, read_json = _paths()
    try:
        THEORY.write_text(render_theory(k, read_json(BELIEFS) or []))
    except OSError:
        pass


def log_loss(k, rnd):
    """Append this round's loss to the learning curve and persist."""
    _, BELIEFS, _, read_json = _paths()
    entry = loss(k, read_json(BELIEFS) or [])
    entry["round"] = rnd
    k["loss_history"].append(entry)
    save(k)
    return entry
