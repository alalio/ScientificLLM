#!/usr/bin/env python3
"""Mechanism Card builder — the scientific instrument of the diagnosis-first harness.

Reads the full CPU report emitted by lol-baseline/analyze.py (stdlib JSON in,
stdlib JSON out), extracts theory-relevant quantities, and derives ranked
mechanisms with *discriminating predictions* rather than a list of knobs to sweep.

A Mechanism Card is short (< CARD_MAX_CHARS), content-addressed (its `id` is
`D` + 6 hex chars of the card body), and is the required evidence anchor for
`lab hyp new --diagnosis D...` / `lab confirm`.

Usage:
  python3 diagnose.py REPORT.json            # print the card
  python3 diagnose.py REPORT.json --json     # print the full card dict
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

from utils import CARD_MAX_CHARS


def _num(x, default=None, nd=3):
    try:
        v = float(x)
        if v != v:  # NaN
            return default
        return round(v, nd)
    except (TypeError, ValueError):
        return default


def _get(d, *path, default=None):
    cur = d
    for k in path:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def _fmt(x, nd=3, suffix=""):
    v = _num(x, None, nd)
    return "n/a" if v is None else f"{v:.{nd}f}{suffix}"


def extract_metrics(rep):
    """Flat, comparable quantities used by hypotheses and belief criteria."""
    dyn = _get(rep, "dynamics", default={}) or {}
    val = _get(rep, "val", default={}) or {}
    cg = _get(rep, "class_gap", default={}) or {}
    head = _get(rep, "head", default={}) or {}
    grad = _get(rep, "gradient", default={}) or {}
    sharp = _get(rep, "sharpness", default={}) or {}
    weights = _get(rep, "weights", default={}) or {}

    # worst spectral collapse across all measured weight groups
    collapse = None
    for g, w in weights.items():
        if not isinstance(w, dict):
            continue
        lo = w.get("stable_rank_frac_min")
        if isinstance(lo, (list, tuple)) and len(lo) == 2:
            v = _num(lo[1])
            if v is not None and (collapse is None or v < collapse[2]):
                collapse = (g, lo[0], v)
    return {
        "val_acc": _num(val.get("acc"), None, 3),
        "final_val_acc": _num(_get(rep, "meta", "final_val_acc"), _num(val.get("acc"))),
        "ece": _num(val.get("ece")),
        "mean_conf": _num(val.get("mean_conf")),
        "opt_temperature": _num(val.get("opt_temperature")),
        "ece_at_opt_temp": _num(val.get("ece_at_opt_temp")),
        "val_slope_last5": _num(dyn.get("slope_last5_pts_per_epoch")),
        "gap_last3_pts": _num(dyn.get("gap_last3_pts")),
        "gap_slope_last10": _num(dyn.get("gap_slope_last10_pts_per_epoch")),
        "still_climbing": bool(dyn.get("still_climbing", False)),
        "best_epoch": dyn.get("best_epoch"),
        "gap_pts_std": _num(cg.get("gap_pts_std")),
        "corr_gap_vs_val_acc": _num(cg.get("corr_gap_vs_val_acc")),
        "corr_row_norm_vs_class_acc": _num(head.get("corr_row_norm_vs_class_acc")),
        "head_row_norm_cv": _num(head.get("row_norm_cv")),
        "min_stable_rank_frac": None if collapse is None else collapse[2],
        "collapse_group": None if collapse is None else collapse[0],
        "collapse_matrix": None if collapse is None else collapse[1],
        "grad_snr_mean": _num(grad.get("grad_snr_mean")),
        "grad_noise_ratio_mean": _num(grad.get("grad_noise_ratio_mean")),
        "lambda_max": _num(sharp.get("lambda_max")),
        "hessian_trace_est": _num(sharp.get("hessian_trace_est")),
        "effective_sharpness": _num(sharp.get("effective_sharpness")),
    }


def derive_mechanisms(m, rep):
    """Ranked, theory-grounded explanations with discriminating predictions.

    Each entry names a *measurement* that separates it from its competitor and
    a legal harness lever (hook or a single --set knob), not a knob sweep.
    """
    out = []
    slope, gslope = m["val_slope_last5"], m["gap_slope_last10"]
    opt_t, ece = m["opt_temperature"], m["ece"]
    srank = m["min_stable_rank_frac"]
    hcorr, gstd = m["corr_row_norm_vs_class_acc"], m["gap_pts_std"]
    snr, sharp = m["grad_snr_mean"], m["effective_sharpness"]

    if slope is not None and gslope is not None and slope > 0.08 and gslope > 0.04:
        out.append({
            "id": "M1", "mechanism": "schedule-limited fit with simultaneous variance growth",
            "evidence": f"val still rising {slope:+.3f} pts/ep while gap grows {gslope:+.3f} pts/ep",
            "alternative": "capacity-limited (more parameters, not more optimisation)",
            "discriminating_test": "branch ep30 for 10 ep with EMA/SWA (HARNESS_EMA_DECAY) vs plain",
            "prediction": "EMA lowers final val_loss and gap without extra capacity; capacity change moves train_clean_acc",
            "lever": "HARNESS_EMA_DECAY=0.995 or HARNESS_SWA_START=30",
        })
    elif slope is not None and slope <= 0.08:
        out.append({
            "id": "M1", "mechanism": "optimisation plateau (loss/gradient limited, not schedule)",
            "evidence": f"val slope last 5 ep = {slope:+.3f} pts/ep",
            "alternative": "generalisation-limited (train-clean accuracy still rising)",
            "discriminating_test": "compare clean-train slope vs val slope and top Hessian eigenvalue",
            "prediction": "if train slope > 0 and val slope ~ 0, regularisation/flatness beats LR tuning",
            "lever": "HARNESS_EMA_DECAY / HARNESS_SWA_START",
        })

    if (ece is not None and ece > 0.08) or (opt_t is not None and (opt_t < 0.85 or opt_t > 1.2)):
        out.append({
            "id": "M2", "mechanism": "logit-scale / calibration mismatch (label smoothing vs confidence)",
            "evidence": f"ece={ece:.3f}, mean_conf={_fmt(m['mean_conf'], 3)}, optimal T={opt_t}",
            "alternative": "true per-class accuracy ceiling (calibration is only a symptom)",
            "discriminating_test": "HARNESS_LOGIT_ADJUST=auto (T + class bias fit on val); check ECE and acc together",
            "prediction": "ECE drops >0.04 while acc is flat => calibration issue, not representation",
            "lever": "HARNESS_LOGIT_ADJUST=auto",
        })

    if srank is not None and srank < 0.15:
        out.append({
            "id": "M3", "mechanism": f"spectral rank collapse in {m['collapse_group']} ({m['collapse_matrix']})",
            "evidence": f"min stable_rank_frac={srank:.3f}; effective rank << matrix rank",
            "alternative": "useful low-rank specialisation (collapse is not harmful)",
            "discriminating_test": "EMA/SWA or a single rank-preserving regularisation change; track rank + val",
            "prediction": "if rank rises with val, collapse was limiting; if rank stays low and val flat, it is benign",
            "lever": "HARNESS_EMA_DECAY / single --set regulariser",
        })

    if (hcorr is not None and hcorr > 0.40) or (gstd is not None and gstd > 8):
        out.append({
            "id": "M4", "mechanism": "class-imbalanced head norms drive per-class memorisation",
            "evidence": f"corr(head row norm, class acc)={_fmt(hcorr, 3)}, per-class gap std={_fmt(gstd, 2)} pts",
            "alternative": "semantically hard classes (confusable labels, not head geometry)",
            "discriminating_test": "logit adjustment / head-norm regularisation; inspect worst-class acc vs confusion pairs",
            "prediction": "worst-class accuracy rises without widening mean gap if head geometry is the cause",
            "lever": "HARNESS_LOGIT_ADJUST=auto (class bias) or single --set head norm control",
        })

    if (snr is not None and snr < 3.0) or (sharp is not None and sharp > 0.5):
        out.append({
            "id": "M5", "mechanism": "noisy gradient / sharp basin (SGD noise limits convergence)",
            "evidence": f"grad SNR={_fmt(snr, 2)}, lambda_max*lr={_fmt(sharp, 3)}",
            "alternative": "flat basin but insufficient steps (budget-limited)",
            "discriminating_test": "weight averaging (EMA/SWA) vs extra epochs; averaging helps only the noisy/sharp case",
            "prediction": "EMA/SWA improves val at equal step count if noise/sharpness is the limit",
            "lever": "HARNESS_EMA_DECAY / HARNESS_SWA_START / HARNESS_UNFREEZE=EPOCHS (operator)",
        })

    if not out:
        out.append({
            "id": "M0", "mechanism": "no dominant pathology detected by the current instrument",
            "evidence": "all measured quantities within benign range",
            "alternative": "measurement blind spot (a quantity not yet instrumented)",
            "discriminating_test": "extend the instrument or write STOP with explicit open questions — do NOT sweep knobs",
            "prediction": "n/a", "lever": "none",
        })
    return out[:4]


def build_card(rep, run=""):
    """Return (card_id, card_dict). card_dict['text'] is the compact card."""
    m = extract_metrics(rep)
    ranked = derive_mechanisms(m, rep)
    val = _get(rep, "val", default={}) or {}
    cg = _get(rep, "class_gap", default={}) or {}
    dyn = _get(rep, "dynamics", default={}) or {}
    sharp = _get(rep, "sharpness", default={}) or {}
    grad = _get(rep, "gradient", default={}) or {}
    traj = _get(rep, "spectral_trajectory", default=[]) or []
    worst = ", ".join(f"{c}:{_fmt(a, 2)}" for c, a in (val.get("worst_classes") or [])[:5])
    conf = "; ".join(f"{c['true']}->{c['pred']}:{c['count']}"
                     for c in (val.get("top_confusions") or [])[:4])
    traj_str = ", ".join(f"{t.get('ckpt')}:{_fmt(t.get('stable_rank_frac_min'), 3)}"
                         for t in traj[:4]) or "n/a"

    lines = [
        f"# Mechanism Card {{{{ID}}}}  run={run}",
        f"CONVERGENCE: val {_fmt(m['final_val_acc'], 2, '%')} best@ep{m['best_epoch']} "
        f"slope5={_fmt(m['val_slope_last5'], 3)}/ep climbing={m['still_climbing']} | "
        f"gap3={_fmt(m['gap_last3_pts'], 2)} gap_slope10={_fmt(m['gap_slope_last10'], 3)}/ep",
        f"CALIBRATION: ece={_fmt(m['ece'])} mean_conf={_fmt(m['mean_conf'])} "
        f"opt_T={_fmt(m['opt_temperature'], 2)} ece@T={_fmt(m['ece_at_opt_temp'])} | "
        f"head_corr={_fmt(m['corr_row_norm_vs_class_acc'], 2)} head_cv={_fmt(m['head_row_norm_cv'], 2)}",
        f"SPECTRUM: min_stable_rank={_fmt(m['min_stable_rank_frac'], 3)} "
        f"in {m['collapse_group']}/{m['collapse_matrix']} | traj {traj_str}",
        f"GRAD/SHARP: grad_snr={_fmt(m['grad_snr_mean'], 2)} "
        f"noise_ratio={_fmt(m['grad_noise_ratio_mean'], 2)} "
        f"lambda_max={_fmt(m['lambda_max'], 3)} lambda_max*lr={_fmt(m['effective_sharpness'], 3)}",
        f"PER-CLASS: worst={worst or 'n/a'} | gap_std={_fmt(m['gap_pts_std'], 2)} "
        f"corr(gap,val)={_fmt(m['corr_gap_vs_val_acc'], 2)} | confusions: {conf or 'n/a'}",
        "MECHANISMS (ranked; each needs a competing explanation + discriminating test):",
    ]
    for r in ranked:
        lines.append(f"  {r['id']} {r['mechanism']} [{r['evidence']}]")
        lines.append(f"     vs: {r['alternative']} | test: {r['discriminating_test']}")
        lines.append(f"     predict: {r['prediction']} | lever: {r['lever']}")
    body = "\n".join(lines)
    cid = "D" + hashlib.sha256(body.encode()).hexdigest()[:6]
    text = body.replace("{{ID}}", cid)
    if len(text) > CARD_MAX_CHARS:
        text = text[:CARD_MAX_CHARS] + "\n...[card truncated]\n"
    return cid, {"id": cid, "run": run, "metrics": m, "ranked": ranked,
                 "text": text, "card_hash": hashlib.sha256(text.encode()).hexdigest()[:12]}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("report", help="full JSON report from analyze.py")
    ap.add_argument("--run", default="")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    rep = json.loads(Path(a.report).read_text())
    cid, card = build_card(rep, a.run)
    print(json.dumps(card, indent=1) if a.json else card["text"])


if __name__ == "__main__":
    main()
