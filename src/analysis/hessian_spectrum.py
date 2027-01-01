#!/usr/bin/env python3
"""hessian_spectrum.py — top Hessian eigenvalue (sharpness) of a checkpoint.

Power iteration with Hessian-vector products (double backward) on a training
batch. The top eigenvalue is a flatness/sharpness proxy: flatter minima
(smaller lambda_max) are the generalisation story the gap rule is groping at, so
this is the loss-landscape signal the dashboard needs. Optionally a Hutchinson
trace estimate (curvature scale). Standalone; reuses errors.py loaders.

Can be slow on CPU (double backward); use a modest --batch / --iters. `lab hessian`.
"""
import argparse, json, sys
from pathlib import Path

import torch
import torch.nn.functional as F

from errors import load_data, build_model, load_ckpt


def _dot(xs, ys):
    return sum((x * y).sum() for x, y in zip(xs, ys))


def top_eigenvalue(grads, params, iters):
    v = [torch.randn_like(p) for p in params]
    nrm = _dot(v, v).sqrt()
    v = [vi / nrm for vi in v]
    eig = torch.tensor(0.0)
    for _ in range(iters):
        Hv = torch.autograd.grad(grads, params, grad_outputs=v, retain_graph=True)
        eig = _dot(Hv, v)                       # Rayleigh quotient (v is unit)
        nrm = _dot(Hv, Hv).sqrt() + 1e-12
        v = [h / nrm for h in Hv]
    return float(eig)


def hutchinson_trace(grads, params, samples):
    est = 0.0
    for _ in range(samples):
        v = [torch.randint_like(p, 0, 2) * 2.0 - 1.0 for p in params]   # Rademacher
        Hv = torch.autograd.grad(grads, params, grad_outputs=v, retain_graph=True)
        est += float(_dot(Hv, v))
    return est / max(1, samples)


def main():
    ap = argparse.ArgumentParser(prog="hessian_spectrum")
    ap.add_argument("--run", required=True)
    ap.add_argument("--code", required=True)
    ap.add_argument("--batch", type=int, default=64, help="small: double-backward is memory-heavy on CPU")
    ap.add_argument("--iters", type=int, default=12, help="power-iteration steps")
    ap.add_argument("--trace", type=int, default=0, help="Hutchinson samples (0 = skip)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    run, code = Path(a.run), Path(a.code)
    if not (run / "state.pt").exists():
        sys.exit(f"{run}/state.pt missing")
    torch.set_num_threads(2)
    sys.path.insert(0, str(code))
    d, _ = load_data(code, 10000)
    model = build_model(code)
    load_ckpt(run / "state.pt", model)
    model.train(False)
    params = [p for p in model.parameters() if p.requires_grad]

    xb, yb = d["train_x"][:a.batch], d["train_y"][:a.batch]
    loss = F.cross_entropy(model(xb).float(), yb)
    grads = torch.autograd.grad(loss, params, create_graph=True)
    # Power iteration converges to the eigenvalue of largest MAGNITUDE (which can be
    # negative). Its magnitude is the spectral radius = the sharpness/curvature scale
    # (well-defined, >=0); report that, plus the signed dominant eigenvalue for
    # transparency. (Reporting the raw signed value alone gave a misleading negative
    # "lambda_max".)
    dominant = top_eigenvalue(grads, params, a.iters)
    tr = hutchinson_trace(grads, params, a.trace) if a.trace else None

    out = {"curvature_spectral_radius": round(abs(dominant), 4),
           "dominant_eigenvalue": round(dominant, 4),
           "loss": round(float(loss), 4), "batch": a.batch, "iters": a.iters}
    if tr is not None:
        out["hessian_trace_est"] = round(tr, 2)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(f"hessian: curvature (|dominant eig|) {out['curvature_spectral_radius']} "
          f"(sharpness; lower = flatter; dominant eig {out['dominant_eigenvalue']}) "
          f"at loss {out['loss']} over batch {a.batch}"
          + (f" | trace~{out['hessian_trace_est']}" if tr is not None else ""))


if __name__ == "__main__":
    main()
