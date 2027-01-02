"""Error structure + data-ceiling analysis (Framework 3 — `lab errors`).

Question: WHERE does the remaining error live, and is 90% even measurable here?

Runs CPU-only against the existing checkpoints of a run (default: master) —
no training, no GPU, ~5-10 min for 5000 val images x 3 checkpoints.

What it measures (all from the existing ckpt_ep20 / ckpt_ep30 / state.pt):
  * top-k accuracy (k = 1, 3, 5, 10) — the single most decisive number for the
    "is 90% reachable" question. top-10 ~ 95% => the information is in the
    features and the head/optimisation is the bottleneck; top-10 ~ top-1 =>
    the features themselves cannot separate the classes.
  * superclass confusion (CIFAR-100 superclasses, name-keyed mapping; coverage
    is reported — semantically unambiguous superclasses only). Errors WITHIN a
    superclass = fine-grained confusion (representation is coarse); errors
    ACROSS superclasses = semantic confusion.
  * prototype / NCM analysis on penultimate features: nearest-class-mean
    accuracy vs the trained head, and the mean per-class Fisher ratio.
    NCM >> head => the decision boundary/head is the bottleneck.
    NCM ~= head => the features cannot separate the classes.
  * linear CKA ep20 <-> final: is the representation still changing late?
  * val-set noise audit: rank val images by mean loss across the checkpoints;
    the top-loss tail that is consistently wrong is a candidate mislabel /
    ambiguity tail -> an estimate of the val split's own ceiling.

Output: one JSON (--out, default agent_state/analysis/errors.json) whose
numbers feed REGISTER/TEST beliefs like "top10_val > 0.90". The hints below
are decision RULES, not conclusions — the agent registers a belief per hint
and lets belief.py decide.

Usage:  python3 analysis/errors.py [--run DIR] [--code DIR] [--images N]
                                   [--tail-frac F] [--out FILE]
"""
import argparse, json, math, sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

# CIFAR-100 superclasses, keyed by the torchvision class NAMES (order-proof).
# Only the semantically unambiguous groupings are embedded; every class not
# listed here is reported as "unmapped" and excluded from the superclass
# numbers (coverage is printed). The mapping-free per-class concentration
# metrics are the primary signal; superclass numbers are secondary.
SUPERCLASSES = {
    "aquatic_mammals": ["beaver", "dolphin", "otter", "seal", "whale"],
    "fish": ["aquarium_fish", "flatfish", "ray", "shark", "trout"],
    "flowers": ["orchid", "poppy", "rose", "sunflower", "tulip"],
    "food_containers": ["bottle", "bowl", "can", "cup", "plate"],
    "fruit_and_vegetables": ["apple", "mushroom", "orange", "pear", "sweet_pepper"],
    "household_electrical_devices": ["clock", "keyboard", "lamp", "telephone", "television"],
    "household_furniture": ["bed", "chair", "couch", "table", "wardrobe"],
    "insects": ["bee", "beetle", "butterfly", "caterpillar", "cockroach"],
    "large_carnivores": ["bear", "leopard", "lion", "tiger", "wolf"],
    "large_natural_outdoor_scenes": ["cloud", "forest", "mountain", "plain", "sea"],
    "medium_man-made_outdoor_things": ["bicycle", "bus", "motorcycle", "train", "pickup_truck"],
    "trees": ["maple_tree", "oak_tree", "palm_tree", "pine_tree", "willow_tree"],
    "people": ["baby", "boy", "girl", "man", "woman"],
}

_NAME2SUPER = {n: sc for sc, members in SUPERCLASSES.items() for n in members}


def load_data(code_dir, images):
    """Val split exactly as train.py defines it (images n_tr..n_tr+n_va per
    class), deterministically subsampled to `images`; plus a train subsample
    (50 per class) for NCM prototypes."""
    import config
    from torchvision import datasets
    tr = datasets.CIFAR100(root=config.DATA_DIR, train=True, download=True)
    targets = np.array(tr.targets)
    n_tr, n_va = config.TRAIN_IMAGES_PER_CLASS, config.VAL_IMAGES_PER_CLASS
    va_idx, tr_idx = [], []
    for c in range(config.NUM_CLASSES):
        idx = np.where(targets == c)[0]
        va_idx.append(idx[n_tr:n_tr + n_va])
        tr_idx.append(idx[:50])
    x = torch.from_numpy(tr.data).permute(0, 3, 1, 2).contiguous()
    y = torch.tensor(tr.targets)
    va_idx = torch.from_numpy(np.concatenate(va_idx))
    tr_idx = torch.from_numpy(np.concatenate(tr_idx))
    step = max(1, math.ceil(len(va_idx) / images))
    va_idx = va_idx[::step][:images]
    # uint8 -> float[0,1], matching master/data.py `to_input` (x.float()/255). The
    # model expects normalised float; feeding raw uint8 crashes the conv. Converting
    # the subsampled subsets here fixes errors.py AND every script that imports this
    # loader (significance/perclass_calibration/grad_noise/hessian_spectrum).
    to_float = lambda t: t.float().div_(255)
    return ({"val_x": to_float(x[va_idx]), "val_y": y[va_idx],
             "train_x": to_float(x[tr_idx]), "train_y": y[tr_idx],
             "classes": list(tr.classes)}, config)


def build_model(code_dir):
    sys.path.insert(0, str(code_dir))
    from model import MaxVit
    return MaxVit()


def load_ckpt(path, model):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    sd = {k.removeprefix("model0."): v for k, v in sd.items()}
    model.load_state_dict(sd)
    return model


def topk_acc(logits, y, ks=(1, 3, 5, 10)):
    out = {}
    for k in ks:
        kk = min(k, logits.shape[1])
        out[str(k)] = round(100 * (logits.topk(kk, dim=1).indices == y[:, None]).any(1)
                          .float().mean().item(), 2)
    return out


def ncm_and_fisher(train_feats, train_y, val_feats, val_y):
    """Nearest-class-mean: prototypes = per-class mean of TRAIN features;
    classify val by nearest prototype. Fisher ratio per class:
    ||mu_c - mu_overall||^2 / mean within-class variance."""
    C = int(train_y.max().item()) + 1
    protos = torch.stack([train_feats[train_y == c].mean(0) for c in range(C)])
    pred = torch.cdist(val_feats, protos).argmin(1)
    ncm_acc = 100 * (pred == val_y).float().mean().item()
    mu = train_feats.mean(0)
    within = torch.stack([((train_feats[train_y == c] - protos[c]) ** 2).sum(1).mean()
                          for c in range(C)])
    between = ((protos - mu) ** 2).sum(1)
    fisher = float((between / within.clamp(min=1e-12)).mean())
    return round(float(ncm_acc), 2), round(fisher, 3)


def linear_cka(fa, fb):
    """Linear CKA between two feature matrices (rows = samples), centred."""
    fa = fa - fa.mean(0, keepdim=True)
    fb = fb - fb.mean(0, keepdim=True)
    num = (fa.T @ fb).pow(2).sum()
    den = (fa.T @ fa).pow(2).sum().sqrt() * (fb.T @ fb).pow(2).sum().sqrt()
    return round(float(num / den.clamp(min=1e-12)), 4)


def main():
    ap = argparse.ArgumentParser(prog="errors.py", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default=None, help="run dir with checkpoints (default: master/run)")
    ap.add_argument("--code", default=None, help="code dir with config.py/model.py (default: master)")
    ap.add_argument("--images", type=int, default=5000, help="val images to analyse (default 5000)")
    ap.add_argument("--tail-frac", type=float, default=0.05, help="top-loss tail fraction (default 0.05)")
    ap.add_argument("--out", default=None, help="output JSON (default: agent_state/analysis/errors.json)")
    a = ap.parse_args()

    repo = Path(__file__).resolve().parent.parent.parent      # ScientificLLM/
    run = Path(a.run) if a.run else repo / "Runtime" / "lab" / "master" / "run"
    code = Path(a.code) if a.code else repo / "Runtime" / "lab" / "master"
    out = Path(a.out) if a.out else repo / "Runtime" / "agent_state" / "analysis" / "errors.json"
    out.parent.mkdir(parents=True, exist_ok=True)

    torch.set_num_threads(2)
    sys.path.insert(0, str(code))          # `import config` / `from model import ...`
    d, config = load_data(code, a.images)
    model = build_model(code)
    model.eval()
    classes = d["classes"]
    super_of = [_NAME2SUPER.get(c, "unmapped") for c in classes]

    ckpts = [p for p in ("ckpt_ep20.pt", "ckpt_ep30.pt", "state.pt") if (run / p).exists()]
    if not ckpts:
        sys.exit(f"no checkpoints in {run}")

    y = d["val_y"]
    per_ckpt, val_feats_final, train_feats = {}, None, None
    ncm, fisher = None, None
    for name in ckpts:
        load_ckpt(run / name, model)
        logits = []
        losses = []
        feats = []

        def hook(_m, _inp, _o):
            feats.append(_inp[0].detach())

        h = model.pre_cl[3].register_forward_hook(hook)
        with torch.no_grad():
            for i in range(0, len(y), 500):
                xb, yb = d["val_x"][i:i + 500], y[i:i + 500]
                lo = model(xb).float()
                logits.append(lo)
                losses.append(F.cross_entropy(lo, yb, reduction="none"))
        h.remove()
        logits, losses, feats = torch.cat(logits), torch.cat(losses), torch.cat(feats)
        topk = topk_acc(logits, y)
        per_ckpt[name] = {"topk": topk, "val_acc": topk["1"],
                          "per_image_loss": losses.tolist(),
                          "correct": (logits.argmax(1) == y).tolist()}
        if name == "state.pt":
            val_feats_final = feats
            load_ckpt(run / name, model)
            feats_tr = []

            def hook_tr(_m, _inp, _o):
                feats_tr.append(_inp[0].detach())

            h2 = model.pre_cl[3].register_forward_hook(hook_tr)
            with torch.no_grad():
                for i in range(0, len(d["train_x"]), 500):
                    model(d["train_x"][i:i + 500])
            h2.remove()
            train_feats = torch.cat(feats_tr)
            ncm, fisher = ncm_and_fisher(train_feats, d["train_y"], val_feats_final, y)
        print(f"  {name}: top1 {topk['1']} top3 {topk['3']} top5 {topk['5']} top10 {topk['10']}",
              flush=True)

    if "state.pt" not in per_ckpt:
        sys.exit(f"state.pt missing in {run} — the final checkpoint is required")
    final = per_ckpt["state.pt"]
    # predictions at the final checkpoint (recomputed; cheap, already cached above)
    load_ckpt(run / "state.pt", model)
    with torch.no_grad():
        pred_np = torch.cat([model(d["val_x"][i:i + 500]).float().argmax(1)
                             for i in range(0, len(y), 500)]).numpy()
    y_np = y.numpy()
    err = pred_np != y_np
    head_acc = final["topk"]["1"]

    # ---- per-class error concentration (mapping-free; the primary signal)
    n_err = int(err.sum())
    per_class_err = np.bincount(y_np[err], minlength=100) if n_err else np.zeros(100)
    share = per_class_err / max(n_err, 1)
    top10_share = float(np.sort(share)[::-1][:10].sum())
    p = share[share > 0]
    entropy = float(-(p * np.log(p)).sum() / math.log(100)) if n_err else 1.0
    concentration = {"top10_class_share_of_errors": round(top10_share, 3),
                     "uniform_share": 0.10,
                     "normalised_entropy": round(entropy, 3),
                     "note": "entropy 1 = diffuse, low = concentrated; top10_share 0.10 = uniform"}

    # ---- superclass confusion (mapped subset only)
    sup = np.array([super_of[c] for c in y_np])
    psup = np.array([super_of[p] for p in pred_np])      # p is a class index, like c
    mapped = sup != "unmapped"
    err_mapped = err & mapped
    within = (round(float((err_mapped & (sup == psup)).sum() / err_mapped.sum()), 3)
              if err_mapped.sum() else None)
    uniq = sorted(set(sup[mapped]))
    sup_counts = {s: int(((sup == s) & err).sum()) for s in uniq}
    top5 = sorted(sup_counts.items(), key=lambda kv: -kv[1])[:5]
    superclass = {"coverage": f"{int(mapped.sum())}/{len(y_np)} images mapped",
                  "within_superclass_error_frac": within,
                  "top5_superclasses_share_of_mapped_errors":
                      round(sum(v for _, v in top5) / max(int(err_mapped.sum()), 1), 3),
                  "per_superclass_errors": sup_counts,
                  "note": "coverage < 100%: only the embedded (unambiguous) superclasses count"}

    # ---- representation drift (CKA ep20 <-> final)
    cka = None
    if "ckpt_ep20.pt" in per_ckpt and val_feats_final is not None:
        load_ckpt(run / "ckpt_ep20.pt", model)
        feats20 = []

        def hook20(_m, _inp, _o):
            feats20.append(_inp[0].detach())

        h3 = model.pre_cl[3].register_forward_hook(hook20)
        with torch.no_grad():
            for i in range(0, len(y), 500):
                model(d["val_x"][i:i + 500])
        h3.remove()
        cka = linear_cka(torch.cat(feats20), val_feats_final)

    # ---- val noise audit -> ceiling estimate
    losses = np.stack([np.array(per_ckpt[k]["per_image_loss"]) for k in ckpts])
    mean_loss = losses.mean(0)
    order = np.argsort(-mean_loss)                        # highest loss first
    tail = order[:max(1, int(len(order) * a.tail_frac))]
    all_wrong = np.ones(len(tail), dtype=bool)
    for k in ckpts:
        all_wrong &= ~np.array(per_ckpt[k]["correct"])[tail]
    tail_wrong_frac = float(all_wrong.mean())
    # Ceiling over ALL val images: examples wrong at EVERY checkpoint are never
    # learned by this recipe (likely mislabel/ambiguity). The achievable ceiling is
    # 100% minus that never-learnable fraction. (The old formula ADDED the wrong-tail
    # fraction to val_acc, so "more consistently wrong" pushed the ceiling UP — a
    # self-contradiction; fixed to go DOWN as more examples are unlearnable.)
    never_right = np.ones(len(y_np), dtype=bool)
    for k in ckpts:
        never_right &= ~np.array(per_ckpt[k]["correct"])
    unlearnable_frac = float(never_right.mean())
    ceiling = round(100 * (1 - unlearnable_frac), 2)
    noise_audit = {"tail_frac": a.tail_frac, "tail_size": int(len(tail)),
                   "tail_consistently_wrong_frac": round(tail_wrong_frac, 3),
                   "unlearnable_frac": round(unlearnable_frac, 3),
                   "val_ceiling_estimate": ceiling,
                   "note": "ceiling = 100*(1 - frac wrong at EVERY checkpoint): those "
                           "examples are never learned (mislabel/ambiguity), so no recipe "
                           "on this data exceeds the ceiling"}

    hints = {}
    top10 = final["topk"]["10"]
    if ncm is not None:
        if top10 >= 90 and ncm - head_acc >= 5:
            hints["H-head"] = (f"plausible: top10 {top10} >= 90 and NCM {ncm} >> head {head_acc} "
                               f"-> information is in the features, the head/optimisation binds")
        if top10 - head_acc <= 5 and abs(ncm - head_acc) <= 2:
            hints["H-representation"] = (f"plausible: top10 {top10} ~= top1 {head_acc} and "
                                         f"NCM {ncm} ~= head -> features cannot separate the classes")
    if unlearnable_frac >= 0.05:
        hints["H-data-ceiling"] = (f"plausible: {round(100 * unlearnable_frac)}% of val is wrong at "
                                   f"EVERY checkpoint (never learned) -> ceiling ~{ceiling}, below 100%")

    result = {"run": str(run), "code_dir": str(code), "images": int(len(y_np)),
              "checkpoints": ckpts,
              "per_checkpoint": {k: {kk: vv for kk, vv in v.items()
                                     if kk not in ("per_image_loss", "correct")}
                                 for k, v in per_ckpt.items()},
              "error_concentration": concentration, "superclass": superclass,
              "ncm": None if ncm is None else
              {"val_acc": ncm, "head_acc": head_acc, "delta_vs_head": round(ncm - head_acc, 2),
               "mean_fisher_ratio": fisher},
              "cka_ep20_vs_final": cka, "noise_audit": noise_audit, "hints": hints}
    out.write_text(json.dumps(result, indent=1))
    print(json.dumps({k: result[k] for k in ("error_concentration", "superclass", "ncm",
                                             "cka_ep20_vs_final", "noise_audit", "hints")},
                     indent=1)[:3000])
    print(f"(saved to {out})")


if __name__ == "__main__":
    main()