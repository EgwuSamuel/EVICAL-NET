"""Fast, GPU-batched evaluation of every method and OOD score on every cell of every fold.

Re-implements run_lodo_eval.py's methods with batched GPU tensors, using the same muq modules,
TTA views, ER rule and typicality fit. Deterministic methods match it to float precision; the
notebook checks this on run 1. Adds:
  * colour-augmented models (softmax_aug, avg_fusion_aug, edl_aug, evical_net_aug), if trained
  * OOD scores: EDL vacuity, Mahalanobis on early conv features (the typicality distance),
    Mahalanobis on the softmax penultimate layer, energy, and a colour-statistics Mahalanobis
  * evaluation of ALL cells (natural prevalence). Balanced subsets are derived in the analysis.

Each method is stored as a float32 logit z = log p1 - log p0, which avoids the float32 tie
problem near p = 1. Output: reports/phase3/suite{tag}__{prefix}.npz

    python scripts/eval_suite.py --tag _sp1_s1 --processed data/harm_split_1 --train_config configs/train_s1.yaml \
        --folds nih_val nih_test bbbc041_all mpidb_all mpidbx_all mpidbf_all --aug
"""
import _bootstrap  # noqa: F401
import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from muq import data_torch as dt
from muq import edl as edl_mod
from muq import engine, er_fusion, inference, models, typicality
from muq.models import enable_mc_dropout
from muq.utils import get_logger, load_config, project_root

log = get_logger()
EPS = 1e-300


def minmax(x):
    lo = x.amin(dim=(1, 2, 3), keepdim=True)
    hi = x.amax(dim=(1, 2, 3), keepdim=True)
    return (x - lo) / (hi - lo + 1e-6)


def logit(p):                       # p: (N,2) float64 numpy
    return np.log(np.maximum(p[:, 1], EPS)) - np.log(np.maximum(p[:, 0], EPS))


def colour_stats(xb):               # xb uint8 (B,H,W,3) -> (B,6): mean/std of RGB over non-black pixels
    x = xb.astype(np.float32) / 255.0
    m = (xb.max(-1) > 15)[..., None]
    n = np.maximum(m.sum((1, 2)), 1)
    mu = (x * m).sum((1, 2)) / n
    sd = np.sqrt(np.maximum(((x - mu[:, None, None]) ** 2 * m).sum((1, 2)) / n, 0))
    return np.concatenate([mu, sd], 1)


class Maha:
    def __init__(self, Z, reg=1e-2):
        self.mu = Z.mean(0)
        self.prec = np.linalg.inv(np.cov(Z - self.mu, rowvar=False) + reg * np.eye(Z.shape[1]))

    def __call__(self, Z):
        d = Z - self.mu
        return np.einsum("ni,ij,nj->n", d, self.prec, d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--processed", required=True)
    ap.add_argument("--train_config", required=True)
    ap.add_argument("--folds", nargs="+", required=True)
    ap.add_argument("--T", type=int, default=10)
    ap.add_argument("--aug", action="store_true")
    ap.add_argument("--rel_max", type=int, default=20000, help="skip rel_fusion (60 passes) on larger folds")
    ap.add_argument("--batch", type=int, default=512)
    args = ap.parse_args()

    root = project_root()
    tcfg = load_config(root / args.train_config)
    seed, size, norm = tcfg["seed"], tcfg["input"]["size"], tcfg["input"]["normalize"]
    assert norm == "minmax", "eval_suite implements the minmax normalisation only"
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(seed)
    proc = Path(args.processed)
    proc = proc if proc.is_absolute() else root / proc
    ck = root / tcfg["paths"]["checkpoints"]
    out = root / "reports" / "phase3"
    out.mkdir(parents=True, exist_ok=True)

    def load(cls, name):
        p = ck / name
        if not p.exists():
            return None
        return engine.load_checkpoint(cls(num_classes=2, input_size=size), p, dev).eval()

    base = load(models.MalariaCNN, f"baseline_nih{args.tag}.pt")
    edlm = load(edl_mod.EvidentialCNN, f"edl_nih{args.tag}.pt")
    base_aug = load(models.MalariaCNN, f"baseline_nih{args.tag}_aug.pt") if args.aug else None
    edl_aug = load(edl_mod.EvidentialCNN, f"edl_nih{args.tag}_aug.pt") if args.aug else None

    # --- fits on the same 5,000 NIH-train cells as run_lodo_eval.py ---
    Xtr = np.load(proc / "nih_train_X.npy", mmap_mode="r")
    ytr = np.load(proc / "nih_train_y.npy")
    tidx = np.sort(np.random.default_rng(seed).choice(len(ytr), min(5000, len(ytr)), replace=False))
    Xt = np.asarray(Xtr[tidx])
    tl = dt.make_array_loader(Xt, ytr[tidx], normalize=norm, batch_size=128)
    typ = typicality.fit(edlm, tl, dev)
    typ_aug = typicality.fit(edl_aug, tl, dev) if edl_aug is not None else None
    with torch.no_grad():
        emb = np.concatenate([base.embed(minmax(torch.from_numpy(Xt[i:i + 512]).to(dev).permute(0, 3, 1, 2).float()))
                              .cpu().numpy() for i in range(0, len(Xt), 512)])
    maha_late = Maha(emb)
    maha_col = Maha(colour_stats(Xt), reg=1e-6)

    def early_d2(model, params, x):
        z = typicality._early_features(model, x)
        d = z - params["mu"]
        return np.einsum("ni,ij,nj->n", d, params["prec"], d)

    @torch.no_grad()
    def batch_eval(xb_u8, do_rel):
        x = minmax(torch.from_numpy(xb_u8).to(dev).permute(0, 3, 1, 2).float())
        views = inference.tta_views(x)
        r = {}
        # softmax family
        base.eval()
        e = base.embed(x)
        lg = base.head(e)
        r["z_softmax"] = (lg[:, 1] - lg[:, 0]).double().cpu().numpy()
        r["ood_energy"] = (-torch.logsumexp(lg, 1)).cpu().numpy()
        r["ood_maha_late"] = maha_late(e.cpu().numpy())
        enable_mc_dropout(base)
        mc = torch.stack([F.softmax(base(x), 1) for _ in range(args.T)]).double().mean(0).cpu().numpy()
        base.eval()
        r["z_mc_dropout"] = logit(mc)
        pv = np.stack([F.softmax(base(v), 1).double().cpu().numpy() for v in views])
        r["z_avg_fusion"] = logit(er_fusion.averaging_fuse(pv))
        r["z_weighted_fusion"] = logit(er_fusion.weighted_fuse(pv, [3, 1, 1, 1, 1, 1]))
        if do_rel:
            src, rel = [], []
            for v in views:
                base.eval()
                det = F.softmax(base(v), 1).argmax(1)
                enable_mc_dropout(base)
                passes = torch.stack([F.softmax(base(v), 1) for _ in range(args.T)])
                src.append(passes.double().mean(0).cpu().numpy())
                rel.append((passes.argmax(2) == det[None]).double().mean(0).cpu().numpy())
            base.eval()
            r["z_rel_fusion"] = logit(er_fusion.er_fuse(np.stack(src), np.stack(rel)))
        # evidential family
        for m, tp, sfx in ((edlm, typ, ""), (edl_aug, typ_aug, "_aug")):
            if m is None:
                continue
            ev = m(x).double()
            alpha = ev + 1
            S = alpha.sum(1, keepdim=True)
            r[f"z_edl{sfx}"] = (torch.log(alpha[:, 1]) - torch.log(alpha[:, 0])).cpu().numpy()
            if sfx == "":
                r["ood_vacuity"] = (2.0 / S[:, 0]).cpu().numpy()
                r["ood_maha_early"] = early_d2(m, tp, x)
            P, U, TAU = [], [], []
            for v in views:
                evv = m(v)
                _, _, pvv = edl_mod.dirichlet_from_evidence(evv)
                P.append(pvv.double().cpu().numpy())
                U.append(edl_mod.dirichlet_uncertainty(evv).double().cpu().numpy())
                TAU.append(typicality.typicality(m, v, tp, dev))
            P, U, TAU = np.stack(P), np.stack(U), np.stack(TAU)
            if sfx == "":
                r["z_edl_er_ours"] = logit(er_fusion.er_fuse(P, 1.0 - U))
            r[f"z_evical_net{sfx}"] = logit(er_fusion.er_fuse(P, (1.0 - U) * TAU))
        if base_aug is not None:
            lg = base_aug(x)
            r["z_softmax_aug"] = (lg[:, 1] - lg[:, 0]).double().cpu().numpy()
            pva = np.stack([F.softmax(base_aug(v), 1).double().cpu().numpy() for v in views])
            r["z_avg_fusion_aug"] = logit(er_fusion.averaging_fuse(pva))
        r["ood_colour"] = maha_col(colour_stats(xb_u8))
        return r

    for prefix in args.folds:
        xp = proc / f"{prefix}_X.npy"
        if not xp.exists():
            log.warning("skip %s (not found)", prefix)
            continue
        t0 = time.time()
        X = np.load(xp, mmap_mode="r")
        y = np.load(proc / f"{prefix}_y.npy").astype(np.int64)
        do_rel = len(y) <= args.rel_max
        parts = [batch_eval(np.asarray(X[i:i + args.batch]), do_rel) for i in range(0, len(y), args.batch)]
        res = {k: np.concatenate([p[k] for p in parts]).astype(np.float32) for k in parts[0]}
        res["y"] = y
        for extra in ("group", "species", "retention"):
            f = proc / f"{prefix}_{extra}.npy"
            if f.exists():
                res[extra] = np.load(f)
        np.savez_compressed(out / f"suite{args.tag}__{prefix}.npz", **res)
        acc = {k[2:]: float(((v > 0).astype(int) == y).mean()) for k, v in res.items() if k.startswith("z_")}
        log.info("[%s] n=%d prev=%.3f %.0fs | acc %s", prefix, len(y), y.mean(), time.time() - t0,
                 " ".join(f"{k}={a:.3f}" for k, a in acc.items()))


if __name__ == "__main__":
    main()
