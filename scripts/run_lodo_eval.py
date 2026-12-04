"""Phase 3 - the headline experiment.

Evaluates every method on each fold (in-domain NIH test + external datasets),
reporting discrimination AND calibration. The story lives in the ECE columns:
baselines are calibrated in-domain but should degrade out-of-domain, while the
evidential + ER-fusion method should stay calibrated.

Methods:
  softmax        - single-pass softmax CNN baseline
  mc_dropout     - Monte-Carlo dropout mean (T passes)
  edl            - evidential single pass (Dirichlet mean)
  avg_fusion     - TTA views, plain averaging
  weighted_fusion- TTA views, weighted mean (emphasise original)
  rel_fusion         - TTA + MC-dropout reliability + ER fusion  (reliability-fusion baseline)
  edl_er (OURS)  - TTA + EDL certainty reliability + ER fusion

    python -u scripts/run_lodo_eval.py --eval_max 2000 --T 10
"""
import _bootstrap  # noqa: F401
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from muq import data_torch as dt
from muq import edl, engine, er_fusion, inference, metrics, models, typicality
from muq.utils import load_config, get_logger, project_root

log = get_logger()


def _fold_arrays(proc: Path, name: str):
    """Return (X uint8 mmap, y) for a fold key -> file prefix."""
    X = np.load(proc / f"{name}_X.npy", mmap_mode="r")
    y = np.load(proc / f"{name}_y.npy")
    return X, y


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_config", default="configs/data.yaml")
    ap.add_argument("--train_config", default="configs/train.yaml")
    ap.add_argument("--per_class", type=int, default=1500,
                    help="class-balanced samples per class, per fold")
    ap.add_argument("--T", type=int, default=10, help="MC-dropout passes")
    ap.add_argument("--subsample_seed", type=int, default=None,
                    help="seed for the class-balanced subsets (default: the training seed); fix it "
                         "to evaluate every run on the same external cells")
    ap.add_argument("--processed", default=None, help="override processed cache dir")
    ap.add_argument("--tag", default="", help="suffix for checkpoints + results file")
    ap.add_argument("--dump", action="store_true",
                    help="save per-sample probs + EDL vacuity per fold (for Phases 4/5/7)")
    ap.add_argument("--only_folds", nargs="*", default=None,
                    help="restrict to these fold keys (e.g. mpidb_external)")
    args = ap.parse_args()

    root = project_root()
    dcfg = load_config(root / args.data_config)
    tcfg = load_config(root / args.train_config)
    engine.set_torch_seed(tcfg["seed"])
    dev = engine.resolve_device(tcfg["device"]); size = tcfg["input"]["size"]; norm = tcfg["input"]["normalize"]
    proc = Path(args.processed) if args.processed else root / dcfg["paths"]["processed"]
    if not proc.is_absolute():
        proc = root / proc
    ckdir = root / tcfg["paths"]["checkpoints"]

    # ---- models ----
    base = models.MalariaCNN(num_classes=2, input_size=size)
    engine.load_checkpoint(base, ckdir / f"baseline_nih{args.tag}.pt", dev)
    edl_model = edl.EvidentialCNN(num_classes=2, input_size=size)
    engine.load_checkpoint(edl_model, ckdir / f"edl_nih{args.tag}.pt", dev)

    # Fit shift-aware typicality on NIH-train early-conv embeddings (for EVICAL-Net)
    Xtr = np.load(proc / "nih_train_X.npy", mmap_mode="r")
    ytr = np.load(proc / "nih_train_y.npy")
    tidx = np.sort(np.random.default_rng(tcfg["seed"]).choice(
        len(ytr), min(5000, len(ytr)), replace=False))
    typ_loader = dt.make_array_loader(np.asarray(Xtr[tidx]), ytr[tidx],
                                      normalize=norm, batch_size=128)
    typ_params = typicality.fit(edl_model, typ_loader, dev)
    log.info("typicality fit: train_d2_median=%.1f q95=%.1f",
             typ_params["train_d2_median"], typ_params["q"])

    # ---- folds (add more external prefixes as they are cached) ----
    fold_files = {"nih_indomain": "nih_test", "bbbc041_external": "bbbc041_all",
                  "mpidb_external": "mpidb_all"}
    folds = {k: v for k, v in fold_files.items() if (proc / f"{v}_X.npy").exists()}
    if args.only_folds:
        folds = {k: v for k, v in folds.items() if k in args.only_folds}
    log.info("evaluating folds: %s", list(folds))

    rows = []
    for fold, prefix in folds.items():
        X, y = _fold_arrays(proc, prefix)
        idx = np.sort(dt.balanced_subsample(
            y, args.per_class, seed=tcfg["seed"] if args.subsample_seed is None else args.subsample_seed))
        Xs, ys = np.asarray(X[idx]), y[idx]
        loader = dt.make_array_loader(Xs, ys, normalize=norm, batch_size=64)
        log.info("[%s] n=%d (balanced) prevalence=%.3f", fold, len(ys), ys.mean())

        method_probs = {}
        # discrimination/calibration baselines
        p, yy = engine.predict_proba(base, loader, dev);              method_probs["softmax"] = (p, yy)
        p, yy = engine.predict_proba_edl(edl_model, loader, dev);     method_probs["edl"] = (p, yy)
        mc = inference.mc_dropout_samples(base, loader, T=args.T, device=dev)
        method_probs["mc_dropout"] = (mc.mean(0), ys)
        # TTA fusion family (softmax baseline)
        src, yy = inference.tta_sources(base, loader, dev, evidential=False)
        method_probs["avg_fusion"] = (er_fusion.averaging_fuse(src), yy)
        method_probs["weighted_fusion"] = (er_fusion.weighted_fuse(src, [3, 1, 1, 1, 1, 1]), yy)
        # MC-dropout reliability-fusion baseline: TTA + MC reliability + ER fuse
        s2, r2, yy = inference.tta_mc_sources(base, loader, T=args.T, device=dev)
        method_probs["rel_fusion"] = (er_fusion.er_fuse(s2, r2), yy)
        # Ablation: TTA + EDL certainty reliability + ER fuse (no shift-awareness)
        se, re, yy = inference.tta_edl_sources(edl_model, loader, dev)
        method_probs["edl_er_ours"] = (er_fusion.er_fuse(se, re), yy)
        # OURS: EVICAL-Net = EDL + SHIFT-AWARE reliability + ER fuse
        sv, rv, yy = inference.tta_evical_sources(edl_model, loader, typ_params, dev)
        method_probs["evical_net"] = (er_fusion.er_fuse(sv, rv), yy)

        for method, (probs, ylab) in method_probs.items():
            m = metrics.summary(probs, ylab)
            rows.append({"fold": fold, "method": method,
                         **{k: round(float(m[k]), 4) for k in
                            ("accuracy", "auc", "sensitivity", "specificity", "ece", "mce")}})
            log.info("  %-16s acc=%.3f auc=%.3f ece=%.3f mce=%.3f",
                     method, m["accuracy"], m["auc"], m["ece"], m["mce"])

        if args.dump:
            # per-sample probabilities (positive-class) + EDL vacuity for Phases 4/5/7
            outdir = root / "reports" / "phase3"; outdir.mkdir(parents=True, exist_ok=True)
            vac = 1.0 - inference.edl_certainty(edl_model, loader, dev)  # (N,) EDL vacuity
            dump = {"y": ys.astype(np.int64), "edl_vacuity": vac.astype(np.float32)}
            for method, (probs, _) in method_probs.items():
                dump[f"{method}"] = np.asarray(probs, np.float32)  # (N,C)
            np.savez_compressed(outdir / f"preds{args.tag}__{fold}.npz", **dump)
            log.info("  dumped per-sample preds -> preds%s__%s.npz", args.tag, fold)

    df = pd.DataFrame(rows)
    outdir = root / "reports" / "phase3"; outdir.mkdir(parents=True, exist_ok=True)
    df.to_csv(outdir / f"lodo_results{args.tag}.csv", index=False)
    df.to_json(outdir / f"lodo_results{args.tag}.json", orient="records", indent=2)

    # Headline pivot: ECE per fold x method
    log.info("=" * 64)
    log.info("ECE by fold x method:\n%s",
             df.pivot(index="method", columns="fold", values="ece").to_string())
    log.info("saved -> %s", outdir / "lodo_results.csv")


if __name__ == "__main__":
    main()
