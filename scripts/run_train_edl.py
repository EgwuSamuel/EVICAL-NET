"""Train the standalone Evidential (Dirichlet) CNN on NIH (Phase 1 baseline / Phase 2 core).

Same backbone + data as the softmax baseline; only the head + loss differ, so the
comparison isolates the uncertainty mechanism. Produces a checkpoint used later by
the EDL and EDL(+)ER evaluation.

    python -u scripts/run_train_edl.py
"""
import _bootstrap  # noqa: F401
import argparse
import json
from pathlib import Path

import torch

from muq import data_torch as dt
from muq import edl, engine, metrics
from muq.utils import load_config, get_logger, project_root, git_revision

log = get_logger()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_config", default="configs/data.yaml")
    ap.add_argument("--train_config", default="configs/train.yaml")
    ap.add_argument("--processed", default=None, help="override processed cache dir")
    ap.add_argument("--tag", default="", help="suffix for checkpoint/result files")
    args = ap.parse_args()

    root = project_root()
    dcfg = load_config(root / args.data_config)
    tcfg = load_config(root / args.train_config)
    engine.set_torch_seed(tcfg["seed"])
    dev = engine.resolve_device(tcfg["device"])

    size = tcfg["input"]["size"]; norm = tcfg["input"]["normalize"]
    bs = tcfg["optim"]["batch_size"]
    proc = Path(args.processed) if args.processed else root / dcfg["paths"]["processed"]
    if not proc.is_absolute():
        proc = root / proc
    if not (proc / "nih_train_X.npy").exists():
        raise SystemExit("cache missing; run run_cache_patches.py --size %d" % size)

    tl = dt.make_cached_loader(proc / "nih_train_X.npy", proc / "nih_train_y.npy",
                               normalize=norm, batch_size=bs, shuffle=True)
    vl = dt.make_cached_loader(proc / "nih_val_X.npy", proc / "nih_val_y.npy",
                               normalize=norm, batch_size=bs)
    te = dt.make_cached_loader(proc / "nih_test_X.npy", proc / "nih_test_y.npy",
                               normalize=norm, batch_size=bs)
    log.info("EDL train %d val %d test %d (cached, %dpx)",
             len(tl.dataset), len(vl.dataset), len(te.dataset), size)

    model = edl.EvidentialCNN(num_classes=2, dropout=0.3, input_size=size)
    ckpt = root / tcfg["paths"]["checkpoints"] / f"edl_nih{args.tag}.pt"
    info = engine.train_edl(model, tl, vl, epochs=tcfg["optim"]["epochs"],
                            lr=tcfg["optim"]["lr"], device=dev,
                            ckpt_path=ckpt, anneal_epochs=10,
                            patience=tcfg["optim"]["patience"])

    engine.load_checkpoint(model, ckpt, dev)
    probs, ys = engine.predict_proba_edl(model, te, dev)
    res = {k: v for k, v in metrics.summary(probs, ys).items() if not k.startswith("_")}
    res.update({"n_test": int(len(ys)), "git": git_revision(),
                "best_epoch": info["best_epoch"], "size": size})
    outdir = root / tcfg["paths"]["results"]; outdir.mkdir(parents=True, exist_ok=True)
    (outdir / f"edl_nih{args.tag}.json").write_text(json.dumps(res, indent=2))
    json.dump(info["history"], open(outdir / f"edl_nih{args.tag}_history.json", "w"), indent=2)

    log.info("=" * 56)
    log.info("EDL (NIH in-domain test): acc=%.3f auc=%.3f sens=%.3f spec=%.3f | ECE=%.3f MCE=%.3f",
             res["accuracy"], res["auc"], res["sensitivity"], res["specificity"],
             res["ece"], res["mce"])


if __name__ == "__main__":
    main()
