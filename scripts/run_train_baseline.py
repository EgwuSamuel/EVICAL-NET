"""Phase 1 - in-domain softmax CNN baseline on NIH.

Establishes the accuracy ceiling (go/no-go: acc >= 0.95) and the *baseline*
calibration (ECE/MCE) that the Phase-2 evidential method must beat under shift.

    python scripts/run_train_baseline.py                 # full run
    python scripts/run_train_baseline.py --smoke         # tiny fast run
"""
import _bootstrap  # noqa: F401
import argparse
import json
from pathlib import Path

from muq import data_torch as dt
from muq import engine, metrics, models
from muq.utils import load_config, get_logger, project_root, git_revision

log = get_logger()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_config", default="configs/data.yaml")
    ap.add_argument("--train_config", default="configs/train.yaml")
    ap.add_argument("--smoke", action="store_true", help="tiny fast sanity run")
    ap.add_argument("--processed", default=None, help="override processed cache dir")
    ap.add_argument("--tag", default="", help="suffix for checkpoint/result files")
    args = ap.parse_args()

    root = project_root()
    dcfg = load_config(root / args.data_config)
    tcfg = load_config(root / args.train_config)
    engine.set_torch_seed(tcfg["seed"])
    dev = engine.resolve_device(tcfg["device"])

    size = tcfg["input"]["size"]; norm = tcfg["input"]["normalize"]
    nw = 0 if args.smoke else tcfg["loader"]["num_workers"]
    max_tr = 800 if args.smoke else tcfg["loader"]["max_train"]
    max_ev = 400 if args.smoke else tcfg["loader"]["max_eval"]
    epochs = 2 if args.smoke else tcfg["optim"]["epochs"]

    proc = Path(args.processed) if args.processed else root / dcfg["paths"]["processed"]
    if not proc.is_absolute():
        proc = root / proc
    bs = tcfg["optim"]["batch_size"]
    cache_ok = (proc / "nih_train_X.npy").exists() and not args.smoke

    if cache_ok:
        log.info("using cached patches from %s", proc)
        train_loader = dt.make_cached_loader(proc / "nih_train_X.npy", proc / "nih_train_y.npy",
                                             normalize=norm, batch_size=bs, shuffle=True, num_workers=nw)
        val_loader = dt.make_cached_loader(proc / "nih_val_X.npy", proc / "nih_val_y.npy",
                                           normalize=norm, batch_size=bs, num_workers=nw)
        test_loader = dt.make_cached_loader(proc / "nih_test_X.npy", proc / "nih_test_y.npy",
                                            normalize=norm, batch_size=bs, num_workers=nw)
        log.info("NIH cells | train %d val %d test %d (cached)",
                 len(train_loader.dataset), len(val_loader.dataset), len(test_loader.dataset))
    else:
        df = dt.load_manifest(root / dcfg["paths"]["manifests"])
        tr = dt.subset(df, dataset="nih", level="cell", split="train")
        va = dt.subset(df, dataset="nih", level="cell", split="val")
        te = dt.subset(df, dataset="nih", level="cell", split="test")
        log.info("NIH cells | train %d val %d test %d (on-the-fly)", len(tr), len(va), len(te))
        train_loader = dt.make_loader(tr, size=size, normalize=norm, batch_size=bs,
                                      shuffle=True, num_workers=nw, max_samples=max_tr, seed=tcfg["seed"])
        val_loader = dt.make_loader(va, size=size, normalize=norm, batch_size=bs,
                                    num_workers=nw, max_samples=max_ev, seed=tcfg["seed"])
        test_loader = dt.make_loader(te, size=size, normalize=norm, batch_size=bs,
                                     num_workers=nw, max_samples=max_ev, seed=tcfg["seed"])

    model = models.MalariaCNN(num_classes=2, dropout=0.3, input_size=size)
    ckpt = root / tcfg["paths"]["checkpoints"] / f"baseline_nih{args.tag}.pt"
    info = engine.train(model, train_loader, val_loader, epochs=epochs,
                        lr=tcfg["optim"]["lr"], device=dev,
                        ckpt_path=ckpt, patience=tcfg["optim"]["patience"])

    # Evaluate best checkpoint on the held-out NIH test set
    engine.load_checkpoint(model, ckpt, dev)
    probs, ys = engine.predict_proba(model, test_loader, dev)
    res = metrics.summary(probs, ys)

    out = {k: v for k, v in res.items() if not k.startswith("_")}
    out.update({"n_test": int(len(ys)), "git": git_revision(),
                "best_epoch": info["best_epoch"], "smoke": args.smoke})
    outdir = root / tcfg["paths"]["results"]; outdir.mkdir(parents=True, exist_ok=True)
    (outdir / f"baseline_nih{args.tag}.json").write_text(json.dumps(out, indent=2))
    json.dump(info["history"], open(outdir / f"baseline_nih{args.tag}_history.json", "w"), indent=2)

    log.info("=" * 56)
    log.info("PHASE 1 baseline (NIH in-domain test):")
    log.info("  acc=%.3f auc=%.3f sens=%.3f spec=%.3f | ECE=%.3f MCE=%.3f",
             out["accuracy"], out["auc"], out["sensitivity"], out["specificity"],
             out["ece"], out["mce"])
    gate = "PASS" if out["accuracy"] >= 0.95 else "BELOW TARGET"
    log.info("  go/no-go (acc>=0.95): %s", gate)
    log.info("  saved -> %s", outdir / f"baseline_nih{args.tag}.json")


if __name__ == "__main__":
    main()
