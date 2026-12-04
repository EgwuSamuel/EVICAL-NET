"""Train the softmax CNN and the evidential CNN with COLOUR (stain) augmentation.

Same backbone, optimiser, early stopping and data as run_train_baseline.py / run_train_edl.py.
The only change: every training batch gets a random colour transform BEFORE the per-image
min-max normalisation used at test time. The transform is per-channel gain, saturation, hue
rotation and gamma. All are zero-preserving, so the harmonised black background stays black.
Geometry is untouched, so the comparison isolates stain/colour robustness.

Checkpoints: checkpoints/baseline_nih{tag}_aug.pt and checkpoints/edl_nih{tag}_aug.pt
(the "_aug" suffix lets the evaluation scripts load them by tag).

    python scripts/train_aug.py --train_config configs/train_s1.yaml --processed data/harm_split_1 --tag _sp1_s1
"""
import _bootstrap  # noqa: F401
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from muq import data_torch as dt
from muq import edl, engine, metrics, models
from muq.utils import get_logger, load_config, project_root

log = get_logger()
_M = torch.tensor([[0.299, 0.587, 0.114], [0.596, -0.274, -0.322], [0.211, -0.523, 0.312]])  # RGB -> YIQ
_MI = torch.linalg.inv(_M)


def minmax(x):
    lo = x.amin(dim=(1, 2, 3), keepdim=True)
    hi = x.amax(dim=(1, 2, 3), keepdim=True)
    return (x - lo) / (hi - lo + 1e-6)


def colour_aug(x, g, gain=0.15, sat=0.3, hue_deg=15.0, gamma=0.3):
    # x: (B,3,H,W) in [0,1]. Random, zero-preserving colour transform per image.
    B, dev = x.shape[0], x.device
    r = lambda *s: (torch.rand(*s, generator=g) * 2 - 1).to(dev)              # noqa: E731
    x = x * (1 + gain * r(B, 3, 1, 1))                                          # channel gains
    grey = (0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]).unsqueeze(1)
    x = grey + (x - grey) * (1 + sat * r(B, 1, 1, 1))                           # saturation
    th = r(B) * math.radians(hue_deg)                                           # hue rotation (YIQ)
    c, s = torch.cos(th), torch.sin(th)
    R = torch.zeros(B, 3, 3, device=dev)
    R[:, 0, 0] = 1; R[:, 1, 1] = c; R[:, 1, 2] = -s; R[:, 2, 1] = s; R[:, 2, 2] = c
    T = _MI.to(dev) @ R @ _M.to(dev)                                            # (B,3,3)
    x = torch.einsum("bij,bjhw->bihw", T, x).clamp(0, 1)
    x = x ** torch.exp(gamma * r(B, 1, 1, 1))                                   # gamma
    return x


class AugLoader:
    # Wraps a cached loader that yields x/255 (normalize='none'): augment on device, then min-max.
    def __init__(self, loader, dev, seed):
        self.loader, self.dev = loader, dev
        self.g = torch.Generator().manual_seed(int(seed))

    def __iter__(self):
        for x, y in self.loader:
            yield minmax(colour_aug(x.to(self.dev), self.g)), y

    def __len__(self):
        return len(self.loader)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_config", required=True)
    ap.add_argument("--processed", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--models", nargs="+", default=["softmax", "edl"])
    args = ap.parse_args()
    root = project_root()
    tcfg = load_config(root / args.train_config)
    seed, dev, size = tcfg["seed"], engine.resolve_device(tcfg["device"]), tcfg["input"]["size"]
    bs, ep, lr, pat = tcfg["optim"]["batch_size"], tcfg["optim"]["epochs"], tcfg["optim"]["lr"], tcfg["optim"]["patience"]
    proc = Path(args.processed)
    proc = proc if proc.is_absolute() else root / proc
    ck = root / tcfg["paths"]["checkpoints"]
    outdir = root / tcfg["paths"]["results"]
    outdir.mkdir(parents=True, exist_ok=True)

    for kind in args.models:
        engine.set_torch_seed(seed)
        raw = dt.make_cached_loader(proc / "nih_train_X.npy", proc / "nih_train_y.npy", normalize="none",
                                    batch_size=bs, shuffle=True)
        val = dt.make_cached_loader(proc / "nih_val_X.npy", proc / "nih_val_y.npy", normalize="minmax", batch_size=bs)
        test = dt.make_cached_loader(proc / "nih_test_X.npy", proc / "nih_test_y.npy", normalize="minmax", batch_size=bs)
        train = AugLoader(raw, dev, seed)
        if kind == "softmax":
            model = models.MalariaCNN(num_classes=2, dropout=0.3, input_size=size)
            path = ck / f"baseline_nih{args.tag}_aug.pt"
            info = engine.train(model, train, val, epochs=ep, lr=lr, device=dev, ckpt_path=path, patience=pat)
            engine.load_checkpoint(model, path, dev)
            probs, ys = engine.predict_proba(model, test, dev)
        else:
            model = edl.EvidentialCNN(num_classes=2, dropout=0.3, input_size=size)
            path = ck / f"edl_nih{args.tag}_aug.pt"
            info = engine.train_edl(model, train, val, epochs=ep, lr=lr, device=dev, ckpt_path=path,
                                    anneal_epochs=10, patience=pat)
            engine.load_checkpoint(model, path, dev)
            probs, ys = engine.predict_proba_edl(model, test, dev)
        res = {k: float(v) for k, v in metrics.summary(probs, ys).items() if not k.startswith("_")}
        res["best_epoch"] = info["best_epoch"]
        name = "baseline_nih" if kind == "softmax" else "edl_nih"
        (outdir / f"{name}{args.tag}_aug.json").write_text(json.dumps(res, indent=2))
        log.info("[%s + colour aug] NIH test: acc=%.3f auc=%.3f ece=%.3f", kind, res["accuracy"], res["auc"], res["ece"])


if __name__ == "__main__":
    main()
