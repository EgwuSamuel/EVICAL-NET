"""Training / evaluation engine (torch). Deterministic, checkpointed."""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .utils import get_logger

log = get_logger()


def resolve_device(name: str = "auto") -> str:
    """'auto' -> 'cuda' when a GPU is available, else 'cpu'; any other value is returned unchanged."""
    if name == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return name


def load_checkpoint(model: nn.Module, path: str | Path, device: str = "cpu") -> nn.Module:
    """Load a checkpoint written by train()/train_edl() and move the model to `device`."""
    state = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(state["model"])
    return model.to(device)


def set_torch_seed(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


@torch.no_grad()
def predict_proba(model: nn.Module, loader: DataLoader, device: str = "cpu"):
    """Return (probs [N,C], labels [N]) with softmax over logits."""
    model.eval()
    probs, ys = [], []
    for x, y in loader:
        p = torch.softmax(model(x.to(device)), dim=1)
        probs.append(p.cpu().numpy()); ys.append(y.numpy())
    return np.concatenate(probs), np.concatenate(ys)


def train(model: nn.Module, train_loader: DataLoader, val_loader: DataLoader,
          *, epochs: int = 15, lr: float = 1e-3, device: str = "cpu",
          ckpt_path: str | Path = "checkpoints/baseline.pt",
          class_weights: list[float] | None = None, patience: int = 5) -> dict:
    from . import metrics  # local import to avoid hard torch<->numpy coupling

    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    w = torch.tensor(class_weights, dtype=torch.float32, device=device) \
        if class_weights else None
    loss_fn = nn.CrossEntropyLoss(weight=w)

    Path(ckpt_path).parent.mkdir(parents=True, exist_ok=True)
    best_auc, best_epoch, hist = -1.0, -1, []
    for ep in range(1, epochs + 1):
        model.train()
        tot, seen = 0.0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward(); opt.step()
            tot += loss.item() * len(y); seen += len(y)
        vprob, vy = predict_proba(model, val_loader, device)
        vm = metrics.summary(vprob, vy)
        hist.append({"epoch": ep, "train_loss": tot / max(1, seen),
                     "val_acc": vm["accuracy"], "val_auc": vm["auc"],
                     "val_ece": vm["ece"]})
        log.info("ep %02d | loss %.4f | val acc %.3f auc %.3f ece %.3f",
                 ep, tot / max(1, seen), vm["accuracy"], vm["auc"], vm["ece"])
        if vm["auc"] >= best_auc:
            best_auc, best_epoch = float(vm["auc"]), ep
            torch.save({"model": model.state_dict(), "epoch": ep,
                        "val_auc": best_auc}, ckpt_path)
        elif ep - best_epoch >= patience:
            log.info("early stop at ep %d (best ep %d, auc %.3f)",
                     ep, best_epoch, best_auc)
            break
    return {"history": hist, "best_epoch": best_epoch, "best_val_auc": best_auc,
            "ckpt": str(ckpt_path)}


@torch.no_grad()
def predict_proba_edl(model: nn.Module, loader: DataLoader, device: str = "cpu"):
    """Evidential model: return (probs [N,C], labels [N]) from Dirichlet mean."""
    from . import edl as edl_mod
    model.eval()
    probs, ys = [], []
    for x, y in loader:
        _, _, p = edl_mod.dirichlet_from_evidence(model(x.to(device)))
        probs.append(p.cpu().numpy()); ys.append(y.numpy())
    return np.concatenate(probs), np.concatenate(ys)


def train_edl(model: nn.Module, train_loader: DataLoader, val_loader: DataLoader,
              *, epochs: int = 15, lr: float = 1e-3, device: str = "cpu",
              ckpt_path: str | Path = "checkpoints/edl.pt",
              anneal_epochs: int = 10, patience: int = 5) -> dict:
    """Train the evidential (Dirichlet) model with the annealed EDL loss."""
    from . import edl as edl_mod, metrics

    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    Path(ckpt_path).parent.mkdir(parents=True, exist_ok=True)
    best_auc, best_epoch, hist = -1.0, -1, []
    for ep in range(1, epochs + 1):
        model.train()
        tot, seen = 0.0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = edl_mod.edl_loss(model(x), y, epoch=ep - 1,
                                    anneal_epochs=anneal_epochs)
            loss.backward(); opt.step()
            tot += loss.item() * len(y); seen += len(y)
        vprob, vy = predict_proba_edl(model, val_loader, device)
        vm = metrics.summary(vprob, vy)
        hist.append({"epoch": ep, "train_loss": tot / max(1, seen),
                     "val_acc": vm["accuracy"], "val_auc": vm["auc"],
                     "val_ece": vm["ece"]})
        log.info("[EDL] ep %02d | loss %.4f | val acc %.3f auc %.3f ece %.3f",
                 ep, tot / max(1, seen), vm["accuracy"], vm["auc"], vm["ece"])
        if vm["auc"] >= best_auc:
            best_auc, best_epoch = float(vm["auc"]), ep
            torch.save({"model": model.state_dict(), "epoch": ep,
                        "val_auc": best_auc}, ckpt_path)
        elif ep - best_epoch >= patience:
            log.info("[EDL] early stop at ep %d (best ep %d, auc %.3f)",
                     ep, best_epoch, best_auc)
            break
    return {"history": hist, "best_epoch": best_epoch, "best_val_auc": best_auc,
            "ckpt": str(ckpt_path)}
