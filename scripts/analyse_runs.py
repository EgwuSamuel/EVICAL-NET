"""Cross-run analysis of eval_suite outputs (multi-split x multi-seed EVICAL-Net robustness study).

Runs standalone, so it can be re-run any time from saved outputs, on Kaggle or locally:
    python analyse_runs.py --data <dir with runs.json + suite*.npz> --out <dir> [--harm <dir with mpidb_rbc_stats.csv>]
Each section is isolated: a failure in one is printed and the others still run.
"""
import argparse
import json
import traceback
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True, help="folder with runs.json and suite*.npz files")
ap.add_argument("--out", required=True)
ap.add_argument("--harm", default=None, help="folder with mpidb_rbc_stats.csv (optional)")
ap.add_argument("--subsample_seed", type=int, default=20260818)
ap.add_argument("--per_class", type=int, default=1500)
ap.add_argument("--b_boot", type=int, default=1000)
ap.add_argument("--b_boot_nat", type=int, default=200)
A = ap.parse_args()
P3, OUT = Path(A.data), Path(A.out)
HARM = Path(A.harm) if A.harm else P3
RUNS = json.loads((P3 / "runs.json").read_text())
SUBSAMPLE_SEED, BALANCED_PER_CLASS, B_BOOT, B_BOOT_NAT = A.subsample_seed, A.per_class, A.b_boot, A.b_boot_nat


def display(x):
    print(x.to_string() if hasattr(x, "to_string") else x, flush=True)


AGG = OUT / "aggregate"
AGG.mkdir(parents=True, exist_ok=True)
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)
BASE_METHODS = ["softmax", "mc_dropout", "avg_fusion", "weighted_fusion", "rel_fusion", "edl", "edl_er_ours",
                "evical_net", "softmax_aug", "avg_fusion_aug", "edl_aug", "evical_net_aug"]
CONTENDERS = ["softmax", "softmax+TS", "softmax_aug", "mc_dropout", "avg_fusion", "edl", "edl+TS", "edl_aug",
              "evical_net", "evical_net+TS"]
NICE = {"softmax": "Softmax", "mc_dropout": "MC dropout", "avg_fusion": "Avg fusion", "weighted_fusion": "Wtd fusion",
        "rel_fusion": "Rel. fusion", "edl": "EDL", "edl_er_ours": "EDL+ER", "evical_net": "EVICAL-Net",
        "softmax_aug": "Softmax+stain", "avg_fusion_aug": "Avg fusion+stain", "edl_aug": "EDL+stain",
        "evical_net_aug": "EVICAL-Net+stain"}
nice = lambda m: NICE.get(m.replace("+TS", ""), m) + (" +TS" if m.endswith("+TS") else "")   # noqa: E731
# Virtual folds: (suite file prefix, subset)
VFOLDS = {"nih_test": ("nih_test", "all"), "bbbc041_bal": ("bbbc041_all", "bal"),
          "bbbc041_nat": ("bbbc041_all", "all"), "mpidb_legacy": ("mpidb_all", "all"),
          "mpidbx_bal": ("mpidbx_all", "bal"), "mpidbx_nat": ("mpidbx_all", "all"),
          "mpidbf_bal": ("mpidbf_all", "bal"), "mpidbf_nat": ("mpidbf_all", "all")}
PAPER = {  # manuscript Tables 1-2: (AUC, ECE)
    "nih_test": {"softmax": (.986, .011), "mc_dropout": (.985, .009), "avg_fusion": (.990, .006), "edl": (.987, .032),
                 "evical_net": (.990, .030)},
    "bbbc041_bal": {"softmax": (.915, .230), "mc_dropout": (.913, .225), "avg_fusion": (.932, .226), "edl": (.952, .038),
                    "evical_net": (.965, .105)},
    "mpidb_legacy": {"softmax": (.778, .243), "mc_dropout": (.774, .239), "avg_fusion": (.778, .248), "edl": (.686, .150),
                     "evical_net": (.693, .275)}}


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -700, 700)))


def balanced_idx(y, per_class, seed):          # identical draw to muq.data_torch.balanced_subsample (+ sort)
    rng = np.random.default_rng(seed)
    return np.sort(np.concatenate([rng.choice(np.where(y == c)[0], size=min(per_class, int((y == c).sum())),
                                              replace=False) for c in np.unique(y)]))


def fit_T(z, y):                               # temperature scaling on NIH validation (binary logit)
    zz = z.astype(np.float64)
    def nll(lt):
        t = np.exp(lt)
        return float(np.mean(np.logaddexp(0, -zz / t) * y + np.logaddexp(0, zz / t) * (1 - y)))
    return float(np.exp(minimize_scalar(nll, bounds=(-4, 4), method="bounded").x))


# ---------- weighted metrics (also the bootstrap engine) ----------
NB = 10


def prep(z, y, g):
    z = z.astype(np.float64)
    p1 = sigmoid(z)
    conf = np.maximum(p1, 1 - p1)
    correct = ((z > 0).astype(int) == y).astype(float)
    binidx = np.clip(np.digitize(conf, np.linspace(0, 1, NB + 1)[1:-1]), 0, NB - 1)
    uniq, inv = np.unique(z, return_inverse=True)
    codes = pd.factorize(g)[0] if g is not None else np.arange(len(y))
    return {"z": z, "p1": p1, "y": y, "conf": conf, "correct": correct, "bin": binidx, "inv": inv,
            "nu": len(uniq), "codes": codes}


def m_ece(P, w):
    s = np.bincount(P["bin"], weights=w * (P["correct"] - P["conf"]), minlength=NB)
    return float(np.abs(s).sum() / w.sum())


def m_brier(P, w):
    return float(np.sum(w * 2.0 * (P["p1"] - P["y"]) ** 2) / w.sum())


def m_auc(P, w):
    wp = np.bincount(P["inv"], weights=w * P["y"], minlength=P["nu"])
    wn = np.bincount(P["inv"], weights=w * (1 - P["y"]), minlength=P["nu"])
    below = np.cumsum(wn) - wn
    den = wp.sum() * wn.sum()
    return float(np.sum(wp * (below + 0.5 * wn)) / den) if den > 0 else np.nan


MFN = {"ece": m_ece, "brier": m_brier, "auc": m_auc}


def full_metrics(P):
    w = np.ones(len(P["y"]))
    y, pred = P["y"], (P["z"] > 0).astype(int)
    p = np.clip(P["p1"], 1e-12, 1 - 1e-12)
    ent = -(p * np.log(p) + (1 - p) * np.log(1 - p))
    keep = np.argsort(ent, kind="stable")[: int(round(0.8 * len(y)))]
    yk, pk = y[keep], pred[keep]
    return {"accuracy": float((pred == y).mean()), "auc": m_auc(P, w), "ece": m_ece(P, w), "brier": m_brier(P, w),
            "nll": float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))),
            "sensitivity": float(((pred == 1) & (y == 1)).sum() / max(1, (y == 1).sum())),
            "specificity": float(((pred == 0) & (y == 0)).sum() / max(1, (y == 0).sum())),
            "sel80_risk": float((pk != yk).mean()),
            "sel80_sens": float(((pk == 1) & (yk == 1)).sum() / max(1, (yk == 1).sum())),
            "prevalence": float(y.mean()), "n": int(len(y))}


# ---------- load every run ----------
DATA, rows, ood_rows, temps = {}, [], [], []
for R in RUNS:
    tag = R["tag"]
    S = {}
    for pfx in {v[0] for v in VFOLDS.values()} | {"nih_val"}:
        f = P3 / f"suite{tag}__{pfx}.npz"
        if f.exists():
            S[pfx] = dict(np.load(f))
    if "nih_val" not in S or "nih_test" not in S:
        print("skipping", R["run"], "(suite outputs missing)")
        continue
    methods = [m for m in BASE_METHODS if f"z_{m}" in S["nih_test"]]
    Tm = {m: fit_T(S["nih_val"][f"z_{m}"], S["nih_val"]["y"]) for m in methods}
    temps += [{"run": R["run"], "method": m, "T": t} for m, t in Tm.items()]
    for vf, (pfx, sub) in VFOLDS.items():
        if pfx not in S:
            continue
        d = S[pfx]
        # balanced: paper protocol (1,500/class) for BBBC041; all positives + as many negatives for MP-IDB
        per_class = BALANCED_PER_CLASS if pfx == "bbbc041_all" else int(np.bincount(d["y"].astype(int)).min())
        idx = balanced_idx(d["y"], per_class, SUBSAMPLE_SEED) if sub == "bal" else np.arange(len(d["y"]))
        y = d["y"][idx].astype(int)
        g = d["group"][idx] if "group" in d else None
        for m in methods:
            if f"z_{m}" not in d:
                continue
            for name, z in ((m, d[f"z_{m}"][idx]), (m + "+TS", d[f"z_{m}"][idx] / Tm[m])):
                P = prep(z, y, g)
                DATA[(R["run"], vf, name)] = P
                rows.append({"run": R["run"], "split": R["split"], "seed": R["seed"], "fold": vf, "method": name,
                             **full_metrics(P)})
        # OOD: NIH test (in-domain) vs this external fold, natural prevalence only
        if sub == "all" and vf != "nih_test":
            din, dout = S["nih_test"], d
            scores = {k[4:]: (din[k], dout[k]) for k in din if k.startswith("ood_") and k in dout}
            for m in ("softmax", "mc_dropout", "edl", "evical_net", "avg_fusion"):
                if f"z_{m}" in din and f"z_{m}" in dout:
                    pin, pout = sigmoid(din[f"z_{m}"].astype(float)), sigmoid(dout[f"z_{m}"].astype(float))
                    H = lambda p: -(np.clip(p, 1e-12, 1) * np.log(np.clip(p, 1e-12, 1))   # noqa: E731
                                    + np.clip(1 - p, 1e-12, 1) * np.log(np.clip(1 - p, 1e-12, 1)))
                    scores[f"entropy_{m}"] = (H(pin), H(pout))
            for k, (a, b) in scores.items():
                yy = np.r_[np.zeros(len(a)), np.ones(len(b))]
                Pq = prep(np.r_[a, b].astype(np.float64), yy.astype(int), None)
                ood_rows.append({"run": R["run"], "fold": vf, "score": k, "auroc": m_auc(Pq, np.ones(len(yy)))})

rng = np.random.default_rng(0)
per_run = pd.DataFrame(rows)
per_run.to_csv(AGG / "per_run_metrics.csv", index=False)
pd.DataFrame(temps).to_csv(AGG / "temperatures.csv", index=False)
n_runs = per_run.run.nunique()
print(f"{n_runs} runs | folds: {sorted(per_run.fold.unique())}")
print("\nFitted temperatures (median over runs; T>1 means the raw model was over-confident on NIH validation):")
print(pd.DataFrame(temps).groupby("method").T.median().round(2).to_string())

# ---------- 1. mean ± SD ----------
KEY = ["accuracy", "auc", "ece", "brier", "nll", "sensitivity", "specificity", "sel80_risk", "sel80_sens"]
per_run.groupby(["fold", "method"])[KEY].agg(["mean", "std"]).to_csv(AGG / "summary_mean_sd.csv")


def table(fold, methods=CONTENDERS, metrics=("accuracy", "auc", "ece", "brier", "sensitivity", "specificity", "sel80_risk")):
    sub = per_run[(per_run.fold == fold) & per_run.method.isin(methods)]
    g = sub.groupby("method")[list(metrics)]
    m, s = g.mean(), g.std().fillna(0)
    t = pd.DataFrame({k: [f"{a:.3f} ± {b:.3f}" for a, b in zip(m[k], s[k])] for k in metrics}, index=m.index)
    return t.loc[[x for x in methods if x in t.index]].rename(index=nice)


for vf in VFOLDS:
    if (per_run.fold == vf).any():
        fr = per_run[per_run.fold == vf]
        nlab = f"{fr.n.min()}" if fr.n.min() == fr.n.max() else f"{fr.n.min()}-{fr.n.max()}"
        print(f"\n=== {vf}: n={nlab}, prevalence={fr.prevalence.mean():.3f}, mean ± SD over "
              f"{per_run[per_run.fold == vf].run.nunique()} runs ===")
        display(table(vf))

# ---------- 2. win counts among contenders ----------
try:
    wins = []
    for (rid, vf), g in per_run[per_run.method.isin(CONTENDERS)].groupby(["run", "fold"]):
        g = g.set_index("method")
        for metric, best in (("ece", g.ece.idxmin()), ("brier", g.brier.idxmin()), ("auc", g.auc.idxmax())):
            wins.append({"fold": vf, "metric": metric, "winner": nice(best)})
    wins = pd.DataFrame(wins).groupby(["fold", "metric", "winner"]).size().rename("runs_won").reset_index()
    wins.to_csv(AGG / "win_counts.csv", index=False)
    print("\n=== Runs won (best ECE / Brier / AUC among the contenders) ===")
    display(wins.pivot_table(index=["fold", "metric"], columns="winner", values="runs_won", fill_value=0).astype(int))
except Exception:
    print("\n!!! section failed (others continue):", '2. win counts among contenders')
    traceback.print_exc()

# ---------- 3. split vs seed variability ----------
try:
    if per_run.split.nunique() > 1 and per_run.seed.nunique() > 1:
        vd = []
        for (vf, m), g in per_run[per_run.method.isin(["softmax", "edl", "evical_net", "softmax+TS", "softmax_aug"])] \
                .groupby(["fold", "method"]):
            for metric in ("ece", "auc"):
                vd.append({"fold": vf, "method": nice(m), "metric": metric,
                           "sd_splits": g.groupby("split")[metric].mean().std(),
                           "sd_seeds": g.groupby("seed")[metric].mean().std(), "sd_total": g[metric].std()})
        vd = pd.DataFrame(vd)
        vd.to_csv(AGG / "variance_split_vs_seed.csv", index=False)
        print("\n=== Variability: SD of split means vs seed means (ECE) ===")
        display(vd[vd.metric == "ece"].pivot_table(index="fold", columns="method", values=["sd_splits", "sd_seeds"]).round(3))
except Exception:
    print("\n!!! section failed (others continue):", '3. split vs seed variability')
    traceback.print_exc()

# ---------- 4. paired comparisons, hierarchical bootstrap (runs x clusters), shared resamples ----------
try:
    COMPARE = [("edl", "softmax"), ("evical_net", "edl"), ("evical_net", "avg_fusion"), ("softmax+TS", "softmax"),
               ("edl", "softmax+TS"), ("softmax_aug", "softmax"), ("edl_aug", "edl"), ("edl+TS", "softmax+TS")]
    paired = []
    for vf in VFOLDS:
        runs_f = sorted(per_run[per_run.fold == vf].run.unique())
        if not runs_f:
            continue
        comps = [(a, b) for a, b in COMPARE if all((r, vf, a) in DATA and (r, vf, b) in DATA for r in runs_f)]
        if not comps:
            continue
        # each run has its own cells/clusters (the NIH test set differs between splits)
        RC = {}
        for r in runs_f:
            Pr = DATA[(r, vf, comps[0][0])]
            RC[r] = (Pr["codes"], int(Pr["codes"].max()) + 1, len(Pr["y"]))
        n_max = max(v[2] for v in RC.values())
        unit = "cluster" if any(v[1] < v[2] for v in RC.values()) else "cell"
        B = B_BOOT_NAT if n_max > 20000 else B_BOOT
        obs = {(a, b, mt): np.array([MFN[mt](DATA[(r, vf, a)], np.ones(RC[r][2])) - MFN[mt](DATA[(r, vf, b)], np.ones(RC[r][2]))
                                     for r in runs_f]) for a, b in comps for mt in MFN}
        boot = {key: np.empty(B) for key in obs}
        for i in range(B):
            rs = rng.choice(len(runs_f), size=len(runs_f), replace=True)
            acc = {key: [] for key in obs}
            for k in rs:
                r = runs_f[k]
                codes, K, _ = RC[r]
                w = np.bincount(rng.integers(0, K, K), minlength=K)[codes].astype(float)
                if w.sum() == 0:
                    continue
                cache = {}
                for (a, b, mt) in obs:
                    for mm in (a, b):
                        if (mm, mt) not in cache:
                            cache[(mm, mt)] = MFN[mt](DATA[(r, vf, mm)], w)
                    acc[(a, b, mt)].append(cache[(a, mt)] - cache[(b, mt)])
            for key in obs:
                boot[key][i] = np.nanmean(acc[key]) if acc[key] else np.nan
        for (a, b, mt), dlt in obs.items():
            lo, hi = np.nanpercentile(boot[(a, b, mt)], [2.5, 97.5])
            better = dlt < 0 if mt in ("ece", "brier") else dlt > 0
            paired.append({"fold": vf, "comparison": f"{nice(a)} − {nice(b)}", "metric": mt, "runs": len(runs_f),
                           "mean_delta": dlt.mean(), "ci95_lo": lo, "ci95_hi": hi,
                           "significant": not (lo <= 0 <= hi), "runs_A_better": f"{int(better.sum())}/{len(runs_f)}",
                           "resampling": f"run x {unit}"})
    paired = pd.DataFrame(paired)
    paired.to_csv(AGG / "paired_deltas_hierarchical_bootstrap.csv", index=False)
    print("\n=== Paired differences A − B (lower ECE/Brier better, higher AUC better); CI = run x cluster bootstrap ===")
    for vf in paired.fold.unique():
        print(f"\n--- {vf} ---")
        display(paired[paired.fold == vf].drop(columns=["fold"]).round(4))
except Exception:
    print("\n!!! section failed (others continue):", '4. paired comparisons, hierarchical bootstrap (runs x clusters), shared resamples')
    traceback.print_exc()

# ---------- 5. seed ensembles (k = number of training seeds per split) ----------
try:
    ens = []
    for vf in VFOLDS:
        for m in ("softmax", "avg_fusion", "edl", "evical_net", "softmax_aug"):
            for sp, g in per_run[(per_run.fold == vf) & (per_run.method == m)].groupby("split"):
                rids = list(g.run)
                if len(rids) < 2 or not all((r, vf, m) in DATA for r in rids):
                    continue
                ys = [DATA[(r, vf, m)]["y"] for r in rids]
                if not all((yy == ys[0]).all() for yy in ys):
                    continue
                p = np.mean([DATA[(r, vf, m)]["p1"] for r in rids], 0)
                z = np.log(np.clip(p, 1e-300, 1)) - np.log(np.clip(1 - p, 1e-300, 1))
                P = prep(z, ys[0], None)
                fm = full_metrics(P)
                ens.append({"fold": vf, "method": nice(m), "split": sp, "k": len(rids),
                            "ens_ece": fm["ece"], "single_ece_mean": g.ece.mean(),
                            "ens_auc": fm["auc"], "single_auc_mean": g.auc.mean(), "ens_brier": fm["brier"],
                            "single_brier_mean": g.brier.mean()})
    if ens:
        ens = pd.DataFrame(ens)
        ens.to_csv(AGG / "seed_ensembles.csv", index=False)
        print("\n=== Seed ensembles vs the average single model (mean over splits) ===")
        display(ens.groupby(["fold", "method"])[["k", "ens_ece", "single_ece_mean", "ens_auc", "single_auc_mean",
                                                 "ens_brier", "single_brier_mean"]].mean().round(3))
except Exception:
    print("\n!!! section failed (others continue):", '5. seed ensembles (k = number of training seeds per split)')
    traceback.print_exc()

# ---------- 6. OOD ----------
try:
    ood = pd.DataFrame(ood_rows)
    if len(ood):
        ood.to_csv(AGG / "ood_per_run.csv", index=False)
        o = ood.groupby(["fold", "score"]).auroc.agg(["mean", "std"]).round(3)
        o.to_csv(AGG / "ood_mean_sd.csv")
        print("\n=== OOD AUROC: NIH test (in-domain) vs external cells; mean ± SD over runs ===")
        display(ood.groupby(["score", "fold"]).auroc.mean().unstack().round(3))
        ow = ood.loc[ood.groupby(["run", "fold"]).auroc.idxmax()].groupby(["fold", "score"]).size().rename("runs_won")
        print("Best OOD score per run (runs won):")
        display(ow.unstack(fill_value=0))
except Exception:
    print("\n!!! section failed (others continue):", '6. OOD')
    traceback.print_exc()

# ---------- 7. MP-IDB rebuilt cohort ----------
try:
    st = HARM / "mpidb_rbc_stats.csv"
    if st.exists():
        print("\n=== Rebuilt MP-IDB cohort (RBC-centred crops) ===")
        display(pd.read_csv(st))
except Exception:
    print("\n!!! section failed (others continue):", '7. MP-IDB rebuilt cohort')
    traceback.print_exc()

# ---------- 8. figure ----------
try:
    FIG_FOLDS = [f for f in ("nih_test", "bbbc041_bal", "bbbc041_nat", "mpidb_legacy", "mpidbx_bal", "mpidbf_bal")
                 if (per_run.fold == f).any()]
    FIG_METHODS = [m for m in CONTENDERS if (per_run.method == m).any()]
    fig, axes = plt.subplots(2, len(FIG_FOLDS), figsize=(4.4 * len(FIG_FOLDS), 7.8), squeeze=False)
    for j, vf in enumerate(FIG_FOLDS):
        sub = per_run[per_run.fold == vf]
        for i, metric in enumerate(("ece", "auc")):
            ax = axes[i, j]
            for k, m in enumerate(FIG_METHODS):
                v = sub[sub.method == m][metric].to_numpy()
                col = "#d62728" if m.startswith("evical") else "#2ca02c" if m.startswith("edl") else "#1f77b4"
                ax.scatter(np.full(len(v), k) + rng.uniform(-0.13, 0.13, len(v)), v, s=12, alpha=0.7, color=col)
                if len(v):
                    ax.hlines(np.mean(v), k - 0.32, k + 0.32, color="k", lw=1.5)
                if vf in PAPER and m in PAPER[vf]:
                    ax.scatter([k], [PAPER[vf][m][0 if metric == "auc" else 1]], marker="x", s=55, color="red", zorder=5)
            ax.set_xticks(range(len(FIG_METHODS)))
            ax.set_xticklabels([nice(m) for m in FIG_METHODS], rotation=65, ha="right", fontsize=7)
            ax.set_title(f"{vf} | {metric.upper()}", fontsize=9)
            ax.grid(alpha=0.3)
    fig.suptitle(f"{n_runs} runs (patient splits x training seeds). Dot = run, bar = mean, red x = manuscript", fontsize=10)
    fig.tight_layout()
    fig.savefig(AGG / "runs_ece_auc.png", dpi=150)
    plt.close(fig)
    print("saved ->", AGG)
except Exception:
    print("\n!!! section failed (others continue):", '8. figure')
    traceback.print_exc()

