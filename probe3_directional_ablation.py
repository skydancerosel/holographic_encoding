#!/usr/bin/env python3
"""
Probe 3 — Directional ablation (full dose-response).

For each task, compute the top-k gradient PCA directions of z, then project them
out of z at inference time and measure accuracy on ALL tasks.

Sweep k = 1, 2, 3, 5, 8, 10, 15, 20, 30, 50, 64 for a complete dose-response.
Also includes cross-ablation: remove TWO tasks' subspaces simultaneously.

Runs on both dual-task and tri-task models, seed 42, WD=1.0.
Evaluates on BOTH train and test splits.

Outputs:
  figABL3_A  — Dose-response: accuracy vs k (per task removed, all tasks measured)
  figABL3_B  — Cross-ablation: remove pairs of subspaces
  figABL3_C  — Selectivity index: (self-damage - collateral) / (self-damage + collateral)
  figABL3_D  — Heatmap: full k × (removed, eval) accuracy matrix
"""

import math, random
from pathlib import Path
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ═══════════════════════════════════════════════════════════════════════════
# Model definitions
# ═══════════════════════════════════════════════════════════════════════════

@dataclass
class MultiTaskConfig:
    P: int = 97; D_MODEL: int = 128; N_LAYERS: int = 2; N_HEADS: int = 4
    D_FF: int = 256; DROPOUT: float = 0.0; TRAIN_FRACTION: float = 0.5
    WEIGHT_DECAY: float = 1.0; SEED: int = 42; ACC_BS: int = 2048

@dataclass
class TriTaskConfig:
    P: int = 97; D_MODEL: int = 128; N_LAYERS: int = 2; N_HEADS: int = 4
    D_FF: int = 256; DROPOUT: float = 0.0; TRAIN_FRACTION: float = 0.5
    WEIGHT_DECAY: float = 1.0; SEED: int = 42; ACC_BS: int = 2048


class MultiTaskTransformer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.tok_emb = nn.Embedding(cfg.P, cfg.D_MODEL)
        self.pos_emb = nn.Parameter(torch.randn(2, cfg.D_MODEL) / math.sqrt(cfg.D_MODEL))
        enc = nn.TransformerEncoderLayer(
            d_model=cfg.D_MODEL, nhead=cfg.N_HEADS,
            dim_feedforward=cfg.D_FF, dropout=cfg.DROPOUT,
            activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(enc, num_layers=cfg.N_LAYERS)
        self.ln = nn.LayerNorm(cfg.D_MODEL)
        self.head_add = nn.Linear(cfg.D_MODEL, cfg.P)
        self.head_mul = nn.Linear(cfg.D_MODEL, cfg.P)

    def forward(self, a, b):
        x = torch.stack([a, b], dim=1)
        h = self.tok_emb(x) + self.pos_emb.unsqueeze(0)
        h = self.encoder(h)
        z = self.ln(h[:, 0, :])
        return self.head_add(z), self.head_mul(z)


class TriTaskTransformer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.tok_emb = nn.Embedding(cfg.P, cfg.D_MODEL)
        self.pos_emb = nn.Parameter(torch.randn(2, cfg.D_MODEL) / math.sqrt(cfg.D_MODEL))
        enc = nn.TransformerEncoderLayer(
            d_model=cfg.D_MODEL, nhead=cfg.N_HEADS,
            dim_feedforward=cfg.D_FF, dropout=cfg.DROPOUT,
            activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(enc, num_layers=cfg.N_LAYERS)
        self.ln = nn.LayerNorm(cfg.D_MODEL)
        self.head_add = nn.Linear(cfg.D_MODEL, cfg.P)
        self.head_mul = nn.Linear(cfg.D_MODEL, cfg.P)
        self.head_sq  = nn.Linear(cfg.D_MODEL, cfg.P)

    def forward(self, a, b):
        x = torch.stack([a, b], dim=1)
        h = self.tok_emb(x) + self.pos_emb.unsqueeze(0)
        h = self.encoder(h)
        z = self.ln(h[:, 0, :])
        return self.head_add(z), self.head_mul(z), self.head_sq(z)


# ═══════════════════════════════════════════════════════════════════════════
# Data
# ═══════════════════════════════════════════════════════════════════════════

def build_dataset(p, frac, seed):
    pairs = [(a, b) for a in range(1, p) for b in range(1, p)]
    rng = random.Random(seed)
    rng.shuffle(pairs)
    n = int(frac * len(pairs))
    return pairs[:n], pairs[n:]


def get_device():
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


# ═══════════════════════════════════════════════════════════════════════════
# Gradient collection & PCA
# ═══════════════════════════════════════════════════════════════════════════

def collect_task_gradients(model, pairs, p, device, task_names, batch_size=512):
    """Compute ∇z L_task for every input, per task."""
    model.eval()
    loss_fn = nn.CrossEntropyLoss(reduction='sum')
    grads = {t: [] for t in task_names}

    for i in range(0, len(pairs), batch_size):
        chunk = pairs[i:i+batch_size]
        ab = torch.tensor(chunk, device=device)
        a, b = ab[:, 0], ab[:, 1]

        x = torch.stack([a, b], dim=1)
        h = model.tok_emb(x) + model.pos_emb.unsqueeze(0)
        h = model.encoder(h)
        z = model.ln(h[:, 0, :])
        z.requires_grad_(True)
        z.retain_grad()

        y_add = (a + b) % p
        y_mul = (a * b) % p

        logits_add = model.head_add(z)
        loss_add = loss_fn(logits_add, y_add)
        g_add = torch.autograd.grad(loss_add, z, retain_graph=True)[0]
        grads["add"].append(g_add.detach().cpu())

        logits_mul = model.head_mul(z)
        loss_mul = loss_fn(logits_mul, y_mul)
        retain = "sq" in task_names
        g_mul = torch.autograd.grad(loss_mul, z, retain_graph=retain)[0]
        grads["mul"].append(g_mul.detach().cpu())

        if "sq" in task_names:
            y_sq = (a * a + b * b) % p
            logits_sq = model.head_sq(z)
            loss_sq = loss_fn(logits_sq, y_sq)
            g_sq = torch.autograd.grad(loss_sq, z)[0]
            grads["sq"].append(g_sq.detach().cpu())

    return {t: torch.cat(grads[t], dim=0) for t in task_names}


def gradient_pca(grad_matrix, k=64):
    """PCA on (N, D) gradient matrix. Returns eigenvalues, eigenvectors (descending)."""
    G = grad_matrix.float()
    G = G - G.mean(dim=0, keepdim=True)
    C = (G.T @ G) / (G.shape[0] - 1)
    evals, evecs = torch.linalg.eigh(C)
    idx = evals.argsort(descending=True)
    evals = evals[idx][:k]
    evecs = evecs[:, idx][:, :k]
    return evals, evecs


# ═══════════════════════════════════════════════════════════════════════════
# Ablation evaluation
# ═══════════════════════════════════════════════════════════════════════════

def build_projector(evecs_dict, remove_tasks, k_per_task):
    """
    Build P_perp = I - V V^T where V spans the union of top-k directions
    from each task in remove_tasks.
    """
    cols = []
    for t in remove_tasks:
        cols.append(evecs_dict[t][:, :k_per_task])
    V = torch.cat(cols, dim=1).float()
    # Orthonormalize the union (may overlap slightly)
    Q, _ = torch.linalg.qr(V)
    P_perp = torch.eye(Q.shape[0]) - Q @ Q.T
    return P_perp, Q.shape[1]  # effective rank removed


def ablate_eval(model, pairs, p, device, task_names, P_perp, batch_size=512):
    """Evaluate all tasks after applying projection P_perp to z."""
    model.eval()
    P_perp_dev = P_perp.to(device)
    correct = {t: 0 for t in task_names}
    total = 0

    with torch.no_grad():
        for i in range(0, len(pairs), batch_size):
            chunk = pairs[i:i+batch_size]
            ab = torch.tensor(chunk, device=device)
            a, b = ab[:, 0], ab[:, 1]

            x = torch.stack([a, b], dim=1)
            h = model.tok_emb(x) + model.pos_emb.unsqueeze(0)
            h = model.encoder(h)
            z = model.ln(h[:, 0, :])
            z_abl = z @ P_perp_dev.T

            y_add = (a + b) % p
            y_mul = (a * b) % p
            correct["add"] += (model.head_add(z_abl).argmax(-1) == y_add).sum().item()
            correct["mul"] += (model.head_mul(z_abl).argmax(-1) == y_mul).sum().item()

            if "sq" in task_names:
                y_sq = (a * a + b * b) % p
                correct["sq"] += (model.head_sq(z_abl).argmax(-1) == y_sq).sum().item()

            total += a.numel()

    return {t: correct[t] / total for t in task_names}


def eval_baseline(model, pairs, p, device, task_names, batch_size=512):
    """Baseline (no ablation) accuracy."""
    model.eval()
    correct = {t: 0 for t in task_names}
    total = 0
    with torch.no_grad():
        for i in range(0, len(pairs), batch_size):
            chunk = pairs[i:i+batch_size]
            ab = torch.tensor(chunk, device=device)
            a, b = ab[:, 0], ab[:, 1]
            if "sq" in task_names:
                la, lm, ls = model(a, b)
                correct["add"] += (la.argmax(-1) == ((a+b) % p)).sum().item()
                correct["mul"] += (lm.argmax(-1) == ((a*b) % p)).sum().item()
                correct["sq"] += (ls.argmax(-1) == ((a*a+b*b) % p)).sum().item()
            else:
                la, lm = model(a, b)
                correct["add"] += (la.argmax(-1) == ((a+b) % p)).sum().item()
                correct["mul"] += (lm.argmax(-1) == ((a*b) % p)).sum().item()
            total += a.numel()
    return {t: correct[t] / total for t in task_names}


# ═══════════════════════════════════════════════════════════════════════════
# Random subspace control
# ═══════════════════════════════════════════════════════════════════════════

def random_ablate_eval(model, pairs, p, device, task_names, k, n_trials=5, batch_size=512):
    """Remove k random directions from z as a control. Average over n_trials."""
    d = 128
    avg = {t: 0.0 for t in task_names}
    for trial in range(n_trials):
        V = torch.randn(d, k)
        Q, _ = torch.linalg.qr(V)
        P_perp = torch.eye(d) - Q @ Q.T
        accs = ablate_eval(model, pairs, p, device, task_names, P_perp, batch_size)
        for t in task_names:
            avg[t] += accs[t]
    return {t: avg[t] / n_trials for t in task_names}


# ═══════════════════════════════════════════════════════════════════════════
# Plotting
# ═══════════════════════════════════════════════════════════════════════════

TASK_COLORS = {"add": "#1f77b4", "mul": "#d62728", "sq": "#2ca02c"}


def plot_dose_response(dose_results, baseline, task_names, model_name, plot_dir,
                       random_ctrl=None):
    """
    figABL3_A: One subplot per removed task. X-axis = k, lines = eval task accuracy.
    """
    removed_tasks = list(dose_results.keys())
    fig, axes = plt.subplots(1, len(removed_tasks), figsize=(6*len(removed_tasks), 5),
                             sharey=True)
    if len(removed_tasks) == 1:
        axes = [axes]

    ks = sorted(dose_results[removed_tasks[0]].keys())

    for ax, t_rem in zip(axes, removed_tasks):
        for t_eval in task_names:
            accs = [dose_results[t_rem][k][t_eval] for k in ks]
            marker = 's' if t_eval == t_rem else 'o'
            lw = 2.5 if t_eval == t_rem else 1.5
            ls = '-' if t_eval == t_rem else '--'
            ax.plot(ks, accs, f'{marker}{ls}', color=TASK_COLORS[t_eval],
                    label=f"eval: {t_eval}" + (" (target)" if t_eval == t_rem else ""),
                    lw=lw, markersize=5)

        # Random control
        if random_ctrl is not None:
            for t_eval in task_names:
                ctrl_accs = [random_ctrl[k][t_eval] for k in ks]
                ax.plot(ks, ctrl_accs, ':', color=TASK_COLORS[t_eval], alpha=0.4, lw=1)

        ax.axhline(1/97, color="gray", ls=":", alpha=0.5)
        ax.set_xlabel("k (dims removed)")
        ax.set_ylabel("Accuracy")
        ax.set_title(f"Remove {t_rem} subspace")
        ax.legend(fontsize=8, loc="lower left")
        ax.set_ylim(-0.02, 1.05)

    fig.suptitle(f"Directional Ablation Dose-Response — {model_name}\n"
                 f"(dotted = random subspace control)", fontsize=12)
    fig.tight_layout()
    fig.savefig(plot_dir / f"figABL3_A_{model_name}.png", dpi=150)
    plt.close(fig)
    print(f"  saved figABL3_A_{model_name}")


def plot_cross_ablation(cross_results, baseline, task_names, model_name, plot_dir):
    """figABL3_B: Bar chart — remove pairs of subspaces at k=10."""
    if len(task_names) < 3:
        # For dual-task, cross-ablation = remove both = remove all
        fig, ax = plt.subplots(figsize=(6, 5))
        pair = ("add", "mul")
        key = "add+mul"
        accs = cross_results[key]
        x = np.arange(len(task_names))
        bars = ax.bar(x, [accs[t] for t in task_names],
                      color=[TASK_COLORS[t] for t in task_names])
        for bar, t in zip(bars, task_names):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f"{accs[t]:.3f}", ha="center", fontsize=10)
        ax.set_xticks(x); ax.set_xticklabels(task_names)
        ax.set_ylabel("Accuracy")
        ax.set_title(f"Cross-Ablation: remove add+mul (k=10 each) — {model_name}")
        ax.axhline(1/97, color="gray", ls=":", label="chance")
        ax.set_ylim(0, 1.05)
        ax.legend()
    else:
        pair_keys = sorted(cross_results.keys())
        fig, axes = plt.subplots(1, len(pair_keys), figsize=(5*len(pair_keys), 5),
                                 sharey=True)
        for ax, key in zip(axes, pair_keys):
            accs = cross_results[key]
            x = np.arange(len(task_names))
            bars = ax.bar(x, [accs[t] for t in task_names],
                          color=[TASK_COLORS[t] for t in task_names])
            for bar, t in zip(bars, task_names):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                        f"{accs[t]:.3f}", ha="center", fontsize=9)
            ax.set_xticks(x); ax.set_xticklabels(task_names)
            ax.set_ylabel("Accuracy")
            ax.set_title(f"Remove {key}\n(k=10 each)")
            ax.axhline(1/97, color="gray", ls=":", alpha=0.5)
            ax.set_ylim(0, 1.05)

    fig.suptitle(f"Cross-Ablation — {model_name}", fontsize=13)
    fig.tight_layout()
    fig.savefig(plot_dir / f"figABL3_B_{model_name}.png", dpi=150)
    plt.close(fig)
    print(f"  saved figABL3_B_{model_name}")


def plot_selectivity(dose_results, task_names, model_name, plot_dir):
    """
    figABL3_C: Selectivity index per k.
    SI = (damage_self - mean_collateral) / (damage_self + mean_collateral)
    SI = 1 means perfectly selective, SI = 0 means non-selective.
    """
    removed_tasks = list(dose_results.keys())
    ks = sorted(dose_results[removed_tasks[0]].keys())

    fig, ax = plt.subplots(figsize=(7, 4))
    for t_rem in removed_tasks:
        si_vals = []
        for k in ks:
            accs = dose_results[t_rem][k]
            damage_self = 1.0 - accs[t_rem]
            others = [t for t in task_names if t != t_rem]
            collateral = np.mean([1.0 - accs[t] for t in others])
            if damage_self + collateral > 1e-8:
                si = (damage_self - collateral) / (damage_self + collateral)
            else:
                si = 0.0
            si_vals.append(si)
        ax.plot(ks, si_vals, 'o-', color=TASK_COLORS[t_rem], label=f"remove {t_rem}",
                lw=2, markersize=5)

    ax.axhline(1.0, color="green", ls="--", alpha=0.3, label="perfect selectivity")
    ax.axhline(0.0, color="red", ls="--", alpha=0.3, label="no selectivity")
    ax.set_xlabel("k (dims removed)")
    ax.set_ylabel("Selectivity index")
    ax.set_title(f"Ablation Selectivity — {model_name}")
    ax.legend(fontsize=8)
    ax.set_ylim(-0.1, 1.1)
    fig.tight_layout()
    fig.savefig(plot_dir / f"figABL3_C_{model_name}.png", dpi=150)
    plt.close(fig)
    print(f"  saved figABL3_C_{model_name}")


def plot_heatmap(dose_results, task_names, model_name, plot_dir):
    """figABL3_D: Heatmap — rows = (removed, k), cols = eval task."""
    removed_tasks = list(dose_results.keys())
    ks = sorted(dose_results[removed_tasks[0]].keys())

    row_labels = []
    data = []
    for t_rem in removed_tasks:
        for k in ks:
            row_labels.append(f"rm {t_rem} k={k}")
            data.append([dose_results[t_rem][k][t] for t in task_names])

    data = np.array(data)
    fig, ax = plt.subplots(figsize=(5, max(6, len(row_labels)*0.35)))
    im = ax.imshow(data, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(task_names))); ax.set_xticklabels(task_names)
    ax.set_yticks(range(len(row_labels))); ax.set_yticklabels(row_labels, fontsize=7)
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            ax.text(j, i, f"{data[i,j]:.2f}", ha="center", va="center", fontsize=6)
    plt.colorbar(im, ax=ax, label="accuracy")
    ax.set_title(f"Ablation Heatmap — {model_name}")
    fig.tight_layout()
    fig.savefig(plot_dir / f"figABL3_D_{model_name}.png", dpi=150)
    plt.close(fig)
    print(f"  saved figABL3_D_{model_name}")


# ═══════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════

def run_probe3(model_type, checkpoint_path, model_name, task_names, plot_dir):
    print(f"\n{'='*70}")
    print(f"  Probe 3: {model_name}")
    print(f"{'='*70}")

    device = get_device()
    print(f"Device: {device}")

    data = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    cfg_dict = data["cfg"]
    P = cfg_dict["P"]

    if model_type == "dual":
        cfg = MultiTaskConfig(**{k: cfg_dict[k] for k in MultiTaskConfig.__dataclass_fields__
                                  if k in cfg_dict})
        model = MultiTaskTransformer(cfg)
    else:
        cfg = TriTaskConfig(**{k: cfg_dict[k] for k in TriTaskConfig.__dataclass_fields__
                                if k in cfg_dict})
        model = TriTaskTransformer(cfg)

    final_step, final_state = data["checkpoints"][-1]
    model.load_state_dict(final_state)
    model = model.to(device)
    model.eval()
    print(f"Loaded step {final_step}")

    train_pairs, test_pairs = build_dataset(P, cfg.TRAIN_FRACTION, cfg.SEED)
    all_pairs = train_pairs + test_pairs

    # ── Compute gradient PCA ──────────────────────────────────────────────
    print("\nComputing task-specific gradient PCA on z (full dataset)...")
    grads = collect_task_gradients(model, all_pairs, P, device, task_names)
    evecs_dict = {}
    evals_dict = {}
    for t in task_names:
        evals, evecs = gradient_pca(grads[t], k=64)
        evals_dict[t] = evals
        evecs_dict[t] = evecs
        cum = torch.cumsum(evals, 0) / evals.sum()
        k90 = (cum >= 0.90).nonzero(as_tuple=True)[0][0].item() + 1
        k99 = (cum >= 0.99).nonzero(as_tuple=True)[0][0].item() + 1
        print(f"  {t}: 90% var @ k={k90}, 99% var @ k={k99}")

    # ── Baseline ──────────────────────────────────────────────────────────
    print("\nBaseline accuracy:")
    base_train = eval_baseline(model, train_pairs, P, device, task_names)
    base_test = eval_baseline(model, test_pairs, P, device, task_names)
    for t in task_names:
        print(f"  {t}: train={base_train[t]:.4f}, test={base_test[t]:.4f}")

    # ── Single-task ablation dose-response ────────────────────────────────
    K_VALUES = [1, 2, 3, 5, 8, 10, 15, 20, 30, 50, 64]
    print(f"\nDose-response sweep: k = {K_VALUES}")

    dose_results_test = {t: {} for t in task_names}
    dose_results_train = {t: {} for t in task_names}

    for t_rem in task_names:
        print(f"\n  Removing {t_rem} subspace:")
        for k in K_VALUES:
            P_perp, eff_rank = build_projector(evecs_dict, [t_rem], k)
            acc_test = ablate_eval(model, test_pairs, P, device, task_names, P_perp)
            acc_train = ablate_eval(model, train_pairs, P, device, task_names, P_perp)
            dose_results_test[t_rem][k] = acc_test
            dose_results_train[t_rem][k] = acc_train
            test_str = " | ".join(f"{t}={acc_test[t]:.3f}" for t in task_names)
            print(f"    k={k:3d} (rank removed={eff_rank:3d}): test [{test_str}]")

    # ── Random subspace control ───────────────────────────────────────────
    print("\nRandom subspace control (5 trials each):")
    random_ctrl = {}
    for k in K_VALUES:
        random_ctrl[k] = random_ablate_eval(model, test_pairs, P, device, task_names, k)
        ctrl_str = " | ".join(f"{t}={random_ctrl[k][t]:.3f}" for t in task_names)
        print(f"  k={k:3d}: [{ctrl_str}]")

    # ── Cross-ablation (remove two tasks at once) ─────────────────────────
    print("\nCross-ablation (k=10 per task):")
    cross_results = {}
    from itertools import combinations
    for pair in combinations(task_names, 2):
        key = "+".join(pair)
        P_perp, eff_rank = build_projector(evecs_dict, list(pair), 10)
        accs = ablate_eval(model, test_pairs, P, device, task_names, P_perp)
        cross_results[key] = accs
        acc_str = " | ".join(f"{t}={accs[t]:.3f}" for t in task_names)
        print(f"  remove {key} (rank removed={eff_rank}): [{acc_str}]")

    # Remove ALL tasks
    P_perp, eff_rank = build_projector(evecs_dict, task_names, 10)
    accs = ablate_eval(model, test_pairs, P, device, task_names, P_perp)
    cross_results["all"] = accs
    acc_str = " | ".join(f"{t}={accs[t]:.3f}" for t in task_names)
    print(f"  remove ALL (rank removed={eff_rank}): [{acc_str}]")

    # ── Plots ─────────────────────────────────────────────────────────────
    print("\nGenerating plots...")
    plot_dir.mkdir(exist_ok=True)
    plot_dose_response(dose_results_test, base_test, task_names, model_name, plot_dir,
                       random_ctrl)
    plot_cross_ablation(cross_results, base_test, task_names, model_name, plot_dir)
    plot_selectivity(dose_results_test, task_names, model_name, plot_dir)
    plot_heatmap(dose_results_test, task_names, model_name, plot_dir)

    # ── Summary table ─────────────────────────────────────────────────────
    print(f"\n{'─'*60}")
    print(f"SUMMARY: {model_name}")
    print(f"{'─'*60}")
    print(f"\nSelectivity index (SI) at k=10:")
    for t_rem in task_names:
        accs = dose_results_test[t_rem][10]
        damage_self = 1.0 - accs[t_rem]
        others = [t for t in task_names if t != t_rem]
        collateral = np.mean([1.0 - accs[t] for t in others])
        si = (damage_self - collateral) / (damage_self + collateral) if (damage_self + collateral) > 1e-8 else 0
        print(f"  remove {t_rem}: self_damage={damage_self:.3f}, collateral={collateral:.3f}, SI={si:.3f}")

    print(f"\nCross-ablation at k=10:")
    for key, accs in cross_results.items():
        acc_str = " | ".join(f"{t}={accs[t]:.3f}" for t in task_names)
        print(f"  remove {key}: [{acc_str}]")

    return {
        "dose_test": dose_results_test,
        "dose_train": dose_results_train,
        "random_ctrl": random_ctrl,
        "cross": cross_results,
        "baseline_test": base_test,
        "baseline_train": base_train,
        "evals": evals_dict,
        "evecs": evecs_dict,
    }


def main():
    PLOT_DIR = Path(__file__).parent / "plots_separability"
    SEED = 42
    results = {}

    # Dual-task
    dual_path = Path(__file__).parent / "modadd_modmul" / "results" / f"multitask_s{SEED}.pt"
    if dual_path.exists():
        results["dual"] = run_probe3("dual", dual_path, f"dual_s{SEED}",
                                      ["add", "mul"], PLOT_DIR)

    # Tri-task
    tri_path = Path(__file__).parent / "tri_task" / "results" / f"tritask_wd1_s{SEED}.pt"
    if tri_path.exists():
        results["tri"] = run_probe3("tri", tri_path, f"tri_s{SEED}",
                                     ["add", "mul", "sq"], PLOT_DIR)

    out_path = PLOT_DIR / "probe3_results.pt"
    torch.save(results, out_path)
    print(f"\nSaved all results to {out_path}")


if __name__ == "__main__":
    main()
