#!/usr/bin/env python3
"""
Compare trajectory PCA directions (weight space) with task-specific structure.

Two analyses:

1. Per-PC task accuracy: Reconstruct the model using ONLY PC_i (one at a time)
   and measure per-task accuracy. If PC_i is task-specific, it should boost
   one task more than others.

2. Cumulative reconstruction: Build up the model PC by PC (PC1, then PC1+2, etc.)
   and track when each task's accuracy recovers. If tasks occupy different PCs,
   they should recover at different k values.

3. PC-removal: Remove one PC at a time from the full reconstruction and measure
   which task drops. Complementary to analysis 1.

4. Activation-space footprint: For each trajectory PC direction, compute the
   induced change in z-space. Check whether it aligns with the task-specific
   gradient subspaces found in probe 3.

Runs on both dual-task (seed 42, WD=1.0) and tri-task.
"""

import math, sys, random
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
# Parameter utilities
# ═══════════════════════════════════════════════════════════════════════════

def flatten_params(model):
    return torch.cat([p.detach().flatten() for p in model.parameters() if p.requires_grad])


def write_params(model, theta):
    with torch.no_grad():
        offset = 0
        for p in model.parameters():
            if not p.requires_grad:
                continue
            n = p.numel()
            p.copy_(theta[offset:offset+n].view_as(p))
            offset += n


def trajectory_pca(checkpoints, model, top_k=20):
    """PCA on full parameter trajectory (uncentered, delta from init)."""
    thetas = []
    for step, sd in checkpoints:
        model.load_state_dict(sd)
        theta = flatten_params(model).cpu().numpy()
        thetas.append(theta)

    X = np.array(thetas)
    X = X - X[0:1, :]  # delta from init
    X = X[1:, :]        # remove zero row
    # Uncentered — preserves drift direction
    U, S, Vt = np.linalg.svd(X, full_matrices=False)
    eigenvalues = S ** 2 / (len(X) - 1)
    explained = eigenvalues / eigenvalues.sum()
    k = min(top_k, len(S))
    return {
        "components": Vt[:k],   # [k, P]
        "singular": S[:k],
        "explained": explained[:k],
    }


# ═══════════════════════════════════════════════════════════════════════════
# Evaluation
# ═══════════════════════════════════════════════════════════════════════════

@torch.no_grad()
def eval_tasks(model, pairs, p, device, task_names, batch_size=2048):
    model.eval()
    correct = {t: 0 for t in task_names}
    total = 0
    for i in range(0, len(pairs), batch_size):
        chunk = pairs[i:i+batch_size]
        ab = torch.tensor(chunk, device=device)
        a, b = ab[:, 0], ab[:, 1]
        if "sq" in task_names:
            la, lm, ls = model(a, b)
            correct["add"] += (la.argmax(-1) == ((a+b)%p)).sum().item()
            correct["mul"] += (lm.argmax(-1) == ((a*b)%p)).sum().item()
            correct["sq"] += (ls.argmax(-1) == ((a*a+b*b)%p)).sum().item()
        else:
            la, lm = model(a, b)
            correct["add"] += (la.argmax(-1) == ((a+b)%p)).sum().item()
            correct["mul"] += (lm.argmax(-1) == ((a*b)%p)).sum().item()
        total += a.numel()
    return {t: correct[t]/total for t in task_names}


# ═══════════════════════════════════════════════════════════════════════════
# Activation-space footprint of trajectory PCs
# ═══════════════════════════════════════════════════════════════════════════

def compute_z_jacobian(model, pairs, p, device, batch_size=512):
    """
    Compute ∂z/∂θ averaged over inputs, using finite differences.
    This is expensive, so instead we use a smarter approach:

    For each trajectory PC direction v_i, perturb θ → θ + ε*v_i,
    measure the change in z for all inputs, and get the "z-footprint"
    of that PC.
    """
    pass  # We'll use the direct perturbation approach below


def pc_z_footprint(model, theta_final, pc_direction, pairs, p, device,
                   epsilon=1e-3, batch_size=512):
    """
    Compute the change in z induced by perturbing weights along pc_direction.
    Returns mean |Δz| per dimension: shape (128,).
    """
    model.eval()
    theta_plus = theta_final + epsilon * pc_direction
    theta_minus = theta_final - epsilon * pc_direction

    dz_accum = torch.zeros(128)
    total = 0

    for i in range(0, len(pairs), batch_size):
        chunk = pairs[i:i+batch_size]
        ab = torch.tensor(chunk, device=device)
        a, b = ab[:, 0], ab[:, 1]

        # z at theta_final + epsilon * v
        write_params(model, theta_plus.to(device))
        x = torch.stack([a, b], dim=1)
        h = model.tok_emb(x) + model.pos_emb.unsqueeze(0)
        h = model.encoder(h)
        z_plus = model.ln(h[:, 0, :]).cpu()

        # z at theta_final - epsilon * v
        write_params(model, theta_minus.to(device))
        x = torch.stack([a, b], dim=1)
        h = model.tok_emb(x) + model.pos_emb.unsqueeze(0)
        h = model.encoder(h)
        z_minus = model.ln(h[:, 0, :]).cpu()

        dz = (z_plus - z_minus) / (2 * epsilon)  # (batch, 128)
        dz_accum += dz.abs().sum(dim=0)
        total += dz.shape[0]

    # Restore original weights
    write_params(model, theta_final.to(device))
    return dz_accum / total  # mean |∂z/∂(ε*v)| per z-dimension


def task_gradient_pca(model, pairs, p, device, task_names, batch_size=512):
    """Compute task-specific gradient PCA on z (reused from probe 3)."""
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

    grad_cat = {t: torch.cat(grads[t], dim=0) for t in task_names}

    # PCA each
    evecs = {}
    for t in task_names:
        G = grad_cat[t].float()
        G = G - G.mean(dim=0, keepdim=True)
        C = (G.T @ G) / (G.shape[0] - 1)
        evals, ec = torch.linalg.eigh(C)
        idx = evals.argsort(descending=True)
        evecs[t] = ec[:, idx][:, :20]  # top-20

    return evecs


# ═══════════════════════════════════════════════════════════════════════════
# Plotting
# ═══════════════════════════════════════════════════════════════════════════

TASK_COLORS = {"add": "#1f77b4", "mul": "#d62728", "sq": "#2ca02c"}


def plot_single_pc_accuracy(results, task_names, model_name, plot_dir):
    """figPC_A: Bar chart — accuracy when reconstructing from each single PC."""
    pcs = sorted(results.keys())
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(pcs))
    width = 0.8 / len(task_names)

    for i, t in enumerate(task_names):
        accs = [results[pc][t] for pc in pcs]
        ax.bar(x + i*width, accs, width, label=t, color=TASK_COLORS[t])

    ax.set_xticks(x + width*(len(task_names)-1)/2)
    ax.set_xticklabels([f"PC{pc}" for pc in pcs])
    ax.set_ylabel("Test accuracy")
    ax.set_ylim(0, 1.05)
    ax.axhline(1/97, color="gray", ls=":", alpha=0.5, label="chance")
    ax.legend()
    ax.set_title(f"Per-Task Accuracy from Single Trajectory PC — {model_name}")
    fig.tight_layout()
    fig.savefig(plot_dir / f"figPC_A_{model_name}.png", dpi=150)
    plt.close(fig)
    print(f"  saved figPC_A_{model_name}")


def plot_cumulative_accuracy(results, baseline, task_names, model_name, plot_dir):
    """figPC_B: Line chart — cumulative reconstruction accuracy."""
    ks = sorted(results.keys())
    fig, ax = plt.subplots(figsize=(8, 5))

    for t in task_names:
        accs = [results[k][t] for k in ks]
        ax.plot(ks, accs, 'o-', color=TASK_COLORS[t], label=t, lw=2, markersize=5)
        ax.axhline(baseline[t], color=TASK_COLORS[t], ls=":", alpha=0.3)

    ax.set_xlabel("Number of PCs (cumulative)")
    ax.set_ylabel("Test accuracy")
    ax.set_ylim(0, 1.05)
    ax.axhline(1/97, color="gray", ls=":", alpha=0.3)
    ax.legend()
    ax.set_title(f"Cumulative PC Reconstruction — {model_name}\n(dotted = full model baseline)")
    fig.tight_layout()
    fig.savefig(plot_dir / f"figPC_B_{model_name}.png", dpi=150)
    plt.close(fig)
    print(f"  saved figPC_B_{model_name}")


def plot_pc_removal(results, baseline, task_names, model_name, plot_dir):
    """figPC_C: Accuracy when removing each single PC from the full model."""
    pcs = sorted(results.keys())
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(pcs))
    width = 0.8 / len(task_names)

    for i, t in enumerate(task_names):
        drops = [baseline[t] - results[pc][t] for pc in pcs]
        ax.bar(x + i*width, drops, width, label=f"{t} drop", color=TASK_COLORS[t])

    ax.set_xticks(x + width*(len(task_names)-1)/2)
    ax.set_xticklabels([f"PC{pc}" for pc in pcs])
    ax.set_ylabel("Accuracy DROP from baseline")
    ax.legend()
    ax.set_title(f"Accuracy Drop When Removing Single PC — {model_name}")
    fig.tight_layout()
    fig.savefig(plot_dir / f"figPC_C_{model_name}.png", dpi=150)
    plt.close(fig)
    print(f"  saved figPC_C_{model_name}")


def plot_z_footprint_overlap(overlap_matrix, task_names, pc_labels, model_name, plot_dir):
    """figPC_D: Heatmap — overlap between each trajectory PC's z-footprint and
    each task's gradient subspace."""
    fig, ax = plt.subplots(figsize=(8, 5))
    data = np.array(overlap_matrix)  # (n_pcs, n_tasks)
    im = ax.imshow(data.T, cmap="YlOrRd", aspect="auto", vmin=0)
    ax.set_xticks(range(len(pc_labels)))
    ax.set_xticklabels(pc_labels)
    ax.set_yticks(range(len(task_names)))
    ax.set_yticklabels(task_names)
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            ax.text(i, j, f"{data[i,j]:.3f}", ha="center", va="center", fontsize=9)
    plt.colorbar(im, ax=ax, label="cos²(PC footprint, task subspace)")
    ax.set_xlabel("Trajectory PC")
    ax.set_ylabel("Task gradient subspace")
    ax.set_title(f"Trajectory PC → z-Space Footprint × Task Subspace — {model_name}")
    fig.tight_layout()
    fig.savefig(plot_dir / f"figPC_D_{model_name}.png", dpi=150)
    plt.close(fig)
    print(f"  saved figPC_D_{model_name}")


# ═══════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════

N_PCS = 10  # analyze top 10 trajectory PCs


def run_analysis(model_type, checkpoint_path, model_name, task_names, plot_dir):
    print(f"\n{'='*70}")
    print(f"  {model_name}")
    print(f"{'='*70}")

    device = get_device()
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

    checkpoints = data["checkpoints"]
    init_state = data["init_state"]

    # Theta init and final
    model.load_state_dict(init_state)
    theta_init = flatten_params(model).cpu()

    final_step, final_state = checkpoints[-1]
    model.load_state_dict(final_state)
    theta_final = flatten_params(model).cpu()
    delta = theta_final - theta_init
    print(f"Loaded step {final_step}, P={theta_init.numel()}, ||Δθ||={delta.norm():.2f}")

    train_pairs, test_pairs = build_dataset(P, cfg.TRAIN_FRACTION, cfg.SEED)
    all_pairs = train_pairs + test_pairs

    # Baseline
    model.load_state_dict(final_state)
    model = model.to(device)
    baseline = eval_tasks(model, test_pairs, P, device, task_names)
    print(f"Baseline: {baseline}")

    # ── Trajectory PCA ────────────────────────────────────────────────────
    print(f"\nComputing trajectory PCA ({len(checkpoints)} checkpoints)...")
    if len(checkpoints) > 100:
        idx = np.linspace(0, len(checkpoints)-1, 100, dtype=int)
        ckpts = [checkpoints[i] for i in idx]
    else:
        ckpts = list(checkpoints)

    model_cpu = model.cpu()
    pca = trajectory_pca(ckpts, model_cpu, top_k=N_PCS+1)
    B = torch.from_numpy(pca["components"]).float()  # [k, P]
    print(f"  Variance explained: {[f'{v:.4f}' for v in pca['explained'][:N_PCS]]}")
    cum = np.cumsum(pca["explained"][:N_PCS])
    print(f"  Cumulative: {[f'{c:.4f}' for c in cum]}")

    model = model.to(device)

    # ── Analysis 1: Single-PC reconstruction ──────────────────────────────
    print(f"\n--- Analysis 1: Single-PC reconstruction ---")
    single_pc_results = {}
    for pc_idx in range(1, N_PCS+1):
        v = B[pc_idx-1]  # [P]
        coeff = v @ delta
        delta_recon = coeff * v
        theta_recon = theta_init + delta_recon
        write_params(model, theta_recon.to(device))
        accs = eval_tasks(model, test_pairs, P, device, task_names)
        single_pc_results[pc_idx] = accs
        var_frac = (delta_recon.norm()**2 / delta.norm()**2).item()
        acc_str = " | ".join(f"{t}={accs[t]:.3f}" for t in task_names)
        print(f"  PC{pc_idx} (var={var_frac:.4f}): [{acc_str}]")

    # ── Analysis 2: Cumulative reconstruction ─────────────────────────────
    print(f"\n--- Analysis 2: Cumulative reconstruction ---")
    cumul_results = {}
    for k in range(1, N_PCS+1):
        Bk = B[:k].T  # [P, k]
        coeffs = Bk.T @ delta  # [k]
        delta_recon = Bk @ coeffs
        theta_recon = theta_init + delta_recon
        write_params(model, theta_recon.to(device))
        accs = eval_tasks(model, test_pairs, P, device, task_names)
        cumul_results[k] = accs
        var_frac = (delta_recon.norm()**2 / delta.norm()**2).item()
        acc_str = " | ".join(f"{t}={accs[t]:.3f}" for t in task_names)
        print(f"  PC1-{k} (var={var_frac:.4f}): [{acc_str}]")

    # ── Analysis 3: Single-PC removal ─────────────────────────────────────
    print(f"\n--- Analysis 3: Single-PC removal ---")
    removal_results = {}
    for pc_idx in range(1, N_PCS+1):
        v = B[pc_idx-1]
        coeff = v @ delta
        delta_removed = delta - coeff * v
        theta_recon = theta_init + delta_removed
        write_params(model, theta_recon.to(device))
        accs = eval_tasks(model, test_pairs, P, device, task_names)
        removal_results[pc_idx] = accs
        acc_str = " | ".join(f"{t}={accs[t]:.3f}" for t in task_names)
        drops = " | ".join(f"{t}={baseline[t]-accs[t]:+.3f}" for t in task_names)
        print(f"  Remove PC{pc_idx}: [{acc_str}]  drop: [{drops}]")

    # ── Analysis 4: z-space footprint ─────────────────────────────────────
    print(f"\n--- Analysis 4: Trajectory PC z-footprint vs task subspaces ---")

    # Restore final weights
    write_params(model, theta_final.to(device))

    # Task gradient PCA on z
    print("  Computing task gradient PCA on z...")
    task_evecs = task_gradient_pca(model, all_pairs, P, device, task_names)

    # For each trajectory PC, compute z-footprint and project onto task subspaces
    print("  Computing z-footprint of each trajectory PC...")
    write_params(model, theta_final.to(device))

    overlap_matrix = []  # (n_pcs, n_tasks)
    for pc_idx in range(1, N_PCS+1):
        v_weight = torch.from_numpy(pca["components"][pc_idx-1]).float()
        footprint = pc_z_footprint(model, theta_final, v_weight, all_pairs, P, device)
        # footprint is (128,) — mean |∂z/∂ε| per z-dimension

        # Normalize to unit vector
        fp_norm = footprint / (footprint.norm() + 1e-12)

        # Project onto each task's gradient subspace (top-10 directions)
        row = []
        for t in task_names:
            V_task = task_evecs[t][:, :10].float()  # (128, 10)
            # cos² = ||V_task^T @ fp||² (projection length squared)
            proj = V_task.T @ fp_norm
            cos2 = (proj ** 2).sum().item()
            row.append(cos2)

        overlap_matrix.append(row)
        row_str = " | ".join(f"{t}={row[i]:.3f}" for i, t in enumerate(task_names))
        print(f"    PC{pc_idx} → task subspace cos²: [{row_str}]")

    # ── Plots ─────────────────────────────────────────────────────────────
    print("\n--- Generating plots ---")
    plot_dir.mkdir(exist_ok=True)
    plot_single_pc_accuracy(single_pc_results, task_names, model_name, plot_dir)
    plot_cumulative_accuracy(cumul_results, baseline, task_names, model_name, plot_dir)
    plot_pc_removal(removal_results, baseline, task_names, model_name, plot_dir)
    plot_z_footprint_overlap(overlap_matrix, task_names,
                             [f"PC{i}" for i in range(1, N_PCS+1)],
                             model_name, plot_dir)

    # ── Summary ───────────────────────────────────────────────────────────
    print(f"\n{'─'*60}")
    print(f"SUMMARY: {model_name}")
    print(f"{'─'*60}")

    print(f"\nVariance explained per PC:")
    for i in range(N_PCS):
        print(f"  PC{i+1}: {pca['explained'][i]:.4f} (cum: {sum(pca['explained'][:i+1]):.4f})")

    print(f"\nCumulative reconstruction (key thresholds):")
    for k in [1, 2, 3, 4, 5, 6, 8, 10]:
        if k in cumul_results:
            acc_str = " | ".join(f"{t}={cumul_results[k][t]:.3f}" for t in task_names)
            print(f"  PC1-{k}: [{acc_str}]")

    print(f"\nTrajectory PC → z-footprint → task subspace overlap:")
    header = "     " + "  ".join(f"{t:>6s}" for t in task_names)
    print(header)
    for i, row in enumerate(overlap_matrix):
        vals = "  ".join(f"{v:6.3f}" for v in row)
        print(f"  PC{i+1}: {vals}")

    return {
        "single_pc": single_pc_results,
        "cumulative": cumul_results,
        "removal": removal_results,
        "z_overlap": overlap_matrix,
        "explained": pca["explained"].tolist(),
        "baseline": baseline,
    }


def main():
    PLOT_DIR = Path(__file__).parent / "plots_separability"
    SEED = 42
    results = {}

    dual_path = Path(__file__).parent / "modadd_modmul" / "results" / f"multitask_s{SEED}.pt"
    if dual_path.exists():
        results["dual"] = run_analysis("dual", dual_path, f"dual_s{SEED}",
                                        ["add", "mul"], PLOT_DIR)

    tri_path = Path(__file__).parent / "tri_task" / "results" / f"tritask_wd1_s{SEED}.pt"
    if tri_path.exists():
        results["tri"] = run_analysis("tri", tri_path, f"tri_s{SEED}",
                                       ["add", "mul", "sq"], PLOT_DIR)

    out_path = PLOT_DIR / "pc_vs_task_results.pt"
    torch.save(results, out_path)
    print(f"\nSaved all results to {out_path}")


if __name__ == "__main__":
    main()
