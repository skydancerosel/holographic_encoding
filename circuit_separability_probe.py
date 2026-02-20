#!/usr/bin/env python3
"""
Circuit separability probe: Are add/mul/square circuits separable or entangled?

Probe 1 — Subspace overlap via task-specific gradient PCA
  For each task, compute ∇z L_task over the full dataset, PCA the gradient cloud,
  then measure pairwise subspace overlap (principal angles, Grassmann distance).

Probe 2 — Linear probes at each layer
  Train linear classifiers on intermediate activations to predict each task label.
  Shows where each task becomes decodable in the network.

Probe 3 — Directional ablation
  Project out one task's gradient subspace from z, measure accuracy on all tasks.
  Causal test: can you knock out one task without affecting others?

Runs on both dual-task (modadd_modmul) and tri-task models, seed 42, WD=1.0.

Outputs:
  figSEP_A  — Principal angles between task gradient subspaces
  figSEP_B  — Subspace overlap heatmap (cosine² of principal angles)
  figSEP_C  — Linear probe accuracy per layer per task
  figSEP_D  — Directional ablation: accuracy after projecting out each task's subspace
  figSEP_E  — Gradient variance explained (eigenspectrum per task)
"""

import math, sys, random
from pathlib import Path
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ═══════════════════════════════════════════════════════════════════════════
# Model definitions (copied from training scripts to avoid import issues)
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
# Probe 1: Gradient subspace overlap
# ═══════════════════════════════════════════════════════════════════════════

def collect_task_gradients(model, pairs, p, device, task_names, batch_size=512):
    """
    For each task, compute ∇z L_task for every input in pairs.
    Returns dict: task_name -> (N, D_MODEL) gradient matrix.
    """
    model.eval()
    loss_fn = nn.CrossEntropyLoss(reduction='sum')
    grads = {t: [] for t in task_names}

    for i in range(0, len(pairs), batch_size):
        chunk = pairs[i:i+batch_size]
        ab = torch.tensor(chunk, device=device)
        a, b = ab[:, 0], ab[:, 1]

        # Forward with hooks to capture z
        x = torch.stack([a, b], dim=1)
        h = model.tok_emb(x) + model.pos_emb.unsqueeze(0)
        h = model.encoder(h)
        z = model.ln(h[:, 0, :])  # (batch, 128)
        z.requires_grad_(True)
        z.retain_grad()

        y_add = (a + b) % p
        y_mul = (a * b) % p

        # Add
        logits_add = model.head_add(z)
        loss_add = loss_fn(logits_add, y_add)
        g_add = torch.autograd.grad(loss_add, z, retain_graph=True)[0]
        grads["add"].append(g_add.detach().cpu())

        # Mul
        logits_mul = model.head_mul(z)
        loss_mul = loss_fn(logits_mul, y_mul)
        g_mul = torch.autograd.grad(loss_mul, z, retain_graph=True)[0]
        grads["mul"].append(g_mul.detach().cpu())

        # Sq (tri-task only)
        if "sq" in task_names:
            y_sq = (a * a + b * b) % p
            logits_sq = model.head_sq(z)
            loss_sq = loss_fn(logits_sq, y_sq)
            g_sq = torch.autograd.grad(loss_sq, z)[0]
            grads["sq"].append(g_sq.detach().cpu())

    return {t: torch.cat(grads[t], dim=0) for t in task_names}


def gradient_pca(grad_matrix, k=20):
    """PCA on (N, D) gradient matrix. Returns eigenvalues, eigenvectors."""
    G = grad_matrix.float()
    G = G - G.mean(dim=0, keepdim=True)
    # Covariance
    C = (G.T @ G) / (G.shape[0] - 1)
    evals, evecs = torch.linalg.eigh(C)
    # Sort descending
    idx = evals.argsort(descending=True)
    evals = evals[idx][:k]
    evecs = evecs[:, idx][:, :k]
    return evals, evecs


def principal_angles(U, V):
    """
    Compute principal angles between subspaces spanned by columns of U and V.
    U: (D, k1), V: (D, k2). Returns angles in radians.
    """
    # QR to ensure orthonormality
    Q_U, _ = torch.linalg.qr(U.float())
    Q_V, _ = torch.linalg.qr(V.float())
    # SVD of Q_U^T @ Q_V
    M = Q_U.T @ Q_V
    _, sigmas, _ = torch.linalg.svd(M)
    # Clamp for numerical stability
    sigmas = sigmas.clamp(-1.0, 1.0)
    angles = torch.acos(sigmas)
    return angles


def grassmann_distance(U, V):
    """Grassmann distance = sqrt(sum of squared principal angles)."""
    angles = principal_angles(U, V)
    return torch.sqrt((angles ** 2).sum()).item()


def subspace_overlap_matrix(U, V):
    """Cosine² of principal angles — measures overlap per dimension."""
    angles = principal_angles(U, V)
    return torch.cos(angles) ** 2


# ═══════════════════════════════════════════════════════════════════════════
# Probe 2: Linear probes at each layer
# ═══════════════════════════════════════════════════════════════════════════

def collect_layer_activations(model, pairs, p, device, batch_size=512):
    """
    Extract activations at: embedding, layer0, layer1, z (post-LN).
    Returns dict of layer_name -> (N, D_MODEL) activations.
    """
    model.eval()
    acts = {"emb": [], "layer0": [], "layer1": [], "z": []}

    # Register hooks
    hook_handles = []
    layer_outputs = {}

    def make_hook(name):
        def hook_fn(module, inp, out):
            layer_outputs[name] = out.detach()
        return hook_fn

    hook_handles.append(model.encoder.layers[0].register_forward_hook(make_hook("layer0")))
    hook_handles.append(model.encoder.layers[1].register_forward_hook(make_hook("layer1")))

    with torch.no_grad():
        for i in range(0, len(pairs), batch_size):
            chunk = pairs[i:i+batch_size]
            ab = torch.tensor(chunk, device=device)
            a, b = ab[:, 0], ab[:, 1]

            # Manual forward to capture embedding
            x = torch.stack([a, b], dim=1)
            h_emb = model.tok_emb(x) + model.pos_emb.unsqueeze(0)
            acts["emb"].append(h_emb[:, 0, :].cpu())

            # Full forward triggers hooks
            _ = model(a, b)

            acts["layer0"].append(layer_outputs["layer0"][:, 0, :].cpu())
            acts["layer1"].append(layer_outputs["layer1"][:, 0, :].cpu())

            # z = LN(layer1 output[:, 0, :])
            z = model.ln(layer_outputs["layer1"][:, 0, :])
            acts["z"].append(z.cpu())

    for h in hook_handles:
        h.remove()

    return {k: torch.cat(v, dim=0) for k, v in acts.items()}


def train_linear_probe(X, y, n_classes, epochs=200, lr=1e-2, wd=1e-3):
    """Train a linear probe on (X, y). Returns test accuracy (80/20 split)."""
    N = X.shape[0]
    perm = torch.randperm(N)
    split = int(0.8 * N)
    X_tr, X_te = X[perm[:split]], X[perm[split:]]
    y_tr, y_te = y[perm[:split]], y[perm[split:]]

    probe = nn.Linear(X.shape[1], n_classes)
    opt = torch.optim.AdamW(probe.parameters(), lr=lr, weight_decay=wd)
    loss_fn = nn.CrossEntropyLoss()

    for epoch in range(epochs):
        probe.train()
        logits = probe(X_tr)
        loss = loss_fn(logits, y_tr)
        opt.zero_grad()
        loss.backward()
        opt.step()

    probe.eval()
    with torch.no_grad():
        acc = (probe(X_te).argmax(dim=-1) == y_te).float().mean().item()
    return acc


# ═══════════════════════════════════════════════════════════════════════════
# Probe 3: Directional ablation
# ═══════════════════════════════════════════════════════════════════════════

def ablate_and_eval(model, pairs, p, device, task_names, subspace_vecs,
                    ablate_name, k_ablate=10, batch_size=512):
    """
    Project out the top-k directions of `ablate_name`'s gradient subspace from z,
    then evaluate all tasks. Returns dict task_name -> accuracy.
    """
    model.eval()
    # Build projection matrix: P_perp = I - V V^T
    V = subspace_vecs[ablate_name][:, :k_ablate].float()  # (D, k)
    V, _ = torch.linalg.qr(V)  # ensure orthonormal
    P_perp = torch.eye(V.shape[0]) - V @ V.T  # (D, D)
    P_perp = P_perp.to(device)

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

            # Ablate: project out target subspace
            z_ablated = z @ P_perp.T

            y_add = (a + b) % p
            y_mul = (a * b) % p

            correct["add"] += (model.head_add(z_ablated).argmax(-1) == y_add).sum().item()
            correct["mul"] += (model.head_mul(z_ablated).argmax(-1) == y_mul).sum().item()

            if "sq" in task_names:
                y_sq = (a * a + b * b) % p
                correct["sq"] += (model.head_sq(z_ablated).argmax(-1) == y_sq).sum().item()

            total += a.numel()

    return {t: correct[t] / total for t in task_names}


# ═══════════════════════════════════════════════════════════════════════════
# Plotting
# ═══════════════════════════════════════════════════════════════════════════

TASK_COLORS = {"add": "#1f77b4", "mul": "#d62728", "sq": "#2ca02c"}

def plot_principal_angles(angles_dict, task_names, model_name, plot_dir):
    """figSEP_A: Principal angles between each pair of task gradient subspaces."""
    pairs_list = [(t1, t2) for i, t1 in enumerate(task_names)
                  for t2 in task_names[i+1:]]
    fig, axes = plt.subplots(1, len(pairs_list), figsize=(5*len(pairs_list), 4))
    if len(pairs_list) == 1:
        axes = [axes]

    for ax, (t1, t2) in zip(axes, pairs_list):
        key = f"{t1}_vs_{t2}"
        angles_deg = np.degrees(angles_dict[key].numpy())
        ax.bar(range(len(angles_deg)), angles_deg, color="#555")
        ax.axhline(90, color="red", ls="--", alpha=0.5, label="orthogonal")
        ax.axhline(0, color="green", ls="--", alpha=0.5, label="aligned")
        ax.set_xlabel("Principal angle index")
        ax.set_ylabel("Angle (degrees)")
        ax.set_title(f"{t1} vs {t2}")
        ax.set_ylim(0, 95)
        ax.legend(fontsize=8)

    fig.suptitle(f"Principal Angles Between Task Gradient Subspaces — {model_name}", fontsize=13)
    fig.tight_layout()
    fig.savefig(plot_dir / f"figSEP_A_{model_name}.png", dpi=150)
    plt.close(fig)
    print(f"  saved figSEP_A_{model_name}")


def plot_overlap_heatmap(overlap_dict, task_names, model_name, plot_dir):
    """figSEP_B: Mean cosine² overlap heatmap."""
    n = len(task_names)
    mat = np.eye(n)
    for i, t1 in enumerate(task_names):
        for j, t2 in enumerate(task_names):
            if i < j:
                key = f"{t1}_vs_{t2}"
                val = overlap_dict[key].mean().item()
                mat[i, j] = val
                mat[j, i] = val

    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(mat, cmap="RdYlGn_r", vmin=0, vmax=1)
    ax.set_xticks(range(n)); ax.set_xticklabels(task_names)
    ax.set_yticks(range(n)); ax.set_yticklabels(task_names)
    for i in range(n):
        for j in range(n):
            ax.text(j, i, f"{mat[i,j]:.3f}", ha="center", va="center", fontsize=12)
    plt.colorbar(im, ax=ax, label="mean cos²(principal angle)")
    ax.set_title(f"Subspace Overlap — {model_name}")
    fig.tight_layout()
    fig.savefig(plot_dir / f"figSEP_B_{model_name}.png", dpi=150)
    plt.close(fig)
    print(f"  saved figSEP_B_{model_name}")


def plot_grassmann(grassmann_dict, task_names, model_name, plot_dir):
    """figSEP_B2: Grassmann distances as bar chart."""
    pairs_list = [(t1, t2) for i, t1 in enumerate(task_names)
                  for t2 in task_names[i+1:]]
    labels = [f"{t1} vs {t2}" for t1, t2 in pairs_list]
    dists = [grassmann_dict[f"{t1}_vs_{t2}"] for t1, t2 in pairs_list]

    fig, ax = plt.subplots(figsize=(5, 4))
    bars = ax.bar(labels, dists, color=["#1f77b4", "#d62728", "#2ca02c"][:len(labels)])
    ax.set_ylabel("Grassmann distance (rad)")
    ax.set_title(f"Grassmann Distance — {model_name}")
    for bar, d in zip(bars, dists):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                f"{d:.3f}", ha="center", fontsize=10)
    fig.tight_layout()
    fig.savefig(plot_dir / f"figSEP_B2_{model_name}.png", dpi=150)
    plt.close(fig)
    print(f"  saved figSEP_B2_{model_name}")


def plot_linear_probes(probe_results, task_names, model_name, plot_dir):
    """figSEP_C: Linear probe accuracy per layer per task."""
    layers = list(probe_results.keys())
    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(len(layers))
    width = 0.8 / len(task_names)

    for i, t in enumerate(task_names):
        accs = [probe_results[l][t] for l in layers]
        ax.bar(x + i * width, accs, width, label=t, color=TASK_COLORS[t])

    ax.set_xticks(x + width * (len(task_names)-1) / 2)
    ax.set_xticklabels(layers)
    ax.set_ylabel("Probe accuracy")
    ax.set_ylim(0, 1.05)
    ax.axhline(1/97, color="gray", ls=":", label="chance (1/97)")
    ax.legend()
    ax.set_title(f"Linear Probe Accuracy per Layer — {model_name}")
    fig.tight_layout()
    fig.savefig(plot_dir / f"figSEP_C_{model_name}.png", dpi=150)
    plt.close(fig)
    print(f"  saved figSEP_C_{model_name}")


def plot_ablation(ablation_results, baseline_acc, task_names, model_name, plot_dir):
    """figSEP_D: Directional ablation — accuracy after removing each task's subspace."""
    ablated_tasks = list(ablation_results.keys())
    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(ablated_tasks) + 1)  # +1 for baseline
    width = 0.8 / len(task_names)

    for i, t in enumerate(task_names):
        accs = [baseline_acc[t]] + [ablation_results[at][t] for at in ablated_tasks]
        ax.bar(x + i * width, accs, width, label=f"eval: {t}", color=TASK_COLORS[t])

    ax.set_xticks(x + width * (len(task_names)-1) / 2)
    ax.set_xticklabels(["baseline"] + [f"remove\n{at}" for at in ablated_tasks])
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0, 1.05)
    ax.axhline(1/97, color="gray", ls=":", label="chance")
    ax.legend(loc="upper right")
    ax.set_title(f"Directional Ablation — {model_name}")
    fig.tight_layout()
    fig.savefig(plot_dir / f"figSEP_D_{model_name}.png", dpi=150)
    plt.close(fig)
    print(f"  saved figSEP_D_{model_name}")


def plot_eigenspectrum(evals_dict, task_names, model_name, plot_dir):
    """figSEP_E: Gradient variance explained (eigenspectrum per task)."""
    fig, ax = plt.subplots(figsize=(7, 4))
    for t in task_names:
        ev = evals_dict[t].numpy()
        ev_frac = ev / ev.sum()
        ax.plot(range(1, len(ev)+1), ev_frac, 'o-', label=t, color=TASK_COLORS[t], markersize=4)
    ax.set_xlabel("PC index")
    ax.set_ylabel("Variance fraction")
    ax.set_title(f"Gradient PCA Eigenspectrum — {model_name}")
    ax.legend()
    ax.set_yscale("log")
    fig.tight_layout()
    fig.savefig(plot_dir / f"figSEP_E_{model_name}.png", dpi=150)
    plt.close(fig)
    print(f"  saved figSEP_E_{model_name}")


# ═══════════════════════════════════════════════════════════════════════════
# Main analysis
# ═══════════════════════════════════════════════════════════════════════════

def run_analysis(model_type, checkpoint_path, model_name, task_names, plot_dir):
    print(f"\n{'='*70}")
    print(f"  {model_name}")
    print(f"{'='*70}")

    device = get_device()
    print(f"Device: {device}")

    # Load checkpoint
    print(f"Loading {checkpoint_path.name}...")
    data = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

    # Get final checkpoint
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

    # Load final weights
    final_step, final_state = data["checkpoints"][-1]
    model.load_state_dict(final_state)
    model = model.to(device)
    model.eval()
    print(f"Loaded checkpoint at step {final_step}")

    # Build dataset
    train_pairs, test_pairs = build_dataset(P, cfg.TRAIN_FRACTION, cfg.SEED)
    all_pairs = train_pairs + test_pairs
    print(f"Dataset: {len(all_pairs)} total pairs")

    # ── Probe 1: Gradient subspace overlap ────────────────────────────────
    print("\n--- Probe 1: Gradient subspace overlap ---")
    print("Collecting task-specific gradients on z...")
    grads = collect_task_gradients(model, all_pairs, P, device, task_names)

    K_SUB = 10  # subspace dimension to compare
    evals_dict = {}
    evecs_dict = {}
    for t in task_names:
        print(f"  {t}: gradient shape {grads[t].shape}, computing PCA...")
        evals, evecs = gradient_pca(grads[t], k=20)
        evals_dict[t] = evals
        evecs_dict[t] = evecs
        top3_frac = evals[:3].sum() / evals.sum()
        print(f"    top-3 variance explained: {top3_frac:.4f}")

    # Pairwise comparisons
    angles_dict = {}
    overlap_dict = {}
    grassmann_dict = {}
    task_pairs = [(t1, t2) for i, t1 in enumerate(task_names) for t2 in task_names[i+1:]]

    for t1, t2 in task_pairs:
        key = f"{t1}_vs_{t2}"
        angles = principal_angles(evecs_dict[t1][:, :K_SUB], evecs_dict[t2][:, :K_SUB])
        overlaps = subspace_overlap_matrix(evecs_dict[t1][:, :K_SUB], evecs_dict[t2][:, :K_SUB])
        gdist = grassmann_distance(evecs_dict[t1][:, :K_SUB], evecs_dict[t2][:, :K_SUB])
        angles_dict[key] = angles
        overlap_dict[key] = overlaps
        grassmann_dict[key] = gdist
        print(f"  {key}: Grassmann dist = {gdist:.4f}, "
              f"mean cos² = {overlaps.mean():.4f}, "
              f"min angle = {np.degrees(angles.min().item()):.1f}°, "
              f"max angle = {np.degrees(angles.max().item()):.1f}°")

    # ── Probe 2: Linear probes ────────────────────────────────────────────
    print("\n--- Probe 2: Linear probes at each layer ---")
    print("Collecting activations...")
    acts = collect_layer_activations(model, all_pairs, P, device)

    # Compute labels
    ab = torch.tensor(all_pairs)
    a, b = ab[:, 0], ab[:, 1]
    labels = {
        "add": ((a + b) % P).long(),
        "mul": ((a * b) % P).long(),
    }
    if "sq" in task_names:
        labels["sq"] = ((a * a + b * b) % P).long()

    probe_results = {}
    for layer_name in ["emb", "layer0", "layer1", "z"]:
        X = acts[layer_name].float()
        probe_results[layer_name] = {}
        for t in task_names:
            acc = train_linear_probe(X, labels[t], n_classes=P)
            probe_results[layer_name][t] = acc
            print(f"  {layer_name:8s} → {t}: {acc:.4f}")

    # ── Probe 3: Directional ablation ─────────────────────────────────────
    print("\n--- Probe 3: Directional ablation ---")

    # Baseline accuracy
    baseline_acc = {}
    with torch.no_grad():
        correct = {t: 0 for t in task_names}
        total = 0
        for i in range(0, len(test_pairs), 512):
            chunk = test_pairs[i:i+512]
            ab_t = torch.tensor(chunk, device=device)
            a_t, b_t = ab_t[:, 0], ab_t[:, 1]
            if model_type == "dual":
                logits = model(a_t, b_t)
                correct["add"] += (logits[0].argmax(-1) == ((a_t+b_t) % P)).sum().item()
                correct["mul"] += (logits[1].argmax(-1) == ((a_t*b_t) % P)).sum().item()
            else:
                logits = model(a_t, b_t)
                correct["add"] += (logits[0].argmax(-1) == ((a_t+b_t) % P)).sum().item()
                correct["mul"] += (logits[1].argmax(-1) == ((a_t*b_t) % P)).sum().item()
                correct["sq"] += (logits[2].argmax(-1) == ((a_t*a_t+b_t*b_t) % P)).sum().item()
            total += a_t.numel()
    baseline_acc = {t: correct[t]/total for t in task_names}
    print(f"  Baseline: {baseline_acc}")

    # Ablate each task's subspace and measure all tasks
    ablation_results = {}
    for k_ablate in [5, 10]:
        print(f"\n  k_ablate = {k_ablate}:")
        for t_remove in task_names:
            accs = ablate_and_eval(model, test_pairs, P, device, task_names,
                                   evecs_dict, t_remove, k_ablate=k_ablate)
            key = f"{t_remove}_k{k_ablate}"
            ablation_results[key] = accs
            print(f"    remove {t_remove} top-{k_ablate}: {accs}")

    # ── Plots ─────────────────────────────────────────────────────────────
    print("\n--- Generating plots ---")
    plot_dir.mkdir(exist_ok=True)
    plot_principal_angles(angles_dict, task_names, model_name, plot_dir)
    plot_overlap_heatmap(overlap_dict, task_names, model_name, plot_dir)
    plot_grassmann(grassmann_dict, task_names, model_name, plot_dir)
    plot_linear_probes(probe_results, task_names, model_name, plot_dir)
    plot_eigenspectrum(evals_dict, task_names, model_name, plot_dir)

    # Ablation plot (use k=10)
    abl_k10 = {t: ablation_results[f"{t}_k10"] for t in task_names}
    plot_ablation(abl_k10, baseline_acc, task_names, model_name, plot_dir)

    # ── Summary ───────────────────────────────────────────────────────────
    print(f"\n{'─'*50}")
    print(f"SUMMARY: {model_name}")
    print(f"{'─'*50}")
    for t1, t2 in task_pairs:
        key = f"{t1}_vs_{t2}"
        print(f"  {key}: Grassmann={grassmann_dict[key]:.4f}, "
              f"mean_cos²={overlap_dict[key].mean():.4f}")
    print()
    for layer_name in ["emb", "layer0", "layer1", "z"]:
        accs = " | ".join(f"{t}={probe_results[layer_name][t]:.3f}" for t in task_names)
        print(f"  probe@{layer_name:8s}: {accs}")
    print()
    print("  Ablation (k=10):")
    for t_remove in task_names:
        accs = ablation_results[f"{t_remove}_k10"]
        line = " | ".join(f"{t}={accs[t]:.3f}" for t in task_names)
        print(f"    remove {t_remove}: {line}")

    return {
        "angles": angles_dict,
        "overlap": overlap_dict,
        "grassmann": grassmann_dict,
        "evals": evals_dict,
        "evecs": evecs_dict,
        "probes": probe_results,
        "ablation": ablation_results,
        "baseline": baseline_acc,
    }


def main():
    PLOT_DIR = Path(__file__).parent / "plots_separability"
    SEED = 42

    results = {}

    # Dual-task: modadd_modmul, WD=1.0, seed 42
    dual_path = Path(__file__).parent / "modadd_modmul" / "results" / f"multitask_s{SEED}.pt"
    if dual_path.exists():
        results["dual"] = run_analysis(
            "dual", dual_path, f"dual_s{SEED}",
            ["add", "mul"], PLOT_DIR)
    else:
        print(f"WARNING: {dual_path} not found, skipping dual-task")

    # Tri-task: WD=1.0, seed 42
    tri_path = Path(__file__).parent / "tri_task" / "results" / f"tritask_wd1_s{SEED}.pt"
    if tri_path.exists():
        results["tri"] = run_analysis(
            "tri", tri_path, f"tri_s{SEED}",
            ["add", "mul", "sq"], PLOT_DIR)
    else:
        print(f"WARNING: {tri_path} not found, skipping tri-task")

    # Save results
    out_path = PLOT_DIR / "separability_results.pt"
    torch.save(results, out_path)
    print(f"\nSaved all results to {out_path}")


if __name__ == "__main__":
    main()
