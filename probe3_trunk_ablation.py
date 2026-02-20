#!/usr/bin/env python3
"""
Probe 3b — Trunk-interior directional ablation.

The previous probe only intervened at z (the bottleneck between trunk and heads).
This probe intervenes INSIDE the trunk at multiple sites:

  Site 0: post-embedding (before encoder)
  Site 1: after encoder layer 0 (both token positions)
  Site 2: after encoder layer 0 attention sublayer (before MLP)
  Site 3: after encoder layer 0 MLP sublayer
  Site 4: after encoder layer 1
  Site 5: after encoder layer 1 attention sublayer (before MLP)
  Site 6: after encoder layer 1 MLP sublayer
  Site 7: z (post-LN bottleneck — same as previous probe, for comparison)

At each site, we:
  1. Collect task-specific gradients (∇_h L_task) at that activation
  2. PCA those gradients to find task-specific directions
  3. Project out those directions and resume the forward pass from that point
  4. Measure accuracy on all tasks

This tests whether separability exists inside the trunk or only emerges at the
final bottleneck.

Outputs:
  figTRUNK_A — Selectivity index per site (summary)
  figTRUNK_B — Dose-response per site (detailed)
  figTRUNK_C — Subspace overlap (mean cos²) between tasks at each site
"""

import math, random
from pathlib import Path
from dataclasses import dataclass
from itertools import combinations

import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ═══════════════════════════════════════════════════════════════════════════
# Model & data (same as before)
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
# Manual forward pass with intervention points
# ═══════════════════════════════════════════════════════════════════════════

def manual_encoder_layer_forward(layer, h):
    """
    Manually unroll a TransformerEncoderLayer (norm_first=True) to expose
    the post-attention and post-MLP activations separately.

    norm_first flow:
      h_attn = h + self_attn(norm1(h))
      h_mlp  = h_attn + ff(norm2(h_attn))
    """
    # Self-attention sublayer
    h_normed = layer.norm1(h)
    # PyTorch's MultiheadAttention
    attn_out, _ = layer.self_attn(h_normed, h_normed, h_normed, need_weights=False)
    h_post_attn = h + layer.dropout1(attn_out)

    # MLP/feedforward sublayer
    h_normed2 = layer.norm2(h_post_attn)
    ff_out = layer.linear2(layer.dropout(layer.activation(layer.linear1(h_normed2))))
    h_post_mlp = h_post_attn + layer.dropout2(ff_out)

    return h_post_attn, h_post_mlp


def full_manual_forward(model, a, b, task_names):
    """
    Run the full forward pass manually, returning activations at every site.
    Sites are keyed by name. Each activation has shape (batch, 2, 128) except
    z which is (batch, 128).
    """
    x = torch.stack([a, b], dim=1)
    h = model.tok_emb(x) + model.pos_emb.unsqueeze(0)
    acts = {"emb": h}  # (batch, 2, 128)

    layer0 = model.encoder.layers[0]
    h_post_attn0, h_post_mlp0 = manual_encoder_layer_forward(layer0, h)
    acts["L0_attn"] = h_post_attn0
    acts["L0"] = h_post_mlp0

    layer1 = model.encoder.layers[1]
    h_post_attn1, h_post_mlp1 = manual_encoder_layer_forward(layer1, h_post_mlp0)
    acts["L1_attn"] = h_post_attn1
    acts["L1"] = h_post_mlp1

    z = model.ln(h_post_mlp1[:, 0, :])
    acts["z"] = z

    return acts


def forward_from_site(model, h_intervened, site_name, task_names):
    """
    Given an intervened activation at `site_name`, resume the forward pass
    from that point and return task logits.

    For sequence-level sites (emb, L0_attn, L0, L1_attn, L1), h has shape (batch, 2, 128).
    For z, h has shape (batch, 128).
    """
    if site_name == "z":
        # Already at bottleneck — just apply heads
        logits = [model.head_add(h_intervened), model.head_mul(h_intervened)]
        if hasattr(model, 'head_sq'):
            logits.append(model.head_sq(h_intervened))
        return logits

    h = h_intervened

    # Resume from the right point
    if site_name == "emb":
        # Run through layer0 fully, then layer1 fully
        _, h = manual_encoder_layer_forward(model.encoder.layers[0], h)
        _, h = manual_encoder_layer_forward(model.encoder.layers[1], h)
    elif site_name == "L0_attn":
        # Finish layer0's MLP, then run layer1
        layer0 = model.encoder.layers[0]
        h_normed2 = layer0.norm2(h)
        ff_out = layer0.linear2(layer0.dropout(layer0.activation(layer0.linear1(h_normed2))))
        h = h + layer0.dropout2(ff_out)
        _, h = manual_encoder_layer_forward(model.encoder.layers[1], h)
    elif site_name == "L0":
        # Run layer1 fully
        _, h = manual_encoder_layer_forward(model.encoder.layers[1], h)
    elif site_name == "L1_attn":
        # Finish layer1's MLP
        layer1 = model.encoder.layers[1]
        h_normed2 = layer1.norm2(h)
        ff_out = layer1.linear2(layer1.dropout(layer1.activation(layer1.linear1(h_normed2))))
        h = h + layer1.dropout2(ff_out)
    elif site_name == "L1":
        pass  # Already at layer1 output, just need LN + heads

    z = model.ln(h[:, 0, :])
    logits = [model.head_add(z), model.head_mul(z)]
    if hasattr(model, 'head_sq'):
        logits.append(model.head_sq(z))
    return logits


# ═══════════════════════════════════════════════════════════════════════════
# Gradient collection at arbitrary sites
# ═══════════════════════════════════════════════════════════════════════════

def collect_site_gradients(model, pairs, p, device, task_names, site_name,
                           batch_size=512):
    """
    For each task, compute the gradient of that task's loss w.r.t. the activation
    at `site_name`. For sequence-level sites, we flatten both token positions into
    a single vector (batch, 256) to capture full information.
    """
    model.eval()
    loss_fn = nn.CrossEntropyLoss(reduction='sum')
    grads = {t: [] for t in task_names}

    for i in range(0, len(pairs), batch_size):
        chunk = pairs[i:i+batch_size]
        ab = torch.tensor(chunk, device=device)
        a, b = ab[:, 0], ab[:, 1]

        y_add = (a + b) % p
        y_mul = (a * b) % p

        # Run manual forward to get all activations
        with torch.no_grad():
            acts_pre = full_manual_forward(model, a, b, task_names)

        # Detach the target site and make it require grad
        h_site = acts_pre[site_name].detach().clone()
        h_site.requires_grad_(True)

        # Resume forward from this site
        logits = forward_from_site(model, h_site, site_name, task_names)

        # Grad for add
        loss_add = loss_fn(logits[0], y_add)
        g_add = torch.autograd.grad(loss_add, h_site, retain_graph=True)[0]
        if site_name != "z":
            g_add = g_add.reshape(g_add.shape[0], -1)  # flatten (batch, 2, 128) -> (batch, 256)
        grads["add"].append(g_add.detach().cpu())

        # Grad for mul
        loss_mul = loss_fn(logits[1], y_mul)
        retain = "sq" in task_names
        g_mul = torch.autograd.grad(loss_mul, h_site, retain_graph=retain)[0]
        if site_name != "z":
            g_mul = g_mul.reshape(g_mul.shape[0], -1)
        grads["mul"].append(g_mul.detach().cpu())

        # Grad for sq
        if "sq" in task_names:
            y_sq = (a * a + b * b) % p
            loss_sq = loss_fn(logits[2], y_sq)
            g_sq = torch.autograd.grad(loss_sq, h_site)[0]
            g_sq = g_sq.reshape(g_sq.shape[0], -1)
            grads["sq"].append(g_sq.detach().cpu())

    return {t: torch.cat(grads[t], dim=0) for t in task_names}


# ═══════════════════════════════════════════════════════════════════════════
# PCA & subspace analysis
# ═══════════════════════════════════════════════════════════════════════════

def gradient_pca(grad_matrix, k=None):
    G = grad_matrix.float()
    G = G - G.mean(dim=0, keepdim=True)
    d = G.shape[1]
    if k is None:
        k = min(64, d)
    C = (G.T @ G) / (G.shape[0] - 1)
    evals, evecs = torch.linalg.eigh(C)
    idx = evals.argsort(descending=True)
    evals = evals[idx][:k]
    evecs = evecs[:, idx][:, :k]
    return evals, evecs


def principal_angles(U, V):
    Q_U, _ = torch.linalg.qr(U.float())
    Q_V, _ = torch.linalg.qr(V.float())
    M = Q_U.T @ Q_V
    _, sigmas, _ = torch.linalg.svd(M)
    sigmas = sigmas.clamp(-1.0, 1.0)
    return torch.acos(sigmas)


def mean_cos2_overlap(U, V):
    angles = principal_angles(U, V)
    return (torch.cos(angles) ** 2).mean().item()


# ═══════════════════════════════════════════════════════════════════════════
# Ablation at arbitrary sites
# ═══════════════════════════════════════════════════════════════════════════

def build_projector(evecs, k):
    """Build P_perp = I - V V^T for top-k directions."""
    V = evecs[:, :k].float()
    Q, _ = torch.linalg.qr(V)
    P_perp = torch.eye(Q.shape[0]) - Q @ Q.T
    return P_perp


def ablate_at_site_and_eval(model, pairs, p, device, task_names, site_name,
                             P_perp, batch_size=512):
    """
    At `site_name`, apply projection P_perp to the activation, then resume
    forward pass and measure all task accuracies.
    """
    model.eval()
    P_dev = P_perp.to(device)
    correct = {t: 0 for t in task_names}
    total = 0

    with torch.no_grad():
        for i in range(0, len(pairs), batch_size):
            chunk = pairs[i:i+batch_size]
            ab = torch.tensor(chunk, device=device)
            a, b = ab[:, 0], ab[:, 1]

            acts = full_manual_forward(model, a, b, task_names)
            h = acts[site_name]

            if site_name == "z":
                # (batch, 128) — project directly
                h_abl = h @ P_dev.T
            else:
                # (batch, 2, 128) — flatten, project, unflatten
                bs = h.shape[0]
                h_flat = h.reshape(bs, -1)  # (batch, 256)
                h_abl_flat = h_flat @ P_dev.T
                h_abl = h_abl_flat.reshape(bs, 2, -1)

            logits = forward_from_site(model, h_abl, site_name, task_names)

            y_add = (a + b) % p
            y_mul = (a * b) % p
            correct["add"] += (logits[0].argmax(-1) == y_add).sum().item()
            correct["mul"] += (logits[1].argmax(-1) == y_mul).sum().item()
            if "sq" in task_names:
                y_sq = (a * a + b * b) % p
                correct["sq"] += (logits[2].argmax(-1) == y_sq).sum().item()
            total += a.numel()

    return {t: correct[t] / total for t in task_names}


def eval_baseline(model, pairs, p, device, task_names, batch_size=512):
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
# Plotting
# ═══════════════════════════════════════════════════════════════════════════

TASK_COLORS = {"add": "#1f77b4", "mul": "#d62728", "sq": "#2ca02c"}

SITE_ORDER = ["emb", "L0_attn", "L0", "L1_attn", "L1", "z"]
SITE_LABELS = {
    "emb": "Embedding",
    "L0_attn": "L0 post-attn",
    "L0": "L0 post-MLP",
    "L1_attn": "L1 post-attn",
    "L1": "L1 post-MLP",
    "z": "z (bottleneck)",
}


def plot_selectivity_across_sites(si_per_site, task_names, model_name, plot_dir):
    """figTRUNK_A: Selectivity index at k=10 for each site."""
    sites = SITE_ORDER
    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(sites))
    width = 0.8 / len(task_names)

    for i, t in enumerate(task_names):
        vals = [si_per_site[s][t] for s in sites]
        ax.bar(x + i * width, vals, width, label=f"remove {t}",
               color=TASK_COLORS[t], alpha=0.85)

    ax.set_xticks(x + width * (len(task_names)-1) / 2)
    ax.set_xticklabels([SITE_LABELS[s] for s in sites], rotation=25, ha="right")
    ax.set_ylabel("Selectivity index")
    ax.set_ylim(-0.1, 1.15)
    ax.axhline(1.0, color="green", ls="--", alpha=0.3)
    ax.axhline(0.0, color="red", ls="--", alpha=0.3)
    ax.legend()
    ax.set_title(f"Ablation Selectivity Across Trunk Sites — {model_name}\n"
                 f"(k=10, SI=1 → perfectly selective)")
    fig.tight_layout()
    fig.savefig(plot_dir / f"figTRUNK_A_{model_name}.png", dpi=150)
    plt.close(fig)
    print(f"  saved figTRUNK_A_{model_name}")


def plot_dose_response_per_site(dose_per_site, task_names, model_name, plot_dir):
    """figTRUNK_B: Grid of dose-response curves. Rows=sites, cols=removed task."""
    sites = SITE_ORDER
    removed_tasks = task_names
    nrows = len(sites)
    ncols = len(removed_tasks)

    fig, axes = plt.subplots(nrows, ncols, figsize=(5*ncols, 3.5*nrows), sharex=True, sharey=True)
    if nrows == 1:
        axes = axes.reshape(1, -1)
    if ncols == 1:
        axes = axes.reshape(-1, 1)

    ks = sorted(dose_per_site[sites[0]][removed_tasks[0]].keys())

    for row, site in enumerate(sites):
        for col, t_rem in enumerate(removed_tasks):
            ax = axes[row, col]
            for t_eval in task_names:
                accs = [dose_per_site[site][t_rem][k][t_eval] for k in ks]
                marker = 's' if t_eval == t_rem else 'o'
                lw = 2 if t_eval == t_rem else 1
                ls = '-' if t_eval == t_rem else '--'
                ax.plot(ks, accs, f'{marker}{ls}', color=TASK_COLORS[t_eval],
                        lw=lw, markersize=3, label=t_eval if row == 0 else "")
            ax.set_ylim(-0.02, 1.05)
            ax.axhline(1/97, color="gray", ls=":", alpha=0.4)
            if row == 0:
                ax.set_title(f"Remove {t_rem}")
            if col == 0:
                ax.set_ylabel(SITE_LABELS[site], fontsize=9)
            if row == nrows - 1:
                ax.set_xlabel("k")

    axes[0, 0].legend(fontsize=7, loc="lower left")
    fig.suptitle(f"Dose-Response Across Trunk Sites — {model_name}", fontsize=13, y=1.01)
    fig.tight_layout()
    fig.savefig(plot_dir / f"figTRUNK_B_{model_name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved figTRUNK_B_{model_name}")


def plot_overlap_across_sites(overlap_per_site, task_names, model_name, plot_dir):
    """figTRUNK_C: Mean cos² overlap between task pairs at each site."""
    sites = SITE_ORDER
    task_pairs = [(t1, t2) for i, t1 in enumerate(task_names) for t2 in task_names[i+1:]]
    pair_colors = ["#1f77b4", "#d62728", "#2ca02c"]

    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(sites))
    width = 0.8 / len(task_pairs)

    for i, (t1, t2) in enumerate(task_pairs):
        key = f"{t1}_vs_{t2}"
        vals = [overlap_per_site[s][key] for s in sites]
        ax.bar(x + i * width, vals, width, label=f"{t1} vs {t2}",
               color=pair_colors[i % len(pair_colors)], alpha=0.85)

    ax.set_xticks(x + width * (len(task_pairs)-1) / 2)
    ax.set_xticklabels([SITE_LABELS[s] for s in sites], rotation=25, ha="right")
    ax.set_ylabel("Mean cos²(principal angles)")
    ax.set_ylim(0, None)
    ax.legend()
    ax.set_title(f"Gradient Subspace Overlap Across Trunk Sites — {model_name}\n"
                 f"(lower = more separable, k=10 subspaces)")
    fig.tight_layout()
    fig.savefig(plot_dir / f"figTRUNK_C_{model_name}.png", dpi=150)
    plt.close(fig)
    print(f"  saved figTRUNK_C_{model_name}")


# ═══════════════════════════════════════════════════════════════════════════
# Main analysis
# ═══════════════════════════════════════════════════════════════════════════

K_VALUES = [1, 2, 3, 5, 8, 10, 15, 20, 30]
K_SUMMARY = 10  # for selectivity index


def run_trunk_probe(model_type, checkpoint_path, model_name, task_names, plot_dir):
    print(f"\n{'='*70}")
    print(f"  Trunk Probe: {model_name}")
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

    baseline = eval_baseline(model, test_pairs, P, device, task_names)
    print(f"Baseline test: {baseline}")

    # ── Per-site analysis ─────────────────────────────────────────────────
    si_per_site = {}
    dose_per_site = {}
    overlap_per_site = {}

    for site in SITE_ORDER:
        print(f"\n--- Site: {SITE_LABELS[site]} ---")

        # Collect gradients
        print(f"  Collecting task gradients at {site}...")
        grads = collect_site_gradients(model, all_pairs, P, device, task_names, site)
        for t in task_names:
            print(f"    {t}: grad shape {grads[t].shape}")

        # PCA
        evecs = {}
        evals = {}
        for t in task_names:
            ev, ec = gradient_pca(grads[t])
            evals[t] = ev
            evecs[t] = ec

        # Subspace overlap
        task_pairs_list = [(t1, t2) for i, t1 in enumerate(task_names)
                           for t2 in task_names[i+1:]]
        overlap_per_site[site] = {}
        for t1, t2 in task_pairs_list:
            key = f"{t1}_vs_{t2}"
            ov = mean_cos2_overlap(evecs[t1][:, :K_SUMMARY], evecs[t2][:, :K_SUMMARY])
            overlap_per_site[site][key] = ov
            print(f"    overlap {key}: cos²={ov:.4f}")

        # Dose-response ablation
        dose_per_site[site] = {t: {} for t in task_names}
        si_per_site[site] = {}

        for t_rem in task_names:
            for k in K_VALUES:
                P_perp = build_projector(evecs[t_rem], k)
                accs = ablate_at_site_and_eval(
                    model, test_pairs, P, device, task_names, site, P_perp)
                dose_per_site[site][t_rem][k] = accs

            # Print k=10 summary
            a10 = dose_per_site[site][t_rem][K_SUMMARY]
            acc_str = " | ".join(f"{t}={a10[t]:.3f}" for t in task_names)
            print(f"    remove {t_rem} k={K_SUMMARY}: [{acc_str}]")

        # Selectivity index at k=K_SUMMARY
        for t_rem in task_names:
            accs = dose_per_site[site][t_rem][K_SUMMARY]
            damage_self = 1.0 - accs[t_rem]
            others = [t for t in task_names if t != t_rem]
            collateral = np.mean([1.0 - accs[t] for t in others])
            if damage_self + collateral > 1e-8:
                si = (damage_self - collateral) / (damage_self + collateral)
            else:
                si = 0.0
            si_per_site[site][t_rem] = si

        si_str = " | ".join(f"rm {t}={si_per_site[site][t]:.3f}" for t in task_names)
        print(f"    Selectivity: {si_str}")

    # ── Plots ─────────────────────────────────────────────────────────────
    print("\n--- Generating plots ---")
    plot_dir.mkdir(exist_ok=True)
    plot_selectivity_across_sites(si_per_site, task_names, model_name, plot_dir)
    plot_dose_response_per_site(dose_per_site, task_names, model_name, plot_dir)
    plot_overlap_across_sites(overlap_per_site, task_names, model_name, plot_dir)

    # ── Summary ───────────────────────────────────────────────────────────
    print(f"\n{'─'*60}")
    print(f"SUMMARY: {model_name}")
    print(f"{'─'*60}")
    print(f"\nSelectivity index (k={K_SUMMARY}) across sites:")
    print(f"{'Site':<16s}", end="")
    for t in task_names:
        print(f"  rm {t:4s}", end="")
    print()
    for site in SITE_ORDER:
        print(f"{SITE_LABELS[site]:<16s}", end="")
        for t in task_names:
            print(f"  {si_per_site[site][t]:6.3f}", end="")
        print()

    print(f"\nSubspace overlap (mean cos², k={K_SUMMARY}):")
    print(f"{'Site':<16s}", end="")
    for t1, t2 in task_pairs_list:
        print(f"  {t1}v{t2:4s}", end="")
    print()
    for site in SITE_ORDER:
        print(f"{SITE_LABELS[site]:<16s}", end="")
        for t1, t2 in task_pairs_list:
            key = f"{t1}_vs_{t2}"
            print(f"  {overlap_per_site[site][key]:6.4f}", end="")
        print()

    return {
        "si": si_per_site,
        "dose": dose_per_site,
        "overlap": overlap_per_site,
        "baseline": baseline,
    }


def main():
    PLOT_DIR = Path(__file__).parent / "plots_separability"
    SEED = 42
    results = {}

    # Dual-task
    dual_path = Path(__file__).parent / "modadd_modmul" / "results" / f"multitask_s{SEED}.pt"
    if dual_path.exists():
        results["dual"] = run_trunk_probe("dual", dual_path, f"dual_s{SEED}",
                                           ["add", "mul"], PLOT_DIR)

    # Tri-task
    tri_path = Path(__file__).parent / "tri_task" / "results" / f"tritask_wd1_s{SEED}.pt"
    if tri_path.exists():
        results["tri"] = run_trunk_probe("tri", tri_path, f"tri_s{SEED}",
                                          ["add", "mul", "sq"], PLOT_DIR)

    out_path = PLOT_DIR / "trunk_probe_results.pt"
    torch.save(results, out_path)
    print(f"\nSaved all results to {out_path}")


if __name__ == "__main__":
    main()
