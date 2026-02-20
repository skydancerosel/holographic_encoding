#!/usr/bin/env python3
"""
Run all separability probes on scaled models.

Adapted from the 6 probe scripts in the parent directory, fully parameterized
for any (D_MODEL, N_LAYERS, N_HEADS, D_FF) configuration.

Probes:
  1. Circuit separability (gradient PCA + linear probes + directional ablation)
  2. Directional ablation dose-response with random control + cross-ablation
  3. Trunk-interior ablation at every sublayer
  4. Trajectory PC vs task structure
  5. Head SVD comparison
  6. Per-matrix SVD (holographic incompressibility test)

Runs on all scaled checkpoints found in scaled/results/.
"""

import math, random, sys
from pathlib import Path
from dataclasses import dataclass
from itertools import combinations

import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

TASK_NAMES = ["add", "mul", "sq"]
TASK_COLORS = {"add": "#1f77b4", "mul": "#d62728", "sq": "#2ca02c"}

# ═══════════════════════════════════════════════════════════════════════════
# Model (parameterized)
# ═══════════════════════════════════════════════════════════════════════════

@dataclass
class ModelConfig:
    P: int = 97
    D_MODEL: int = 256
    N_LAYERS: int = 4
    N_HEADS: int = 8
    D_FF: int = 512
    DROPOUT: float = 0.0
    TRAIN_FRACTION: float = 0.5
    SEED: int = 42
    ACC_BS: int = 2048


class TriTaskTransformer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.P, cfg.D_MODEL)
        self.pos_emb = nn.Parameter(torch.randn(2, cfg.D_MODEL) / math.sqrt(cfg.D_MODEL))
        enc = nn.TransformerEncoderLayer(
            d_model=cfg.D_MODEL, nhead=cfg.N_HEADS,
            dim_feedforward=cfg.D_FF, dropout=cfg.DROPOUT,
            activation="gelu", batch_first=True, norm_first=True,
        )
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
# Shared utilities
# ═══════════════════════════════════════════════════════════════════════════

@torch.no_grad()
def eval_baseline(model, pairs, p, device, batch_size=512):
    model.eval()
    correct = {t: 0 for t in TASK_NAMES}
    total = 0
    for i in range(0, len(pairs), batch_size):
        chunk = pairs[i:i+batch_size]
        ab = torch.tensor(chunk, device=device)
        a, b = ab[:, 0], ab[:, 1]
        la, lm, ls = model(a, b)
        correct["add"] += (la.argmax(-1) == ((a+b) % p)).sum().item()
        correct["mul"] += (lm.argmax(-1) == ((a*b) % p)).sum().item()
        correct["sq"] += (ls.argmax(-1) == ((a*a+b*b) % p)).sum().item()
        total += a.numel()
    return {t: correct[t]/total for t in TASK_NAMES}


def gradient_pca(grad_matrix, k=64):
    G = grad_matrix.float()
    G = G - G.mean(dim=0, keepdim=True)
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


def mean_cos2(U, V):
    angles = principal_angles(U, V)
    return (torch.cos(angles) ** 2).mean().item()


def build_projector_from_evecs(evecs, k):
    V = evecs[:, :k].float()
    Q, _ = torch.linalg.qr(V)
    P_perp = torch.eye(Q.shape[0]) - Q @ Q.T
    return P_perp


def collect_z_gradients(model, pairs, p, device, d_model, batch_size=512):
    """Collect ∇_z L_task for each task over all pairs."""
    model.eval()
    loss_fn = nn.CrossEntropyLoss(reduction='sum')
    grads = {t: [] for t in TASK_NAMES}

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
        y_sq = (a * a + b * b) % p

        g_add = torch.autograd.grad(loss_fn(model.head_add(z), y_add), z, retain_graph=True)[0]
        grads["add"].append(g_add.detach().cpu())

        g_mul = torch.autograd.grad(loss_fn(model.head_mul(z), y_mul), z, retain_graph=True)[0]
        grads["mul"].append(g_mul.detach().cpu())

        g_sq = torch.autograd.grad(loss_fn(model.head_sq(z), y_sq), z)[0]
        grads["sq"].append(g_sq.detach().cpu())

    return {t: torch.cat(grads[t], dim=0) for t in TASK_NAMES}


def selectivity_index(accs, t_rem):
    damage_self = 1.0 - accs[t_rem]
    others = [t for t in TASK_NAMES if t != t_rem]
    collateral = np.mean([1.0 - accs[t] for t in others])
    if damage_self + collateral > 1e-8:
        return (damage_self - collateral) / (damage_self + collateral)
    return 0.0


# ═══════════════════════════════════════════════════════════════════════════
# Probe 1+2+3: Circuit separability (combined)
# ═══════════════════════════════════════════════════════════════════════════

def ablate_z_eval(model, pairs, p, device, P_perp, batch_size=512):
    model.eval()
    P_dev = P_perp.to(device)
    correct = {t: 0 for t in TASK_NAMES}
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
            z_abl = z @ P_dev.T
            y_add = (a + b) % p; y_mul = (a * b) % p; y_sq = (a*a + b*b) % p
            correct["add"] += (model.head_add(z_abl).argmax(-1) == y_add).sum().item()
            correct["mul"] += (model.head_mul(z_abl).argmax(-1) == y_mul).sum().item()
            correct["sq"] += (model.head_sq(z_abl).argmax(-1) == y_sq).sum().item()
            total += a.numel()
    return {t: correct[t]/total for t in TASK_NAMES}


def run_probe_separability(model, cfg, test_pairs, all_pairs, device, model_name, plot_dir):
    """Probe 1 (gradient overlap) + Probe 3 (directional ablation at z)."""
    print(f"\n{'─'*60}")
    print(f"  PROBE: Circuit Separability @ z — {model_name}")
    print(f"{'─'*60}")

    P = cfg.P
    d = cfg.D_MODEL

    # Gradient PCA
    print("  Collecting z gradients...")
    grads = collect_z_gradients(model, all_pairs, P, device, d)
    evecs = {}
    evals = {}
    for t in TASK_NAMES:
        ev, ec = gradient_pca(grads[t], k=min(64, d))
        evals[t] = ev
        evecs[t] = ec
        cum = torch.cumsum(ev, 0) / ev.sum()
        k90 = (cum >= 0.90).nonzero(as_tuple=True)[0][0].item() + 1
        print(f"    {t}: 90% var @ k={k90}")

    # Subspace overlap
    K_SUB = 10
    for t1, t2 in combinations(TASK_NAMES, 2):
        ov = mean_cos2(evecs[t1][:, :K_SUB], evecs[t2][:, :K_SUB])
        print(f"    overlap {t1} vs {t2}: cos²={ov:.4f}")

    # Baseline
    baseline = eval_baseline(model, test_pairs, P, device)
    print(f"  Baseline: {baseline}")

    # Dose-response at z
    K_VALUES = [1, 2, 3, 5, 8, 10, 15, 20, 30, 50, min(64, d)]
    K_VALUES = sorted(set(K_VALUES))
    dose_results = {t: {} for t in TASK_NAMES}

    for t_rem in TASK_NAMES:
        for k in K_VALUES:
            P_perp = build_projector_from_evecs(evecs[t_rem], k)
            accs = ablate_z_eval(model, test_pairs, P, device, P_perp)
            dose_results[t_rem][k] = accs

        a10 = dose_results[t_rem][10]
        si = selectivity_index(a10, t_rem)
        acc_str = " | ".join(f"{t}={a10[t]:.3f}" for t in TASK_NAMES)
        print(f"    remove {t_rem} k=10: [{acc_str}]  SI={si:.3f}")

    # Random control
    random_ctrl = {}
    for k in K_VALUES:
        avg = {t: 0.0 for t in TASK_NAMES}
        for _ in range(5):
            V = torch.randn(d, k)
            Q, _ = torch.linalg.qr(V)
            P_perp = torch.eye(d) - Q @ Q.T
            accs = ablate_z_eval(model, test_pairs, P, device, P_perp)
            for t in TASK_NAMES:
                avg[t] += accs[t]
        random_ctrl[k] = {t: avg[t]/5 for t in TASK_NAMES}

    # Cross-ablation
    cross_results = {}
    for pair in combinations(TASK_NAMES, 2):
        cols = [evecs[t][:, :10] for t in pair]
        V = torch.cat(cols, dim=1).float()
        Q, _ = torch.linalg.qr(V)
        P_perp = torch.eye(d) - Q @ Q.T
        accs = ablate_z_eval(model, test_pairs, P, device, P_perp)
        cross_results["+".join(pair)] = accs
        acc_str = " | ".join(f"{t}={accs[t]:.3f}" for t in TASK_NAMES)
        print(f"    cross-remove {'+'.join(pair)}: [{acc_str}]")

    # Plots
    _plot_dose_response(dose_results, baseline, random_ctrl, model_name, plot_dir)
    _plot_selectivity(dose_results, model_name, plot_dir)

    return {
        "evecs": evecs, "evals": evals,
        "dose": dose_results, "random_ctrl": random_ctrl,
        "cross": cross_results, "baseline": baseline,
    }


def _plot_dose_response(dose_results, baseline, random_ctrl, model_name, plot_dir):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5), sharey=True)
    for ax, t_rem in zip(axes, TASK_NAMES):
        ks = sorted(dose_results[t_rem].keys())
        for t_eval in TASK_NAMES:
            accs = [dose_results[t_rem][k][t_eval] for k in ks]
            marker = 's' if t_eval == t_rem else 'o'
            lw = 2.5 if t_eval == t_rem else 1.5
            ls = '-' if t_eval == t_rem else '--'
            ax.plot(ks, accs, f'{marker}{ls}', color=TASK_COLORS[t_eval],
                    label=f"{t_eval}" + (" (target)" if t_eval == t_rem else ""),
                    lw=lw, markersize=5)
            if random_ctrl:
                ctrl = [random_ctrl[k][t_eval] for k in ks]
                ax.plot(ks, ctrl, ':', color=TASK_COLORS[t_eval], alpha=0.4, lw=1)
        ax.axhline(1/97, color="gray", ls=":", alpha=0.5)
        ax.set_xlabel("k (dims removed)")
        ax.set_ylabel("Accuracy")
        ax.set_title(f"Remove {t_rem}")
        ax.legend(fontsize=8)
        ax.set_ylim(-0.02, 1.05)
    fig.suptitle(f"Dose-Response — {model_name}", fontsize=13)
    fig.tight_layout()
    fig.savefig(plot_dir / f"figDOSE_{model_name}.png", dpi=150)
    plt.close(fig)
    print(f"  saved figDOSE_{model_name}")


def _plot_selectivity(dose_results, model_name, plot_dir):
    ks = sorted(dose_results[TASK_NAMES[0]].keys())
    fig, ax = plt.subplots(figsize=(7, 4))
    for t_rem in TASK_NAMES:
        si_vals = [selectivity_index(dose_results[t_rem][k], t_rem) for k in ks]
        ax.plot(ks, si_vals, 'o-', color=TASK_COLORS[t_rem], label=f"remove {t_rem}", lw=2)
    ax.axhline(1.0, color="green", ls="--", alpha=0.3)
    ax.axhline(0.0, color="red", ls="--", alpha=0.3)
    ax.set_xlabel("k (dims removed)")
    ax.set_ylabel("Selectivity index")
    ax.set_title(f"Selectivity — {model_name}")
    ax.legend()
    ax.set_ylim(-0.1, 1.1)
    fig.tight_layout()
    fig.savefig(plot_dir / f"figSEL_{model_name}.png", dpi=150)
    plt.close(fig)
    print(f"  saved figSEL_{model_name}")


# ═══════════════════════════════════════════════════════════════════════════
# Probe: Trunk-interior ablation (parameterized for N layers)
# ═══════════════════════════════════════════════════════════════════════════

def manual_encoder_layer_forward(layer, h):
    h_normed = layer.norm1(h)
    attn_out, _ = layer.self_attn(h_normed, h_normed, h_normed, need_weights=False)
    h_post_attn = h + layer.dropout1(attn_out)
    h_normed2 = layer.norm2(h_post_attn)
    ff_out = layer.linear2(layer.dropout(layer.activation(layer.linear1(h_normed2))))
    h_post_mlp = h_post_attn + layer.dropout2(ff_out)
    return h_post_attn, h_post_mlp


def full_manual_forward(model, a, b):
    """Run full forward, returning activations at every sublayer site."""
    x = torch.stack([a, b], dim=1)
    h = model.tok_emb(x) + model.pos_emb.unsqueeze(0)
    acts = {"emb": h}

    n_layers = len(model.encoder.layers)
    for li in range(n_layers):
        layer = model.encoder.layers[li]
        h_post_attn, h_post_mlp = manual_encoder_layer_forward(layer, h)
        acts[f"L{li}_attn"] = h_post_attn
        acts[f"L{li}"] = h_post_mlp
        h = h_post_mlp

    z = model.ln(h[:, 0, :])
    acts["z"] = z
    return acts


def forward_from_site(model, h_intervened, site_name):
    """Resume forward from an intervention site."""
    n_layers = len(model.encoder.layers)

    if site_name == "z":
        return [model.head_add(h_intervened), model.head_mul(h_intervened),
                model.head_sq(h_intervened)]

    h = h_intervened

    if site_name == "emb":
        for li in range(n_layers):
            _, h = manual_encoder_layer_forward(model.encoder.layers[li], h)
    elif "_attn" in site_name:
        # e.g. "L1_attn" — finish this layer's MLP, then run remaining layers
        li = int(site_name.split("_")[0][1:])
        layer = model.encoder.layers[li]
        h_normed2 = layer.norm2(h)
        ff_out = layer.linear2(layer.dropout(layer.activation(layer.linear1(h_normed2))))
        h = h + layer.dropout2(ff_out)
        for lj in range(li + 1, n_layers):
            _, h = manual_encoder_layer_forward(model.encoder.layers[lj], h)
    else:
        # e.g. "L1" — run remaining layers
        li = int(site_name[1:])
        for lj in range(li + 1, n_layers):
            _, h = manual_encoder_layer_forward(model.encoder.layers[lj], h)

    z = model.ln(h[:, 0, :])
    return [model.head_add(z), model.head_mul(z), model.head_sq(z)]


def collect_site_gradients(model, pairs, p, device, site_name, d_model, batch_size=512):
    model.eval()
    loss_fn = nn.CrossEntropyLoss(reduction='sum')
    grads = {t: [] for t in TASK_NAMES}

    for i in range(0, len(pairs), batch_size):
        chunk = pairs[i:i+batch_size]
        ab = torch.tensor(chunk, device=device)
        a, b = ab[:, 0], ab[:, 1]
        y_add = (a + b) % p; y_mul = (a * b) % p; y_sq = (a*a + b*b) % p

        with torch.no_grad():
            acts_pre = full_manual_forward(model, a, b)

        h_site = acts_pre[site_name].detach().clone()
        h_site.requires_grad_(True)
        logits = forward_from_site(model, h_site, site_name)

        g_add = torch.autograd.grad(loss_fn(logits[0], y_add), h_site, retain_graph=True)[0]
        if site_name != "z":
            g_add = g_add.reshape(g_add.shape[0], -1)
        grads["add"].append(g_add.detach().cpu())

        g_mul = torch.autograd.grad(loss_fn(logits[1], y_mul), h_site, retain_graph=True)[0]
        if site_name != "z":
            g_mul = g_mul.reshape(g_mul.shape[0], -1)
        grads["mul"].append(g_mul.detach().cpu())

        g_sq = torch.autograd.grad(loss_fn(logits[2], y_sq), h_site)[0]
        if site_name != "z":
            g_sq = g_sq.reshape(g_sq.shape[0], -1)
        grads["sq"].append(g_sq.detach().cpu())

    return {t: torch.cat(grads[t], dim=0) for t in TASK_NAMES}


def ablate_at_site_eval(model, pairs, p, device, site_name, P_perp, batch_size=512):
    model.eval()
    P_dev = P_perp.to(device)
    correct = {t: 0 for t in TASK_NAMES}
    total = 0
    with torch.no_grad():
        for i in range(0, len(pairs), batch_size):
            chunk = pairs[i:i+batch_size]
            ab = torch.tensor(chunk, device=device)
            a, b = ab[:, 0], ab[:, 1]
            acts = full_manual_forward(model, a, b)
            h = acts[site_name]
            if site_name == "z":
                h_abl = h @ P_dev.T
            else:
                bs = h.shape[0]
                h_flat = h.reshape(bs, -1)
                h_abl = (h_flat @ P_dev.T).reshape(bs, 2, -1)
            logits = forward_from_site(model, h_abl, site_name)
            y_add = (a+b) % p; y_mul = (a*b) % p; y_sq = (a*a+b*b) % p
            correct["add"] += (logits[0].argmax(-1) == y_add).sum().item()
            correct["mul"] += (logits[1].argmax(-1) == y_mul).sum().item()
            correct["sq"] += (logits[2].argmax(-1) == y_sq).sum().item()
            total += a.numel()
    return {t: correct[t]/total for t in TASK_NAMES}


def run_probe_trunk(model, cfg, test_pairs, all_pairs, device, model_name, plot_dir):
    """Trunk interior ablation at every sublayer."""
    print(f"\n{'─'*60}")
    print(f"  PROBE: Trunk Interior Ablation — {model_name}")
    print(f"{'─'*60}")

    P = cfg.P
    d = cfg.D_MODEL
    n_layers = cfg.N_LAYERS

    # Build site list dynamically
    sites = ["emb"]
    for li in range(n_layers):
        sites.append(f"L{li}_attn")
        sites.append(f"L{li}")
    sites.append("z")

    site_labels = {"emb": "Embedding", "z": "z (bottleneck)"}
    for li in range(n_layers):
        site_labels[f"L{li}_attn"] = f"L{li} post-attn"
        site_labels[f"L{li}"] = f"L{li} post-MLP"

    K_SUMMARY = 10
    K_VALUES = [1, 2, 3, 5, 8, 10, 15, 20, 30]

    si_per_site = {}
    overlap_per_site = {}

    for site in sites:
        print(f"\n  --- Site: {site_labels[site]} ---")

        grads = collect_site_gradients(model, all_pairs, P, device, site, d)
        evecs = {}
        for t in TASK_NAMES:
            _, ec = gradient_pca(grads[t], k=min(64, grads[t].shape[1]))
            evecs[t] = ec

        # Overlap
        overlap_per_site[site] = {}
        for t1, t2 in combinations(TASK_NAMES, 2):
            k_use = min(K_SUMMARY, evecs[t1].shape[1], evecs[t2].shape[1])
            ov = mean_cos2(evecs[t1][:, :k_use], evecs[t2][:, :k_use])
            overlap_per_site[site][f"{t1}_vs_{t2}"] = ov
            print(f"    overlap {t1} vs {t2}: cos²={ov:.4f}")

        # Ablation at k=10
        si_per_site[site] = {}
        for t_rem in TASK_NAMES:
            k_use = min(K_SUMMARY, evecs[t_rem].shape[1])
            P_perp = build_projector_from_evecs(evecs[t_rem], k_use)
            accs = ablate_at_site_eval(model, test_pairs, P, device, site, P_perp)
            si = selectivity_index(accs, t_rem)
            si_per_site[site][t_rem] = si
            acc_str = " | ".join(f"{t}={accs[t]:.3f}" for t in TASK_NAMES)
            print(f"    remove {t_rem} k={k_use}: [{acc_str}]  SI={si:.3f}")

    # Plot selectivity across sites
    fig, ax = plt.subplots(figsize=(max(9, len(sites)*1.2), 5))
    x = np.arange(len(sites))
    width = 0.8 / len(TASK_NAMES)
    for i, t in enumerate(TASK_NAMES):
        vals = [si_per_site[s][t] for s in sites]
        ax.bar(x + i*width, vals, width, label=f"remove {t}", color=TASK_COLORS[t])
    ax.set_xticks(x + width)
    ax.set_xticklabels([site_labels[s] for s in sites], rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("Selectivity index")
    ax.set_ylim(-0.1, 1.15)
    ax.axhline(1.0, color="green", ls="--", alpha=0.3)
    ax.axhline(0.0, color="red", ls="--", alpha=0.3)
    ax.legend()
    ax.set_title(f"Trunk Interior Selectivity — {model_name}")
    fig.tight_layout()
    fig.savefig(plot_dir / f"figTRUNK_{model_name}.png", dpi=150)
    plt.close(fig)
    print(f"  saved figTRUNK_{model_name}")

    # Plot overlap across sites
    fig, ax = plt.subplots(figsize=(max(9, len(sites)*1.2), 5))
    task_pairs = list(combinations(TASK_NAMES, 2))
    pair_colors = ["#1f77b4", "#d62728", "#2ca02c"]
    width = 0.8 / len(task_pairs)
    for i, (t1, t2) in enumerate(task_pairs):
        key = f"{t1}_vs_{t2}"
        vals = [overlap_per_site[s][key] for s in sites]
        ax.bar(x + i*width, vals, width, label=f"{t1} vs {t2}", color=pair_colors[i])
    ax.set_xticks(x + width)
    ax.set_xticklabels([site_labels[s] for s in sites], rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("Mean cos²")
    ax.legend()
    ax.set_title(f"Subspace Overlap Across Trunk — {model_name}")
    fig.tight_layout()
    fig.savefig(plot_dir / f"figTRUNK_overlap_{model_name}.png", dpi=150)
    plt.close(fig)
    print(f"  saved figTRUNK_overlap_{model_name}")

    return {"si": si_per_site, "overlap": overlap_per_site}


# ═══════════════════════════════════════════════════════════════════════════
# Probe: Head SVD comparison
# ═══════════════════════════════════════════════════════════════════════════

def run_probe_head_svd(model, cfg, test_pairs, all_pairs, device, model_name, plot_dir,
                        grad_evecs=None):
    """Head SVD vs gradient PCA comparison."""
    print(f"\n{'─'*60}")
    print(f"  PROBE: Head SVD — {model_name}")
    print(f"{'─'*60}")

    P = cfg.P
    d = cfg.D_MODEL

    # Head SVD (free)
    head_svd = {}
    for t in TASK_NAMES:
        W = getattr(model, f"head_{t}").weight.detach().cpu().float()
        U, S, Vt = torch.linalg.svd(W, full_matrices=False)
        head_svd[t] = {"V": Vt.T, "S": S}
        eff_rank = (S > 0.01*S.max()).sum().item()
        print(f"  head_{t}: top-5 σ={S[:5].tolist()}, eff_rank={eff_rank}")

    # Head SVD overlap
    for k in [5, 10, 20]:
        for t1, t2 in combinations(TASK_NAMES, 2):
            k_use = min(k, head_svd[t1]["V"].shape[1], head_svd[t2]["V"].shape[1])
            ov = mean_cos2(head_svd[t1]["V"][:, :k_use], head_svd[t2]["V"][:, :k_use])
            print(f"    k={k}: {t1} vs {t2} cos²={ov:.4f}")

    # Gradient PCA if not provided
    if grad_evecs is None:
        grads = collect_z_gradients(model, all_pairs, P, device, d)
        grad_evecs = {}
        for t in TASK_NAMES:
            _, ec = gradient_pca(grads[t], k=min(64, d))
            grad_evecs[t] = ec

    # Ablation comparison
    baseline = eval_baseline(model, test_pairs, P, device)
    K_ABL = 10

    print(f"\n  Ablation comparison (k={K_ABL}):")
    for t_rem in TASK_NAMES:
        # Head SVD
        V_svd = head_svd[t_rem]["V"][:, :K_ABL]
        Q, _ = torch.linalg.qr(V_svd.float())
        P_perp_svd = torch.eye(d) - Q @ Q.T
        acc_svd = ablate_z_eval(model, test_pairs, P, device, P_perp_svd)

        # Gradient PCA
        P_perp_grad = build_projector_from_evecs(grad_evecs[t_rem], K_ABL)
        acc_grad = ablate_z_eval(model, test_pairs, P, device, P_perp_grad)

        print(f"    Remove {t_rem}:")
        for t in TASK_NAMES:
            print(f"      {t}: SVD={acc_svd[t]:.3f} | GradPCA={acc_grad[t]:.3f}")

    # Plot
    fig, axes = plt.subplots(1, 3, figsize=(18, 5), sharey=True)
    for ax, t_rem in zip(axes, TASK_NAMES):
        V_svd = head_svd[t_rem]["V"][:, :K_ABL]
        Q, _ = torch.linalg.qr(V_svd.float())
        P_perp = torch.eye(d) - Q @ Q.T
        acc_svd = ablate_z_eval(model, test_pairs, P, device, P_perp)
        P_perp_g = build_projector_from_evecs(grad_evecs[t_rem], K_ABL)
        acc_grad = ablate_z_eval(model, test_pairs, P, device, P_perp_g)
        x = np.arange(3)
        w = 0.35
        ax.bar(x - w/2, [acc_svd[t] for t in TASK_NAMES], w, label="Head SVD", color="steelblue")
        ax.bar(x + w/2, [acc_grad[t] for t in TASK_NAMES], w, label="Grad PCA", color="coral")
        ax.set_xticks(x); ax.set_xticklabels(TASK_NAMES)
        ax.set_ylabel("Accuracy")
        ax.set_ylim(0, 1.05)
        ax.set_title(f"Remove {t_rem}")
        ax.axhline(1/97, color="gray", ls=":", alpha=0.5)
        ax.legend(fontsize=8)
    fig.suptitle(f"Head SVD vs Grad PCA — {model_name}", fontsize=13)
    fig.tight_layout()
    fig.savefig(plot_dir / f"figHSVD_{model_name}.png", dpi=150)
    plt.close(fig)
    print(f"  saved figHSVD_{model_name}")

    return {"head_svd": head_svd}


# ═══════════════════════════════════════════════════════════════════════════
# Probe: Trajectory PC vs task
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
    thetas = []
    for step, sd in checkpoints:
        model.load_state_dict(sd)
        theta = flatten_params(model).cpu().numpy()
        thetas.append(theta)
    X = np.array(thetas)
    X = X - X[0:1, :]
    X = X[1:, :]
    U, S, Vt = np.linalg.svd(X, full_matrices=False)
    eigenvalues = S**2 / (len(X) - 1)
    explained = eigenvalues / eigenvalues.sum()
    k = min(top_k, len(S))
    return {"components": Vt[:k], "singular": S[:k], "explained": explained[:k]}


def run_probe_pc_vs_task(model, cfg, checkpoints, init_state, final_state,
                          test_pairs, all_pairs, device, model_name, plot_dir):
    """Trajectory PCA analysis."""
    print(f"\n{'─'*60}")
    print(f"  PROBE: Trajectory PC vs Task — {model_name}")
    print(f"{'─'*60}")

    P = cfg.P
    N_PCS = 10

    # Theta init/final
    model.load_state_dict(init_state)
    theta_init = flatten_params(model).cpu()
    model.load_state_dict(final_state)
    theta_final = flatten_params(model).cpu()
    delta = theta_final - theta_init
    print(f"  P={theta_init.numel()}, ||Δθ||={delta.norm():.2f}")

    # Baseline
    model = model.to(device)
    baseline = eval_baseline(model, test_pairs, P, device)
    print(f"  Baseline: {baseline}")

    # Trajectory PCA
    if len(checkpoints) > 100:
        idx = np.linspace(0, len(checkpoints)-1, 100, dtype=int)
        ckpts = [checkpoints[i] for i in idx]
    else:
        ckpts = list(checkpoints)

    model_cpu = model.cpu()
    pca = trajectory_pca(ckpts, model_cpu, top_k=N_PCS+1)
    B = torch.from_numpy(pca["components"]).float()
    cum = np.cumsum(pca["explained"][:N_PCS])
    print(f"  Variance explained: {[f'{v:.4f}' for v in pca['explained'][:N_PCS]]}")
    print(f"  Cumulative: {[f'{c:.4f}' for c in cum]}")

    model = model.to(device)

    # Cumulative reconstruction
    print("\n  Cumulative reconstruction:")
    cumul_results = {}
    for k in range(1, N_PCS+1):
        Bk = B[:k].T
        coeffs = Bk.T @ delta
        delta_recon = Bk @ coeffs
        theta_recon = theta_init + delta_recon
        write_params(model, theta_recon.to(device))
        accs = eval_baseline(model, test_pairs, P, device)
        cumul_results[k] = accs
        acc_str = " | ".join(f"{t}={accs[t]:.3f}" for t in TASK_NAMES)
        var_frac = (delta_recon.norm()**2 / delta.norm()**2).item()
        print(f"    PC1-{k} (var={var_frac:.4f}): [{acc_str}]")

    # Single-PC removal
    print("\n  Single-PC removal:")
    removal_results = {}
    for pc_idx in range(1, N_PCS+1):
        v = B[pc_idx-1]
        coeff = v @ delta
        delta_removed = delta - coeff * v
        theta_recon = theta_init + delta_removed
        write_params(model, theta_recon.to(device))
        accs = eval_baseline(model, test_pairs, P, device)
        removal_results[pc_idx] = accs
        drops = " | ".join(f"{t}={baseline[t]-accs[t]:+.3f}" for t in TASK_NAMES)
        print(f"    Remove PC{pc_idx}: drop [{drops}]")

    # Restore
    write_params(model, theta_final.to(device))

    # Plots
    ks = sorted(cumul_results.keys())
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    for t in TASK_NAMES:
        ax1.plot(ks, [cumul_results[k][t] for k in ks], 'o-', color=TASK_COLORS[t], label=t, lw=2)
        ax1.axhline(baseline[t], color=TASK_COLORS[t], ls=":", alpha=0.3)
    ax1.set_xlabel("# PCs (cumulative)")
    ax1.set_ylabel("Test accuracy")
    ax1.set_ylim(0, 1.05)
    ax1.legend()
    ax1.set_title("Cumulative PC Reconstruction")

    pcs = sorted(removal_results.keys())
    x = np.arange(len(pcs))
    width = 0.8 / len(TASK_NAMES)
    for i, t in enumerate(TASK_NAMES):
        drops = [baseline[t] - removal_results[pc][t] for pc in pcs]
        ax2.bar(x + i*width, drops, width, label=t, color=TASK_COLORS[t])
    ax2.set_xticks(x + width)
    ax2.set_xticklabels([f"PC{pc}" for pc in pcs])
    ax2.set_ylabel("Accuracy DROP")
    ax2.legend()
    ax2.set_title("Per-PC Removal Damage")

    fig.suptitle(f"Trajectory PCA — {model_name}", fontsize=13)
    fig.tight_layout()
    fig.savefig(plot_dir / f"figPC_{model_name}.png", dpi=150)
    plt.close(fig)
    print(f"  saved figPC_{model_name}")

    return {
        "cumulative": cumul_results, "removal": removal_results,
        "explained": pca["explained"].tolist(), "baseline": baseline,
    }


# ═══════════════════════════════════════════════════════════════════════════
# Probe: Per-matrix SVD (holographic incompressibility)
# ═══════════════════════════════════════════════════════════════════════════

def extract_weight_matrices(state_dict, d_model, n_layers):
    matrices = {}
    for li in range(n_layers):
        ipw = state_dict[f"encoder.layers.{li}.self_attn.in_proj_weight"].cpu().float()
        matrices[f"L{li}_WQ"] = ipw[:d_model].clone()
        matrices[f"L{li}_WK"] = ipw[d_model:2*d_model].clone()
        matrices[f"L{li}_WV"] = ipw[2*d_model:].clone()
        matrices[f"L{li}_WO"] = state_dict[f"encoder.layers.{li}.self_attn.out_proj.weight"].cpu().float().clone()
        matrices[f"L{li}_FF1"] = state_dict[f"encoder.layers.{li}.linear1.weight"].cpu().float().clone()
        matrices[f"L{li}_FF2"] = state_dict[f"encoder.layers.{li}.linear2.weight"].cpu().float().clone()
    for name in ["head_add", "head_mul", "head_sq"]:
        key = f"{name}.weight"
        if key in state_dict:
            matrices[name] = state_dict[key].cpu().float().clone()
    matrices["tok_emb"] = state_dict["tok_emb.weight"].cpu().float().clone()
    return matrices


def write_truncated_svd(model, init_state, final_state, matrices_final, matrices_init,
                         rank_k, device, test_pairs, P, d_model, n_layers):
    new_state = {k: v.clone() for k, v in final_state.items()}

    for name, W_final in matrices_final.items():
        W_init = matrices_init[name]
        delta = W_final - W_init
        if delta.norm() < 1e-12:
            continue
        U, S, Vt = torch.linalg.svd(delta, full_matrices=False)
        k = min(rank_k, len(S))
        delta_approx = U[:, :k] @ torch.diag(S[:k]) @ Vt[:k, :]

        if name == "tok_emb":
            new_state["tok_emb.weight"] = W_init + delta_approx
        elif name.startswith("head_"):
            new_state[f"{name}.weight"] = W_init + delta_approx
        elif name.startswith("L"):
            parts = name.split("_", 1)
            li = int(parts[0][1:])
            wtype = parts[1]
            if wtype in ("WQ", "WK", "WV"):
                sd_key = f"encoder.layers.{li}.self_attn.in_proj_weight"
                d = d_model
                offsets = {"WQ": (0, d), "WK": (d, 2*d), "WV": (2*d, 3*d)}
                start, end = offsets[wtype]
                new_state[sd_key][start:end] = W_init + delta_approx
            elif wtype == "WO":
                new_state[f"encoder.layers.{li}.self_attn.out_proj.weight"] = W_init + delta_approx
            elif wtype == "FF1":
                new_state[f"encoder.layers.{li}.linear1.weight"] = W_init + delta_approx
            elif wtype == "FF2":
                new_state[f"encoder.layers.{li}.linear2.weight"] = W_init + delta_approx

    model.load_state_dict(new_state)
    model = model.to(device)
    return eval_baseline(model, test_pairs, P, device)


def run_probe_matrix_svd(model, cfg, init_state, final_state,
                          test_pairs, device, model_name, plot_dir):
    """Per-matrix SVD analysis: are individual weight matrices low-rank?"""
    print(f"\n{'─'*60}")
    print(f"  PROBE: Per-Matrix SVD — {model_name}")
    print(f"{'─'*60}")

    P = cfg.P
    d = cfg.D_MODEL
    n_layers = cfg.N_LAYERS

    matrices_final = extract_weight_matrices(final_state, d, n_layers)
    matrices_init = extract_weight_matrices(init_state, d, n_layers)

    # SVD of deltas
    print("\n  Weight deltas — effective rank:")
    analyses = {}
    for name in sorted(matrices_final.keys()):
        delta = matrices_final[name] - matrices_init[name]
        if delta.norm() < 1e-12:
            print(f"    {name:12s} — no change")
            continue
        U, S, Vt = torch.linalg.svd(delta, full_matrices=False)
        S_np = S.numpy()
        cum = np.cumsum(S_np**2) / (S_np**2).sum()
        k90 = np.searchsorted(cum, 0.90) + 1
        k99 = np.searchsorted(cum, 0.99) + 1
        analyses[name] = {"S": S_np, "k90": k90, "k99": k99, "shape": delta.shape}
        print(f"    {name:12s} {str(tuple(delta.shape)):>12s}  k90={k90:3d}  k99={k99:3d}  full={len(S_np):3d}")

    # Reconstruction accuracy
    print("\n  Per-matrix rank-k SVD reconstruction:")
    baseline = eval_baseline(model, test_pairs, P, device)
    print(f"    Baseline: {baseline}")

    recon_results = {}
    for rank_k in [1, 2, 3, 5, 8, 10, 15, 20, 30, 50, min(64, d)]:
        accs = write_truncated_svd(model, init_state, final_state,
                                    matrices_final, matrices_init,
                                    rank_k, device, test_pairs, P, d, n_layers)
        recon_results[rank_k] = accs
        acc_str = " | ".join(f"{t}={accs[t]:.3f}" for t in TASK_NAMES)
        print(f"    rank={rank_k:3d}: [{acc_str}]")

    # Restore
    model.load_state_dict(final_state)
    model = model.to(device)

    # Plot reconstruction
    ks = sorted(recon_results.keys())
    fig, ax = plt.subplots(figsize=(8, 5))
    for t in TASK_NAMES:
        accs = [recon_results[k][t] for k in ks]
        ax.plot(ks, accs, 'o-', color=TASK_COLORS[t], label=t, lw=2)
        ax.axhline(baseline[t], color=TASK_COLORS[t], ls=":", alpha=0.3)
    ax.set_xlabel("SVD rank k (per matrix)")
    ax.set_ylabel("Test accuracy")
    ax.set_ylim(0, 1.05)
    ax.axhline(1/97, color="gray", ls=":", alpha=0.3)
    ax.legend()
    ax.set_title(f"Per-Matrix SVD Reconstruction — {model_name}")
    fig.tight_layout()
    fig.savefig(plot_dir / f"figSVD_recon_{model_name}.png", dpi=150)
    plt.close(fig)
    print(f"  saved figSVD_recon_{model_name}")

    # Plot singular spectra
    fig, ax = plt.subplots(figsize=(10, 5))
    for name in sorted(analyses.keys()):
        S = analyses[name]["S"]
        ax.semilogy(range(1, len(S)+1), S/S[0], '.-', label=name, markersize=3, lw=1)
    ax.set_xlabel("Singular value index")
    ax.set_ylabel("σᵢ / σ₁")
    ax.set_title(f"SV Spectra (weight deltas) — {model_name}")
    ax.legend(fontsize=6, ncol=3)
    fig.tight_layout()
    fig.savefig(plot_dir / f"figSVD_spectra_{model_name}.png", dpi=150)
    plt.close(fig)
    print(f"  saved figSVD_spectra_{model_name}")

    return {"analyses": analyses, "recon": recon_results, "baseline": baseline}


# ═══════════════════════════════════════════════════════════════════════════
# Master runner
# ═══════════════════════════════════════════════════════════════════════════

def run_all(checkpoint_path, model_name, plot_dir):
    print(f"\n{'='*70}")
    print(f"  ALL PROBES: {model_name}")
    print(f"{'='*70}")

    device = get_device()
    print(f"Device: {device}")

    data = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    cfg_dict = data["cfg"]

    cfg = ModelConfig(
        P=cfg_dict["P"],
        D_MODEL=cfg_dict["D_MODEL"],
        N_LAYERS=cfg_dict["N_LAYERS"],
        N_HEADS=cfg_dict["N_HEADS"],
        D_FF=cfg_dict["D_FF"],
        SEED=cfg_dict["SEED"],
        TRAIN_FRACTION=cfg_dict["TRAIN_FRACTION"],
    )

    model = TriTaskTransformer(cfg)
    final_step, final_state = data["checkpoints"][-1]
    model.load_state_dict(final_state)
    model = model.to(device)
    model.eval()
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Loaded step {final_step}, {n_params:,} params")
    print(f"  d={cfg.D_MODEL}, layers={cfg.N_LAYERS}, heads={cfg.N_HEADS}, ff={cfg.D_FF}")

    train_pairs, test_pairs = build_dataset(cfg.P, cfg.TRAIN_FRACTION, cfg.SEED)
    all_pairs = train_pairs + test_pairs

    results = {}
    plot_dir.mkdir(exist_ok=True, parents=True)

    # 1. Circuit separability (gradient PCA + ablation at z)
    r1 = run_probe_separability(model, cfg, test_pairs, all_pairs, device, model_name, plot_dir)
    results["separability"] = r1

    # 2. Trunk interior ablation
    r2 = run_probe_trunk(model, cfg, test_pairs, all_pairs, device, model_name, plot_dir)
    results["trunk"] = r2

    # 3. Head SVD comparison (reuse gradient evecs from probe 1)
    r3 = run_probe_head_svd(model, cfg, test_pairs, all_pairs, device, model_name, plot_dir,
                             grad_evecs=r1["evecs"])
    results["head_svd"] = r3

    # 4. Trajectory PC vs task
    r4 = run_probe_pc_vs_task(model, cfg, data["checkpoints"], data["init_state"],
                               final_state, test_pairs, all_pairs, device, model_name, plot_dir)
    results["pc_vs_task"] = r4

    # 5. Per-matrix SVD (holographic test)
    # Restore final state after trajectory PC analysis modified it
    model.load_state_dict(final_state)
    model = model.to(device)
    model.eval()
    r5 = run_probe_matrix_svd(model, cfg, data["init_state"], final_state,
                               test_pairs, device, model_name, plot_dir)
    results["matrix_svd"] = r5

    # Save
    out_path = plot_dir / f"all_probe_results_{model_name}.pt"
    torch.save(results, out_path)
    print(f"\nSaved all results to {out_path}")

    # Summary
    print(f"\n{'='*70}")
    print(f"  SUMMARY: {model_name}")
    print(f"{'='*70}")
    print(f"  Model: d={cfg.D_MODEL}, L={cfg.N_LAYERS}, H={cfg.N_HEADS}, FF={cfg.D_FF}")
    print(f"  Params: {n_params:,}")

    print(f"\n  Separability at z (SI @ k=10):")
    for t in TASK_NAMES:
        a10 = r1["dose"][t][10]
        si = selectivity_index(a10, t)
        print(f"    remove {t}: SI={si:.3f}")

    print(f"\n  Trunk selectivity (k=10):")
    for site, sis in r2["si"].items():
        si_str = " | ".join(f"rm {t}={sis[t]:.3f}" for t in TASK_NAMES)
        print(f"    {site:12s}: {si_str}")

    print(f"\n  Trajectory PCA:")
    print(f"    Variance explained (top-5): {r4['explained'][:5]}")
    if 5 in r4["cumulative"]:
        acc5 = " | ".join(f"{t}={r4['cumulative'][5][t]:.3f}" for t in TASK_NAMES)
        print(f"    Cumulative PC1-5: [{acc5}]")

    print(f"\n  Per-matrix SVD reconstruction:")
    for k in [5, 10, 20]:
        if k in r5["recon"]:
            acc_str = " | ".join(f"{t}={r5['recon'][k][t]:.3f}" for t in TASK_NAMES)
            print(f"    rank={k}: [{acc_str}]")

    return results


def main():
    RESULTS_DIR = Path(__file__).parent / "results"
    PLOT_DIR = Path(__file__).parent / "plots_scaled"

    if not RESULTS_DIR.exists():
        print(f"No results directory found at {RESULTS_DIR}")
        print("Run train_scaled.py first!")
        sys.exit(1)

    for pt_file in sorted(RESULTS_DIR.glob("scaled_*.pt")):
        model_name = pt_file.stem  # e.g. "scaled_large_wd1_s42"
        run_all(pt_file, model_name, PLOT_DIR)


if __name__ == "__main__":
    main()
