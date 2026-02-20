#!/usr/bin/env python3
"""
Direct SVD of final weight matrices — are they low-rank?

For each weight matrix (WQ, WK, WV, WO per layer, plus task heads),
compute full SVD and check:
  1. Singular value spectrum (sharp dropoff = low-rank)
  2. Effective rank (how many singular values needed for 90%, 99%)
  3. Reconstruction accuracy from truncated SVD at various ranks
  4. Same analysis on weight DELTAS (ΔW = W_final - W_init)

Also computes compression ratio: k*(d1+d2) / (d1*d2) for rank-k approx.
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
# Extract weight matrices
# ═══════════════════════════════════════════════════════════════════════════

def extract_weight_matrices(model, state_dict=None):
    """Extract all weight matrices as a dict of name -> tensor.
    Extracts directly from state_dict to avoid aliasing issues."""
    if state_dict is None:
        state_dict = model.state_dict()

    d = 128  # D_MODEL

    matrices = {}
    for li in range(2):  # N_LAYERS
        ipw = state_dict[f"encoder.layers.{li}.self_attn.in_proj_weight"].cpu().float()
        matrices[f"L{li}_WQ"] = ipw[:d].clone()
        matrices[f"L{li}_WK"] = ipw[d:2*d].clone()
        matrices[f"L{li}_WV"] = ipw[2*d:].clone()
        matrices[f"L{li}_WO"] = state_dict[f"encoder.layers.{li}.self_attn.out_proj.weight"].cpu().float().clone()
        matrices[f"L{li}_FF1"] = state_dict[f"encoder.layers.{li}.linear1.weight"].cpu().float().clone()
        matrices[f"L{li}_FF2"] = state_dict[f"encoder.layers.{li}.linear2.weight"].cpu().float().clone()

    for name in ["head_add", "head_mul", "head_sq"]:
        key = f"{name}.weight"
        if key in state_dict:
            matrices[name] = state_dict[key].cpu().float().clone()

    matrices["tok_emb"] = state_dict["tok_emb.weight"].cpu().float().clone()

    return matrices


# ═══════════════════════════════════════════════════════════════════════════
# SVD analysis
# ═══════════════════════════════════════════════════════════════════════════

def analyze_matrix(W, name):
    """Full SVD analysis of a single weight matrix."""
    U, S, Vt = torch.linalg.svd(W.float(), full_matrices=False)
    S_np = S.numpy()
    total_energy = (S_np ** 2).sum()
    cum_energy = np.cumsum(S_np ** 2) / total_energy

    # Effective rank at various thresholds
    k90 = np.searchsorted(cum_energy, 0.90) + 1
    k95 = np.searchsorted(cum_energy, 0.95) + 1
    k99 = np.searchsorted(cum_energy, 0.99) + 1
    full_rank = len(S_np)

    # Compression ratio at various k
    d1, d2 = W.shape
    compressions = {}
    for k in [1, 2, 3, 5, 10, 20, k90, k95, k99]:
        k = min(k, full_rank)
        storage_svd = k * (d1 + d2 + 1)
        storage_full = d1 * d2
        ratio = storage_full / storage_svd
        energy = cum_energy[k-1] if k > 0 else 0
        compressions[k] = {"ratio": ratio, "energy": energy}

    return {
        "S": S_np,
        "cum_energy": cum_energy,
        "k90": k90, "k95": k95, "k99": k99,
        "full_rank": full_rank,
        "shape": (d1, d2),
        "compressions": compressions,
        "condition": S_np[0] / S_np[-1] if S_np[-1] > 1e-12 else float('inf'),
    }


# ═══════════════════════════════════════════════════════════════════════════
# Reconstruction accuracy test
# ═══════════════════════════════════════════════════════════════════════════

def write_truncated_svd(model, init_state, final_state, matrices_final, matrices_init,
                         rank_k, device, test_pairs, P, task_names):
    """
    Replace each weight matrix with its rank-k SVD approximation of the delta,
    then measure task accuracy.
    """
    new_state = {k: v.clone() for k, v in final_state.items()}

    for name, W_final in matrices_final.items():
        if name == "tok_emb":
            sd_key = "tok_emb.weight"
        elif name.startswith("head_"):
            sd_key = f"{name}.weight"
        elif name.startswith("L"):
            # Parse L{i}_{type}
            parts = name.split("_", 1)
            li = int(parts[0][1:])
            wtype = parts[1]

            if wtype in ("WQ", "WK", "WV"):
                sd_key = f"encoder.layers.{li}.self_attn.in_proj_weight"
                d = W_final.shape[0]
                offsets = {"WQ": (0, d), "WK": (d, 2*d), "WV": (2*d, 3*d)}
                start, end = offsets[wtype]
                W_init = matrices_init[name]
                delta = W_final - W_init
                U, S, Vt = torch.linalg.svd(delta, full_matrices=False)
                k = min(rank_k, len(S))
                delta_approx = U[:, :k] @ torch.diag(S[:k]) @ Vt[:k, :]
                new_state[sd_key][start:end] = W_init + delta_approx
                continue
            elif wtype == "WO":
                sd_key = f"encoder.layers.{li}.self_attn.out_proj.weight"
            elif wtype == "FF1":
                sd_key = f"encoder.layers.{li}.linear1.weight"
            elif wtype == "FF2":
                sd_key = f"encoder.layers.{li}.linear2.weight"
        else:
            continue

        if sd_key not in new_state:
            continue
        if name.startswith("L") and name.split("_")[1] in ("WQ", "WK", "WV"):
            continue  # already handled above

        W_init = matrices_init[name]
        delta = W_final - W_init
        U, S, Vt = torch.linalg.svd(delta, full_matrices=False)
        k = min(rank_k, len(S))
        delta_approx = U[:, :k] @ torch.diag(S[:k]) @ Vt[:k, :]
        new_state[sd_key] = W_init + delta_approx

    model.load_state_dict(new_state)
    model = model.to(device)
    model.eval()
    correct = {t: 0 for t in task_names}
    total = 0
    with torch.no_grad():
        for i in range(0, len(test_pairs), 2048):
            chunk = test_pairs[i:i+2048]
            ab = torch.tensor(chunk, device=device)
            a, b = ab[:, 0], ab[:, 1]
            if "sq" in task_names:
                la, lm, ls = model(a, b)
                correct["add"] += (la.argmax(-1)==((a+b)%P)).sum().item()
                correct["mul"] += (lm.argmax(-1)==((a*b)%P)).sum().item()
                correct["sq"] += (ls.argmax(-1)==((a*a+b*b)%P)).sum().item()
            else:
                la, lm = model(a, b)
                correct["add"] += (la.argmax(-1)==((a+b)%P)).sum().item()
                correct["mul"] += (lm.argmax(-1)==((a*b)%P)).sum().item()
            total += a.numel()
    return {t: correct[t]/total for t in task_names}


# ═══════════════════════════════════════════════════════════════════════════
# Plotting
# ═══════════════════════════════════════════════════════════════════════════

def plot_singular_spectra(analyses, model_name, plot_dir, suffix=""):
    """Singular value spectra for all weight matrices."""
    attn_keys = [k for k in analyses if k.startswith("L") and not k.endswith(("FF1","FF2"))]
    mlp_keys = [k for k in analyses if k.endswith(("FF1", "FF2"))]
    head_keys = [k for k in analyses if k.startswith("head_")]
    other_keys = [k for k in analyses if k == "tok_emb"]

    groups = [
        ("Attention", attn_keys),
        ("MLP", mlp_keys),
        ("Heads", head_keys),
    ]

    fig, axes = plt.subplots(1, len(groups), figsize=(6*len(groups), 5))
    for ax, (title, keys) in zip(axes, groups):
        for k in sorted(keys):
            S = analyses[k]["S"]
            S_norm = S / S[0]
            ax.semilogy(range(1, len(S)+1), S_norm, '.-', label=k, markersize=3, lw=1.2)
        ax.set_xlabel("Singular value index")
        ax.set_ylabel("σᵢ / σ₁")
        ax.set_title(title)
        ax.legend(fontsize=7, ncol=2)
        ax.set_ylim(1e-4, 1.5)

    fig.suptitle(f"Singular Value Spectra{suffix} — {model_name}", fontsize=13)
    fig.tight_layout()
    tag = "delta" if suffix else "final"
    fig.savefig(plot_dir / f"figSVD_{tag}_{model_name}.png", dpi=150)
    plt.close(fig)
    print(f"  saved figSVD_{tag}_{model_name}")


def plot_effective_rank(analyses, model_name, plot_dir, suffix=""):
    """Bar chart of effective rank at 90%, 95%, 99%."""
    keys = sorted(analyses.keys())
    fig, ax = plt.subplots(figsize=(12, 5))
    x = np.arange(len(keys))
    w = 0.25

    for i, (thresh, color) in enumerate([("k90", "#2ca02c"), ("k95", "#ff7f0e"), ("k99", "#d62728")]):
        vals = [analyses[k][thresh] for k in keys]
        ax.bar(x + i*w, vals, w, label=f"{thresh[1:]}% energy", color=color, alpha=0.8)

    full_ranks = [analyses[k]["full_rank"] for k in keys]
    ax.bar(x + 3*w, full_ranks, w, label="full rank", color="#888", alpha=0.3)

    ax.set_xticks(x + 1.5*w)
    ax.set_xticklabels(keys, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Effective rank")
    ax.legend()
    tag = " (Δ from init)" if suffix else " (final weights)"
    ax.set_title(f"Effective Rank{tag} — {model_name}")
    fig.tight_layout()
    ftag = "delta" if suffix else "final"
    fig.savefig(plot_dir / f"figRANK_{ftag}_{model_name}.png", dpi=150)
    plt.close(fig)
    print(f"  saved figRANK_{ftag}_{model_name}")


def plot_reconstruction_accuracy(recon_results, baseline, task_names, model_name, plot_dir):
    """Accuracy vs rank-k per-matrix SVD reconstruction."""
    ks = sorted(recon_results.keys())
    fig, ax = plt.subplots(figsize=(8, 5))
    TASK_COLORS = {"add": "#1f77b4", "mul": "#d62728", "sq": "#2ca02c"}
    for t in task_names:
        accs = [recon_results[k][t] for k in ks]
        ax.plot(ks, accs, 'o-', color=TASK_COLORS[t], label=t, lw=2, markersize=5)
        ax.axhline(baseline[t], color=TASK_COLORS[t], ls=":", alpha=0.3)
    ax.set_xlabel("SVD rank k (per matrix)")
    ax.set_ylabel("Test accuracy")
    ax.set_ylim(0, 1.05)
    ax.axhline(1/97, color="gray", ls=":", alpha=0.3)
    ax.legend()
    ax.set_title(f"Per-Matrix Rank-k SVD Reconstruction — {model_name}\n"
                 f"(every weight matrix truncated to rank k)")
    fig.tight_layout()
    fig.savefig(plot_dir / f"figSVD_recon_{model_name}.png", dpi=150)
    plt.close(fig)
    print(f"  saved figSVD_recon_{model_name}")


# ═══════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════

def run(model_type, checkpoint_path, model_name, task_names, plot_dir):
    print(f"\n{'='*70}")
    print(f"  {model_name}")
    print(f"{'='*70}")

    device = get_device()
    data = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    cfg_dict = data["cfg"]
    P = cfg_dict["P"]

    if model_type == "dual":
        cfg = MultiTaskConfig(**{k: cfg_dict[k] for k in MultiTaskConfig.__dataclass_fields__ if k in cfg_dict})
        model = MultiTaskTransformer(cfg)
    else:
        cfg = TriTaskConfig(**{k: cfg_dict[k] for k in TriTaskConfig.__dataclass_fields__ if k in cfg_dict})
        model = TriTaskTransformer(cfg)

    init_state = data["init_state"]
    _, final_state = data["checkpoints"][-1]

    train_pairs, test_pairs = build_dataset(P, cfg.TRAIN_FRACTION, cfg.SEED)

    # Extract matrices
    matrices_final = extract_weight_matrices(model, final_state)
    matrices_init = extract_weight_matrices(model, init_state)

    # ── SVD of final weights ──────────────────────────────────────────────
    print("\n--- SVD of final weight matrices ---")
    analyses_final = {}
    for name in sorted(matrices_final.keys()):
        W = matrices_final[name]
        a = analyze_matrix(W, name)
        analyses_final[name] = a
        print(f"  {name:12s} {str(a['shape']):>12s}  "
              f"k90={a['k90']:3d}  k95={a['k95']:3d}  k99={a['k99']:3d}  "
              f"full={a['full_rank']:3d}  "
              f"σ1={a['S'][0]:.3f}  σ1/σn={a['condition']:.1f}")

    # ── SVD of weight deltas ──────────────────────────────────────────────
    print("\n--- SVD of weight DELTAS (ΔW = W_final - W_init) ---")
    analyses_delta = {}
    for name in sorted(matrices_final.keys()):
        delta = matrices_final[name] - matrices_init[name]
        if delta.norm() < 1e-12:
            print(f"  {name:12s} — no change")
            continue
        a = analyze_matrix(delta, name)
        analyses_delta[name] = a
        print(f"  {name:12s} {str(a['shape']):>12s}  "
              f"k90={a['k90']:3d}  k95={a['k95']:3d}  k99={a['k99']:3d}  "
              f"full={a['full_rank']:3d}  "
              f"σ1={a['S'][0]:.3f}  σ1/σn={a['condition']:.1f}")

    # ── Compression table ─────────────────────────────────────────────────
    print("\n--- Compression ratios (weight deltas) ---")
    print(f"{'Matrix':<12s}  {'Shape':>12s}  {'k':>4s}  {'Energy':>7s}  {'Ratio':>7s}  {'Params(k)':>10s}  {'Params(full)':>12s}")
    for name in sorted(analyses_delta.keys()):
        a = analyses_delta[name]
        d1, d2 = a["shape"]
        for k in [2, 3, 5, 10, a["k90"], a["k99"]]:
            k = min(k, a["full_rank"])
            if k in a["compressions"]:
                c = a["compressions"][k]
            else:
                storage_svd = k * (d1 + d2 + 1)
                energy = a["cum_energy"][k-1]
                c = {"ratio": d1*d2 / storage_svd, "energy": energy}
            params_k = k * (d1 + d2 + 1)
            params_full = d1 * d2
            print(f"  {name:<12s}  {str(a['shape']):>12s}  k={k:3d}  "
                  f"{c['energy']:6.4f}  {c['ratio']:6.1f}x  "
                  f"{params_k:>10,}  {params_full:>12,}")

    # ── Reconstruction accuracy ───────────────────────────────────────────
    print("\n--- Reconstruction accuracy (per-matrix rank-k SVD of deltas) ---")

    # Baseline
    model.load_state_dict(final_state)
    model = model.to(device)
    model.eval()
    correct = {t: 0 for t in task_names}; total = 0
    with torch.no_grad():
        for i in range(0, len(test_pairs), 2048):
            chunk = test_pairs[i:i+2048]
            ab = torch.tensor(chunk, device=device)
            a, b = ab[:, 0], ab[:, 1]
            if "sq" in task_names:
                la, lm, ls = model(a, b)
                correct["add"] += (la.argmax(-1)==((a+b)%P)).sum().item()
                correct["mul"] += (lm.argmax(-1)==((a*b)%P)).sum().item()
                correct["sq"] += (ls.argmax(-1)==((a*a+b*b)%P)).sum().item()
            else:
                la, lm = model(a, b)
                correct["add"] += (la.argmax(-1)==((a+b)%P)).sum().item()
                correct["mul"] += (lm.argmax(-1)==((a*b)%P)).sum().item()
            total += a.numel()
    baseline = {t: correct[t]/total for t in task_names}
    print(f"  Baseline: {baseline}")

    recon_results = {}
    for rank_k in [1, 2, 3, 4, 5, 8, 10, 15, 20, 30, 50, 64]:
        accs = write_truncated_svd(model, init_state, final_state,
                                    matrices_final, matrices_init,
                                    rank_k, device, test_pairs, P, task_names)
        recon_results[rank_k] = accs
        acc_str = " | ".join(f"{t}={accs[t]:.3f}" for t in task_names)
        print(f"  rank={rank_k:3d}: [{acc_str}]")

    # ── Plots ─────────────────────────────────────────────────────────────
    print("\n--- Plots ---")
    plot_dir.mkdir(exist_ok=True)
    plot_singular_spectra(analyses_final, model_name, plot_dir)
    plot_singular_spectra(analyses_delta, model_name, plot_dir, suffix=" (Δ from init)")
    plot_effective_rank(analyses_final, model_name, plot_dir)
    plot_effective_rank(analyses_delta, model_name, plot_dir, suffix=" (Δ)")
    plot_reconstruction_accuracy(recon_results, baseline, task_names, model_name, plot_dir)

    # ── Summary ───────────────────────────────────────────────────────────
    print(f"\n{'─'*60}")
    print(f"SUMMARY: {model_name}")
    print(f"{'─'*60}")
    print(f"\nWeight deltas — effective rank:")
    for name in sorted(analyses_delta.keys()):
        a = analyses_delta[name]
        print(f"  {name:12s}: k90={a['k90']:3d}, k99={a['k99']:3d}, full={a['full_rank']:3d}")
    print(f"\nReconstruction accuracy (rank-k SVD of all deltas):")
    for k in [3, 5, 10, 20]:
        if k in recon_results:
            acc_str = " | ".join(f"{t}={recon_results[k][t]:.3f}" for t in task_names)
            print(f"  rank={k:3d}: [{acc_str}]")


def main():
    PLOT_DIR = Path(__file__).parent / "plots_separability"
    SEED = 42

    dual_path = Path(__file__).parent / "modadd_modmul" / "results" / f"multitask_s{SEED}.pt"
    if dual_path.exists():
        run("dual", dual_path, f"dual_s{SEED}", ["add", "mul"], PLOT_DIR)

    tri_path = Path(__file__).parent / "tri_task" / "results" / f"tritask_wd1_s{SEED}.pt"
    if tri_path.exists():
        run("tri", tri_path, f"tri_s{SEED}", ["add", "mul", "sq"], PLOT_DIR)


if __name__ == "__main__":
    main()
