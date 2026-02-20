#!/usr/bin/env python3
"""
Quick comparison: Head SVD vs gradient PCA for finding task subspaces.

Head SVD: Just take the row space of each head's weight matrix.
Gradient PCA: The expensive approach from probe 3 (pre-computed, loaded from cache).

Compares:
  1. Subspace overlap between head SVD directions across tasks
  2. Agreement between head SVD and gradient PCA directions
  3. Ablation using head SVD directions (do they work as well?)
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
# Model definitions (minimal)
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
# Subspace tools
# ═══════════════════════════════════════════════════════════════════════════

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


# ═══════════════════════════════════════════════════════════════════════════
# Gradient PCA (for comparison — recomputed fresh)
# ═══════════════════════════════════════════════════════════════════════════

def gradient_pca_on_z(model, pairs, p, device, task_names, k=20, batch_size=512):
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
        z.requires_grad_(True); z.retain_grad()

        y_add = (a + b) % p; y_mul = (a * b) % p
        g_add = torch.autograd.grad(loss_fn(model.head_add(z), y_add), z, retain_graph=True)[0]
        grads["add"].append(g_add.detach().cpu())

        retain = "sq" in task_names
        g_mul = torch.autograd.grad(loss_fn(model.head_mul(z), y_mul), z, retain_graph=retain)[0]
        grads["mul"].append(g_mul.detach().cpu())

        if "sq" in task_names:
            y_sq = (a*a + b*b) % p
            g_sq = torch.autograd.grad(loss_fn(model.head_sq(z), y_sq), z)[0]
            grads["sq"].append(g_sq.detach().cpu())

    evecs = {}
    for t in task_names:
        G = torch.cat(grads[t], dim=0).float()
        G = G - G.mean(dim=0, keepdim=True)
        C = (G.T @ G) / (G.shape[0] - 1)
        evals, ec = torch.linalg.eigh(C)
        idx = evals.argsort(descending=True)
        evecs[t] = ec[:, idx][:, :k]
    return evecs


# ═══════════════════════════════════════════════════════════════════════════
# Ablation with head SVD directions
# ═══════════════════════════════════════════════════════════════════════════

def ablate_and_eval(model, pairs, p, device, task_names, V_remove, batch_size=512):
    """Project out columns of V_remove from z, measure all tasks."""
    model.eval()
    Q, _ = torch.linalg.qr(V_remove.float())
    P_perp = (torch.eye(Q.shape[0]) - Q @ Q.T).to(device)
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
            z_abl = z @ P_perp.T
            y_add = (a+b) % p; y_mul = (a*b) % p
            correct["add"] += (model.head_add(z_abl).argmax(-1) == y_add).sum().item()
            correct["mul"] += (model.head_mul(z_abl).argmax(-1) == y_mul).sum().item()
            if "sq" in task_names:
                y_sq = (a*a + b*b) % p
                correct["sq"] += (model.head_sq(z_abl).argmax(-1) == y_sq).sum().item()
            total += a.numel()
    return {t: correct[t]/total for t in task_names}


# ═══════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════

TASK_COLORS = {"add": "#1f77b4", "mul": "#d62728", "sq": "#2ca02c"}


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

    _, final_state = data["checkpoints"][-1]
    model.load_state_dict(final_state)
    model = model.to(device)
    model.eval()

    train_pairs, test_pairs = build_dataset(P, cfg.TRAIN_FRACTION, cfg.SEED)
    all_pairs = train_pairs + test_pairs

    # ── Head SVD ──────────────────────────────────────────────────────────
    print("\n--- Head SVD (instant, no forward passes) ---")
    head_svd = {}
    for t in task_names:
        W = getattr(model, f"head_{t}").weight.detach().cpu().float()  # (97, 128)
        U, S, Vt = torch.linalg.svd(W, full_matrices=False)
        # Vt: (97, 128) — rows are right singular vectors
        # Columns of V = rows of Vt transposed = directions in z-space the head reads
        head_svd[t] = {"V": Vt.T, "S": S}  # V: (128, 97)
        print(f"  head_{t}: top-5 singular values = {S[:5].tolist()}")
        print(f"    effective rank (S > 1% of S_max): {(S > 0.01*S.max()).sum().item()}")

    # ── Compare head SVD subspaces ────────────────────────────────────────
    print("\n--- Head SVD subspace overlap (top-k right singular vectors) ---")
    for k in [5, 10, 20]:
        print(f"\n  k={k}:")
        for i, t1 in enumerate(task_names):
            for t2 in task_names[i+1:]:
                ov = mean_cos2(head_svd[t1]["V"][:, :k], head_svd[t2]["V"][:, :k])
                print(f"    {t1} vs {t2}: mean cos² = {ov:.4f}")

    # ── Gradient PCA ──────────────────────────────────────────────────────
    print("\n--- Gradient PCA (for comparison) ---")
    grad_evecs = gradient_pca_on_z(model, all_pairs, P, device, task_names)

    # ── Compare head SVD vs gradient PCA ──────────────────────────────────
    print("\n--- Head SVD vs Gradient PCA agreement ---")
    for k in [5, 10, 20]:
        print(f"\n  k={k}:")
        for t in task_names:
            ov = mean_cos2(head_svd[t]["V"][:, :k], grad_evecs[t][:, :k])
            print(f"    {t}: head_SVD vs grad_PCA  mean cos² = {ov:.4f}")

    # ── Ablation comparison ───────────────────────────────────────────────
    print("\n--- Ablation: Head SVD directions vs Gradient PCA directions ---")

    K_ABL = 10
    # Baseline
    baseline = ablate_and_eval(model, test_pairs, P, device, task_names,
                                torch.zeros(128, 0))  # no removal = identity

    # Actually compute baseline properly
    correct = {t: 0 for t in task_names}; total = 0
    with torch.no_grad():
        for i in range(0, len(test_pairs), 512):
            chunk = test_pairs[i:i+512]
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

    print(f"\n  Removing top-{K_ABL} directions per task:")
    for t_rem in task_names:
        # Head SVD ablation
        V_svd = head_svd[t_rem]["V"][:, :K_ABL]
        acc_svd = ablate_and_eval(model, test_pairs, P, device, task_names, V_svd)

        # Gradient PCA ablation
        V_grad = grad_evecs[t_rem][:, :K_ABL]
        acc_grad = ablate_and_eval(model, test_pairs, P, device, task_names, V_grad)

        print(f"\n    Remove {t_rem} (head SVD k={K_ABL}):")
        for t in task_names:
            print(f"      {t}: {acc_svd[t]:.4f}  (drop={baseline[t]-acc_svd[t]:+.4f})")
        print(f"    Remove {t_rem} (grad PCA k={K_ABL}):")
        for t in task_names:
            print(f"      {t}: {acc_grad[t]:.4f}  (drop={baseline[t]-acc_grad[t]:+.4f})")

    # ── Plot ──────────────────────────────────────────────────────────────
    print("\n--- Plot ---")
    plot_dir.mkdir(exist_ok=True)

    # Comparison bar chart
    fig, axes = plt.subplots(1, len(task_names), figsize=(6*len(task_names), 5), sharey=True)
    if len(task_names) == 2:
        axes = list(axes)

    for ax, t_rem in zip(axes, task_names):
        V_svd = head_svd[t_rem]["V"][:, :K_ABL]
        acc_svd = ablate_and_eval(model, test_pairs, P, device, task_names, V_svd)
        V_grad = grad_evecs[t_rem][:, :K_ABL]
        acc_grad = ablate_and_eval(model, test_pairs, P, device, task_names, V_grad)

        x = np.arange(len(task_names))
        w = 0.35
        bars1 = ax.bar(x - w/2, [acc_svd[t] for t in task_names], w,
                        label="Head SVD", color="steelblue", alpha=0.8)
        bars2 = ax.bar(x + w/2, [acc_grad[t] for t in task_names], w,
                        label="Grad PCA", color="coral", alpha=0.8)
        ax.set_xticks(x); ax.set_xticklabels(task_names)
        ax.set_ylabel("Accuracy after ablation")
        ax.set_ylim(0, 1.05)
        ax.set_title(f"Remove {t_rem} (k={K_ABL})")
        ax.axhline(1/97, color="gray", ls=":", alpha=0.5)
        ax.legend(fontsize=8)

    fig.suptitle(f"Head SVD vs Gradient PCA Ablation — {model_name}", fontsize=13)
    fig.tight_layout()
    fig.savefig(plot_dir / f"figHSVD_{model_name}.png", dpi=150)
    plt.close(fig)
    print(f"  saved figHSVD_{model_name}")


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
