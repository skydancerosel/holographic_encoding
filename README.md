Multi-task grokking experiments showing that grokked Transformers encode learned algorithms through globally low-rank but locally full-rank weight structure. Includes training code, analysis probes (trajectory PCA, per-matrix SVD, joint SVD, circuit separability), and all figures for 15 experimental conditions (3 model scales × 5 weight decays).

---

## The Geometry of Multi-Task Grokking: Transverse Instability, Superposition, and Weight Decay Phase Structure

> Yongzhong Xu (2026)

We extend geometric analysis of grokking to multi-task modular arithmetic, training shared-trunk Transformers on dual-task (mod-add + mod-mul) and tri-task (mod-add + mod-mul + mod-sq) objectives across a systematic weight decay sweep (up to 90 runs). We find five consistent phenomena: **(1)** Tasks grok in a fixed order (mul &rarr; sq &rarr; add) with near-orthogonal task heads. **(2)** Optimization trajectories remain confined to a low-dimensional execution manifold with near-perfect integrability (&rho; &asymp; 1.000), and commutator defect onset precedes grokking in all 42 tested conditions. **(3)** Weight decay acts as a phase parameter controlling grokking timescale, Hessian curvature depth, and reconstruction threshold; zero decay has curvature but no grokking. **(4)** Solutions occupy only 4--8 PCA directions yet are full-rank, incompressible, and destroyed by &plusmn;5% scaling (holographic incompressibility). **(5)** Removing <10% of orthogonal gradient components eliminates grokking, but dual-task models recover at 50% deletion via redundant center manifolds, while tri-task models do not (transverse fragility).

The `modadd_modmul/` and `tri_task/` directories contain all training scripts and analysis code for this paper.

---

# Global Low-Rank, Local Full-Rank: The Holographic Encoding of Learned Algorithms

Code and figures for the paper:

> **Global Low-Rank, Local Full-Rank: The Holographic Encoding of Learned Algorithms**
> Yongzhong Xu (2026)

## Overview

We train shared-trunk Transformers on three modular arithmetic tasks (addition, multiplication, and x^2+y^2, all mod 97) across three model scales (315K--2.2M parameters) and five weight decay settings (15 conditions total). We systematically compare three reconstruction methods for the learned weights:

| Method | What it does | Result |
|--------|-------------|--------|
| **Trajectory PCA** | Project final weights onto top-k PCs of the training trajectory | 3--5 PCs recover >95% accuracy |
| **Per-matrix SVD** | Truncate each weight matrix's change independently | Rank 64 yields chance level |
| **Joint SVD** | Stack all weight-change vectors, single SVD | Sub-full rank also fails |

This reveals the **holographic encoding principle**: grokked solutions are *globally low-rank* in the space of learning directions but *locally full-rank* in parameter space. The only method that efficiently reconstructs the solution is the one that leverages the training trajectory itself.

### Additional findings

- **Circuit separability**: Gradient-based probes show task circuits are nearly orthogonal in activation space (selectivity index > 0.96, subspace overlap < 0.12), yet holographically entangled in weight space.
- **Weight decay modulates compressibility**: Higher WD makes the trunk *less* compressible by per-matrix SVD despite constant spectral entropy (~0.87).
- **Heads vs trunk**: Task heads are highly compressible (rank 64 gives >99%); the holographic encoding lives entirely in the shared trunk.
- **Task-agnostic PCs**: No trajectory PC is task-specific---removing any critical PC kills all three tasks simultaneously.

## Model Configurations

| Model | d_model | Layers | Heads | d_ff | Parameters |
|-------|---------|--------|-------|------|------------|
| Baseline | 128 | 2 | 4 | 256 | 315K |
| Medium | 128 | 4 | 4 | 256 | 580K |
| Large | 256 | 4 | 8 | 512 | 2.2M |

Weight decay sweep: &lambda; &isin; {0.1, 0.2, 0.3, 0.5, 1.0} for each scale.

## Repository Structure

```
holographic_encoding/
├── modadd_modmul/              # Dual-task training & analysis (mod-add + mod-mul)
│   ├── train_multitask.py
│   ├── pca_analysis.py
│   ├── commutator_analysis.py
│   └── plots/
│
├── tri_task/                   # Tri-task training & analysis (+ mod-sq)
│   ├── train_tritask.py
│   ├── pca_analysis.py
│   ├── commutator_analysis.py
│   └── plots/
│
├── scaled/                     # Scaled sweep (3 sizes x 5 WDs = 15 conditions)
│   ├── train_scaled.py                # Train all 15 models
│   ├── run_all_probes.py              # Run all probes (trajectory PCA, SVD, separability)
│   └── plots_scaled/                  # 145 figures
│       ├── fig_large_cumul_by_task.png        # Trajectory PCA by task (Fig 1)
│       ├── fig_trunk_svd_vs_wd.png            # Per-matrix SVD vs WD (Fig 2)
│       └── fig_recon_vs_params_ext.png        # 3-method comparison (Fig 3)
│
├── circuit_separability_probe.py      # Gradient-based selectivity index & subspace overlap
├── probe3_directional_ablation.py     # Directional ablation (dose-response)
├── probe3_trunk_ablation.py           # Trunk-interior SI and cross-ablation
├── probe_pc_vs_task.py                # PC removal / cumulative reconstruction
├── head_svd_comparison.py             # Head vs trunk SVD compressibility
├── weight_matrix_svd.py              # Per-matrix SVD spectra & reconstruction
│
├── plots_separability/         # 46 figures from baseline separability probes
└── .gitignore
```

## Running the Experiments

### Prerequisites

```bash
pip install torch numpy matplotlib scipy tqdm
```

### 1. Train models

```bash
# Baseline dual-task and tri-task
python modadd_modmul/train_multitask.py
python tri_task/train_tritask.py

# Scaled sweep: 3 model sizes x 5 weight decays
python scaled/train_scaled.py
```

Checkpoints are saved to `results/` subdirectories (~20GB total, excluded from git via `*.pt` in `.gitignore`).

### 2. Run probes

```bash
# All 6 probes across 15 conditions (trajectory PCA, per-matrix SVD, head SVD,
# directional ablation, trunk SI/overlap, circuit separability)
python scaled/run_all_probes.py
```

### 3. Individual analyses

```bash
python circuit_separability_probe.py       # Selectivity index, subspace overlap
python probe3_directional_ablation.py      # Dose-response ablation curves
python probe3_trunk_ablation.py            # Trunk-interior SI, cross-ablation
python probe_pc_vs_task.py                 # Cumulative & removal PC reconstruction
python head_svd_comparison.py              # Head vs trunk compressibility
python weight_matrix_svd.py               # Per-matrix SVD spectra
```

## Key Results (summary)

**k\*(95%)**: minimum trajectory PCs for >95% accuracy reconstruction

| Model | WD=0.1 | WD=0.2 | WD=0.3 | WD=0.5 | WD=1.0 |
|-------|--------|--------|--------|--------|--------|
| Baseline | 5 | 5 | 6 | 3 | 5 |
| Medium | 5 | 5 | 4 | 3 | 4 |
| Large | 4 | 3 | 3 | 2 | 2 |

**Per-matrix SVD at rank 64** (trunk only): 3%--87% accuracy depending on WD.

**Joint SVD at half rank**: 1%--11% accuracy. Full rank required for recovery.

**Selectivity index**: >0.96 across all 15 conditions (activation-level separability).

## Related Papers

- [Low-Dimensional Execution Manifolds in Transformer Learning Dynamics](https://arxiv.org/abs/2602.10496) (arXiv:2602.10496)
- [Low-Dimensional and Transversely Curved Optimization Dynamics in Grokking](https://arxiv.org/abs/2602.16746) (arXiv:2602.16746)
- [Early-Warning Signals of Grokking via Loss-Landscape Geometry](https://arxiv.org/abs/2602.16967) (arXiv:2602.16967)

## Citation

```bibtex
@article{xu2026holographic,
  title={Global Low-Rank, Local Full-Rank: The Holographic Encoding of Learned Algorithms},
  author={Xu, Yongzhong},
  journal={arXiv preprint},
  year={2026}
}
```

## License

MIT
