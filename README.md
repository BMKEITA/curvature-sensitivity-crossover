# The Curvature–Sensitivity Crossover in Repeated Unlearning Republications: Calibrated Auditing of Weight-Space and Differentially Private Defenses

Boubacar M. Keita, Diarra Kassim, and Xiaoqiang Di

School of Computer Science and Technology and Jilin Province Key Laboratory of Network and Information Security, Changchun University of Science and Technology.

---

## 1. What this repository contains

This is the complete reproducibility artifact for the manuscript

> *The Curvature–Sensitivity Crossover in Repeated Unlearning Republications:
> Calibrated Auditing of Weight-Space and Differentially Private Defenses*

The repository contains:

- the **CPU reference engine** (`fu_v4_3.py`) that implements exact Sherman–Morrison unlearning, the Analytic Gaussian DP mechanism, and the frontier utilities;
- the **GPU auditor** (`fu_v4_8_gpu.py`) that runs the per-target Monte Carlo calibration and the seed-level cluster bootstrap used in every table and figure;
- the **feature extractor** (`extract_dino_features.py`) that produces the frozen DINO ViT-B/16 embeddings for MNIST, CIFAR-10, and CIFAR-100;
- the **figure generator** (`generate_tifs_figures.py`) that produces Figures 1–3;
- the **verified execution logs** (`logs/`) for the three primary benchmarks;
- the **per-family Holm correction file** (`holm_correction_results.txt`);
- this `README.md`.

---

## 2. Environment

The artifact was produced with:

| Component | Version |
|-----------|---------|
| Python | 3.10 |
| NumPy | ≥ 1.24 |
| SciPy | ≥ 1.10 |
| PyTorch | ≥ 2.0 (CUDA 11.8 or 12.x) |
| torchvision | matching PyTorch |
| Matplotlib | ≥ 3.7 |
| pypdf (optional, for PDF text checks) | ≥ 3.0 |

A CUDA-capable GPU (NVIDIA TITAN Xp or newer) is required for the full benchmark.
The CPU engine (`fu_v4_3.py`) runs without a GPU but is ~50× slower per seed.

---

## 3. Data and feature extraction and Run the GPU auditor on each dataset with both leverage strata

The three benchmarks are built from frozen **DINO ViT-B/16** embeddings (`torch.hub.load("facebookresearch/dino:main", "dino_vitb16")`, `d = 768`), L2-normalized (`||x_i||_2 = 1`).

```bash
python extract_dino_features.py --datasets mnist cifar10 cifar100 --batch_size 256

for ds in mnist cifar10 cifar100; do
  python fu_v4_8_gpu.py \
      --features dino_${ds}.npz \
      --both_strata \
      --seeds 30 --B 3000 --M 300 \
      --ks 1 2 5 10 \
      --levels 0.10 0.15 0.25 --prim_level 0.10 \
      --composition_mode per_release --eps_dp 4.0 --adjacency remove \
      2>&1 | tee logs/03_${ds}.log
done
