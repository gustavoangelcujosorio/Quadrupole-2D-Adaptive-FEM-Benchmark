# Asymptotic Convergence and Computational Cost Analysis of the Adaptive Finite Element Method for the 2D Quadrupole Electrostatic Potential

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10](https://img.shields.io/badge/Python-3.10-3776AB.svg?logo=python&logoColor=white)](https://www.python.org/)
[![FEniCS](https://img.shields.io/badge/FEniCS-2019.1.0-009688.svg)](https://fenicsproject.org/)

Official repository, deterministic FEniCS benchmark code, and consolidated dataset for the research article:  
**"Análisis de Convergencia Asintótica y Costo Computacional del Método del Elemento Finito con Refinamiento Adaptativo para el Potencial Electrostático Cuadrupolar 2D"** (*Preprint / Benchmark Dataset*, 2026).

---

## Overview

Establishing reliable numerical reference solutions (**Ground Truth**) to audit physics-informed surrogate models (such as PINNs) requires strict spatial independence verification and unbiased resource profiling. This repository implements a deterministic, single-threaded Finite Element Method (FEM) benchmark in **FEniCS** for the 2D electrostatic potential of an electric quadrupole governed by Poisson's equation:

```math
\nabla^2 \varphi(x,y) = -\frac{\rho(x,y)}{\epsilon_0} \quad \text{in } \Omega = [-1, 1]^2\;\text{m}^2, \qquad \varphi|_{\partial\Omega} = 0
```

### Key Methodological Features
* **Smooth Charge Regularization:** Point charges at (±a, ±a) are regularized via infinitely differentiable Gaussian kernels (ρ ∈ C<sup>∞</sup>(Ω)) with s = 0.05 m ≪ a = 0.30 m, avoiding numerical singularities while preserving the central saddle-point topology (∇φ = **0** at the origin).
* **Strict Hardware Parity:** Linear algebra backends (`OMP`, `OPENBLAS`, `MKL`) are locked to `1` thread, preceded by a JIT compilation warm-up pass and evaluated over 10 interleaved runs (M<sub>k</sub> → A<sub>k</sub>) to eliminate concurrency noise and thermal drift.
* **Hierarchical Verification:** Contrasts a quasi-uniform control Delaunay hierarchy (M<sub>1</sub>–M<sub>4</sub>, 1,654 to 102,393 DoF) against a locally adaptive conforming bisection hierarchy (A<sub>1</sub>–A<sub>4</sub>, 842 to 38,202 DoF) interpolated onto a common 200 × 200 (40,000-node) evaluation grid.
* **Asymptotic Uncertainty Quantification:** Audits second-order P<sub>1</sub> convergence via Cauchy inter-mesh discrepancies, cross-validation against M<sub>4</sub>, non-constant refinement ratio Richardson extrapolation (p<sub>obs</sub>), and Roache's Grid Convergence Index (GCI with F<sub>s</sub> = 1.25).

---

## Summary of High-Resolution Results (M<sub>4</sub> vs. A<sub>4</sub>)

Full *a posteriori* metrics across all eight discretization levels are stored in [`resumen_metricas_mef.csv`](resumen_metricas_mef.csv).

| Metric | Quasi-Uniform Reference (M<sub>4</sub>) | Locally Adaptive Baseline (A<sub>4</sub>) | Relative Impact (A<sub>4</sub> vs. M<sub>4</sub>) |
| :--- | :---: | :---: | :---: |
| **Active Degrees of Freedom (DoF)** | 102,393 | 38,202 | **−62.69% DoF** |
| **Triangular Elements** | 203,687 | 75,849 | **−62.76% cells** |
| **Minimum Edge Diameter (h<sub>min</sub>)** | 0.0050 m | 0.0020 m | **2.50× finer at poles** |
| **Peak Potential (max |φ<sub>h</sub>|)** | 0.3254 V | 0.3252 V | **0.06% difference** |
| **Observed Convergence Order (p<sub>obs</sub>)** | 1.934 | 1.874 | **Confirmed O(h<sup>2</sup>)** |
| **Roache GCI (F<sub>s</sub> = 1.25)** | 0.042% | 0.095% | **Both < 0.1% threshold** |
| **Cross-Validation Error (ε<sub>A4 ↔ M4</sub>)** | Reference | 4.861 × 10<sup>−4</sup> (0.049%) | **Certified Ground Truth parity** |
| **Mesh Generation Time (T<sub>Malla</sub>)** | 0.8653 ± 0.1064 s | 0.2506 ± 0.0028 s | **3.45× speedup** |
| **Linear Solver Time (T<sub>Solv</sub>)** | 0.7975 ± 0.0620 s | 0.2098 ± 0.0077 s | **3.80× speedup** |
| **Total Cycle Time (T<sub>Total</sub>)** | 1.6628 s (52.0% mesh) | 0.4604 s (54.4% mesh) | **3.61× overall speedup** |

---

## Visual Results

### 1. Unified Mesh Independence & L<sub>2</sub>(Ω) Asymptotic Convergence (Figure I)
![Unified Convergence Study](estudio_convergencia_unificado_mef.png)

### 2. Conforming Adaptive Delaunay Topology (A<sub>2</sub> Global & 10× Zoom in A<sub>4</sub>, Figure II)
![Adaptive Mesh Diagnostic](malla_adaptativa_diagnostico_zoom.png)

### 3. Single-Thread Computational Cost Profiling (Figure III)
![Computational Cost Profiling](perfil_costo_computacional_mef.png)

### 4. Verified 2D Quadrupole Electrostatic Potential — Ground Truth φ<sub>M4</sub>(x,y) (Figure IV)
![Quadrupole Ground Truth](cuadrupolo_mef_ground_truth.png)

---

## Reproducible Environment Setup

### Option A: Conda Environment (Recommended for Linux / Ubuntu / WSL)

Create and activate the exact environment using the provided [`environment.yml`](environment.yml):

```bash
git clone https://github.com/gustavoangelcujosorio/Quadrupole-2D-Adaptive-FEM-Benchmark.git
cd Quadrupole-2D-Adaptive-FEM-Benchmark
conda env create -f environment.yml
conda activate quadrupole-fem
```

### Option B: Official FEniCS Docker Container

If you prefer not to install Conda locally, run the benchmark directly inside the official legacy FEniCS container:

```bash
git clone https://github.com/gustavoangelcujosorio/Quadrupole-2D-Adaptive-FEM-Benchmark.git
cd Quadrupole-2D-Adaptive-FEM-Benchmark
docker run --rm -v $(pwd):/home/fenics/shared -w /home/fenics/shared quay.io/fenicsproject/stable:current "python3 benchmark_mef_cuadrupolo.py"
```

---

## Running the Benchmark

Once inside the active environment, execute:

```bash
python3 benchmark_mef_cuadrupolo.py
```

The script runs the JIT cache warm-up pass, executes the 10 interleaved runs across M<sub>1</sub>–M<sub>4</sub> and A<sub>1</sub>–A<sub>4</sub>, computes Richardson extrapolation and GCI metrics, exports `resumen_metricas_mef.csv` along with IEEE 754 `float64` reference tensors (`.npy`), and regenerates all four 300-DPI figures.

---

## Citation

If you use this benchmark code or reference dataset in your research, please cite:

```bibtex
@misc{CujOsorio2026_QuadrupoleFEM,
  author       = {Cuj Osorio, Gustavo A. and Ch{\'a}vez Bosquez, Oscar A.},
  title        = {An{\'a}lisis de Convergencia Asint{\'o}tica y Costo Computacional del M{\'e}todo del Elemento Finito con Refinamiento Adaptativo para el Potencial Electrost{\'a}tico Cuadrupolar 2D},
  year         = {2026},
  howpublished = {GitHub repository},
  url          = {https://github.com/gustavoangelcujosorio/Quadrupole-2D-Adaptive-FEM-Benchmark}
}
```
