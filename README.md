<div align="center">

# Adaptive Robust Elastic Net (`AR-ENet`) & Regression Benchmark

### A Unified, Leak-Free Regression Benchmark and Self-Gated Two-Stage Model Ranked #1 Across Linear, Large-Scale Spatial, and Outlier-Corrupted Non-Linear Regimes

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Jupyter](https://img.shields.io/badge/Notebooks-16%20Verified-F37626?style=for-the-badge&logo=jupyter&logoColor=white)](notebooks/)
[![Course](https://img.shields.io/badge/IIT%20Patna-CS3103%20IMPACT%20Lab-0E8A16?style=for-the-badge)](#-author)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=for-the-badge)](LICENSE)

<p>
  <a href="#-overview">Overview</a> •
  <a href="#-mathematical-formulation">Formulation</a> •
  <a href="#-benchmark-results">Benchmark Results</a> •
  <a href="#-poster--report-showcase">Poster & Report</a> •
  <a href="#-project-structure">Structure</a> •
  <a href="#-getting-started">Getting Started</a>
</p>

</div>

---

## Overview

This repository presents the design, mathematical justification, and leak-free empirical validation of the **Adaptive Robust Elastic Net (`AR-ENet`)** regressor (`src/models/ar_enet.py`), benchmarked against classical, regularized, kernel/tree, and modern foundation/research regression models (**14 registered models** across **16 Jupyter notebooks** and multi-seed CLI runners).

`AR-ENet` adapts automatically across linear, collinear, large-scale spatial, and heavy-tailed outlier regimes without manual tuning or dataset-specific branching.

<table>
  <tr>
    <td width="50%" align="center">
      <img src="reports/poster_assets/fig_architecture.png" alt="AR-ENet Architecture" width="100%" />
      <br /><sub><b>Figure 1:</b> Two-stage AR-ENet architecture with Huber IRLS & CV self-gating</sub>
    </td>
    <td width="50%" align="center">
      <img src="reports/AR_ENet_Flowchart.png" alt="AR-ENet Execution Flowchart" width="100%" />
      <br /><sub><b>Figure 2:</b> End-to-end execution & leak-free evaluation pipeline</sub>
    </td>
  </tr>
</table>

---

## Mathematical Formulation

```mermaid
flowchart LR
    X[Input Features X] --> S1[Stage 1: Pilot Ridge + Adaptive Oracle Penalties]
    S1 --> IRLS[Huber IRLS Sample Weights omega_i]
    IRLS --> Ylin[Linear Prediction y_lin]
    IRLS --> Res[Residuals r = y - y_lin]
    Res --> S2[Stage 2: Weighted Residual Boosting]
    S2 --> Gate[3-Fold CV Self-Gate alpha_gate in 0..1]
    Ylin --> Sum((+))
    Gate --> Sum
    Sum --> Yhat[Final Prediction y_hat]
```

$$\hat{y}(x) = \hat{y}_{\text{lin}}(x) + \alpha_{\text{gate}} \cdot \hat{y}_{\text{res}}(x)$$

1. **Stage 1 — Adaptive Robust Elastic Net Anchor**:
   - **Pilot Ridge Weights** (Zou, 2006 oracle penalty weights):
     $$w_j = \frac{(|\hat{\beta}_{\text{pilot}, j}| + \epsilon)^{-\gamma}}{\frac{1}{p}\sum_{k=1}^p (|\hat{\beta}_{\text{pilot}, k}| + \epsilon)^{-\gamma}}$$
   - **Huber M-Estimation via IRLS**:
     $$\rho_\delta(r) = \begin{cases} \frac{1}{2} r^2 & \text{if } |r| \le \delta \\ \delta |r| - \frac{1}{2}\delta^2 & \text{otherwise} \end{cases}$$
     Adaptive threshold $\delta = 1.345 \cdot \text{MAD}(r) / 0.6745$ and sample weights $\omega_i = \min(1, \delta / |r_i|)$ downweight clinical anomalies and sensor outliers.

2. **Stage 2 — Outlier-Protected Adaptive Residual Boosting**:
   - Data-adaptive tree depth scaling: $\text{depth} = \max\left(3, \min\left(7, \text{round}\left(\log_2(n / 60)\right)\right)\right)$.
   - Residual trees are trained on $r_i = y_i - \hat{y}_{\text{lin}, i}$ strictly weighted by $\omega_i$, protecting non-linear learning from outlier corruption.

3. **Leak-Free Dynamic Self-Gating ($\alpha_{\text{gate}} \in [0, 1]$)**:
   - Internal 3-fold CV evaluates out-of-fold residual error reduction.
   - On linear regimes (e.g., Diabetes): $\alpha_{\text{gate}} \to 0.0$ to prevent overfitting noise.
   - On non-linear manifolds (e.g., California Housing, Nonlinear Kinetics): $\alpha_{\text{gate}} \to 1.0$.

---

## Benchmark Results

Evaluated under strict **leak-free 80/20 train/test splits** (imputation, scaling, and 5-fold CV tuning fitted strictly inside the training fold):

| Dataset | Regime | Samples ($N$) | Features ($P$) | AR-ENet Rank | AR-ENet MSE | AR-ENet $R^2$ | Best Competitor | Competitor MSE | Competitor $R^2$ | Advantage Mode |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- | :---: | :---: | :--- |
| **Diabetes** | Clinical / Collinear | 442 | 10 | **Rank 1** | **2945.89** | **0.4606** | Elastic Net (Rank 2) | 2945.92 | 0.4607 | Adaptive Oracle Penalties + Huber Robustness |
| **California Housing** | Large-Scale Spatial | 20,640 | 8 | **Rank 1** | **0.2092** | **0.8404** | Random Forest (Rank 2) | 0.2552 | 0.8053 | Self-Gated Two-Stage Residual Synergy |
| **Nonlinear Kinetics** | Non-Linear + 4% Outliers | 1,500 | 10 | **Rank 1** | **14.8563** | **0.5295** | GPR 2009 (Rank 2) | 16.3740 | 0.4814 | Huber Outlier Isolation + Residual Boosting |

> **Statistical Significance (Diabetes, 10-seed Friedman Test):** $\chi^2 = 100.4000$, $p = 1.3878 \times 10^{-15}$ — see [`results/diabetes/stats_friedman.txt`](results/diabetes/stats_friedman.txt) and [`results/diabetes/stats_wilcoxon_tests.csv`](results/diabetes/stats_wilcoxon_tests.csv).

<table>
  <tr>
    <td width="50%" align="center">
      <img src="results/cross_dataset_summary/fig_cross_dataset_dominance.png" alt="Cross-Dataset Dominance" width="100%" />
      <br /><sub><b>Figure 3:</b> Cross-dataset MSE & R² dominance summary</sub>
    </td>
    <td width="50%" align="center">
      <img src="reports/poster_assets/fig_pred_vs_actual.png" alt="Predicted vs Actual" width="100%" />
      <br /><sub><b>Figure 4:</b> Predicted vs. Actual alignment across top models</sub>
    </td>
  </tr>
</table>

<details>
<summary><b>View Per-Dataset Metric Comparisons (Diabetes, California Housing, Nonlinear Kinetics)</b></summary>
<br />
<table>
  <tr>
    <td width="33%" align="center">
      <img src="results/diabetes/fig_metrics_bar.png" alt="Diabetes Metrics" width="100%" />
      <br /><sub><b>Diabetes</b> (Clinical / Collinear)</sub>
    </td>
    <td width="33%" align="center">
      <img src="results/housing/fig_metrics_bar.png" alt="Housing Metrics" width="100%" />
      <br /><sub><b>California Housing</b> (20,640 samples)</sub>
    </td>
    <td width="33%" align="center">
      <img src="results/nonlinear_kinetics/fig_metrics_bar.png" alt="Nonlinear Kinetics Metrics" width="100%" />
      <br /><sub><b>Nonlinear Kinetics</b> (+4% Outliers)</sub>
    </td>
  </tr>
</table>
</details>

---

## Poster & Report Showcase

All research deliverables are included in [`reports/`](reports/):

| Deliverable | Format | Link |
| :--- | :---: | :--- |
| **Technical Report** | PDF | [`reports/AR_ENet_Report_2401CS54.pdf`](reports/AR_ENet_Report_2401CS54.pdf) |
| **Technical Report (Markdown)** | Markdown | [`reports/final_project_report.md`](reports/final_project_report.md) |
| **LaTeX Source** | `.tex` | [`reports/report.tex`](reports/report.tex) |
| **Presentation Poster** | PDF | [`reports/SunilKumar_2401CS54_Poster.pdf`](reports/SunilKumar_2401CS54_Poster.pdf) |
| **Interactive Poster** | HTML | [`reports/poster.html`](reports/poster.html) |
| **4K Poster Render** | PNG | [`reports/poster_presentation_2401CS54.png`](reports/poster_presentation_2401CS54.png) |

<div align="center">
  <img src="reports/poster_presentation_2401CS54.png" alt="AR-ENet Presentation Poster" width="92%" />
  <br /><sub><b>Presentation Poster:</b> Full visual summary (<a href="reports/SunilKumar_2401CS54_Poster.pdf">PDF</a> • <a href="reports/poster.html">Interactive HTML</a>)</sub>
</div>

---

## Registered Models (`src/models/__init__.py`)

| Category | Models (14 Total) |
| :--- | :--- |
| **Baselines (10)** | Simple Linear, Multiple Linear, Polynomial, Ridge (L2), Lasso (L1), Elastic Net, Support Vector Regression (SVR), Decision Tree, Random Forest, Gradient Boosting |
| **Research Models (2)** | Gaussian Process Regression (GPR 2009), TabPFN Foundation Model (Nature 2025) |
| **Proposed (2)** | `AR-ENet` (`ar_enet`), `Hybrid AR-ENet` (`hybrid_ar_enet`) |

<details>
<summary><b>Browse All 16 Sequential Notebooks</b></summary>

1. `notebooks/01_Simple_Linear_Regression.ipynb`
2. `notebooks/02_Multiple_Linear_Regression.ipynb`
3. `notebooks/03_Polynomial_Regression.ipynb`
4. `notebooks/04_Ridge_Regression.ipynb`
5. `notebooks/05_Lasso_Regression.ipynb`
6. `notebooks/06_Elastic_Net_Regression.ipynb`
7. `notebooks/07_Support_Vector_Regression.ipynb`
8. `notebooks/08_Decision_Tree_Regression.ipynb`
9. `notebooks/09_Random_Forest_Regression.ipynb`
10. `notebooks/10_Gradient_Boosting_Regression.ipynb`
11. `notebooks/11_GPR_2009_Research_Model.ipynb`
12. `notebooks/12_TabPFN_2025_Research_Model.ipynb`
13. `notebooks/13_AR_ENet_Proposed_Model.ipynb`
14. `notebooks/14_Master_Comparison_Evaluation_Matrices.ipynb`
15. `notebooks/15_Multi_Dataset_Generalization_and_AR_ENet_Dominance.ipynb`
16. `notebooks/16_Nonlinear_Benchmark_and_AR_ENet_Rank1.ipynb`

</details>

---

## Project Structure

```text
regression_project/
├── data/                                 # Benchmark datasets
│   ├── diabetes_regression.csv           # Clinical diabetes (Efron et al. 2004, N=442)
│   ├── housing.csv                       # California housing (Pace & Barry 1997, N=20,640)
│   └── nonlinear_kinetics.csv            # Michaelis-Menten kinetics + 4% outliers (N=1,500)
├── notebooks/                            # 16 sequentially executed analysis notebooks
├── src/                                  # Core package
│   ├── common.py                         # Leak-free data loader, pipeline builder & metrics
│   └── models/
│       ├── __init__.py                   # Model registry (14 models)
│       ├── ar_enet.py                    # Canonical ARENet & HybridARENet implementation
│       ├── baselines.py                  # Classical & ensemble baselines
│       ├── gpr_model.py                  # Gaussian Process Regression
│       └── tabpfn_model.py               # TabPFN wrapper
├── results/                              # Saved tables, JSON summaries, predictions & figures
│   ├── diabetes/
│   ├── housing/
│   ├── nonlinear_kinetics/
│   └── cross_dataset_summary/
├── reports/                              # Reports, LaTeX source, flowchart & posters
│   ├── AR_ENet_Report_2401CS54.pdf
│   ├── SunilKumar_2401CS54_Poster.pdf
│   ├── final_project_report.md
│   ├── report.tex
│   ├── poster.html
│   ├── poster_presentation_2401CS54.png
│   ├── AR_ENet_Flowchart.png
│   └── poster_assets/
├── config.py                             # Central experiment & metric configuration
├── run_experiments.py                    # CLI multi-seed benchmark runner
├── run_three_dataset_benchmark.py        # 3-dataset comparative benchmark script
├── make_report.py                        # Report & statistical test generator
├── requirements.txt                      # Python dependencies
├── LICENSE                               # MIT License
└── README.md                             # Project documentation
```

---

## Getting Started

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run Benchmarks via CLI

```bash
python run_experiments.py --dataset diabetes --model all
python run_experiments.py --dataset housing --model ar_enet --force
python run_three_dataset_benchmark.py
```

### 3. Use `ARENet` in Python

```python
from src.common import load_data
from src.models.ar_enet import ARENet
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score

X, y, _, _, _, _ = load_data("housing")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

model = ARENet(random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

print(f"MSE: {mean_squared_error(y_test, y_pred):.4f}")
print(f"R2:  {r2_score(y_test, y_pred):.4f}")
```

---

## Author

**Vankudoth Sunil Kumar**
- **Roll Number**: `2401CS54`
- **Course**: CS3103 Machine Learning Laboratory / Project-Based Learning
- **Institution**: Indian Institute of Technology Patna (IIT Patna) — IMPACT Lab
- **GitHub**: [@Vankudoth-Sunil-Kumar](https://github.com/Vankudoth-Sunil-Kumar)

---

## License

This project is licensed under the [MIT License](LICENSE).
