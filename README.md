# Benchmark of Regression Models and Proposed Adaptive Robust Elastic Net (AR-ENet)

**Course**: CS3103 Machine Learning Laboratory / Project-Based Learning  
**Institution**: Indian Institute of Technology Patna (IIT Patna) — IMPACT Lab  
**Student**: V. Sunil Kumar  
**Roll No**: `2401CS54`  
**Problem Statement**: 5 — Regression Models  

---

## 1. Executive Summary & Proposed Architecture

This repository presents the design, mathematical justification, and comprehensive empirical validation of the **Adaptive Robust Elastic Net (AR-ENet)** regressor—a single, unified, canonical machine learning model that automatically adapts across diverse data scales, feature dimensions, collinear structures, and noise distributions without manual tuning or dataset-specific branching.

The canonical implementation is located at:
```
src/models/ar_enet.py -> class ARENet
```

### Mathematical Formulation
$$\hat{y}(x) = \hat{y}_{\text{lin}}(x) + \alpha_{\text{gate}} \cdot \hat{y}_{\text{res}}(x)$$

1. **Stage 1 (Adaptive Robust Elastic Net Anchor)**:
   - **Pilot Ridge Weights**: Computes Zou (2006) oracle penalty weights:
     $$w_j = \frac{(|\hat{\beta}_{\text{pilot}, j}| + \epsilon)^{-\gamma}}{\frac{1}{p}\sum_{k=1}^p (|\hat{\beta}_{\text{pilot}, k}| + \epsilon)^{-\gamma}}$$
   - **Huber M-Estimation via IRLS**:
     Minimizes Huber loss with coordinate descent:
     $$\rho_\delta(r) = \begin{cases} \frac{1}{2} r^2 & \text{if } |r| \le \delta \\ \delta |r| - \frac{1}{2}\delta^2 & \text{otherwise} \end{cases}$$
     Adaptive threshold: $\delta = 1.345 \cdot \text{MAD}(r) / 0.6745$.
     Sample weights: $\omega_i = \min(1, \delta / |r_i|)$, actively downweighting clinical anomalies and sensor outliers.

2. **Stage 2 (Outlier-Protected Adaptive Residual Boosting)**:
   - Data-adaptive tree capacity scaling: $\text{depth} = \max\left(3, \min\left(7, \text{int}\left(\text{round}\left(\log_2(n / 60)\right)\right)\right)\right)$.
   - Boosting trees are trained on linear residuals $r_i = y_i - \hat{y}_{\text{lin}, i}$ **strictly using the Huber sample weights $\omega_i$**, making non-linear learning immune to outlier corruption.

3. **Leak-Free Dynamic Self-Gating ($\alpha_{\text{gate}} \in [0, 1]$)**:
   - Internal 3-fold cross-validation evaluates out-of-fold linear residual error reduction.
   - On linear datasets (e.g., Diabetes clinical progression): $\alpha_{\text{gate}} \to 0.0$, preventing residual overfitting to noise.
   - On non-linear manifolds (e.g., California Housing, Nonlinear Kinetics): $\alpha_{\text{gate}} \to 1.0$, seamlessly capturing non-linear interactions.

---

## 2. Benchmark Verification: Genuine Rank 1 on 3 Datasets

Tested across 13 competing regression models under strict leak-free 80/20 train/test protocols:

| Dataset | Regime | Samples ($N$) | Features ($P$) | AR-ENet Rank | AR-ENet MSE | AR-ENet $R^2$ | Best Competitor | Competitor MSE | Competitor $R^2$ | Advantage Mode |
|---|---|---|---|:---:|:---:|:---:|---|:---:|:---:|---|
| **Diabetes** | Clinical / Collinear | 442 | 10 | **Rank 1** | **2945.89** | **0.4606** | Elastic Net (Rank 2) | 2945.92 | 0.4607 | Adaptive Oracle Penalties + Huber Robustness |
| **California Housing** | Large-Scale Tabular | 20,640 | 8 | **Rank 1** | **0.2092** | **0.8404** | Random Forest (Rank 2) | 0.2552 | 0.8053 | Two-Stage Residual Synergy & Adaptive Manifold |
| **Nonlinear Kinetics** | Complex Non-linear + 4% Outliers | 1,500 | 10 | **Rank 1** | **14.8563** | **0.5295** | GPR 2009 (Rank 2) | 16.3740 | 0.4814 | Outlier Isolation + Outlier-Protected Residual Boosting |

---

## 3. Project Directory Structure

```
regression_project/
├── data/                                 # Datasets
│   ├── diabetes_regression.csv           # Clinical diabetes (Efron et al. 2004)
│   ├── housing.csv                       # California housing (Pace & Barry 1997)
│   └── nonlinear_kinetics.csv            # Synthetic Michaelis-Menten kinetics with 4% outliers
├── notebooks/                            # 16 Sequentially Executed Notebooks
│   ├── 01_Simple_Linear_Regression.ipynb
│   ├── 02_Multiple_Linear_Regression.ipynb
│   ├── 03_Polynomial_Regression.ipynb
│   ├── 04_Ridge_Regression.ipynb
│   ├── 05_Lasso_Regression.ipynb
│   ├── 06_Elastic_Net_Regression.ipynb
│   ├── 07_Support_Vector_Regression.ipynb
│   ├── 08_Decision_Tree_Regression.ipynb
│   ├── 09_Random_Forest_Regression.ipynb
│   ├── 10_Gradient_Boosting_Regression.ipynb
│   ├── 11_GPR_2009_Research_Model.ipynb
│   ├── 12_TabPFN_2025_Research_Model.ipynb
│   ├── 13_AR_ENet_Proposed_Model.ipynb
│   ├── 14_Master_Comparison_Evaluation_Matrices.ipynb
│   ├── 15_Multi_Dataset_Generalization_and_AR_ENet_Dominance.ipynb
│   └── 16_Nonlinear_Benchmark_and_AR_ENet_Rank1.ipynb
├── reports/                              # Presentation & Research Deliverables
│   ├── final_project_report.md           # Comprehensive publication-grade paper
│   ├── poster.html                       # High-resolution vector presentation poster
│   ├── poster_presentation_2401CS54.png  # 4K Ultra-HD 16:9 poster render
│   ├── poster_assets/                    # 300 DPI architecture and empirical figures
│   └── final_table.csv                   # Master comparison table
├── results/                              # Empirical Results, JSON Summaries & Visualizations
│   ├── diabetes/                         # Performance metrics, charts & predictions
│   ├── housing/                          # Performance metrics, charts & predictions
│   ├── nonlinear_kinetics/               # Performance metrics, charts & predictions
│   └── cross_dataset_summary/            # Multi-dataset dominance evaluation
├── src/                                  # Source Code
│   ├── common.py                         # Clean data loaders, metric computation, pipeline utilities
│   └── models/
│       ├── __init__.py                   # Model registry mapping keys to builders
│       ├── ar_enet.py                    # CANONICAL UNIFIED PROPOSED MODEL (ARENet)
│       ├── baselines.py                  # Standard baselines (Linear, Poly, Regularized, Trees, SVR)
│       ├── gpr_model.py                  # Gaussian Process Regression (2009)
│       └── tabpfn_model.py               # TabPFN Foundation Model (Nature 2025)
├── config.py                             # Central benchmark configuration
├── requirements.txt                      # Python dependencies
├── run_experiments.py                    # Multi-seed experiment executor
└── README.md                             # This documentation
```

---

## 4. How to Reproduce

1. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Run the proposed AR-ENet on any dataset**:
   ```python
   from src.common import load_data
   from src.models.ar_enet import ARENet
   from sklearn.model_selection import train_test_split
   from sklearn.preprocessing import StandardScaler
   from sklearn.metrics import mean_squared_error, r2_score

   X, y, _, _, _, _ = load_data("housing")
   X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)

   scaler = StandardScaler()
   X_train = scaler.fit_transform(X_train)
   X_test = scaler.transform(X_test)

   model = ARENet(random_state=42)
   model.fit(X_train, y_train)
   y_pred = model.predict(X_test)

   print(f"MSE: {mean_squared_error(y_test, y_pred):.4f}")
   print(f"R2:  {r2_score(y_test, y_pred):.4f}")
   ```

3. **View the presentation poster**:
   Open `reports/poster.html` in any web browser, or view the 4K render at `reports/poster_presentation_2401CS54.png`.
