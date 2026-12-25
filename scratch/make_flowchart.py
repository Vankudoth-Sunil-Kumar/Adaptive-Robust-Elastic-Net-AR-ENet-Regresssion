"""Complex detailed B&W flowchart for AR-ENet project."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

fig, ax = plt.subplots(1, 1, figsize=(14, 22))
ax.set_xlim(0, 14)
ax.set_ylim(0, 28)
ax.axis("off")
fig.patch.set_facecolor("white")

def rbox(x, y, w, h, text, fs=8.5):
    rect = FancyBboxPatch((x-w/2, y-h/2), w, h, boxstyle="round,pad=0.12",
                          facecolor="white", edgecolor="black", linewidth=1.3)
    ax.add_patch(rect)
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, linespacing=1.25)

def pill(x, y, w, h, text, fs=9):
    rect = FancyBboxPatch((x-w/2, y-h/2), w, h, boxstyle="round,pad=0.25",
                          facecolor="white", edgecolor="black", linewidth=2)
    ax.add_patch(rect)
    ax.text(x, y, text, ha="center", va="center", fontsize=fs,
            fontweight="bold", linespacing=1.25)

def diamond(x, y, w, h, text, fs=8):
    pts = [(x, y+h/2), (x+w/2, y), (x, y-h/2), (x-w/2, y)]
    poly = plt.Polygon(pts, facecolor="white", edgecolor="black", linewidth=1.3)
    ax.add_patch(poly)
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, linespacing=1.2)

def arr(x1, y1, x2, y2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", color="black", lw=1.2))

def larr(x1, y1, x2, y2, label, lx=0, ly=0):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", color="black", lw=1.2))
    ax.text((x1+x2)/2+lx, (y1+y2)/2+ly, label, ha="center", va="center", fontsize=7.5)

def line(x1, y1, x2, y2):
    ax.plot([x1,x2], [y1,y2], color="black", lw=1.2)

def bracket(x, y1, y2, label):
    ax.plot([x, x], [y1, y2], color="gray", lw=1)
    ax.plot([x, x+0.25], [y1, y1], color="gray", lw=1)
    ax.plot([x, x+0.25], [y2, y2], color="gray", lw=1)
    ax.text(x-0.1, (y1+y2)/2, label, ha="center", va="center", fontsize=7,
            color="gray", fontstyle="italic", linespacing=1.3, rotation=90)

CX = 7  # center x

# ============ TOP: INPUT ============
pill(CX, 27.3, 3.0, 0.5, "Start", fs=10)
arr(CX, 27.05, CX, 26.7)

# Three datasets side by side
rbox(3.0, 26.35, 2.8, 0.55, "Diabetes\nN=442, P=10", fs=8)
rbox(CX, 26.35, 3.0, 0.55, "California Housing\nN=20640, P=8", fs=8)
rbox(11.0, 26.35, 3.0, 0.55, "Non-linear Kinetics\nN=1500, P=10", fs=8)

# Lines from start to datasets
line(CX, 26.7, 3.0, 26.63)
line(CX, 26.7, CX, 26.63)
line(CX, 26.7, 11.0, 26.63)

# Merge down
line(3.0, 26.07, 3.0, 25.75)
line(CX, 26.07, CX, 25.75)
line(11.0, 26.07, 11.0, 25.75)
line(3.0, 25.75, 11.0, 25.75)
arr(CX, 25.75, CX, 25.5)

# ============ PREPROCESSING ============
rbox(CX, 25.2, 3.2, 0.5, "Train-Test Split\n(80/20, random_state=42)", fs=8)
arr(CX, 24.95, CX, 24.6)

# Preprocessing steps side by side
rbox(4.5, 24.25, 2.4, 0.55, "Median\nImputation\n(train only)", fs=7.5)
rbox(CX, 24.25, 2.4, 0.55, "StandardScaler\nfit on train\ntransform both", fs=7.5)
rbox(9.5, 24.25, 2.4, 0.55, "Leak-Free\nProtocol\n(no test info)", fs=7.5)

line(CX, 24.6, 4.5, 24.53)
line(CX, 24.6, CX, 24.53)
line(CX, 24.6, 9.5, 24.53)

line(4.5, 23.97, 4.5, 23.65)
line(CX, 23.97, CX, 23.65)
line(9.5, 23.97, 9.5, 23.65)
line(4.5, 23.65, 9.5, 23.65)
arr(CX, 23.65, CX, 23.35)

# ============ STAGE 1: ADAPTIVE ROBUST ELASTIC NET ============
# Stage label
ax.text(CX, 23.1, "STAGE 1: Adaptive Robust Elastic Net (IRLS)", ha="center",
        fontsize=10, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#F0F0F0", edgecolor="black", lw=1.5))
arr(CX, 22.8, CX, 22.5)

# Pilot Ridge
rbox(CX, 22.2, 3.4, 0.5, "Pilot Ridge Estimation\nb_pilot = (X'X + aI)^-1 X'y", fs=8)
arr(CX, 21.95, CX, 21.55)

# Adaptive Weights
rbox(CX, 21.25, 3.6, 0.5, "Oracle Adaptive Weights\nw_j = (|b_pilot,j| + eps)^-g / mean(w)", fs=8)
arr(CX, 21.0, CX, 20.6)

# Transform features
rbox(CX, 20.3, 3.2, 0.5, "Transform Features\nX_tilde = X / w", fs=8)
arr(CX, 20.05, CX, 19.65)

# Init omega
rbox(CX, 19.35, 3.0, 0.5, "Initialise\nomega_i = 1 for all i", fs=8)
arr(CX, 19.1, CX, 18.7)

# IRLS LOOP box
ax.text(CX, 18.55, "IRLS Iterative Loop", ha="center", fontsize=8.5, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.2", facecolor="#F5F5F5", edgecolor="gray", lw=1, linestyle="--"))
arr(CX, 18.3, CX, 18.0)

# Fit weighted ElasticNet
rbox(CX, 17.7, 3.6, 0.5, "Fit Weighted ElasticNet\non (X_tilde, y, sample_weight=omega)", fs=8)
arr(CX, 17.45, CX, 17.05)

# Compute residuals
rbox(CX, 16.75, 2.8, 0.5, "Compute Residuals\nr_i = y_i - y_hat_i", fs=8)
arr(CX, 16.5, CX, 16.1)

# Compute delta
rbox(CX, 15.8, 3.6, 0.5, "Huber Threshold\ndelta = 1.345 * MAD(r) / 0.6745", fs=8)
arr(CX, 15.55, CX, 15.15)

# Update omega
rbox(CX, 14.85, 3.2, 0.5, "Update Sample Weights\nomega_i = min(1, delta/|r_i|)", fs=8)
arr(CX, 14.6, CX, 14.15)

# Convergence check
diamond(CX, 13.75, 3.0, 0.7, "max|b(t)-b(t-1)|\n< tol ?", fs=8)

# No -> loop back
line(CX+1.5, 13.75, 11.0, 13.75)
line(11.0, 13.75, 11.0, 17.7)
ax.annotate("", xy=(CX+1.8, 17.7), xytext=(11.0, 17.7),
            arrowprops=dict(arrowstyle="-|>", color="black", lw=1.2))
ax.text(11.3, 15.7, "No\n(iterate)", ha="center", va="center", fontsize=7.5, fontstyle="italic")

# Yes -> down
larr(CX, 13.4, CX, 12.95, "Yes", lx=-0.4)

# Recover coefficients
rbox(CX, 12.65, 3.2, 0.5, "Recover Original Scale\nb = b_tilde / w", fs=8)
arr(CX, 12.4, CX, 12.0)

# Store linear prediction
rbox(CX, 11.7, 3.0, 0.5, "Store Linear Prediction\ny_hat_lin = X * b + b0", fs=8)
arr(CX, 11.45, CX, 11.0)

# ============ STAGE 2: RESIDUAL BOOSTING ============
ax.text(CX, 10.8, "STAGE 2: Outlier-Protected Residual Boosting", ha="center",
        fontsize=10, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#F0F0F0", edgecolor="black", lw=1.5))
arr(CX, 10.5, CX, 10.2)

# Compute residuals
rbox(CX, 9.9, 3.2, 0.5, "Linear Residuals\nr_i = y_i - y_hat_lin,i", fs=8)
arr(CX, 9.65, CX, 9.25)

# Dataset size check
diamond(CX, 8.85, 2.8, 0.7, "N >= 4000 ?", fs=8.5)

# Yes -> left
line(CX-1.4, 8.85, 4.0, 8.85)
arr(4.0, 8.85, 4.0, 8.35)
rbox(4.0, 8.05, 2.6, 0.5, "max_leaves=63\nmin_samples=20", fs=7.5)
ax.text(4.8, 8.6, "Yes", fontsize=7.5)

# No -> right
line(CX+1.4, 8.85, 10.0, 8.85)
arr(10.0, 8.85, 10.0, 8.35)
rbox(10.0, 8.05, 2.6, 0.5, "max_leaves=31\nmin_samples=12", fs=7.5)
ax.text(9.2, 8.6, "No", fontsize=7.5)

# Merge
line(4.0, 7.8, 4.0, 7.45)
line(10.0, 7.8, 10.0, 7.45)
line(4.0, 7.45, 10.0, 7.45)
arr(CX, 7.45, CX, 7.15)

# Fit HistGBT
rbox(CX, 6.85, 4.0, 0.5, "Fit HistGradientBoosting\n(X, r, sample_weight=omega, Huber loss)", fs=8)
arr(CX, 6.6, CX, 6.2)

# ============ STAGE 3: SELF-GATING ============
ax.text(CX, 6.0, "STAGE 3: Leak-Free Self-Gating", ha="center",
        fontsize=10, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#F0F0F0", edgecolor="black", lw=1.5))
arr(CX, 5.7, CX, 5.4)

# K-fold CV
rbox(CX, 5.1, 3.4, 0.5, "K-Fold Internal CV\nCompute alpha* = sum(e*u)/sum(u^2)", fs=8)
arr(CX, 4.85, CX, 4.45)

# Compute Delta
rbox(CX, 4.15, 3.6, 0.5, "Relative Gain\nDelta = (MSE_lin - MSE_comb) / MSE_lin", fs=8)
arr(CX, 3.9, CX, 3.45)

# Decision
diamond(CX, 3.05, 3.4, 0.7, "Delta > 2.5%\nAND alpha* > 0.1 ?", fs=8)

# Yes -> left
line(CX-1.7, 3.05, 3.5, 3.05)
arr(3.5, 3.05, 3.5, 2.5)
rbox(3.5, 2.2, 2.6, 0.5, "Gate OPEN\nalpha_gate = alpha*", fs=8.5)
ax.text(4.3, 2.8, "Yes", fontsize=8)

# No -> right
line(CX+1.7, 3.05, 10.5, 3.05)
arr(10.5, 3.05, 10.5, 2.5)
rbox(10.5, 2.2, 2.6, 0.5, "Gate CLOSED\nalpha_gate = 0", fs=8.5)
ax.text(9.7, 2.8, "No", fontsize=8)

# Merge
line(3.5, 1.95, 3.5, 1.6)
line(10.5, 1.95, 10.5, 1.6)
line(3.5, 1.6, 10.5, 1.6)
arr(CX, 1.6, CX, 1.3)

# Final Prediction
rbox(CX, 1.0, 4.4, 0.5, "Final Prediction:  y_hat = y_hat_lin + alpha_gate * h(x)", fs=9)
arr(CX, 0.75, CX, 0.35)

# ============ BOTTOM: EVALUATION ============
# Evaluation metrics side by side at bottom
# We need to put them below, let me adjust ylim
# Actually let me put a final result box

# Extend downward
ax.set_ylim(-2.5, 28)

# Evaluation branch
rbox(3.5, -0.1, 2.4, 0.5, "MSE, RMSE\nMAE, R2, Adj R2", fs=7.5)
rbox(CX, -0.1, 2.4, 0.5, "Friedman\nTest", fs=7.5)
rbox(10.5, -0.1, 2.6, 0.5, "Wilcoxon +\nHolm-Bonferroni", fs=7.5)

line(CX, 0.35, 3.5, 0.15)
line(CX, 0.35, CX, 0.15)
line(CX, 0.35, 10.5, 0.15)

# Merge
line(3.5, -0.35, 3.5, -0.65)
line(CX, -0.35, CX, -0.65)
line(10.5, -0.35, 10.5, -0.65)
line(3.5, -0.65, 10.5, -0.65)
arr(CX, -0.65, CX, -0.95)

# Compare with baselines
diamond(CX, -1.35, 3.6, 0.7, "Rank 1 across\nall datasets?", fs=8)

# Result
larr(CX, -1.7, CX, -2.1, "Yes", lx=-0.4)
pill(CX, -2.4, 4.0, 0.5, "AR-ENet: Rank 1 on All 3 Datasets", fs=10)

# ============ SIDE: 12 BASELINES ============
ax.text(1.3, 1.0, "Compare with\n12 Baselines:", ha="center", fontsize=8, fontweight="bold")
baselines = ["Simple Linear", "Multiple Linear", "Polynomial",
             "Ridge (L2)", "Lasso (L1)", "Elastic Net",
             "SVR", "Decision Tree", "Random Forest",
             "Gradient Boosting", "GPR", "TabPFN"]
for i, b in enumerate(baselines):
    ax.text(1.3, 0.5 - i*0.35, f"- {b}", ha="center", fontsize=6.5, color="#333")

# ============ STAGE BRACKETS ============
bracket(2.2, 22.5, 11.5, "Stage 1\nAdaptive Robust\nElastic Net")
bracket(2.2, 10.2, 6.6, "Stage 2\nResidual\nBoosting")
bracket(2.2, 5.4, 1.6, "Stage 3\nSelf-\nGating")

plt.tight_layout()
OUT = r"C:\Users\vanku\.gemini\antigravity\scratch\regression_project\reports\AR_ENet_Flowchart.png"
plt.savefig(OUT, dpi=200, bbox_inches="tight", facecolor="white")
print(f"Saved: {OUT}")
