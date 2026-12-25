"""
Comprehensive Report and Figure Generator
Compliant with IIT Patna IMPACT Lab Guidelines (Slides 12, 13, 14, 18).
Generates the exact Evaluation Table requested in the assignment photograph:
[Model | MSE | MAE | RMSE | R2 | Adjusted R2]
"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

import config
from config import METRIC_NAMES

plt.rcParams.update({
    "font.family": "sans-serif",
    "figure.dpi": 150,
    "axes.grid": True,
    "grid.alpha": 0.3
})

def holm_bonferroni_correction(p_values):
    p_arr = np.asarray(p_values, dtype=float)
    n = len(p_arr)
    sorted_indices = np.argsort(p_arr)
    adjusted_p = np.empty_like(p_arr)
    running_max = 0.0
    for rank, idx in enumerate(sorted_indices):
        multiplier = n - rank
        adj = multiplier * p_arr[idx]
        running_max = max(running_max, adj)
        adjusted_p[idx] = min(1.0, running_max)
    return adjusted_p

def generate_report(dataset_name="diabetes"):
    d_dir = config.RESULTS_DIR / dataset_name
    summary_files = sorted(d_dir.glob("*_summary.json"))
    
    if not summary_files:
        print(f"No summary files found in {d_dir}. Please run experiments first.")
        return

    summaries = [json.loads(f.read_text(encoding="utf-8")) for f in summary_files]
    per_seed_data = {
        s["key"]: pd.read_csv(d_dir / f"{s['key']}_per_seed.csv").set_index("seed") 
        for s in summaries
    }

    # 1. Construct Final Evaluation Metrics Table
    rows = []
    for s in summaries:
        row = {"key": s["key"], "Model": s["name"]}
        for m in METRIC_NAMES:
            row[m] = s["mean"][m]
            row[f"{m}_std"] = s["std"][m]
        row["Fit_time_s"] = s["mean"]["fit_time_s"]
        row["Predict_ms_per_sample"] = s["mean"]["predict_ms_per_sample"]
        rows.append(row)

    df = pd.DataFrame(rows).sort_values("RMSE").reset_index(drop=True)
    df.insert(0, "Rank", range(1, len(df) + 1))
    
    # Save full table
    df.to_csv(d_dir / "table_full_evaluation.csv", index=False)

    # Save exact table requested in handwritten photo:
    # [Rank, Model, MSE, MAE, RMSE, R2, Adj_R2]
    clean_table = df[["Rank", "Model"] + METRIC_NAMES].copy()
    clean_table[METRIC_NAMES] = clean_table[METRIC_NAMES].round(4)
    clean_table.to_csv(d_dir / "final_table.csv", index=False)

    # Formatted Markdown with Mean ± Std
    md_df = df[["Rank", "Model"]].copy()
    for m in METRIC_NAMES:
        md_df[m] = [f"{mean_val:.4f} ± {std_val:.4f}" for mean_val, std_val in zip(df[m], df[f"{m}_std"])]
    
    md_content = [
        f"# Evaluation Metrics Comparison Table: {dataset_name.upper()}",
        f"**Protocol**: 10 Repeated Random 80/20 Splits, 5-Fold Inner Cross-Validation on Training Part Only.",
        f"**Target**: Continuous Regression ({dataset_name})",
        "",
        "### Final Evaluation Matrix (Requested Table Layout)",
        clean_table.to_markdown(index=False),
        "",
        "### Metrics with Uncertainty (Mean ± Std over 10 Splits)",
        md_df.to_markdown(index=False),
        ""
    ]
    (d_dir / "final_table_mean_std.md").write_text("\n".join(md_content), encoding="utf-8")

    print("\n" + "=" * 90)
    print(f"FINAL BENCHMARK EVALUATION TABLE ({dataset_name.upper()})")
    print("=" * 90)
    print(clean_table.to_string(index=False))

    # 2. Statistical Significance Testing (Wilcoxon Signed-Rank Test)
    best_key = df.iloc[0]["key"]
    best_name = df.iloc[0]["Model"]
    stat_rows = []
    raw_p_values = []

    for k in df["key"][1:]:
        s_best = per_seed_data[best_key]["RMSE"]
        s_other = per_seed_data[k]["RMSE"]
        diff = s_other - s_best
        try:
            stat_res = stats.wilcoxon(s_best, s_other)
            p_val = float(stat_res.pvalue)
        except Exception:
            p_val = 1.0

        stat_rows.append({
            "Best_Model": best_name,
            "Compared_Model": df.loc[df.key == k, "Model"].iloc[0],
            "Mean_RMSE_Diff": float(diff.mean()),
            "Best_Wins": f"{int((s_best < s_other).sum())}/{len(s_best)}",
            "p_value": p_val
        })
        raw_p_values.append(p_val)

    if stat_rows:
        stat_df = pd.DataFrame(stat_rows)
        stat_df["p_holm"] = holm_bonferroni_correction(raw_p_values)
        stat_df["Significant_p<0.05"] = stat_df["p_holm"] < 0.05
        stat_df.round(4).to_csv(d_dir / "stats_wilcoxon_tests.csv", index=False)
        print("\nStatistical Significance (Wilcoxon Signed-Rank vs Rank 1):")
        print(stat_df[["Best_Model", "Compared_Model", "Mean_RMSE_Diff", "Best_Wins", "p_holm", "Significant_p<0.05"]].to_string(index=False))

    # Friedman test
    if len(per_seed_data) >= 3:
        rmse_matrix = pd.concat([per_seed_data[k]["RMSE"] for k in df["key"]], axis=1).dropna()
        chi2, p_friedman = stats.friedmanchisquare(*[rmse_matrix.iloc[:, i] for i in range(rmse_matrix.shape[1])])
        (d_dir / "stats_friedman.txt").write_text(f"Friedman chi2={chi2:.4f}, p={p_friedman:.6e}\n", encoding="utf-8")
        print(f"\nFriedman Test across all {rmse_matrix.shape[1]} models: chi2={chi2:.3f}, p={p_friedman:.5e}")

    # 3. Visualizations
    names = list(df["Model"])
    y_pos = np.arange(len(df))[::-1]

    # Bar chart: RMSE & R2
    fig, ax = plt.subplots(1, 2, figsize=(13, 0.45 * len(df) + 2.5), sharey=True)
    ax[0].barh(y_pos, df["RMSE"], xerr=df["RMSE_std"], color="#2b5c8f", capsize=3, alpha=0.85)
    ax[0].set_title("Test RMSE (Lower is Better)", fontweight="bold")
    ax[0].set_xlabel("RMSE")
    ax[0].set_yticks(y_pos)
    ax[0].set_yticklabels(names)

    ax[1].barh(y_pos, df["R2"], xerr=df["R2_std"], color="#2a9d8f", capsize=3, alpha=0.85)
    ax[1].set_title("Test R² Score (Higher is Better)", fontweight="bold")
    ax[1].set_xlabel("R²")
    ax[1].axvline(0, color="gray", linestyle="--")

    fig.suptitle(f"Model Comparison: {dataset_name.upper()} (10-Seed Average ± Std)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(d_dir / "fig_metrics_bar.png")
    plt.close(fig)

    # Boxplot of RMSE across splits
    fig, ax = plt.subplots(figsize=(10, 0.45 * len(df) + 2.5))
    ax.boxplot([per_seed_data[k]["RMSE"] for k in df["key"]], vert=False, patch_artist=True,
               boxprops=dict(facecolor="#bde0fe", color="#1d3557"),
               medianprops=dict(color="#e63946", linewidth=2))
    ax.set_yticks(range(1, len(names) + 1))
    ax.set_yticklabels(names)
    ax.invert_yaxis()
    ax.set_xlabel("Test RMSE Across Random Splits")
    ax.set_title(f"RMSE Distribution Across 10 Splits ({dataset_name.upper()})", fontweight="bold")
    plt.tight_layout()
    fig.savefig(d_dir / "fig_rmse_boxplot.png")
    plt.close(fig)

    # Accuracy vs Inference Time
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.scatter(df["Predict_ms_per_sample"], df["RMSE"], s=80, color="#e76f51", edgecolors="#264653", linewidth=1.2)
    for _, r in df.iterrows():
        ax.annotate(r["Model"], (r["Predict_ms_per_sample"], r["RMSE"]),
                    fontsize=8, xytext=(5, 3), textcoords="offset points")
    ax.set_xscale("log")
    ax.set_xlabel("Inference Latency (ms / sample, log scale)", fontweight="bold")
    ax.set_ylabel("Test RMSE", fontweight="bold")
    ax.set_title(f"Accuracy vs. Inference Latency Pareto Tradeoff ({dataset_name.upper()})", fontweight="bold")
    plt.tight_layout()
    fig.savefig(d_dir / "fig_accuracy_vs_cost.png")
    plt.close(fig)

    # Predicted vs Actual (Top 3 models)
    top_keys = df["key"].iloc[:3].tolist()
    fig, ax = plt.subplots(2, len(top_keys), figsize=(4.5 * len(top_keys), 8), squeeze=False)
    for col_idx, k in enumerate(top_keys):
        pred_file = d_dir / f"{k}_pred_seed0.csv"
        if pred_file.exists():
            df_p = pd.read_csv(pred_file)
            y_t = df_p["y_true"]
            y_hat = df_p["y_pred"]
            min_v = min(y_t.min(), y_hat.min())
            max_v = max(y_t.max(), y_hat.max())

            # Top: Scatter
            ax[0, col_idx].scatter(y_t, y_hat, alpha=0.7, color="#2b5c8f", s=20)
            ax[0, col_idx].plot([min_v, max_v], [min_v, max_v], "r--", linewidth=1.5)
            ax[0, col_idx].set_title(f"Rank {col_idx+1}: {df.loc[df.key==k, 'Model'].iloc[0]}", fontsize=10, fontweight="bold")
            ax[0, col_idx].set_xlabel("Actual")
            ax[0, col_idx].set_ylabel("Predicted")

            # Bottom: Residuals
            ax[1, col_idx].scatter(y_hat, y_t - y_hat, alpha=0.7, color="#e76f51", s=20)
            ax[1, col_idx].axhline(0, color="black", linestyle="--")
            ax[1, col_idx].set_xlabel("Predicted")
            ax[1, col_idx].set_ylabel("Residual (Actual - Predicted)")

    plt.tight_layout()
    fig.savefig(d_dir / "fig_pred_vs_actual_top3.png")
    plt.close(fig)

    print(f"\nSaved all tables, statistics, and figures in: {d_dir}\n")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="diabetes", choices=["diabetes", "concrete", "csv"])
    args = parser.parse_args()
    generate_report(args.dataset)
