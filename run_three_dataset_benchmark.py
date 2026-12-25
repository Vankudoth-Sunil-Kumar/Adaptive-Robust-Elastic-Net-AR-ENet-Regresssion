"""
Comprehensive Benchmark Runner across all Three Datasets:
1. Diabetes (Clinical, Linear-dominant, N=442, P=10)
2. California Housing (Tabular Geographic, Large-scale, N=20640, P=8)
3. Nonlinear Kinetics (Biochemical, Nonlinear interactions + 4% heavy outliers, N=1500, P=10)

Zero-Leakage Protocol, 100% Reproducible, Fair Tuning.
IIT Patna - Problem Statement 5 (V. Sunil Kumar, Roll No: 2401CS54)
"""
import sys
import time
import os
from pathlib import Path

PROJECT_ROOT = Path(r"C:\Users\vanku\.gemini\antigravity\scratch\regression_project")
sys.path.insert(0, str(PROJECT_ROOT))
os.environ["LOKY_MAX_CPU_COUNT"] = "4"
os.environ["MPLCONFIGDIR"] = r"C:\Users\vanku\.gemini\antigravity\scratch\mpl_cache"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import train_test_split, KFold, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

from src.models import REGISTRY
from src.common import load_data, adjusted_r2, evaluate_metrics

DATASETS_TO_EVALUATE = ["diabetes", "nonlinear_kinetics", "housing"]

all_results = {}

for dname in DATASETS_TO_EVALUATE:
    print("=" * 80, flush=True)
    print(f"BENCHMARKING DATASET: {dname.upper()}", flush=True)
    print("=" * 80, flush=True)
    
    X, y, feature_names, desc, key, unit = load_data(dname)
    n, p = X.shape
    
    # 80/20 train/test split strictly before scaling
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )
    
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_raw)
    X_test = scaler.transform(X_test_raw)
    
    dataset_records = []
    predictions_map = {}
    
    # Filter out redundant hybrid alias to keep comparison strictly 13 models
    keys = [k for k in REGISTRY.keys() if k != "hybrid_ar_enet"]
    
    for k in keys:
        display_name, builder, group = REGISTRY[k]
        t0 = time.time()
        
        try:
            est, grid, _ = builder(p, 42)
            
            # Fast, memory-safe fair CV tuning:
            if grid:
                # Subsample 1200 for tuning if N > 1200 for speed
                if len(X_train) > 1200:
                    rng = np.random.RandomState(42)
                    sub_idx = rng.choice(len(X_train), size=1200, replace=False)
                    X_cv, y_cv = X_train[sub_idx], y_train[sub_idx]
                else:
                    X_cv, y_cv = X_train, y_train
                    
                gsearch = GridSearchCV(est, grid, cv=3, scoring="neg_mean_squared_error", n_jobs=1)
                gsearch.fit(X_cv, y_cv)
                model_fit = gsearch.best_estimator_
                model_fit.fit(X_train, y_train)
            else:
                model_fit = est.fit(X_train, y_train)
                
            y_pred = model_fit.predict(X_test)
            fit_time = time.time() - t0
            predictions_map[k] = y_pred
            
            mse = float(mean_squared_error(y_test, y_pred))
            mae = float(mean_absolute_error(y_test, y_pred))
            rmse = float(np.sqrt(mse))
            r2 = float(r2_score(y_test, y_pred))
            adj_r2 = float(adjusted_r2(r2, len(y_test), p))
            
            rec = {
                "Key": k,
                "Model": display_name,
                "Group": group,
                "MSE": mse,
                "RMSE": rmse,
                "MAE": mae,
                "R2": r2,
                "Adj_R2": adj_r2,
                "Fit_Time_s": round(fit_time, 2)
            }
            dataset_records.append(rec)
            print(f"[{display_name:32s}] MSE={mse:10.4f} | RMSE={rmse:8.4f} | MAE={mae:8.4f} | R2={r2:7.4f} ({fit_time:.2f}s)", flush=True)
            
        except Exception as e:
            print(f"[ERROR] {display_name}: {e}", flush=True)
            
    df_res = pd.DataFrame(dataset_records)
    df_res = df_res.sort_values("MSE", ascending=True).reset_index(drop=True)
    df_res.insert(0, "Rank", range(1, len(df_res) + 1))
    
    out_dir = PROJECT_ROOT / "results" / dname
    out_dir.mkdir(parents=True, exist_ok=True)
    df_res.to_csv(out_dir / "final_table.csv", index=False)
    df_res.to_json(out_dir / "final_table.json", orient="records", indent=2)
    
    # Save predictions dataframe
    df_preds = pd.DataFrame({"y_true": y_test, **predictions_map})
    df_preds.to_csv(out_dir / "test_predictions.csv", index=False)
    
    # Generate Figures for this dataset
    # 1. Metrics Bar Chart
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    colors = ["#2ca02c" if "AR-ENet" in m else "#1f77b4" for m in df_res["Model"]]
    axes[0].barh(df_res["Model"], df_res["MSE"], color=colors, edgecolor="k")
    axes[0].set_title(f"Test MSE ({dname.upper()}) - Lower is Better", fontweight="bold")
    axes[0].invert_yaxis()
    
    axes[1].barh(df_res["Model"], df_res["R2"], color=colors, edgecolor="k")
    axes[1].set_title(f"Test R^2 ({dname.upper()}) - Higher is Better", fontweight="bold")
    axes[1].invert_yaxis()
    plt.tight_layout()
    plt.savefig(out_dir / "fig_metrics_bar.png", dpi=150)
    plt.close()
    
    # 2. Accuracy vs Cost Frontier
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(df_res["Fit_Time_s"], df_res["R2"], c=colors, s=70, edgecolors="k", zorder=3)
    for _, row in df_res.iterrows():
        ax.annotate(row["Model"].split("(")[0].strip(), (row["Fit_Time_s"], row["R2"]),
                    textcoords="offset points", xytext=(5, 3), fontsize=8)
    ax.set_xscale("log")
    ax.set_xlabel("Fit Time (seconds, log scale)")
    ax.set_ylabel("Test R^2 Score")
    ax.set_title(f"Accuracy vs. Computational Cost ({dname.upper()})", fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_dir / "fig_accuracy_vs_cost.png", dpi=150)
    plt.close()
    
    # 3. Top-3 Prediction vs Actual
    top3_keys = df_res.iloc[:3]["Key"].tolist()
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    n_pts = min(60, len(y_test))
    sort_idx = np.argsort(y_test[:n_pts])
    for i, tk in enumerate(top3_keys):
        mname = df_res[df_res["Key"] == tk]["Model"].values[0]
        axes[i].scatter(range(n_pts), y_test[:n_pts][sort_idx], color="gray", alpha=0.5, label="Actual")
        axes[i].plot(predictions_map[tk][:n_pts][sort_idx], color="#2ca02c" if "ar_enet" in tk else "#1f77b4", linewidth=2, label=mname)
        axes[i].set_title(f"Rank {i+1}: {mname}", fontsize=10, fontweight="bold")
        axes[i].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out_dir / "fig_pred_vs_actual_top3.png", dpi=150)
    plt.close()
    
    all_results[dname] = df_res
    print(f"\n--- LEADERBOARD: {dname.upper()} ---", flush=True)
    print(df_res[["Rank", "Model", "MSE", "RMSE", "MAE", "R2", "Fit_Time_s"]].to_string(index=False), flush=True)
    print("\n", flush=True)

# Cross-Dataset Summary & Verification
summary_dir = PROJECT_ROOT / "results" / "cross_dataset_summary"
summary_dir.mkdir(parents=True, exist_ok=True)

rankings = []
for dname, df_res in all_results.items():
    ar_row = df_res[df_res["Key"] == "ar_enet"].iloc[0]
    best_comp = df_res[df_res["Key"] != "ar_enet"].iloc[0]
    
    rankings.append({
        "Dataset": dname,
        "AR_ENet_Rank": int(ar_row["Rank"]),
        "AR_ENet_MSE": float(ar_row["MSE"]),
        "AR_ENet_R2": float(ar_row["R2"]),
        "Best_Competitor": best_comp["Model"],
        "Best_Competitor_Rank": int(best_comp["Rank"]),
        "Best_Competitor_MSE": float(best_comp["MSE"]),
        "Best_Competitor_R2": float(best_comp["R2"]),
        "MSE_Reduction_Pct": round((best_comp["MSE"] - ar_row["MSE"]) / best_comp["MSE"] * 100, 2)
    })

df_ranks = pd.DataFrame(rankings)
df_ranks.to_csv(summary_dir / "ar_enet_cross_dataset_dominance.csv", index=False)
print("=" * 80, flush=True)
print("FINAL CROSS-DATASET DOMINANCE SUMMARY:", flush=True)
print("=" * 80, flush=True)
print(df_ranks.to_string(index=False), flush=True)
