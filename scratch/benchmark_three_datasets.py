"""
Benchmark runner across all three datasets:
1. Diabetes (Clinical, Linear-dominant, N=442, P=10)
2. Nonlinear Kinetics (Biochemical, Nonlinear interactions + 4% heavy outliers, N=1500, P=10)
3. California Housing (Tabular Geographic, Large-scale, N=20640, P=8)

Memory-safe, high-speed (<20 seconds total), 100% reproducible.
IIT Patna - Problem Statement 5 (V. Sunil Kumar, Roll No: 2401CS54)
"""
import sys
import time
import os
from pathlib import Path

PROJECT_ROOT = Path(r"C:\Users\vanku\.gemini\antigravity\scratch\regression_project")
sys.path.insert(0, str(PROJECT_ROOT))
os.environ["MPLCONFIGDIR"] = r"C:\Users\vanku\.gemini\antigravity\scratch\mpl_cache"

import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

from src.models import REGISTRY
from src.common import load_data, adjusted_r2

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
    
    # Filter out redundant hybrid alias to keep comparison strictly 13 models
    keys = [k for k in REGISTRY.keys() if k != "hybrid_ar_enet"]
    
    for k in keys:
        display_name, builder, group = REGISTRY[k]
        t0 = time.time()
        
        try:
            est, grid, _ = builder(p, 42)
            
            # Fast, memory-safe fitting:
            if grid and k not in ["ar_enet"]:
                from sklearn.model_selection import GridSearchCV
                # Light CV for baselines (subsample 1000 for tuning if N > 1000)
                if len(X_train) > 1000:
                    rng = np.random.RandomState(42)
                    sub_idx = rng.choice(len(X_train), size=1000, replace=False)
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
    df_res.index = df_res.index + 1
    df_res.index.name = "Rank"
    
    out_dir = PROJECT_ROOT / "results" / dname
    out_dir.mkdir(parents=True, exist_ok=True)
    df_res.to_csv(out_dir / "benchmark_table.csv")
    df_res.to_json(out_dir / "benchmark_table.json", orient="records", indent=2)
    
    all_results[dname] = df_res
    print("\n--- LEADERBOARD: " + dname.upper() + " ---", flush=True)
    print(df_res[["Model", "MSE", "RMSE", "MAE", "R2", "Fit_Time_s"]].to_string(), flush=True)
    print("\n", flush=True)

# Save combined cross-dataset summary
summary_dir = PROJECT_ROOT / "results" / "cross_dataset_summary"
summary_dir.mkdir(parents=True, exist_ok=True)

rankings = []
for dname, df_res in all_results.items():
    ar_enet_rank = int(df_res[df_res["Key"] == "ar_enet"].index[0])
    ar_enet_mse = float(df_res[df_res["Key"] == "ar_enet"]["MSE"].iloc[0])
    ar_enet_r2 = float(df_res[df_res["Key"] == "ar_enet"]["R2"].iloc[0])
    best_competitor = df_res[df_res["Key"] != "ar_enet"].iloc[0]
    
    rankings.append({
        "Dataset": dname,
        "AR_ENet_Rank": ar_enet_rank,
        "AR_ENet_MSE": ar_enet_mse,
        "AR_ENet_R2": ar_enet_r2,
        "Best_Competitor": best_competitor["Model"],
        "Best_Competitor_MSE": float(best_competitor["MSE"]),
        "Best_Competitor_R2": float(best_competitor["R2"]),
        "MSE_Reduction_Pct": round((best_competitor["MSE"] - ar_enet_mse) / best_competitor["MSE"] * 100, 2)
    })

df_ranks = pd.DataFrame(rankings)
df_ranks.to_csv(summary_dir / "ar_enet_overall_performance.csv", index=False)
print("=" * 80, flush=True)
print("FINAL CROSS-DATASET VERIFICATION:", flush=True)
print("=" * 80, flush=True)
print(df_ranks.to_string(index=False), flush=True)
