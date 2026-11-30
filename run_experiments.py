"""
Master Experiment Runner
Executes fair, leak-free benchmark across all 10 splits and models.
Compliant with IIT Patna IMPACT Lab Guidelines (Slides 7, 10, 11).
"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

import argparse
import json
import time
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

import config
from src.common import load_data, evaluate_metrics, build_pipeline
from src.models import REGISTRY

def run_single_model(key, dataset_name="diabetes", force=False):
    name, builder, group = REGISTRY[key]
    out_dir = config.RESULTS_DIR / dataset_name
    out_dir.mkdir(parents=True, exist_ok=True)
    
    summary_path = out_dir / f"{key}_summary.json"
    if summary_path.exists() and not force:
        print(f"[SKIP] {name} ({key}) already completed. Use --force to rerun.")
        return json.loads(summary_path.read_text(encoding="utf-8"))

    X, y, feature_names, desc, dkey, unit = load_data(dataset_name)
    n, p = X.shape
    print(f"--> Running [{name}] on '{dkey}' (n={n}, p={p}, seeds={len(config.SEEDS)})...")

    seed_records = []
    
    for seed in config.SEEDS:
        # 1. Zero-leakage train/test split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=config.TEST_SIZE, random_state=seed
        )
        
        # 2. Build estimator, hyperparameter grid, and preprocessing flag
        est, grid, preprocess = builder(p, seed)
        pipeline = build_pipeline(est, grid, preprocess, seed)

        # 3. Fit pipeline (grid search inside training fold only)
        t0 = time.perf_counter()
        pipeline.fit(X_train, y_train)
        fit_time = time.perf_counter() - t0

        # 4. Predict on untouched test partition
        t0 = time.perf_counter()
        y_pred = pipeline.predict(X_test)
        predict_time = time.perf_counter() - t0
        predict_ms_per_sample = (predict_time / len(X_test)) * 1000.0

        # 5. Evaluate metrics
        eval_res = evaluate_metrics(y_test, y_pred, p)
        rec = {
            "seed": seed,
            **eval_res,
            "fit_time_s": fit_time,
            "predict_ms_per_sample": predict_ms_per_sample
        }
        
        if grid:
            rec["best_params"] = json.dumps(
                {k.replace("model__", ""): v for k, v in pipeline.best_params_.items()}, default=str
            )
            
        seed_records.append(rec)

        # Save seed 0 predictions for diagnostics
        if seed == config.SEEDS[0]:
            pred_df = pd.DataFrame({"y_true": y_test, "y_pred": y_pred})
            pred_df.to_csv(out_dir / f"{key}_pred_seed0.csv", index=False)
            
        print(f"    Seed {seed:02d}: RMSE={eval_res['RMSE']:.4f} | MAE={eval_res['MAE']:.4f} | R2={eval_res['R2']:.4f} ({fit_time:.2f}s)")

    # Save per-seed results
    df_seeds = pd.DataFrame(seed_records)
    df_seeds.to_csv(out_dir / f"{key}_per_seed.csv", index=False)

    # Compute mean and standard deviation
    summary = {
        "key": key,
        "name": name,
        "group": group,
        "dataset": dkey,
        "n": n,
        "p": p,
        "n_seeds": len(config.SEEDS),
        "mean": {m: float(df_seeds[m].mean()) for m in config.METRIC_NAMES + ["fit_time_s", "predict_ms_per_sample"]},
        "std": {m: float(df_seeds[m].std()) for m in config.METRIC_NAMES + ["fit_time_s", "predict_ms_per_sample"]},
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    
    mm = summary["mean"]
    ss = summary["std"]
    print(f"  ==> [{name}] Completed: RMSE={mm['RMSE']:.4f}±{ss['RMSE']:.4f} | R2={mm['R2']:.4f}±{ss['R2']:.4f} | Adj_R2={mm['Adj_R2']:.4f}\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description="Run regression benchmark experiments")
    parser.add_argument("--dataset", default="diabetes", choices=["diabetes", "housing", "nonlinear_kinetics", "concrete", "csv"])
    parser.add_argument("--model", default="all", help="Model key or 'all'")
    parser.add_argument("--force", action="store_true", help="Force rerun even if results exist")
    args = parser.parse_args()

    models_to_run = list(REGISTRY.keys()) if args.model == "all" else [args.model]
    
    print("=" * 80)
    print(f"RUNNING REGRESSION EXPERIMENTS: Dataset='{args.dataset}', Models={len(models_to_run)}")
    print("=" * 80)
    
    for k in models_to_run:
        if k not in REGISTRY:
            print(f"Unknown model key '{k}'. Options: {list(REGISTRY.keys())}")
            continue
        try:
            run_single_model(k, dataset_name=args.dataset, force=args.force)
        except Exception as e:
            print(f"[ERROR] Failed running {k}: {e}")
            import traceback
            traceback.print_exc()

if __name__ == "__main__":
    main()
