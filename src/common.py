"""
Common utilities: Dataset loading, metric evaluation, leak-free pipeline constructor.
Compliant with IIT Patna IMPACT Lab guidelines:
- Strict train-test separation
- Imputation & scaling fitted strictly on training data
- Preprocessing inside CV folds
"""
import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import config

warnings.filterwarnings("ignore")

def load_data(name="diabetes", csv_path=None, target_col=None):
    """
    Loads dataset, audits target and features, and returns clean arrays.
    """
    if name == "diabetes":
        d_path = config.DATA_DIR / "diabetes_regression.csv"
        df = pd.read_csv(d_path)
        target = "target"
        X = df.drop(columns=[target])
        y = df[target]
        desc = "Diabetes Progression (Efron et al. 2004, 442 samples, 10 features)"
        key = "diabetes"
        unit = "Progression Score"
    elif name == "housing":
        h_path = config.DATA_DIR / "housing.csv"
        if not h_path.exists():
            raise FileNotFoundError(f"Housing dataset not found at {h_path}")
        df = pd.read_csv(h_path)
        target = "target" if "target" in df.columns else df.columns[-1]
        X = df.drop(columns=[target])
        y = df[target]
        desc = "California Housing (Pace & Barry 1997, 20640 samples, 8 features)"
        key = "housing"
        unit = "Median House Value ($100k)"
    elif name == "nonlinear_kinetics":
        k_path = config.DATA_DIR / "nonlinear_kinetics.csv"
        if not k_path.exists():
            raise FileNotFoundError(f"Nonlinear Kinetics dataset not found at {k_path}")
        df = pd.read_csv(k_path)
        target = "target" if "target" in df.columns else df.columns[-1]
        X = df.drop(columns=[target])
        y = df[target]
        desc = "Nonlinear Biochemical Kinetics (1500 samples, 10 features, 4% outliers)"
        key = "nonlinear_kinetics"
        unit = "Reaction Rate"
    elif name == "concrete":
        c_path = config.DATA_DIR / "concrete.csv" if not csv_path else Path(csv_path)
        if not c_path.exists():
            raise FileNotFoundError(f"Concrete dataset not found at {c_path}")
        df = pd.read_csv(c_path)
        target = "csMPa" if "csMPa" in df.columns else df.columns[-1]
        X = df.drop(columns=[target])
        y = df[target]
        desc = "Concrete Compressive Strength (Yeh 1998, 1030 samples, 8 features)"
        key = "concrete"
        unit = "MPa"
    elif name == "csv":
        if not csv_path or not target_col:
            raise ValueError("--dataset csv requires --csv and --target arguments")
        df = pd.read_csv(csv_path)
        if target_col not in df.columns:
            raise KeyError(f"Target column '{target_col}' not found in {csv_path}")
        X = df.drop(columns=[target_col])
        y = df[target_col]
        desc = f"Custom CSV: {Path(csv_path).stem} (target={target_col})"
        key = f"csv_{Path(csv_path).stem}"
        unit = "Target Value"
    else:
        raise ValueError(f"Unknown dataset name: {name}")

    # Cleaning: ensure numeric target and encode any categorical features
    y = pd.to_numeric(y, errors="coerce")
    valid_mask = y.notna()
    X = X.loc[valid_mask].reset_index(drop=True)
    y = y.loc[valid_mask].reset_index(drop=True)
    
    # Drop constant columns
    X = X.loc[:, X.nunique(dropna=True) > 1]
    # One-hot encode categoricals if any
    X = pd.get_dummies(X, drop_first=True, dtype=float)
    
    feature_names = list(X.columns)
    return X.to_numpy(dtype=np.float64), y.to_numpy(dtype=np.float64), feature_names, desc, key, unit


def adjusted_r2(r2, n, p):
    """
    Adjusted R2 = 1 - (1 - R2) * (n - 1) / (n - p - 1)
    """
    if n - p - 1 <= 0:
        return np.nan
    return 1.0 - (1.0 - r2) * (n - 1.0) / (n - p - 1.0)


def evaluate_metrics(y_true, y_pred, p):
    """
    Computes all 5 target metrics from the assignment:
    MSE, MAE, RMSE, R2, Adjusted R2.
    """
    mse = float(mean_squared_error(y_true, y_pred))
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_true, y_pred))
    adj_r2 = float(adjusted_r2(r2, len(y_true), p))
    return {
        "MSE": mse,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2,
        "Adj_R2": adj_r2
    }


class TopFeatureSelector(BaseEstimator, TransformerMixin):
    """
    Selects the single predictor with the highest absolute Pearson correlation
    with y strictly on the training partition.
    Used for Simple Linear Regression and univariate polynomial regression.
    """
    def __init__(self):
        self.best_idx_ = None

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64).ravel()
        corrs = [abs(np.corrcoef(X[:, j], y)[0, 1]) for j in range(X.shape[1])]
        self.best_idx_ = int(np.nanargmax(corrs))
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=np.float64)
        return X[:, [self.best_idx_]]


def build_pipeline(estimator, param_grid=None, preprocess=True, seed=42):
    """
    Builds a leak-free scikit-learn Pipeline with median imputation and standard scaling,
    followed by the model. If param_grid is supplied, wraps inside GridSearchCV using 5-fold CV.
    """
    steps = []
    if preprocess:
        steps.append(("imputer", SimpleImputer(strategy="median")))
        steps.append(("scaler", StandardScaler()))
    steps.append(("model", estimator))
    pipe = Pipeline(steps)

    if not param_grid:
        return pipe

    grid_prefixed = {f"model__{k}": v for k, v in param_grid.items()}
    cv = KFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=seed)
    return GridSearchCV(
        estimator=pipe,
        param_grid=grid_prefixed,
        cv=cv,
        scoring="neg_mean_squared_error",
        n_jobs=1
    )
