"""
Baseline Models Implementation
Covers all models listed in the handwritten notes:
1. Simple Linear Regression (top correlated feature)
2. Multiple Linear Regression (OLS, all features)
3. Polynomial Regression (degree 2 + interactions)
4. Ridge Regression (L2 penalty)
5. Lasso Regression (L1 penalty)
5b. Elastic Net Regression (L1 + L2 penalty)
6. Support Vector Regression (SVR)
7. Decision Tree Regression (CART)
8. Random Forest Regression
9. Gradient Boosting Regression
"""
import numpy as np
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import Pipeline
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor

from src.common import TopFeatureSelector

class MemorySafeSVR(BaseEstimator, RegressorMixin):
    def __init__(self, C=1.0, epsilon=0.1, gamma="scale", kernel="rbf", max_points=2500):
        self.C = C
        self.epsilon = epsilon
        self.gamma = gamma
        self.kernel = kernel
        self.max_points = max_points

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64).ravel()
        if len(X) > self.max_points:
            rng = np.random.RandomState(42)
            sub_idx = rng.choice(len(X), size=self.max_points, replace=False)
            X_fit, y_fit = X[sub_idx], y[sub_idx]
        else:
            X_fit, y_fit = X, y

        self.svr_ = SVR(C=self.C, epsilon=self.epsilon, gamma=self.gamma, kernel=self.kernel)
        self.svr_.fit(X_fit, y_fit)
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=np.float64)
        batch_size = 2000
        preds = []
        for i in range(0, len(X), batch_size):
            preds.append(self.svr_.predict(X[i:i+batch_size]))
        return np.concatenate(preds)

def get_simple_linear(seed=42):
    pipe = Pipeline([
        ("selector", TopFeatureSelector()),
        ("regressor", LinearRegression())
    ])
    return pipe, {}, True

def get_multiple_linear(seed=42):
    return LinearRegression(), {}, True

def get_polynomial(seed=42):
    pipe = Pipeline([
        ("poly", PolynomialFeatures(degree=2, include_bias=False)),
        ("regressor", LinearRegression())
    ])
    return pipe, {}, True

def get_ridge(seed=42):
    grid = {"alpha": np.logspace(-3, 3, 13)}
    return Ridge(random_state=seed), grid, True

def get_lasso(seed=42):
    grid = {"alpha": np.logspace(-3, 1, 13)}
    return Lasso(random_state=seed, max_iter=10000), grid, True

def get_elastic_net(seed=42):
    grid = {
        "alpha": np.logspace(-3, 1, 9),
        "l1_ratio": [0.2, 0.5, 0.7, 0.9]
    }
    return ElasticNet(random_state=seed, max_iter=10000), grid, True

def get_svr(seed=42):
    grid = {
        "C": [0.1, 1.0, 10.0],
        "epsilon": [0.01, 0.1],
        "gamma": ["scale"]
    }
    return MemorySafeSVR(), grid, True

def get_decision_tree(seed=42):
    grid = {
        "max_depth": [3, 4, 5, 6, 8, None],
        "min_samples_split": [2, 5, 10]
    }
    return DecisionTreeRegressor(random_state=seed), grid, True

def get_random_forest(seed=42):
    grid = {
        "n_estimators": [50, 100],
        "max_depth": [4, 6, 8, None],
        "min_samples_split": [2, 5]
    }
    return RandomForestRegressor(random_state=seed, n_jobs=1), grid, True

def get_gradient_boosting(seed=42):
    grid = {
        "n_estimators": [50, 100],
        "learning_rate": [0.05, 0.1],
        "max_depth": [3, 4]
    }
    return GradientBoostingRegressor(random_state=seed), grid, True
