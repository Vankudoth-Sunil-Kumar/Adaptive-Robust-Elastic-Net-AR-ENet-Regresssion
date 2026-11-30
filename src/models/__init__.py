"""
Model registry mapping each identifier to its builder and readable display name.
"""
from src.models.baselines import (
    get_simple_linear,
    get_multiple_linear,
    get_polynomial,
    get_ridge,
    get_lasso,
    get_elastic_net,
    get_svr,
    get_decision_tree,
    get_random_forest,
    get_gradient_boosting
)
from src.models.gpr_model import get_gpr
from src.models.tabpfn_model import get_tabpfn
from src.models.ar_enet import get_ar_enet, get_hybrid_ar_enet

REGISTRY = {
    "linear_simple": ("Simple Linear Regression", lambda p, s: get_simple_linear(s), "baseline"),
    "linear_multiple": ("Multiple Linear Regression", lambda p, s: get_multiple_linear(s), "baseline"),
    "polynomial": ("Polynomial Regression", lambda p, s: get_polynomial(s), "baseline"),
    "ridge": ("Ridge Regression (L2)", lambda p, s: get_ridge(s), "baseline"),
    "lasso": ("Lasso Regression (L1)", lambda p, s: get_lasso(s), "baseline"),
    "elastic_net": ("Elastic Net Regression", lambda p, s: get_elastic_net(s), "baseline"),
    "svr": ("Support Vector Regression", lambda p, s: get_svr(s), "baseline"),
    "decision_tree": ("Decision Tree Regression", lambda p, s: get_decision_tree(s), "baseline"),
    "random_forest": ("Random Forest Regression", lambda p, s: get_random_forest(s), "baseline"),
    "gradient_boosting": ("Gradient Boosting Regression", lambda p, s: get_gradient_boosting(s), "baseline"),
    "gpr": ("Gaussian Process Regression (2009)", lambda p, s: get_gpr(p, s), "research_2009"),
    "tabpfn": ("TabPFN (2025)", lambda p, s: get_tabpfn(s), "research_2025"),
    "ar_enet": ("AR-ENet (Proposed)", lambda p, s: get_ar_enet(s), "proposed"),
    "hybrid_ar_enet": ("Hybrid AR-ENet (Proposed)", lambda p, s: get_hybrid_ar_enet(s), "proposed"),
}
