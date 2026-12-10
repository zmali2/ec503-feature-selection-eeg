"""Feature selection methods for the EC503 project.

Every method has the same signature so the harness can treat them alike:

    select_<name>(X, y, k, random_state=0) -> 1-D array of k column indices

X is the TRAINING portion only and is already standardized by the harness
(zero mean, unit variance, fitted on the training fold). Never pass test data.

Implemented here: ANOVA F-test, L1-regularized logistic regression, RFE.
Random Forest importance and ReliefF are Rong's, in feature_selection.py; they
are added to SELECTORS at the bottom when that file is present.
"""
import numpy as np
import sklearn
from sklearn.feature_selection import RFE, f_classif
from sklearn.linear_model import LogisticRegression

_SK_VERSION = tuple(int(v) for v in sklearn.__version__.split(".")[:2])


def _top_k(scores, k):
    """Indices of the k largest scores, returned in ascending index order."""
    order = np.argsort(-np.asarray(scores), kind="stable")
    return np.sort(order[:k])


# --------------------------------------------------------------------------
# 1. ANOVA F-test (filter)
# --------------------------------------------------------------------------
def select_anova(X, y, k, random_state=0):
    """Rank features one at a time by the between-class / within-class F statistic."""
    f_stat, _ = f_classif(X, y)
    f_stat = np.nan_to_num(f_stat, nan=0.0)
    return _top_k(f_stat, k)


# --------------------------------------------------------------------------
# 2. L1-regularized logistic regression (embedded)
# --------------------------------------------------------------------------
def _l1_logreg(C, random_state=0):
    """L1 logistic regression that works across scikit-learn versions."""
    if _SK_VERSION >= (1, 8):  # 'penalty' was deprecated in 1.8
        return LogisticRegression(l1_ratio=1.0, C=C, solver="liblinear",
                                  random_state=random_state)
    return LogisticRegression(penalty="l1", C=C, solver="liblinear",
                              random_state=random_state)


def select_l1(X, y, k, random_state=0, log_c_range=(-4.0, 2.0), n_bisect=14):
    """Keep the features with nonzero L1 coefficients.

    The regularization strength C is tuned by bisection (on log10 C) to the
    strongest penalty that still leaves at least k nonzero coefficients, so
    the subset size is comparable with the other methods. If more than k
    survive, the k largest |coefficients| are kept.
    """
    def fit(log_c):
        model = _l1_logreg(10.0 ** log_c, random_state).fit(X, y)
        return np.abs(model.coef_).ravel()

    lo, hi = log_c_range
    best = None
    for _ in range(n_bisect):
        mid = 0.5 * (lo + hi)
        coef = fit(mid)
        if np.count_nonzero(coef) >= k:
            hi, best = mid, coef   # enough features: try a stronger penalty
        else:
            lo = mid               # too few features: weaken the penalty
    if best is None:
        # No penalty inside the range kept k features. Use the weakest penalty,
        # and if even that keeps fewer than k, fill the rest of the subset
        # using the univariate F ranking so it still has k features.
        best = fit(log_c_range[1])
        if np.count_nonzero(best) < k:
            f_stat, _ = f_classif(X, y)
            tie_break = np.nan_to_num(f_stat, nan=0.0) / (1.0 + np.nanmax(f_stat))
            best = best * 1e6 + tie_break
    return _top_k(best, k)


# --------------------------------------------------------------------------
# 3. Recursive Feature Elimination (wrapper)
# --------------------------------------------------------------------------
def select_rfe(X, y, k, random_state=0, step=1):
    """RFE with an L2 logistic regression: drop the weakest feature, refit, repeat."""
    estimator = LogisticRegression(C=1.0, max_iter=2000, random_state=random_state)
    rfe = RFE(estimator, n_features_to_select=k, step=step).fit(X, y)
    return np.flatnonzero(rfe.support_)


# --------------------------------------------------------------------------
# Methods the harness runs, in display order
# --------------------------------------------------------------------------
SELECTORS = {
    "ANOVA": select_anova,
    "L1": select_l1,
    "RFE": select_rfe,
}
# Rong's Random Forest and ReliefF (feature_selection.py) use the same
# interface, select_<name>(X, y, k, random_state) -> k indices, so they are
# added as they are.
try:
    from feature_selection import SELECTORS as RONG_SELECTORS
    SELECTORS.update(RONG_SELECTORS)
except ImportError:
    pass
