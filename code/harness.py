"""Shared evaluation harness for every feature selection method.

Protocol (Section 4.2 of the proposal):
  1. Hold out 20% of the data as a test set (stratified; by participant when
     `groups` is given, so no participant is in both train and test).
  2. Run 5-fold cross-validation on the remaining 80%. Inside every fold the
     scaler, the feature selector and the classifier are fitted on the
     training part of that fold only, so nothing leaks from validation data.
  3. For each (method, subset size, classifier) pick the classifier's C with
     the best mean validation accuracy.
  4. Refit scaler + selector + classifier on the full 80% with that C and
     score once on the held-out test set.

Outputs: classification scores (accuracy, macro-F1), selection runtime,
selection stability (mean pairwise Jaccard similarity of the subsets chosen
in the five folds) and, when the true informative features are known,
feature-recovery precision / recall / F1.

Typical use:
    from fs_methods import SELECTORS
    from harness import evaluate
    results = evaluate(X, y, SELECTORS, ks=[10, 20, 40, 80, 160], truth=truth)
    results["summary"]            # one row per method x k x classifier
    results["selection_summary"]  # one row per method x k
"""
import itertools
import time

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import (GroupShuffleSplit, StratifiedGroupKFold,
                                     StratifiedKFold, StratifiedShuffleSplit)
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

BASELINE = "All features"

# name -> (function building the classifier for a given C, grid of C values)
CLASSIFIERS = {
    "LogReg": (lambda C: LogisticRegression(C=C, max_iter=2000),
               [0.01, 0.1, 1.0, 10.0]),
    "SVM-RBF": (lambda C: SVC(kernel="rbf", C=C, gamma="scale"),
                [0.1, 1.0, 10.0]),
}


# ---------------------------------------------------------------- metrics
def ci95(values):
    """Half-width of the 95% t confidence interval of the mean."""
    values = np.asarray(values, dtype=float)
    n = len(values)
    if n < 2:
        return np.nan
    return float(stats.t.ppf(0.975, n - 1) * values.std(ddof=1) / np.sqrt(n))


def recovery_scores(selected, true_features):
    """Precision, recall and F1 of a selected subset against known features."""
    selected, true_features = set(map(int, selected)), set(map(int, true_features))
    hits = len(selected & true_features)
    precision = hits / len(selected) if selected else 0.0
    recall = hits / len(true_features) if true_features else 0.0
    f1 = 2 * precision * recall / (precision + recall) if hits else 0.0
    return precision, recall, f1


def jaccard_stability(subsets):
    """Mean pairwise Jaccard similarity between feature subsets (1 = identical)."""
    sets = [set(map(int, s)) for s in subsets]
    pairs = list(itertools.combinations(sets, 2))
    if not pairs:
        return np.nan
    return float(np.mean([len(a & b) / len(a | b) for a, b in pairs]))


# ----------------------------------------------------------------- splits
def _outer_split(y, groups, test_size, seed):
    dummy = np.zeros(len(y))
    if groups is None:
        splitter = StratifiedShuffleSplit(n_splits=1, test_size=test_size,
                                          random_state=seed)
        return next(splitter.split(dummy, y))
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    return next(splitter.split(dummy, y, groups))


def _inner_folds(y, groups, n_folds, seed):
    dummy = np.zeros(len(y))
    if groups is None:
        cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        return list(cv.split(dummy, y))
    cv = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    return list(cv.split(dummy, y, groups))


# ------------------------------------------------------------ core pieces
def _select(selector, X_train, y_train, k, seed):
    """Run one selector and time it. `selector=None` means keep everything."""
    if selector is None:
        return np.arange(X_train.shape[1]), 0.0
    start = time.perf_counter()
    idx = np.asarray(selector(X_train, y_train, k, random_state=seed))
    return np.sort(idx), time.perf_counter() - start


def _score(clf_name, C, X_train, y_train, X_eval, y_eval, classifiers):
    model = classifiers[clf_name][0](C).fit(X_train, y_train)
    pred = model.predict(X_eval)
    return (accuracy_score(y_train, model.predict(X_train)),
            accuracy_score(y_eval, pred),
            f1_score(y_eval, pred, average="macro"))


def _recovery_row(idx, truth):
    row = {}
    if truth is not None:
        for name in ("informative", "relevant"):
            p, r, f = recovery_scores(idx, truth[name])
            row.update({f"precision_{name}": p, f"recall_{name}": r, f"f1_{name}": f})
    return row


def evaluate(X, y, selectors, ks, groups=None, truth=None, classifiers=None,
             test_size=0.2, n_folds=5, seed=503, verbose=False):
    """Run the full protocol. Returns a dict of pandas DataFrames:

    summary            per method x k x classifier: tuned C, CV and test scores
    selection_summary  per method x k: runtime, stability, feature recovery
    fold_scores        raw per-fold classifier scores (every C)
    fold_selection     raw per-fold selections
    """
    classifiers = classifiers or CLASSIFIERS
    X, y = np.asarray(X, dtype=float), np.asarray(y)
    groups = None if groups is None else np.asarray(groups)
    n_features = X.shape[1]
    ks = [k for k in ks if k < n_features]
    configs = [(BASELINE, None, n_features)]
    configs += [(name, fn, k) for name, fn in selectors.items() for k in ks]

    train_idx, test_idx = _outer_split(y, groups, test_size, seed)
    X_train, y_train = X[train_idx], y[train_idx]
    X_test, y_test = X[test_idx], y[test_idx]
    groups_train = None if groups is None else groups[train_idx]

    # ---- cross-validation on the training portion
    fold_scores, fold_selection = [], []
    folds = _inner_folds(y_train, groups_train, n_folds, seed)
    for fold, (fit_idx, val_idx) in enumerate(folds):
        scaler = StandardScaler().fit(X_train[fit_idx])
        X_fit, X_val = scaler.transform(X_train[fit_idx]), scaler.transform(X_train[val_idx])
        y_fit, y_val = y_train[fit_idx], y_train[val_idx]
        for method, selector, k in configs:
            idx, runtime = _select(selector, X_fit, y_fit, k, seed + fold)
            fold_selection.append({"fold": fold, "method": method, "k": k,
                                   "runtime_s": runtime, "selected": idx.tolist(),
                                   **_recovery_row(idx, truth)})
            for clf_name, (_, grid) in classifiers.items():
                for C in grid:
                    train_acc, val_acc, val_f1 = _score(
                        clf_name, C, X_fit[:, idx], y_fit, X_val[:, idx], y_val, classifiers)
                    fold_scores.append({"fold": fold, "method": method, "k": k,
                                        "clf": clf_name, "C": C, "train_acc": train_acc,
                                        "val_acc": val_acc, "val_f1": val_f1})
            if verbose:
                print(f"  fold {fold} {method:>12s} k={k:<4d} select {runtime:6.2f}s", flush=True)
    fold_scores = pd.DataFrame(fold_scores)
    fold_selection = pd.DataFrame(fold_selection)

    # ---- refit on the full training portion and score the held-out test set
    scaler = StandardScaler().fit(X_train)
    X_train_s, X_test_s = scaler.transform(X_train), scaler.transform(X_test)
    summary, selection_summary = [], []
    for method, selector, k in configs:
        idx, runtime_full = _select(selector, X_train_s, y_train, k, seed)
        sel = fold_selection[(fold_selection.method == method) & (fold_selection.k == k)]
        sel_row = {"method": method, "k": k,
                   "runtime_s_mean": sel.runtime_s.mean(),
                   "runtime_s_ci95": ci95(sel.runtime_s),
                   "runtime_s_full_train": runtime_full,
                   "jaccard_stability": (np.nan if selector is None
                                         else jaccard_stability(sel.selected))}
        if truth is not None:
            for col in [c for c in sel.columns if c.startswith(("precision_", "recall_", "f1_"))]:
                sel_row[f"cv_{col}"] = sel[col].mean()
            sel_row.update({f"full_{name}": v for name, v in _recovery_row(idx, truth).items()})
        sel_row["selected_full_train"] = idx.tolist()
        selection_summary.append(sel_row)

        for clf_name in classifiers:
            scores = fold_scores[(fold_scores.method == method) & (fold_scores.k == k)
                                 & (fold_scores.clf == clf_name)]
            mean_by_c = scores.groupby("C").val_acc.mean()
            best_c = float(mean_by_c.idxmax())          # ties -> smallest C
            best = scores[scores.C == best_c]
            train_acc, test_acc, test_f1 = _score(
                clf_name, best_c, X_train_s[:, idx], y_train, X_test_s[:, idx], y_test, classifiers)
            summary.append({
                "method": method, "k": k, "clf": clf_name, "best_C": best_c,
                "cv_train_acc_mean": best.train_acc.mean(), "cv_train_acc_ci95": ci95(best.train_acc),
                "cv_val_acc_mean": best.val_acc.mean(), "cv_val_acc_ci95": ci95(best.val_acc),
                "cv_val_f1_mean": best.val_f1.mean(), "cv_val_f1_ci95": ci95(best.val_f1),
                "train_acc": train_acc, "test_acc": test_acc, "test_f1": test_f1,
            })

    return {"summary": pd.DataFrame(summary),
            "selection_summary": pd.DataFrame(selection_summary),
            "fold_scores": fold_scores, "fold_selection": fold_selection,
            "n_train": len(train_idx), "n_test": len(test_idx)}
