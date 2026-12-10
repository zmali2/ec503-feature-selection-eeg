"""Run the harness on the extracted EEG features (Experiments 2-4 on real data).

First run eeg_extract_features.py, then (from the code/ folder):
    python run_eeg.py

About 20% of PARTICIPANTS are held out for testing and the 5 cross-validation
folds are also split by participant, so a participant's trials never appear
on both sides of a split. Results go to ../results/:

    eeg_scores.csv       per method x k x classifier: tuned C, cross-validation
                         mean and 95% CI across folds, and held-out test scores
    eeg_selection.csv    per method x k: runtime and Jaccard stability
    eeg_selected_features.csv   names of the features each method kept

The first rows ("All features") are the full-feature baseline.
"""
import argparse
import os

import numpy as np
import pandas as pd

from fs_methods import SELECTORS
from harness import evaluate

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "..", "results")
SUBSET_SIZES = [10, 20, 40, 80, 160]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", default=os.path.join(RESULTS, "eeg_features.npz"))
    parser.add_argument("--seed", type=int, default=503)
    parser.add_argument("--baseline-only", action="store_true",
                        help="skip feature selection; only score all 256 features")
    parser.add_argument("--per-participant-zscore", action="store_true",
                        help="pilot: standardize each participant's features with their "
                             "own trials (no labels used) before the usual pipeline; "
                             "outputs get the suffix _zscore")
    args = parser.parse_args()

    data = np.load(args.features, allow_pickle=False)
    X, y, groups = data["X"], data["y"], data["groups"]
    names = data["feature_names"]
    print(f"{X.shape[0]} trials, {X.shape[1]} features, "
          f"{len(np.unique(groups))} participants")
    suffix = ""
    if args.per_participant_zscore:
        suffix = "_zscore"
        X = X.copy()
        for participant in np.unique(groups):
            rows = groups == participant
            X[rows] = (X[rows] - X[rows].mean(axis=0)) / X[rows].std(axis=0)

    selectors = {} if args.baseline_only else SELECTORS
    out = evaluate(X, y, selectors, SUBSET_SIZES, groups=groups,
                   seed=args.seed, verbose=True)
    print(f"train trials: {out['n_train']}, test trials: {out['n_test']}")

    out["summary"].to_csv(os.path.join(RESULTS, f"eeg_scores{suffix}.csv"), index=False)
    selection = out["selection_summary"]
    selection.drop(columns=["selected_full_train"]).to_csv(
        os.path.join(RESULTS, f"eeg_selection{suffix}.csv"), index=False)
    selected = [{"method": row.method, "k": row.k,
                 "features": " ".join(names[i] for i in row.selected_full_train)}
                for row in selection.itertuples() if row.method != "All features"]
    pd.DataFrame(selected).to_csv(
        os.path.join(RESULTS, f"eeg_selected_features{suffix}.csv"), index=False)

    cols = ["method", "k", "clf", "best_C", "cv_val_acc_mean", "cv_val_acc_ci95",
            "cv_val_f1_mean", "train_acc", "test_acc", "test_f1"]
    print(out["summary"][cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
