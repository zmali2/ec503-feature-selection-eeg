"""Run the synthetic-data experiments (Experiments 1, 3 and 4 of the proposal).

Usage (from the code/ folder):
    python run_synthetic.py                 # 10 repetitions, about 15 min on 2 cores
    python run_synthetic.py --reps 2        # quick check

Each repetition draws a fresh dataset (seed = 503 + repetition), then runs
the full protocol in harness.evaluate. Results are written to ../results/:

    synthetic_scores_raw.csv       one row per dataset x repetition x method x k x classifier
    synthetic_selection_raw.csv    one row per dataset x repetition x method x k
    synthetic_scores.csv           mean and 95% CI across repetitions
    synthetic_selection.csv        mean and 95% CI across repetitions

Any method added to fs_methods.SELECTORS is picked up automatically.
To add methods to existing results without rerunning the others:
    python run_synthetic.py --methods RandomForest ReliefF --merge
Afterwards run:  python make_figures.py
"""
import argparse
import os
import time

import pandas as pd
from joblib import Parallel, delayed

from fs_methods import SELECTORS
from harness import BASELINE, ci95, evaluate
from synthetic_data import make_standard, make_xor

BASE_SEED = 503
# name -> (generator, subset sizes). The first size equals the number of
# truly informative features, which is the setting used for Experiment 1.
DATASETS = {
    "standard": (make_standard, [10, 20, 40, 80, 160]),
    "xor": (make_xor, [4, 10, 20, 40, 80, 160]),
}
HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "..", "results")


def run_one(dataset, rep, methods=None):
    make, ks = DATASETS[dataset]
    seed = BASE_SEED + rep
    X, y, truth = make(seed=seed)
    selectors = SELECTORS if not methods else {m: SELECTORS[m] for m in methods}
    start = time.time()
    out = evaluate(X, y, selectors, ks, truth=truth, seed=seed)
    print(f"{dataset:>8s} rep {rep}: {time.time() - start:5.1f}s", flush=True)
    scores = out["summary"].assign(dataset=dataset, rep=rep)
    selection = out["selection_summary"].assign(dataset=dataset, rep=rep)
    return scores, selection


def aggregate(raw, keys):
    """Mean and 95% CI half-width across repetitions for every numeric column."""
    numeric = [c for c in raw.select_dtypes("number").columns if c not in keys + ["rep"]]
    grouped = raw.groupby(keys, sort=False)[numeric]
    mean = grouped.mean()
    half = grouped.agg(ci95).add_suffix("_ci95")
    n = grouped.size().rename("n_reps")
    return pd.concat([mean, half, n], axis=1).reset_index()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reps", type=int, default=10)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--methods", nargs="+", choices=list(SELECTORS),
                        help="run only these methods (default: every method in SELECTORS)")
    parser.add_argument("--merge", action="store_true",
                        help="with --methods: replace only those methods' rows in the existing raw results")
    args = parser.parse_args()
    os.makedirs(RESULTS, exist_ok=True)

    tasks = [(d, r) for d in DATASETS for r in range(args.reps)]
    outputs = Parallel(n_jobs=args.jobs)(delayed(run_one)(d, r, args.methods) for d, r in tasks)
    scores = pd.concat([o[0] for o in outputs], ignore_index=True)
    selection = pd.concat([o[1] for o in outputs], ignore_index=True)

    if args.merge and args.methods:
        # Seeds are fixed, so the baseline and the other methods are unchanged:
        # keep the old rows and swap in the new methods' rows.
        new = set(args.methods)
        old_scores = pd.read_csv(os.path.join(RESULTS, "synthetic_scores_raw.csv"))
        old_selection = pd.read_csv(os.path.join(RESULTS, "synthetic_selection_raw.csv"))
        scores = pd.concat([old_scores[~old_scores.method.isin(new)],
                            scores[scores.method != BASELINE]], ignore_index=True)
        selection = pd.concat([old_selection[~old_selection.method.isin(new)],
                               selection[selection.method != BASELINE]], ignore_index=True)

    scores.to_csv(os.path.join(RESULTS, "synthetic_scores_raw.csv"), index=False)
    selection.to_csv(os.path.join(RESULTS, "synthetic_selection_raw.csv"), index=False)
    aggregate(scores, ["dataset", "method", "k", "clf"]).to_csv(
        os.path.join(RESULTS, "synthetic_scores.csv"), index=False)
    aggregate(selection, ["dataset", "method", "k"]).to_csv(
        os.path.join(RESULTS, "synthetic_selection.csv"), index=False)
    print("Wrote results to", os.path.abspath(RESULTS))


if __name__ == "__main__":
    main()
