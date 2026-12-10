"""Upper bound for the synthetic experiments: classify with the TRUE informative features.

Uses the same datasets, seeds and 80/20 splits as run_synthetic.py, keeps only
the known informative columns, tunes C by 5-fold cross-validation and scores
the held-out test set. This is what a perfect feature selector would achieve.

Usage (from the code/ folder):
    python oracle_check.py           # writes ../results/synthetic_oracle.csv
"""
import os

import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from harness import CLASSIFIERS, _outer_split, ci95
from run_synthetic import BASE_SEED, DATASETS

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "..", "results")


def main(reps=10):
    rows = []
    for dataset, (make, _) in DATASETS.items():
        for rep in range(reps):
            seed = BASE_SEED + rep
            X, y, truth = make(seed=seed)
            X = X[:, truth["informative"]]
            train, test = _outer_split(y, None, 0.2, seed)
            for clf_name, (build, grid) in CLASSIFIERS.items():
                pipe = make_pipeline(StandardScaler(), build(1.0))
                step = pipe.steps[-1][0]
                cv = StratifiedKFold(5, shuffle=True, random_state=seed)
                search = GridSearchCV(pipe, {f"{step}__C": grid}, cv=cv).fit(X[train], y[train])
                rows.append({"dataset": dataset, "rep": rep, "clf": clf_name,
                             "test_acc": accuracy_score(y[test], search.predict(X[test]))})
    raw = pd.DataFrame(rows)
    out = raw.groupby(["dataset", "clf"]).test_acc.agg(["mean", ci95, "count"]).reset_index()
    out.columns = ["dataset", "clf", "test_acc", "test_acc_ci95", "n_reps"]
    out.to_csv(os.path.join(RESULTS, "synthetic_oracle.csv"), index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
