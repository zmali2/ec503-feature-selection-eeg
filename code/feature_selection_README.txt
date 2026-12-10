feature_selection.py — ReliefF and Random Forest selectors

WHAT IT DOES
Two feature selectors with the same interface:

    select_relieff(X, y, k, random_state=0)
    select_random_forest(X, y, k, random_state=0)

Each takes training data and returns the indices of the k best
features, sorted ascending. SELECTORS maps names to these functions.

- ReliefF: features that differ little between nearby same-class
  samples and a lot between nearby other-class samples score high.
  Uses 10 nearest neighbours per class, Manhattan distance on
  min-max scaled features, all samples. random_state is unused
  (kept only to match the interface).
- Random Forest: 500 trees, Gini impurity importance, n_jobs=-1.

Ties keep the original column order. Each call refits from scratch.

HOW TO USE
Put feature_selection.py next to harness.py:

    from harness import evaluate
    from feature_selection import SELECTORS
    out = evaluate(X, y, SELECTORS, ks=[4, 20], truth=truth, seed=503)

For EEG, drop truth and pass groups=subject_ids.
evaluate() handles scaling, splits and classification; the selectors
only ever see training folds. Don't pass pre-selected features.

To add them to an existing SELECTORS dict (e.g. ANOVA, L1, RFE):

    from feature_selection import SELECTORS as RONG_SELECTORS
    SELECTORS.update(RONG_SELECTORS)

DEPENDENCIES
numpy, scipy, scikit-learn