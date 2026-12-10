import numpy as np
from scipy.spatial.distance import cdist
from sklearn.ensemble import RandomForestClassifier


def select_relieff(X, y, k, random_state=0):
    #ReliefF: 10 nearest hits/misses, all fit samples, Manhattan distance.
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    n, p = X.shape
    if not isinstance(k, (int, np.integer)) or not 1 <= k <= p:
        raise ValueError('k must be an integer between 1 and the feature count')

    span = X.max(axis=0) - X.min(axis=0)
    span[span == 0] = 1.0
    Xn = (X - X.min(axis=0)) / span
    distances = cdist(Xn, Xn, metric='cityblock')
    np.fill_diagonal(distances, np.inf)

    classes, counts = np.unique(y, return_counts=True)
    if len(classes) < 2:
        raise ValueError('ReliefF requires at least two classes')
    priors = dict(zip(classes, counts / n))
    weights = np.zeros(p)
    for i in range(n):
        for c in classes:
            members = np.flatnonzero(y == c)
            neighbours = min(10, len(members) - (c == y[i]))
            if neighbours <= 0:
                continue
            nearest = members[np.argpartition(distances[i, members], neighbours - 1)[:neighbours]]
            difference = np.abs(Xn[nearest] - Xn[i]).mean(axis=0)
            if c == y[i]:
                weights -= difference
            else:
                weights += priors[c] / (1 - priors[y[i]]) * difference
    scores = weights / n
    return np.sort(np.argsort(-scores, kind='stable')[:k])


def select_random_forest(X, y, k, random_state=0):
    #Random Forest: 500 trees, impurity-based importance, stable top-k.
    X = np.asarray(X, dtype=float)
    if not isinstance(k, (int, np.integer)) or not 1 <= k <= X.shape[1]:
        raise ValueError('k must be an integer between 1 and the feature count')
    forest = RandomForestClassifier(n_estimators=500, random_state=random_state, n_jobs=-1)
    forest.fit(X, y)
    return np.sort(np.argsort(-forest.feature_importances_, kind='stable')[:k])


SELECTORS = {
    'RandomForest': select_random_forest,
    'ReliefF': select_relieff,
}
