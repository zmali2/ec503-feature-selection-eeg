"""Synthetic datasets with known informative features.

Both generators return (X, y, truth), where truth is a dict with
    "informative": indices of the features that generate the label
    "relevant":    informative features plus any redundant copies of them
"""
import numpy as np
from sklearn.datasets import make_classification

N_SAMPLES = 1000
N_FEATURES = 256


def make_standard(seed=503, n_samples=N_SAMPLES, n_features=N_FEATURES,
                  n_informative=20, n_redundant=20, n_clusters_per_class=1):
    """Linear-type problem from scikit-learn's make_classification.

    shuffle=False keeps the feature layout known:
        columns 0-19   informative
        columns 20-39  redundant (random linear combinations of the informative ones)
        columns 40-255 irrelevant noise
    n_clusters_per_class=1 gives each class a single Gaussian cluster, so the
    classes are (approximately) linearly separable in the informative subspace.
    """
    X, y = make_classification(
        n_samples=n_samples, n_features=n_features,
        n_informative=n_informative, n_redundant=n_redundant, n_repeated=0,
        n_classes=2, n_clusters_per_class=n_clusters_per_class,
        shuffle=False, random_state=seed)
    truth = {
        "informative": np.arange(n_informative),
        "relevant": np.arange(n_informative + n_redundant),
    }
    return X, y, truth


def make_xor(seed=503, n_samples=N_SAMPLES, n_features=N_FEATURES, n_pairs=2):
    """XOR-type problem: the label depends only on feature interactions.

    All features are independent Uniform(-1, 1). The label is
        y = 1  if  x0*x1 + x2*x3 + ... > 0   (n_pairs products),  else 0
    so columns 0 .. 2*n_pairs-1 are informative, but each one on its own is
    statistically independent of the label. Univariate and linear methods
    therefore have nothing to detect; only methods that consider features
    jointly can find them.
    """
    rng = np.random.default_rng(seed)
    X = rng.uniform(-1.0, 1.0, size=(n_samples, n_features))
    interaction = sum(X[:, 2 * j] * X[:, 2 * j + 1] for j in range(n_pairs))
    y = (interaction > 0).astype(int)
    informative = np.arange(2 * n_pairs)
    return X, y, {"informative": informative, "relevant": informative}
