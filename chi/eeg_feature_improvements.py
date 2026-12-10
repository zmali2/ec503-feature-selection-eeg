import numpy as np

# Load EEG dataset already uploaded to Colab
data = np.load("/content/eeg_features.npz", allow_pickle=False)

X = data["X"]
y = data["y"]
groups = data["groups"]
feature_names = data["feature_names"]

# Inspect dataset
print("Features:", X.shape)
print("Labels:", np.unique(y, return_counts=True))
print("Participants:", len(np.unique(groups)))
print("First 8 features:", feature_names[:8])

#Generate relative band-power features from team's 256 EEG features
import numpy as np
from scipy.special import softmax

# Reshape: trials × 64 channels × 4 frequency bands
X_bands = X.reshape(X.shape[0], 64, 4)

# Convert log10 band power to relative band power
X_relative = softmax(X_bands * np.log(10), axis=2)

# Reshape back to 256 features
X_relative = X_relative.reshape(X.shape[0], 256)

# each channel's four bands sum to 1
band_sums = X_relative.reshape(-1, 64, 4).sum(axis=2)
print("Original features:", X.shape)
print("Relative features:", X_relative.shape)
print("Band sums correct:", np.allclose(band_sums, 1.0))
print("Missing values:", np.isnan(X_relative).sum())

# Save new dataset without changing original data
np.savez_compressed(
    "/content/eeg_relative_power.npz",
    X=X_relative,
    y=y,
    groups=groups,
    feature_names=feature_names
)
print("Saved eeg_relative_power.npz")

# Run full 256 relative-power classification experiment without feature selection
from harness import evaluate
import pandas as pd

# Evaluate relative band-power features
results = evaluate(
    X_relative,
    y,
    selectors={},
    ks=[10, 20, 40, 80, 160],
    groups=groups,
    seed=503,
    verbose=True
)

# Display classification results
relative_scores = results["summary"]

display(relative_scores[
    ["method", "k", "clf", "cv_val_acc_mean",
     "cv_val_f1_mean", "test_acc", "test_f1"]
].round(3))

# Save results
relative_scores.to_csv(
    "/content/eeg_relative_power_scores.csv",
    index=False
)

# Compare with original baseline from team's progress report
baseline = {
    "LogReg": 0.561,
    "SVM-RBF": 0.500
}

comparison = relative_scores[
    ["clf", "cv_val_acc_mean", "test_acc", "test_f1"]
].copy()

comparison["baseline_test_acc"] = (
    comparison["clf"].map(baseline)
)

comparison["accuracy_change"] = (
    comparison["test_acc"]
    - comparison["baseline_test_acc"]
)

display(comparison.round(3))

# Figure: Original vs. Relative Band Power

import matplotlib.pyplot as plt
import numpy as np

# Original full-feature baseline from the team's progress report
baseline = {
    "LogReg": 0.561,
    "SVM-RBF": 0.500
}

# New relative band-power results
scores = relative_scores.set_index("clf")

classifiers = ["LogReg", "SVM-RBF"]

original_acc = np.array([baseline[c] for c in classifiers])
relative_acc = scores.loc[classifiers, "test_acc"].values

x = np.arange(len(classifiers))
width = 0.32

fig, ax = plt.subplots(figsize=(7, 4.5))

bars1 = ax.bar(
    x - width / 2,
    original_acc * 100,
    width,
    label="Original log band power"
)

bars2 = ax.bar(
    x + width / 2,
    relative_acc * 100,
    width,
    label="Relative band power"
)

# Chance-level reference
ax.axhline(
    50,
    color="gray",
    linestyle="--",
    linewidth=1.2,
    label="Chance level (50%)"
)

# Percentage labels
ax.bar_label(bars1, fmt="%.1f%%", padding=3)
ax.bar_label(bars2, fmt="%.1f%%", padding=3)

ax.set_xticks(x)
ax.set_xticklabels(classifiers)
ax.set_xlabel("Classifier")
ax.set_ylabel("Held-out Test Accuracy (%)")
ax.set_title("EEG Feature Representation Comparison")
ax.set_ylim(0, 70)

ax.legend(fontsize=9)
ax.grid(axis="y", alpha=0.2)

plt.tight_layout()

plt.savefig(
    "/content/fig_eeg_feature_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
