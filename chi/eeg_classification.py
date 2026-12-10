# ============================================================
# EEG BASELINE CLASSIFICATION: LOGISTIC REGRESSION AND SVM
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import GroupShuffleSplit, GroupKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, f1_score


# 1. Load EEG Features
df = pd.read_csv("eeg_features_20_subjects.csv")
# Separate features, labels, and subject IDs
feature_columns = [
    col for col in df.columns
    if col not in ["label", "subject", "run"]
]

X = df[feature_columns].to_numpy()
y = df["label"].to_numpy()
groups = df["subject"].to_numpy()
print("Features:", X.shape)
print("Labels:", y.shape)


# 2. Split Training and Test Data
# Hold out 20% of subjects for testing
splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)
train_idx, test_idx = next(
    splitter.split(X, y, groups=groups)
)
X_train, X_test = X[train_idx], X[test_idx]
y_train, y_test = y[train_idx], y[test_idx]

groups_train = groups[train_idx]
groups_test = groups[test_idx]

# Verify that subjects do not overlap
assert set(groups_train).isdisjoint(set(groups_test))
print("Training subjects:", sorted(set(groups_train)))
print("Testing subjects:", sorted(set(groups_test)))
print("Training trials:", len(X_train))
print("Testing trials:", len(X_test))


# 3. Classification models: Logistic Regression and SVM pipelines
# Standardize features using training data only
models = {
    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            max_iter=2000,
            random_state=42
        ))
    ]),

    "SVM (RBF)": Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", SVC(
            kernel="rbf",
            C=1.0,
            gamma="scale"
        ))
    ])
}

# 4. Grouped 5-Fold Cross-Validation
# Evaluate models using training subjects only
cv = GroupKFold(n_splits=5)
cv_results = []
for name, model in models.items():
    scores = cross_validate(
        estimator=model,
        X=X_train,
        y=y_train,
        groups=groups_train,
        cv=cv,
        scoring={
            "accuracy": "accuracy",
            "f1_macro": "f1_macro"
        },
        n_jobs=-1
    )

    # Store average performance across folds
    cv_results.append({
        "Model": name,
        "CV Accuracy Mean": scores["test_accuracy"].mean(),
        "CV Accuracy Std": scores["test_accuracy"].std(),
        "CV Macro F1 Mean": scores["test_f1_macro"].mean(),
        "CV Macro F1 Std": scores["test_f1_macro"].std()
    })

df_cv = pd.DataFrame(cv_results)
df_cv.to_csv(
    "eeg_baseline_cv_results.csv",
    index=False
)
print("\nGrouped Cross-Validation Results:")
display(df_cv)

# Plot Cross-Validation Results
plot_data = df_cv.set_index("Model")[
    ["CV Accuracy Mean", "CV Macro F1 Mean"]
]
ax = plot_data.plot(
    kind="bar",
    figsize=(9, 5),
    rot=0
)
ax.set_title("EEG Classification - Cross-Validation Results")
ax.set_xlabel("Classification Model")
ax.set_ylabel("Cross-Validation Score")
ax.set_ylim(0, 0.7)
ax.legend(["Accuracy", "Macro-F1"])

# Display percentage values above each bar
for container in ax.containers:
    labels = [f"{bar.get_height()*100:.2f}%" for bar in container]
    ax.bar_label(container, labels=labels, padding=4, fontsize=10)
plt.tight_layout()
plt.savefig(
    "eeg_baseline_cv_comparison.png",
    dpi=300,
    bbox_inches="tight"
)
plt.show()


# 6. Export Classification Results
df_test = pd.DataFrame(results)
# Verify expected output dimensions
assert df_test.shape == (2, 4)
df_test.to_csv(
    "eeg_baseline_test_results.csv",
    index=False
)
print("\nFinal Test Results:")
display(df_test)

# Plot Final Test Results
plot_data = df_test.set_index("Model")[
    ["Test Accuracy", "Test Macro F1"]
]
ax = plot_data.plot(
    kind="bar",
    figsize=(9, 5),
    rot=0
)
ax.set_title("EEG Classification - Final Test Results")
ax.set_xlabel("Classification Model")
ax.set_ylabel("Test Score")
ax.set_ylim(0, 0.7)
ax.legend(["Accuracy", "Macro-F1"])

# Display percentage values above each bar
for container in ax.containers:
    labels = [f"{bar.get_height()*100:.2f}%" for bar in container]
    ax.bar_label(container, labels=labels, padding=4, fontsize=10)
plt.tight_layout()
plt.savefig(
    "eeg_baseline_test_comparison.png",
    dpi=300,
    bbox_inches="tight"
)
plt.show()


# 7. Export Subject-Level Split
train_subjects = sorted(set(groups_train))
test_subjects = sorted(set(groups_test))

split_df = pd.DataFrame({
    "subject": train_subjects + test_subjects,
    "split": (
        ["train"] * len(train_subjects)
        + ["test"] * len(test_subjects)
    )
})
split_df.to_csv(
    "eeg_subject_split.csv",
    index=False
)
print("\nSubject Split:")
display(split_df)
