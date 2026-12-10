# Which Features Matter? Comparing Feature Selection Methods for High-Dimensional EEG Classification

EC503 Learning from Data, Boston University, Fall 2026
Zakariya Ali, Chi Nguyen, Rong Tang

We compare five feature-selection methods (ANOVA F-test, L1-regularized logistic regression, recursive feature elimination, Random Forest importance and ReliefF) on three datasets with 256 features each: a standard synthetic dataset, an XOR-type synthetic dataset whose label depends only on feature interactions, and left- versus right-hand motor imagery EEG from the PhysioNet EEG Motor Movement/Imagery Dataset. Each selected subset is evaluated with L2-regularized logistic regression and an RBF-kernel SVM.

## Repository layout

```
code/      shared pipeline: datasets, the five selectors, evaluation, figures (produces every result in the report except Figure 2)
results/   outputs of code/ (CSV tables, Figure 1, and the extracted EEG features)
chi/       Chi's EEG preprocessing and baseline, and the relative band power experiment (Figure 2)
requirements.txt
```

## Setup

Python 3.10 or later.

```
pip install -r requirements.txt
```

`mne` and `pooch` are only needed to download and preprocess the raw EEG. The extracted EEG features are already in `results/eeg_features.npz`, so the EEG experiments run without downloading anything.

## Code structure

All scripts in `code/` are run from inside the `code/` folder and write to `../results/`.

| File | Author | What it does |
|---|---|---|
| `synthetic_data.py` | Zak | Generates the standard dataset (scikit-learn `make_classification`: 20 informative, 20 redundant, 216 irrelevant features) and the XOR dataset (label = 1 if x1·x2 + x3·x4 > 0), and returns the indices of the true informative features. |
| `fs_methods.py` | Zak | ANOVA, L1 (bisection on the penalty to get exactly k features) and RFE. Each selector is `select_x(X, y, k, random_state) -> k column indices`. Rong's two selectors are added to the shared `SELECTORS` dictionary from `feature_selection.py`. |
| `feature_selection.py` | Rong | Random Forest importance (500 trees, Gini) and ReliefF (10 nearest hits and misses, Manhattan distance on min-max scaled features), with the same interface. See `feature_selection_README.txt`. |
| `harness.py` | Zak | The shared evaluation used for every method and dataset: stratified 80/20 split (or a participant-level split for EEG), five-fold cross-validation on the training part (grouped by participant for EEG), scaler, selector and classifier fitted inside each fold only, C tuned on validation accuracy, one final test score, plus runtime, Jaccard stability and feature recovery. |
| `run_synthetic.py` | Zak | Runs all five methods on both synthetic datasets for 10 repetitions (seed = 503 + repetition) and writes per-run and averaged (mean ± 95% CI) results. |
| `oracle_check.py` | Zak | Upper bound: classifiers trained on exactly the true informative features. |
| `make_figures.py` | Zak | Builds Figure 1 (`fig_synthetic.png`) and the full synthetic tables (`tables_synthetic.md`). |
| `eeg_extract_features.py` | Zak | Downloads PhysioNet runs 4, 8 and 12 for participants 1–20 with MNE, filters 4–30 Hz, cuts 0.5–3.5 s epochs after the T1/T2 cues, and computes log Welch band power in four bands for 64 channels (256 features, 900 trials). Writes `eeg_features.npz` and `eeg_dataset_summary.csv`. |
| `run_eeg.py` | Zak | Runs all five methods on the EEG features with a seeded participant-level split (participants 9, 11, 12 and 14 are held out for testing) and participant-grouped cross-validation on the other 16. |
| `chi/eeg_preprocessing.py` | Chi | Chi's independent preprocessing and feature extraction for the same 20 participants, used to cross-check the shared features. |
| `chi/eeg_classification.py` | Chi | Chi's baseline classification on her features, with a participant-level split. |
| `chi/eeg_feature_improvements.py` | Chi | Converts the shared log band power features to relative band power (each band divided by the total of the four bands in its channel) and evaluates them with the shared harness (Figure 2). |

## Reproducing the report

| Report item | Command (from `code/` unless noted) | Output in `results/` |
|---|---|---|
| Tables 1, 2, 3, D1, D2 and Figure 1 | `python run_synthetic.py` (about 30 minutes on 2 cores), then `python oracle_check.py` and `python make_figures.py` | `synthetic_scores.csv`, `synthetic_selection.csv`, `synthetic_paired.csv`, `synthetic_oracle.csv`, `fig_synthetic.png`, `tables_synthetic.md` |
| Table 4 and Tables D3, D4 | `python run_eeg.py` (about 7 minutes) | `eeg_scores.csv` (accuracy and macro-F1, Table 4 and D3), `eeg_selection.csv` (runtime and Jaccard stability, D4), `eeg_selected_features.csv` (the channels and bands each method kept) |
| Table A1 (EEG part) | `python eeg_extract_features.py` (needs internet; already run) | `eeg_features.npz`, `eeg_dataset_summary.csv` |
| Relative band power results in Section 5.4 and Figure 2 | `chi/eeg_feature_improvements.py` (see note below) | `chi/results/eeg_relative_power_scores.csv`, `chi/results/eeg_feature_comparison.csv`, `chi/results/fig_eeg_feature_comparison.png` |

A quick check of the synthetic pipeline: `python run_synthetic.py --reps 2`.

Accuracies, selected features and stability reproduce exactly because all seeds are fixed. Runtimes depend on the machine.

## Notes

- The scripts in `chi/` were written as Google Colab notebook cells. They use Colab paths (`/content/...`), a `!pip install mne` line and `display()`. To run `eeg_feature_improvements.py` outside Colab, run it in a Jupyter notebook from the `code/` folder (it imports `harness.py`) and change `/content/eeg_features.npz` to `../results/eeg_features.npz`.
- `run_eeg.py --baseline-only --per-participant-zscore` runs an extra normalization pilot that is not part of the final report.
- The raw EEG is public: G. Schalk, EEG Motor Movement/Imagery Dataset, PhysioNet, https://physionet.org/content/eegmmidb/1.0.0/. It is not stored in this repository.
