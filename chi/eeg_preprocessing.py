#downloads the 60 EDF recordings
!pip install mne

from mne.datasets import eegbci

subjects = list(range(1, 21))
runs = [4, 8, 12]

for subject in subjects:
    files = eegbci.load_data(subject, runs)
    print(f"Subject {subject}: {files}")

# EEG preprocessing & Feature Extraction
import mne
import numpy as np
import pandas as pd
import time
from mne.datasets import eegbci

# Download EEG data — Subjects 1–20, Runs 4, 8, 12.
subjects = list(range(1, 21))
runs = [4, 8, 12]
# Preprocess EEG and extract 256 features
# Define frequency bands for PSD feature extraction
bands = {
    "theta": (4, 8),
    "alpha": (8, 12),
    "lower_beta": (12, 20),
    "upper_beta": (20, 30)
}
all_dfs = []
processing_log = []


# PROCESS ALL EEG RECORDINGS
for subject in subjects:
    for run in runs:
        print(f"\nProcessing Subject {subject}, Run {run}")
        start_time = time.time()

        # Download EDF file
        file_paths = eegbci.load_data(
            subject,
            runs=[run]
        )
        # Load EEG recording
        raw = mne.io.read_raw_edf(
            file_paths[0],
            preload=True,
            verbose=False
        )
        # Standardize channel names
        eegbci.standardize(raw)

        # Identify events
        events, event_id = mne.events_from_annotations(
            raw,
            verbose=False
        )
        # Ensure left/right imagery events exist
        if not {"T1", "T2"}.issubset(event_id):
            raise ValueError(
                f"Missing T1/T2: Subject {subject}, Run {run}"
            )
        # Apply 4-30 Hz bandpass filter
        raw.filter(
            l_freq=4,
            h_freq=30,
            picks="eeg",
            verbose=False
        )

        # Extract motor imagery epochs
        epochs = mne.Epochs(
            raw,
            events,
            #Assign binary labels for imagined left vs right-hand movement
            event_id={
                "left_hand": event_id["T1"],
                "right_hand": event_id["T2"]
            },
            # Extract EEG trials from 0.5-3.5s after each movement cue
            tmin=0.5,
            tmax=3.5,
            baseline=None,
            picks="eeg",
            preload=True,
            verbose=False
        )

        # Calculate Welch PSD
        # Extract 256 features per trial
        spectrum = epochs.compute_psd(
            method="welch",
            fmin=4,
            fmax=30,
            n_fft=256,
            n_per_seg=256,
            n_overlap=128,
            verbose=False
        )

        psds = spectrum.get_data()
        freqs = spectrum.freqs

        # Extract spectral features
        features = []
        feature_names = []
        for band_name, (fmin, fmax) in bands.items():
            if band_name == "upper_beta":
                mask = (freqs >= fmin) & (freqs <= fmax)
            else:
                mask = (freqs >= fmin) & (freqs < fmax)
            band_power = psds[:, :, mask].mean(axis=2)
            features.append(band_power)
            for channel in epochs.ch_names:
                feature_names.append(
                    f"{channel}_{band_name}"
                )

        # Combine features
        X = np.concatenate(features, axis=1)
        # Log transformation
        X = np.log10(X + 1e-12)
        # Binary class labels
        # 0 = imagined left fist
        # 1 = imagined right fist
        y = (
            epochs.events[:, 2] == event_id["T2"]
        ).astype(int)

        # Create feature table
        df_subject = pd.DataFrame(
            X,
            columns=feature_names
        )
        df_subject["label"] = y
        df_subject["subject"] = subject
        df_subject["run"] = run

        all_dfs.append(df_subject)

        # Record processing summary
        processing_log.append({
            "subject": subject,
            "run": run,
            "trials": len(epochs),
            "left_trials": int(np.sum(y == 0)),
            "right_trials": int(np.sum(y == 1)),
            "features": X.shape[1],
            "runtime_seconds": round(
                time.time() - start_time, 2
            )
        })

        print(
            f"Completed: {len(epochs)} trials, "
            f"{X.shape[1]} features"
        )

        raw.close()


# COMBINE ALL PARTICIPANTS
df_all = pd.concat(
    all_dfs,
    ignore_index=True
)
df_log = pd.DataFrame(processing_log)

# Verify data integrity
feature_cols = [
    c for c in df_all.columns
    if c not in ["label", "subject", "run"]
]
assert len(feature_cols) == 256
assert df_all[feature_cols].notna().all().all()
assert np.isfinite(df_all[feature_cols].to_numpy()).all()
assert df_all["subject"].nunique() == 20
assert len(df_log) == 60


# SAVE RESULTS
df_all.to_csv(
    "eeg_features_20_subjects.csv",
    index=False
)

df_log.to_csv(
    "eeg_processing_summary.csv",
    index=False
)
print("\n========== FINAL SUMMARY ==========")
print("Total participants:", df_all["subject"].nunique())
print("Total recordings:", len(df_log))
print("Total EEG trials:", len(df_all))
print("Number of EEG features:", len(feature_cols))
print("DataFrame shape:", df_all.shape)
print("\nClass distribution:")
print(df_all["label"].value_counts().sort_index())
print("\nProcessing summary:")
print(df_log.to_string(index=False))
print("\nAll files saved successfully.")
