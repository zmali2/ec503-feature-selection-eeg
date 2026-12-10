"""Turn PhysioNet EEG Motor Movement/Imagery recordings into a feature table.

Pipeline (Section 3.3 of the proposal):
  1. Download runs 4, 8 and 12 (imagined left vs right fist) for each participant.
  2. Band-pass filter 4-30 Hz.
  3. Cut one epoch per T1 (left) / T2 (right) cue, from 0.5 s to 3.5 s after the cue.
  4. Welch power spectral density per channel (1 s windows, 50% overlap).
  5. Average the power in four bands (theta, mu/alpha, lower beta, upper beta)
     and take log10  ->  64 channels x 4 bands = 256 features per trial.

Standardization is NOT done here: the harness fits the scaler on training
folds only, which is what prevents leakage.

Setup (once):
    pip install mne pooch scipy numpy pandas

Usage (from the code/ folder):
    python eeg_extract_features.py                  # participants 1-20
    python eeg_extract_features.py --subjects 1-40

Outputs in ../results/:
    eeg_features.npz           X (trials x 256), y (0 = left, 1 = right),
                               groups (participant id), feature_names
    eeg_dataset_summary.csv    trial and class counts per participant (Appendix A)

NOTE: this script needs internet access to download from PhysioNet (about
7.5 MB per participant). Files already downloaded are reused.
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy.signal import welch

RUNS = [4, 8, 12]                 # motor imagery: left fist vs right fist
EVENT_ID = {"T1": 1, "T2": 2}     # T1 = left fist, T2 = right fist
TMIN, TMAX = 0.5, 3.5             # seconds after the cue
L_FREQ, H_FREQ = 4.0, 30.0
EXPECTED_SFREQ = 160.0
BANDS = {                         # [low, high) in Hz
    "theta": (4.0, 8.0),
    "mu": (8.0, 12.0),
    "lowbeta": (12.0, 20.0),
    "highbeta": (20.0, 30.0),
}
HERE = os.path.dirname(os.path.abspath(__file__))


def band_power_features(epochs_data, sfreq, bands=BANDS):
    """Log band power per channel.

    epochs_data: array (n_epochs, n_channels, n_times) in microvolts.
    Returns array (n_epochs, n_channels * n_bands); column order is
    channel-major: ch0_theta, ch0_mu, ch0_lowbeta, ch0_highbeta, ch1_theta, ...
    """
    nperseg = int(round(sfreq))                      # 1 s windows -> 1 Hz resolution
    freqs, psd = welch(epochs_data, fs=sfreq, nperseg=nperseg,
                       noverlap=nperseg // 2, axis=-1)
    power = [psd[..., (freqs >= lo) & (freqs < hi)].mean(axis=-1)
             for lo, hi in bands.values()]
    power = np.stack(power, axis=-1)                 # (epochs, channels, bands)
    power = np.maximum(power, 1e-20)                 # guard against log(0) on flat channels
    return np.log10(power).reshape(power.shape[0], -1)


def feature_names(ch_names, bands=BANDS):
    return [f"{ch}_{band}" for ch in ch_names for band in bands]


def load_subject(subject, data_dir):
    """Return (epochs_data in microvolts, labels 0/1, channel names, sfreq)."""
    import mne
    from mne.datasets import eegbci

    files = eegbci.load_data(subject, RUNS, path=data_dir, update_path=False)
    raws = [mne.io.read_raw_edf(f, preload=True, verbose="ERROR") for f in files]
    raw = mne.concatenate_raws(raws)
    eegbci.standardize(raw)                          # clean channel names (e.g. 'C3')
    sfreq = float(raw.info["sfreq"])
    if abs(sfreq - EXPECTED_SFREQ) > 1e-6:
        raise ValueError(f"sampling rate {sfreq} Hz, expected {EXPECTED_SFREQ} Hz")
    raw.filter(L_FREQ, H_FREQ, fir_design="firwin", verbose="ERROR")
    events, _ = mne.events_from_annotations(raw, event_id=EVENT_ID, verbose="ERROR")
    epochs = mne.Epochs(raw, events, EVENT_ID, tmin=TMIN, tmax=TMAX, baseline=None,
                        picks="eeg", preload=True, verbose="ERROR")
    try:
        data = epochs.get_data(copy=False)           # MNE 1.6 and later
    except TypeError:
        data = epochs.get_data()                     # older MNE
    data = data * 1e6                                # volts -> microvolts
    labels = epochs.events[:, 2] - 1                 # 0 = left, 1 = right
    return data, labels, epochs.ch_names, sfreq


def parse_subjects(text):
    """'1-20' or '1,2,5-8' -> list of ints."""
    subjects = []
    for part in text.split(","):
        if "-" in part:
            lo, hi = part.split("-")
            subjects.extend(range(int(lo), int(hi) + 1))
        else:
            subjects.append(int(part))
    return subjects


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--subjects", default="1-20")
    parser.add_argument("--data-dir", default=os.path.join(HERE, "..", "data"))
    parser.add_argument("--out-dir", default=os.path.join(HERE, "..", "results"))
    args = parser.parse_args()
    os.makedirs(args.data_dir, exist_ok=True)
    os.makedirs(args.out_dir, exist_ok=True)

    X, y, groups, summary, names = [], [], [], [], None
    for subject in parse_subjects(args.subjects):
        try:
            data, labels, ch_names, sfreq = load_subject(subject, args.data_dir)
        except Exception as err:                     # keep going, but say so
            print(f"S{subject:03d}: SKIPPED ({err})")
            summary.append({"subject": subject, "status": f"skipped: {err}"})
            continue
        feats = band_power_features(data, sfreq)
        names = names or feature_names(ch_names)
        X.append(feats)
        y.append(labels)
        groups.append(np.full(len(labels), subject))
        summary.append({"subject": subject, "status": "ok", "n_trials": len(labels),
                        "n_left": int((labels == 0).sum()),
                        "n_right": int((labels == 1).sum()),
                        "n_channels": len(ch_names), "sfreq": sfreq})
        print(f"S{subject:03d}: {len(labels)} trials "
              f"({(labels == 0).sum()} left, {(labels == 1).sum()} right)")

    X, y, groups = np.vstack(X), np.concatenate(y), np.concatenate(groups)
    np.savez_compressed(os.path.join(args.out_dir, "eeg_features.npz"),
                        X=X, y=y, groups=groups, feature_names=np.array(names))
    pd.DataFrame(summary).to_csv(
        os.path.join(args.out_dir, "eeg_dataset_summary.csv"), index=False)
    print(f"\nSaved {X.shape[0]} trials x {X.shape[1]} features from "
          f"{len(np.unique(groups))} participants "
          f"({(y == 0).sum()} left, {(y == 1).sum()} right) to {os.path.abspath(args.out_dir)}")


if __name__ == "__main__":
    main()
