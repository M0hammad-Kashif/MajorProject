"""PhysioNet EEG Motor Movement/Imagery data loading and splitting."""

from pathlib import Path

import mne
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset, TensorDataset


def load_physionet_epochs(
    data_dir: str | Path = "data",
    subjects: range = range(1, 80),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Download/load PhysioNet runs 4, 8, and 12 and return left/right epochs.

    The returned EEG is shaped (trials, channels, time) and expressed in mV.
    Labels are 0 for left imagery and 1 for right imagery. The third array
    contains the subject identifier for each epoch.
    """
    all_x = []
    all_y = []
    all_subject_ids = []
    for subject in subjects:
        paths = mne.datasets.eegbci.load_data(
            subject, [4, 8, 12], path=str(data_dir)
        )
        if not paths:
            continue

        raws = [
            mne.io.read_raw_edf(
                path, preload=True, stim_channel="auto", verbose="ERROR"
            )
            for path in paths
        ]
        raw = mne.concatenate_raws(raws)
        events, _ = mne.events_from_annotations(raw, verbose="ERROR")
        eeg_picks = mne.pick_types(
            raw.info, meg=False, eeg=True, stim=False, eog=False, exclude="bads"
        )
        if len(eeg_picks) == 0:
            raise ValueError(f"No EEG channels found for subject {subject}.")

        epochs = mne.Epochs(
            raw,
            events,
            event_id={"left": 2, "right": 3},
            tmin=1,
            tmax=4.1,
            proj=False,
            picks=eeg_picks,
            baseline=None,
            preload=True,
            verbose="ERROR",
        )
        if len(epochs) == 0:
            continue
        x = (epochs.get_data() * 1e3).astype(np.float32)
        y = (epochs.events[:, 2] - 2).astype(np.int64)
        all_x.append(x)
        all_y.append(y)
        all_subject_ids.append(np.full(len(y), subject, dtype=np.int64))

    if not all_x:
        raise ValueError("No left/right imagery epochs were found.")
    return (
        np.concatenate(all_x),
        np.concatenate(all_y),
        np.concatenate(all_subject_ids),
    )


def make_data_loaders(
    x: np.ndarray,
    y: np.ndarray,
    subject_ids: np.ndarray,
    batch_size: int = 32,
    seed: int = 42,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Create reproducible 81/9/10 participant-level train/validation/test splits."""
    if len(x) != len(y) or len(x) != len(subject_ids) or len(x) == 0:
        raise ValueError("EEG, labels, and subject IDs must have matching non-zero lengths.")
    if batch_size < 1:
        raise ValueError("Batch size must be positive.")

    train_subjects, validation_subjects, test_subjects = split_subject_ids(
        subject_ids, seed
    )

    dataset = TensorDataset(
        torch.from_numpy(x),
        torch.from_numpy(y).long().reshape(-1, 1),
    )
    train_indices = np.flatnonzero(np.isin(subject_ids, train_subjects)).tolist()
    validation_indices = np.flatnonzero(
        np.isin(subject_ids, validation_subjects)
    ).tolist()
    test_indices = np.flatnonzero(np.isin(subject_ids, test_subjects)).tolist()

    train_data = Subset(dataset, train_indices)
    validation_data = Subset(dataset, validation_indices)
    test_data = Subset(dataset, test_indices)
    loader_generator = torch.Generator().manual_seed(seed)
    return (
        DataLoader(train_data, batch_size=batch_size, shuffle=True, generator=loader_generator),
        DataLoader(validation_data, batch_size=batch_size, shuffle=False),
        DataLoader(test_data, batch_size=batch_size, shuffle=False),
    )


def split_subject_ids(
    subject_ids: np.ndarray,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return disjoint participant groups in an approximate 81/9/10 split."""
    subjects = np.unique(subject_ids)
    if len(subjects) < 3:
        raise ValueError("At least 3 participants are required for grouped data splits.")

    shuffled_subjects = np.random.default_rng(seed).permutation(subjects)
    train_count = max(1, round(len(subjects) * 0.81))
    validation_count = max(1, round(len(subjects) * 0.09))
    if train_count + validation_count >= len(subjects):
        train_count = len(subjects) - 2
        validation_count = 1

    return (
        shuffled_subjects[:train_count],
        shuffled_subjects[train_count : train_count + validation_count],
        shuffled_subjects[train_count + validation_count :],
    )


def make_contrastive_loaders(
    x: np.ndarray,
    subject_ids: np.ndarray,
    batch_size: int = 32,
    seed: int = 42,
) -> tuple[DataLoader, DataLoader]:
    """Create unlabeled loaders using the same participant split as fine-tuning."""
    if len(x) != len(subject_ids) or len(x) == 0:
        raise ValueError("EEG and subject IDs must have matching non-zero lengths.")
    if batch_size < 1:
        raise ValueError("Batch size must be positive.")

    train_subjects, validation_subjects, _ = split_subject_ids(subject_ids, seed)
    dataset = TensorDataset(torch.from_numpy(x))
    train_indices = np.flatnonzero(np.isin(subject_ids, train_subjects)).tolist()
    validation_indices = np.flatnonzero(
        np.isin(subject_ids, validation_subjects)
    ).tolist()
    train_data = Subset(dataset, train_indices)
    validation_data = Subset(dataset, validation_indices)
    loader_generator = torch.Generator().manual_seed(seed)
    return (
        DataLoader(
            train_data,
            batch_size=batch_size,
            shuffle=True,
            generator=loader_generator,
        ),
        DataLoader(validation_data, batch_size=batch_size, shuffle=False),
    )
