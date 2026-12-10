"""Predict left/right motor imagery from a preprocessed NumPy EEG epoch."""

import argparse
from pathlib import Path

import numpy as np
import torch

from model import EEGClassifier


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="NumPy .npy file: (channels, time) or (trials, channels, time)")
    parser.add_argument("--checkpoint", default="checkpoints/best_model.pt")
    parser.add_argument("--cpu", action="store_true", help="Force CPU inference")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    checkpoint = torch.load(Path(args.checkpoint), map_location=device)
    model = EEGClassifier(
        eeg_channels=checkpoint["eeg_channels"], dropout=checkpoint["dropout"]
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    sample = np.load(args.input)
    if sample.ndim == 2:
        sample = sample[None, ...]
    if sample.ndim != 3:
        raise ValueError("Input must have shape (channels, time) or (trials, channels, time).")
    tensor = torch.as_tensor(sample, dtype=torch.float32, device=device)
    with torch.no_grad():
        probabilities = torch.sigmoid(model(tensor)).squeeze(1).cpu().numpy()
    for index, probability in enumerate(probabilities):
        label = "right" if probability >= 0.5 else "left"
        print(f"Trial {index + 1}: {label} (right_probability={probability:.4f})")


if __name__ == "__main__":
    main()
