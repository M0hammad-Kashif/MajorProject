"""Train and evaluate the motor imagery EEG classifier."""

import argparse
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn

from data import load_physionet_epochs, make_data_loaders
from model import EEGClassifier


def evaluate(
    model: nn.Module, loader: torch.utils.data.DataLoader, device: torch.device
) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    true_positive = false_positive = false_negative = correct = total = 0
    criterion = nn.BCEWithLogitsLoss()
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device).float()
            logits = model(x)
            total_loss += criterion(logits, y).item() * len(y)
            predicted = logits >= 0
            actual = y >= 0.5
            true_positive += int((predicted & actual).sum().item())
            false_positive += int((predicted & ~actual).sum().item())
            false_negative += int((~predicted & actual).sum().item())
            correct += int((predicted == actual).sum().item())
            total += len(y)
    if total == 0:
        raise ValueError("Cannot evaluate an empty data split.")
    precision = true_positive / max(true_positive + false_positive, 1)
    recall = true_positive / max(true_positive + false_negative, 1)
    return {
        "loss": total_loss / total,
        "accuracy": correct / total,
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / max(precision + recall, 1e-12),
    }


def train(args: argparse.Namespace) -> None:
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    x, y, subject_ids = load_physionet_epochs(
        data_dir=args.data_dir,
        subjects=range(args.first_subject, args.last_subject + 1),
    )
    train_loader, validation_loader, test_loader = make_data_loaders(
        x, y, subject_ids, batch_size=args.batch_size, seed=args.seed
    )

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    model = EEGClassifier(eeg_channels=x.shape[1], dropout=args.dropout).to(device)
    if args.pretrained_checkpoint:
        pretrained = torch.load(args.pretrained_checkpoint, map_location=device)
        if pretrained["eeg_channels"] != model.eeg_channels:
            raise ValueError(
                "Pretrained encoder channel count does not match the training data."
            )
        model.encoder.load_state_dict(pretrained["encoder_state_dict"])
        print(f"Loaded contrastive encoder from {args.pretrained_checkpoint}")

    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer,
        milestones=[max(1, int(args.epochs * fraction)) for fraction in (0.25, 0.5, 0.75)],
        gamma=0.1,
    )
    criterion = nn.BCEWithLogitsLoss()
    checkpoint_path = Path(args.checkpoint)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    best_accuracy = -1.0
    epochs_without_improvement = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        seen = 0
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device).float()
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(batch_x), batch_y)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * len(batch_y)
            seen += len(batch_y)

        validation = evaluate(model, validation_loader, device)
        scheduler.step()
        print(
            f"Epoch {epoch:03d}/{args.epochs} "
            f"train_loss={running_loss / seen:.4f} "
            f"val_loss={validation['loss']:.4f} "
            f"val_accuracy={validation['accuracy']:.4f}"
        )

        if validation["accuracy"] > best_accuracy:
            best_accuracy = validation["accuracy"]
            epochs_without_improvement = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "eeg_channels": model.eeg_channels,
                    "dropout": model.dropout_rate,
                },
                checkpoint_path,
            )
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience:
                print(f"Early stopping after {epoch} epochs.")
                break

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    print(f"\nTest metrics using best validation checkpoint ({checkpoint_path}):")
    for name, value in evaluate(model, test_loader, device).items():
        print(f"{name}: {value:.4f}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data", help="MNE EEGBCI download/cache directory")
    parser.add_argument("--first-subject", type=int, default=1)
    parser.add_argument("--last-subject", type=int, default=79)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=5e-4)
    parser.add_argument("--dropout", type=float, default=0.14)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint", default="checkpoints/best_model.pt")
    parser.add_argument(
        "--pretrained-checkpoint",
        help="Optional encoder checkpoint from pretrain_contrastive.py",
    )
    parser.add_argument("--cpu", action="store_true", help="Force CPU training")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.first_subject < 1 or args.last_subject - args.first_subject < 2:
        raise SystemExit(
            "Select at least 3 subjects with first-subject >= 1 and "
            "last-subject >= first-subject."
        )
    if args.epochs < 1 or args.batch_size < 1 or args.patience < 1:
        raise SystemExit("Epochs, batch size, and patience must be positive.")
    train(args)


if __name__ == "__main__":
    main()
