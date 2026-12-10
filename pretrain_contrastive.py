"""Pretrain an EEG encoder with self-supervised NT-Xent contrastive learning."""

import argparse
import random
from pathlib import Path

import numpy as np
import torch

from contrastive import ContrastiveEEGModel, nt_xent_loss
from data import load_physionet_epochs, make_contrastive_loaders


def run_epoch(
    model: ContrastiveEEGModel,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    temperature: float = 0.5,
) -> float:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total_samples = 0
    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for (x,) in loader:
            if len(x) < 2:
                continue
            x = x.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            view_one, view_two = model(x)
            loss = nt_xent_loss(view_one, view_two, temperature)
            if training:
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(x)
            total_samples += len(x)
    if total_samples == 0:
        raise ValueError("Contrastive data split has no batches with at least two samples.")
    return total_loss / total_samples


def train(args: argparse.Namespace) -> None:
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    x, _, subject_ids = load_physionet_epochs(
        data_dir=args.data_dir,
        subjects=range(args.first_subject, args.last_subject + 1),
    )
    train_loader, validation_loader = make_contrastive_loaders(
        x, subject_ids, batch_size=args.batch_size, seed=args.seed
    )
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    model = ContrastiveEEGModel(
        eeg_channels=x.shape[1],
        projection_dim=args.projection_dim,
        dropout=args.dropout,
        mask_ratio=args.mask_ratio,
        noise_std=args.noise_std,
        shift_ratio=args.shift_ratio,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer,
        milestones=[max(1, int(args.epochs * fraction)) for fraction in (0.25, 0.5, 0.75)],
        gamma=0.1,
    )
    checkpoint_path = Path(args.checkpoint)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    best_validation_loss = float("inf")
    epochs_without_improvement = 0

    for epoch in range(1, args.epochs + 1):
        train_loss = run_epoch(
            model, train_loader, device, optimizer, args.temperature
        )
        validation_loss = run_epoch(
            model, validation_loader, device, temperature=args.temperature
        )
        scheduler.step()
        print(
            f"Epoch {epoch:03d}/{args.epochs} "
            f"train_loss={train_loss:.4f} val_loss={validation_loss:.4f}"
        )

        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            epochs_without_improvement = 0
            torch.save(
                {
                    "encoder_state_dict": model.encoder.state_dict(),
                    "eeg_channels": model.encoder.eeg_channels,
                    "dropout": model.encoder.dropout_rate,
                    "projection_dim": args.projection_dim,
                    "validation_loss": validation_loss,
                    "seed": args.seed,
                },
                checkpoint_path,
            )
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience:
                print(f"Early stopping after {epoch} epochs.")
                break

    print(f"Best encoder checkpoint saved to {checkpoint_path}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--first-subject", type=int, default=1)
    parser.add_argument("--last-subject", type=int, default=79)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--dropout", type=float, default=0.14)
    parser.add_argument("--projection-dim", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.5)
    parser.add_argument("--mask-ratio", type=float, default=0.2)
    parser.add_argument("--noise-std", type=float, default=0.1)
    parser.add_argument("--shift-ratio", type=float, default=0.1)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--checkpoint", default="checkpoints/contrastive_encoder.pt"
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
    if args.epochs < 1 or args.batch_size < 2 or args.patience < 1:
        raise SystemExit("Epochs and patience must be positive; batch size must be at least 2.")
    if args.projection_dim < 1 or args.temperature <= 0:
        raise SystemExit("Projection dimension and temperature must be positive.")
    if args.noise_std < 0 or not 0 <= args.mask_ratio <= 1 or not 0 <= args.shift_ratio <= 1:
        raise SystemExit("Augmentation ratios must be in [0, 1] and noise non-negative.")
    train(args)


if __name__ == "__main__":
    main()
