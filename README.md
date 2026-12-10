# Neural Decoding of Motor Imagery for BCI Applications

A research project on classifying imagined left- and right-hand movement from
EEG. This repository turns the original Google Colab notebook export into
individual Python modules for PhysioNet data loading, self-supervised
contrastive pretraining, supervised fine-tuning, evaluation, and inference.

## What is implemented

- **Dataset:** PhysioNet EEG Motor Movement/Imagery (EEGMMIDB), using runs 4,
  8, and 12 for subjects 1–79 by default.
- **Preprocessing:** MNE loads the recordings, extracts 1.0–4.1 second epochs
  for left/right imagery, and converts the EEG values from volts to millivolts.
- **Model:** two 1D convolution layers, two Transformer blocks, temporal
  average pooling, and a binary classifier trained with binary
  cross-entropy-with-logits.
- **Contrastive pretraining:** two independently augmented views of each EEG
  epoch are encoded and compared using symmetric NT-Xent loss. The best
  validation encoder can initialize supervised fine-tuning.
- **Evaluation:** deterministic participant-level 81%/9%/10%
  train/validation/test split; the best validation-accuracy checkpoint is
  evaluated on held-out participants.
- **Inference:** accepts one or more already-preprocessed epochs saved as a
  NumPy `.npy` file.

The current data pipeline supports PhysioNet EEGMMIDB only; BCI Competition IV
Dataset 2a is not implemented.

## Contrastive-learning diagrams

The following thesis figures illustrate the contrastive-learning concepts:

<table>
  <tr>
    <td width="50%" align="center">
      <img src="assets/contrastive_augmentation.png" alt="Two independently augmented views are encoded into representations and trained to agree" height="450">
    </td>
    <td width="50%" align="center">
      <img src="assets/ssl_sl.png" alt="Thesis self-supervised training workflow" height="450">
    </td>
  </tr>
</table>

The second figure includes an EMA teacher/student workflow. The current code
does **not** implement EMA; it uses two independently augmented EEG views,
a shared encoder and projection head, and NT-Xent loss.

## Project files

| File | Purpose |
| --- | --- |
| `data.py` | Download/load PhysioNet recordings, epoch EEG, and create data splits |
| `model.py` | CNN–Transformer classifier |
| `contrastive.py` | EEG augmentation, contrastive model, and NT-Xent objective |
| `pretrain_contrastive.py` | Self-supervised encoder pretraining |
| `train.py` | Supervised fine-tuning, checkpoint selection, and test metrics |
| `predict.py` | Predict from preprocessed NumPy EEG epochs |
| `assets/contrastive_augmentation.png` | Contrastive-learning concept diagram from the thesis |
| `assets/ssl_sl.png` | Self-supervised training workflow diagram from the thesis |
| `requirements.txt` | Python dependencies |

## Setup

Python 3.10–3.13 is recommended.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
```

The first training run downloads the selected PhysioNet recordings through
MNE. Ensure you have an internet connection and enough disk space. The default
download/cache directory is `data/` within this project.

## Pretrain, fine-tune, and evaluate

First, pretrain the encoder using only the training participants. Validation
participants are used to select the best contrastive checkpoint; test
participants are excluded from pretraining.

```bash
python pretrain_contrastive.py --seed 42
```

Then fine-tune the pretrained encoder on labeled training epochs and evaluate
the best checkpoint on held-out test participants:

```bash
python train.py --pretrained-checkpoint checkpoints/contrastive_encoder.pt --seed 42
```

Both scripts default to subjects 1–79 and use the same deterministic
participant-level 81%/9%/10% split. Use identical subject range and seed
arguments in both commands. For a smaller CPU run:

```bash
python pretrain_contrastive.py --first-subject 1 --last-subject 10 --epochs 20 --cpu
python train.py --first-subject 1 --last-subject 10 --epochs 20 --cpu \
  --pretrained-checkpoint checkpoints/contrastive_encoder.pt
```

With the default 79 participants, the split uses 64/7/8 participants
(approximately 81%/9%/10%). Since participants may contribute different
numbers of epochs, the exact trial proportions can differ slightly. At least
3 subjects are required to create all three splits. Run each script with
`--help` to see its options.

## Predict

Prepare a NumPy array using the same preprocessing as the training data:
shape `(channels, time)` for one epoch or `(trials, channels, time)` for a
batch. Values should be in millivolts, matching `data.py`.

```bash
python predict.py --input epoch.npy --checkpoint checkpoints/best_model.pt
```

## Results and reproducibility

The thesis reports the following results in its results table:

| Dataset | Accuracy | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: |
| PhysioNet EEGMMIDB | 91.3% | 88.8% | 94.2% | 91.4% |
| BCI Competition IV 2a | 94.6% | 92.9% | 96.4% | 94.7% |

These are **thesis-reported figures**, not results reproduced by the scripts
in this repository. The thesis abstract gives a different PhysioNet accuracy
(92.3%); the table above follows the detailed results table. The code now
implements contrastive pretraining and supervised fine-tuning for PhysioNet,
but does not provide the BCI Competition IV evaluation pipeline. Actual
results depend on the split, augmentations, hardware, software versions, and
training configuration.

## Project background

This work was completed by Md Haider Zama and Mohammad Kashif at Jamia Millia
Islamia under the supervision of Dr. Sarfaraz Masood. The thesis PDF is not
included in this repository.
