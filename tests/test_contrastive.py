import unittest

import torch

from contrastive import ContrastiveEEGModel, augment_eeg, nt_xent_loss
from model import EEGClassifier


class ContrastiveLearningTests(unittest.TestCase):
    def test_nt_xent_is_symmetric_and_backpropagates(self):
        torch.manual_seed(7)
        first_view = torch.randn(4, 8, requires_grad=True)
        second_view = torch.randn(4, 8, requires_grad=True)

        loss = nt_xent_loss(first_view, second_view)
        reverse_loss = nt_xent_loss(second_view, first_view)
        loss.backward()

        self.assertTrue(torch.isfinite(loss))
        self.assertAlmostEqual(loss.item(), reverse_loss.item(), places=6)
        self.assertIsNotNone(first_view.grad)
        self.assertIsNotNone(second_view.grad)

    def test_augmentations_preserve_batch_shape(self):
        torch.manual_seed(11)
        eeg = torch.randn(3, 4, 32)

        augmented = augment_eeg(eeg)

        self.assertEqual(augmented.shape, eeg.shape)
        self.assertFalse(torch.equal(augmented, eeg))

    def test_nt_xent_rejects_singleton_batch(self):
        with self.assertRaisesRegex(ValueError, "at least two"):
            nt_xent_loss(torch.randn(1, 8), torch.randn(1, 8))

    def test_nt_xent_uses_matching_views_as_positives(self):
        embeddings = torch.eye(2)

        loss = nt_xent_loss(embeddings, embeddings, temperature=0.5)

        expected = torch.log1p(2 * torch.exp(torch.tensor(-2.0)))
        self.assertAlmostEqual(loss.item(), expected.item(), places=6)

    def test_pretrained_encoder_fits_downstream_classifier(self):
        torch.manual_seed(13)
        eeg = torch.randn(2, 4, 32)
        contrastive_model = ContrastiveEEGModel(
            eeg_channels=4,
            projection_dim=6,
            dropout=0,
            mask_ratio=0,
            noise_std=0,
            shift_ratio=0,
        )
        classifier = EEGClassifier(eeg_channels=4, dropout=0)
        classifier.encoder.load_state_dict(contrastive_model.encoder.state_dict())
        classifier.eval()

        self.assertEqual(classifier(eeg).shape, (2, 1))


if __name__ == "__main__":
    unittest.main()
