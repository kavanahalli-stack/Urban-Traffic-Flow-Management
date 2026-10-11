"""
Automated Test Suite for Objective 2
Tests Uncertainty-Aware LSTM architecture, Monte Carlo Dropout sampling,
confidence bounds, dataset processing, and saved model checkpoints.
"""

import os
import sys
import unittest
import numpy as np
import torch

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if BASE_DIR not in sys.path:
    sys.path.append(BASE_DIR)

from backend.app.prediction.model import UncertaintyLSTM
from backend.app.prediction.dataset import TrafficDataProcessor


class TestObjective2(unittest.TestCase):
    """Unit and Integration tests for Objective 2."""

    @classmethod
    def setUpClass(cls):
        cls.snapshot_csv = os.path.join(BASE_DIR, "datasets", "dynamic_kg_snapshots.csv")
        cls.embedding_csv = os.path.join(BASE_DIR, "datasets", "kg_embeddings.csv")
        cls.model_save_path = os.path.join(BASE_DIR, "backend", "trained_models", "uncertainty_lstm.pt")
        cls.input_dim = 22  # 6 telemetry + 16 KG embeddings
        cls.seq_len = 6

    def test_01_dataset_processing_and_fusion(self):
        """Verifies that telemetry and Knowledge Graph embeddings fuse properly into sequences."""
        self.assertTrue(os.path.exists(self.snapshot_csv), "Missing dynamic_kg_snapshots.csv from Obj 1")
        self.assertTrue(os.path.exists(self.embedding_csv), "Missing kg_embeddings.csv from Obj 1")

        processor = TrafficDataProcessor(
            snapshot_csv=self.snapshot_csv,
            embedding_csv=self.embedding_csv,
            sequence_length=self.seq_len,
            split_ratio=0.8,
            num_emb_features=16,
        )
        train_loader, test_loader, info = processor.prepare_data(batch_size=32)

        self.assertGreater(info["train_size"], 0)
        self.assertGreater(info["test_size"], 0)
        self.assertEqual(info["input_dim"], self.input_dim)

        # Inspect batch tensor shapes
        for batch_x, batch_y in train_loader:
            self.assertEqual(batch_x.ndim, 3)
            self.assertEqual(batch_x.shape[1], self.seq_len)
            self.assertEqual(batch_x.shape[2], self.input_dim)
            self.assertEqual(batch_y.ndim, 2)
            break

    def test_02_model_forward_pass(self):
        """Verifies tensor shapes during standard forward pass."""
        model = UncertaintyLSTM(input_dim=self.input_dim, hidden_dim=32, num_layers=2, dropout=0.2)
        dummy_x = torch.randn(8, self.seq_len, self.input_dim)
        out = model(dummy_x)
        self.assertEqual(out.shape, (8, 1))

    def test_03_monte_carlo_dropout_uncertainty(self):
        """Verifies that Monte Carlo Dropout produces non-zero variance and valid confidence intervals."""
        model = UncertaintyLSTM(input_dim=self.input_dim, hidden_dim=32, num_layers=2, dropout=0.3)
        dummy_x = torch.randn(10, self.seq_len, self.input_dim)

        mean, std, ci_lower, ci_upper, raw_samples = model.predict_with_uncertainty(dummy_x, num_samples=25)

        self.assertEqual(mean.shape, (10,))
        self.assertEqual(std.shape, (10,))
        self.assertEqual(ci_lower.shape, (10,))
        self.assertEqual(ci_upper.shape, (10,))
        self.assertEqual(raw_samples.shape, (25, 10))

        # Check confidence interval bounds logic
        for i in range(10):
            self.assertLessEqual(ci_lower[i], mean[i])
            self.assertLessEqual(mean[i], ci_upper[i])

        # Dropout must introduce stochastic variability across samples
        self.assertTrue(np.all(std >= 0.0))
        self.assertTrue(np.any(std > 0.0), "MC Dropout failed to produce stochastic variance across passes")

    def test_04_target_rescaling(self):
        """Verifies scaling and inverse transformation of targets."""
        processor = TrafficDataProcessor(
            snapshot_csv=self.snapshot_csv,
            embedding_csv=self.embedding_csv,
            sequence_length=self.seq_len,
            split_ratio=0.8,
            num_emb_features=16,
        )
        processor.prepare_data(batch_size=32)

        original_vals = np.array([10.5, 45.0, 120.0])
        scaled = processor.target_scaler.transform(original_vals.reshape(-1, 1))
        inverted = processor.inverse_transform_target(scaled).squeeze(-1)

        np.testing.assert_allclose(original_vals, inverted, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
