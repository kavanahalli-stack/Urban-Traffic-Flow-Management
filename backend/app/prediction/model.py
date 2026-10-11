"""
Uncertainty-Aware LSTM Model for Travel-Time Prediction (Objective 2)
Implements an LSTM architecture with Monte Carlo Dropout for epistemic uncertainty quantification.
"""

from typing import Tuple
import numpy as np
import torch
import torch.nn as nn


class UncertaintyLSTM(nn.Module):
    """
    Uncertainty-Aware LSTM Model.
    Utilizes Monte Carlo Dropout at inference time to perform variational inference,
    yielding both the predicted expected travel time and the predictive uncertainty (variance/std).
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 64,
        num_layers: int = 2,
        dropout: float = 0.25,
    ):
        super(UncertaintyLSTM, self).__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.dropout_rate = dropout

        # Multi-layer LSTM
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        # Regressor head with active dropout for Monte Carlo sampling
        self.dropout = nn.Dropout(p=dropout)
        self.fc1 = nn.Linear(hidden_dim, 32)
        self.relu = nn.ReLU()
        self.fc_out = nn.Linear(32, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through LSTM and feedforward regression head.
        x: [batch_size, sequence_length, input_dim]
        returns: [batch_size, 1]
        """
        # lstm_out: [batch_size, sequence_length, hidden_dim]
        lstm_out, _ = self.lstm(x)

        # Gather last sequence step representation
        last_step = lstm_out[:, -1, :]

        # Stochastic dropout pass
        dropped = self.dropout(last_step)
        h = self.relu(self.fc1(dropped))
        h = self.dropout(h)
        out = self.fc_out(h)
        return out

    def predict_with_uncertainty(
        self, x: torch.Tensor, num_samples: int = 50
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Performs Monte Carlo Dropout sampling at test time:
        - Keeps Dropout active while keeping batchnorm/layernorm static.
        - Executes N stochastic forward passes.
        - Computes:
            1. Predictive Mean (expected travel time)
            2. Predictive Standard Deviation (uncertainty metric)
            3. 95% Confidence Interval Lower Bound (mean - 1.96 * std)
            4. 95% Confidence Interval Upper Bound (mean + 1.96 * std)
            5. Raw sample array for distribution plotting
        """
        self.eval()

        # Specifically enable Dropout modules during evaluation for MC Dropout
        def enable_mc_dropout(m):
            if isinstance(m, nn.Dropout):
                m.train()

        self.apply(enable_mc_dropout)

        predictions = []
        with torch.no_grad():
            for _ in range(num_samples):
                out = self.forward(x)
                predictions.append(out.cpu().numpy())

        # predictions shape: [num_samples, batch_size, 1]
        raw_samples = np.stack(predictions, axis=0).squeeze(-1)  # [num_samples, batch_size]
        mean = np.mean(raw_samples, axis=0)                      # [batch_size]
        std = np.std(raw_samples, axis=0)                        # [batch_size]
        ci_lower = mean - 1.96 * std
        ci_upper = mean + 1.96 * std

        return mean, std, ci_lower, ci_upper, raw_samples
