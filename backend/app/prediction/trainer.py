"""
Model Trainer for Uncertainty-Aware LSTM (Objective 2)
Handles training loops, loss optimization, validation, and checkpoint serialization.
"""

import os
from typing import Dict, Any, Tuple
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .model import UncertaintyLSTM
from .dataset import TrafficDataProcessor


def train_uncertainty_lstm(
    train_loader: DataLoader,
    test_loader: DataLoader,
    processor: TrafficDataProcessor,
    input_dim: int,
    epochs: int = 30,
    lr: float = 0.002,
    hidden_dim: int = 64,
    num_layers: int = 2,
    dropout: float = 0.25,
    save_path: str = "backend/trained_models/uncertainty_lstm.pt",
) -> Tuple[UncertaintyLSTM, Dict[str, list]]:
    """
    Trains the Uncertainty-Aware LSTM using Smooth L1 Loss and Adam optimizer.
    Saves the trained model weights and preprocessing scaler parameters.
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Trainer] Training UncertaintyLSTM on device: {device}")

    model = UncertaintyLSTM(
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        dropout=dropout,
    ).to(device)

    criterion = nn.SmoothL1Loss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=4)

    history = {"train_loss": [], "val_loss": []}
    best_val_loss = float("inf")

    for epoch in range(1, epochs + 1):
        # 1. Training Phase
        model.train()
        running_train_loss = 0.0
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)

            optimizer.zero_grad()
            pred = model(batch_x)
            loss = criterion(pred, batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            running_train_loss += loss.item() * len(batch_x)

        epoch_train_loss = running_train_loss / len(train_loader.dataset)

        # 2. Validation Phase
        model.eval()
        running_val_loss = 0.0
        with torch.no_grad():
            for batch_x, batch_y in test_loader:
                batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                pred = model(batch_x)
                loss = criterion(pred, batch_y)
                running_val_loss += loss.item() * len(batch_x)

        epoch_val_loss = running_val_loss / len(test_loader.dataset)
        scheduler.step(epoch_val_loss)

        history["train_loss"].append(epoch_train_loss)
        history["val_loss"].append(epoch_val_loss)

        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            # Save checkpoint
            checkpoint = {
                "model_state": model.state_dict(),
                "input_dim": input_dim,
                "hidden_dim": hidden_dim,
                "num_layers": num_layers,
                "dropout": dropout,
                "feature_mean": processor.feature_scaler.mean_.tolist(),
                "feature_scale": processor.feature_scaler.scale_.tolist(),
                "target_mean": processor.target_scaler.mean_.tolist(),
                "target_scale": processor.target_scaler.scale_.tolist(),
                "feature_columns": processor.feature_columns,
                "epoch": epoch,
                "val_loss": epoch_val_loss,
            }
            torch.save(checkpoint, save_path)

        if epoch % 5 == 0 or epoch == 1:
            print(
                f"[Epoch {epoch:02d}/{epochs:02d}] "
                f"Train Loss: {epoch_train_loss:.4f} | "
                f"Val Loss: {epoch_val_loss:.4f} | "
                f"LR: {optimizer.param_groups[0]['lr']:.6f}"
            )

    print(f"[Trainer] Training completed. Best validation loss: {best_val_loss:.4f}. Model saved to {save_path}")
    return model, history
