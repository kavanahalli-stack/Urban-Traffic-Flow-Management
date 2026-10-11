"""
Traffic Sequence Dataset Preparation Module
Merges SUMO microscopic metrics with Dynamic Knowledge Graph Embeddings
to construct spatio-temporal training and evaluation sequences.
"""

import os
from typing import Tuple, List, Dict, Any, Optional
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler


class TrafficTravelTimeDataset(Dataset):
    """PyTorch Dataset wrapping multi-step traffic sequences and target travel times."""

    def __init__(self, x_data: np.ndarray, y_data: np.ndarray, metadata: List[Dict[str, Any]]):
        self.x = torch.tensor(x_data, dtype=torch.float32)
        self.y = torch.tensor(y_data, dtype=torch.float32).unsqueeze(-1)
        self.metadata = metadata

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.x[idx], self.y[idx]


class TrafficDataProcessor:
    """
    Loads, cleans, fuses, and normalizes traffic telemetry and Knowledge Graph embeddings
    into temporal sequence matrices for the Uncertainty-Aware LSTM.
    """

    def __init__(
        self,
        snapshot_csv: str,
        embedding_csv: str,
        sequence_length: int = 6,
        split_ratio: float = 0.8,
        num_emb_features: int = 16,
    ):
        self.snapshot_csv = snapshot_csv
        self.embedding_csv = embedding_csv
        self.sequence_length = sequence_length
        self.split_ratio = split_ratio
        self.num_emb_features = num_emb_features

        self.feature_scaler = StandardScaler()
        self.target_scaler = StandardScaler()

        self.feature_columns: List[str] = []
        self.is_fitted = False

    def prepare_data(
        self, batch_size: int = 64
    ) -> Tuple[DataLoader, DataLoader, Dict[str, Any]]:
        """
        Processes datasets, creates chronological train/test splits,
        and returns DataLoaders along with metadata.
        """
        df_snap = pd.read_csv(self.snapshot_csv)
        df_emb = pd.read_csv(self.embedding_csv)

        # Merge telemetry snapshots with KG embeddings
        # Identify embedding columns
        emb_cols = [f"emb_{i}" for i in range(self.num_emb_features)]
        merge_cols = ["timestamp", "edge_id"] + emb_cols
        
        df_merged = pd.merge(df_snap, df_emb[merge_cols], on=["timestamp", "edge_id"], how="inner")
        df_merged = df_merged.sort_values(by=["edge_id", "timestamp"]).reset_index(drop=True)

        telemetry_features = [
            "speed",
            "speed_ratio",
            "density",
            "occupancy",
            "waiting_time",
            "queue_length",
        ]
        self.feature_columns = telemetry_features + emb_cols
        print(f"[DataProcessor] Fused {len(self.feature_columns)} features: 6 telemetry + {self.num_emb_features} KG embeddings.")

        train_x_list, train_y_list, train_meta = [], [], []
        test_x_list, test_y_list, test_meta = [], [], []

        # Build chronological sequences per road edge
        for eid, group in df_merged.groupby("edge_id"):
            group = group.sort_values("timestamp").reset_index(drop=True)
            n_samples = len(group)
            if n_samples <= self.sequence_length:
                continue

            split_idx = int(n_samples * self.split_ratio)
            features = group[self.feature_columns].values
            targets = group["travel_time"].values
            timestamps = group["timestamp"].values

            # Generate rolling sequences
            for i in range(n_samples - self.sequence_length):
                seq_x = features[i : i + self.sequence_length]
                seq_y = targets[i + self.sequence_length]  # Predict next-step travel time
                t_stamp = timestamps[i + self.sequence_length]

                meta = {
                    "edge_id": eid,
                    "timestamp": t_stamp,
                    "target_actual": float(seq_y),
                }

                # Chronological allocation
                if i + self.sequence_length < split_idx:
                    train_x_list.append(seq_x)
                    train_y_list.append(seq_y)
                    train_meta.append(meta)
                else:
                    test_x_list.append(seq_x)
                    test_y_list.append(seq_y)
                    test_meta.append(meta)

        train_x = np.array(train_x_list)
        train_y = np.array(train_y_list)
        test_x = np.array(test_x_list)
        test_y = np.array(test_y_list)

        print(f"[DataProcessor] Sequences generated: {len(train_x)} Train, {len(test_x)} Test.")

        # Fit Scalers on Training Data Only
        n_train, seq_len, n_feat = train_x.shape
        train_x_flat = train_x.reshape(-1, n_feat)
        self.feature_scaler.fit(train_x_flat)
        train_x_scaled = self.feature_scaler.transform(train_x_flat).reshape(n_train, seq_len, n_feat)

        n_test, _, _ = test_x.shape
        test_x_flat = test_x.reshape(-1, n_feat)
        test_x_scaled = self.feature_scaler.transform(test_x_flat).reshape(n_test, seq_len, n_feat)

        self.target_scaler.fit(train_y.reshape(-1, 1))
        train_y_scaled = self.target_scaler.transform(train_y.reshape(-1, 1)).squeeze(-1)
        test_y_scaled = self.target_scaler.transform(test_y.reshape(-1, 1)).squeeze(-1)

        self.is_fitted = True

        # Build PyTorch Datasets
        train_ds = TrafficTravelTimeDataset(train_x_scaled, train_y_scaled, train_meta)
        test_ds = TrafficTravelTimeDataset(test_x_scaled, test_y_scaled, test_meta)

        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
        test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

        info = {
            "input_dim": n_feat,
            "sequence_length": self.sequence_length,
            "train_size": len(train_ds),
            "test_size": len(test_ds),
            "test_metadata": test_meta,
            "feature_columns": self.feature_columns,
        }

        return train_loader, test_loader, info

    def inverse_transform_target(self, y_scaled: np.ndarray) -> np.ndarray:
        """Transforms normalized model predictions back to raw travel times in seconds."""
        orig_shape = y_scaled.shape
        y_flat = y_scaled.reshape(-1, 1)
        inv = self.target_scaler.inverse_transform(y_flat)
        return inv.reshape(orig_shape)
