"""
Objective 2 Pipeline Orchestrator
Executes data preprocessing, sequence generation, Uncertainty-Aware LSTM training,
Monte Carlo Dropout evaluation, and artifact generation.
"""

import os
import sys

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
if BASE_DIR not in sys.path:
    sys.path.append(BASE_DIR)

from backend.app.prediction.dataset import TrafficDataProcessor
from backend.app.prediction.trainer import train_uncertainty_lstm
from backend.app.prediction.evaluator import UncertaintyEvaluator


def run_objective2_pipeline():
    snapshot_csv = os.path.join(BASE_DIR, "datasets", "dynamic_kg_snapshots.csv")
    embedding_csv = os.path.join(BASE_DIR, "datasets", "kg_embeddings.csv")
    model_save_path = os.path.join(BASE_DIR, "backend", "trained_models", "uncertainty_lstm.pt")
    results_dir = os.path.join(BASE_DIR, "results")

    if not os.path.exists(snapshot_csv) or not os.path.exists(embedding_csv):
        raise FileNotFoundError("Objective 1 datasets not found. Please run Objective 1 pipeline first.")

    print("\n=======================================================")
    print(" STARTING OBJECTIVE 2: UNCERTAINTY-AWARE LSTM PIPELINE")
    print("=======================================================\n")

    # 1. Prepare Datasets & Sequences
    processor = TrafficDataProcessor(
        snapshot_csv=snapshot_csv,
        embedding_csv=embedding_csv,
        sequence_length=6,
        split_ratio=0.8,
        num_emb_features=16,
    )
    train_loader, test_loader, info = processor.prepare_data(batch_size=64)

    # 2. Train Model
    model, history = train_uncertainty_lstm(
        train_loader=train_loader,
        test_loader=test_loader,
        processor=processor,
        input_dim=info["input_dim"],
        epochs=30,
        lr=0.002,
        hidden_dim=64,
        num_layers=2,
        dropout=0.25,
        save_path=model_save_path,
    )

    # 3. Evaluate with Monte Carlo Dropout
    evaluator = UncertaintyEvaluator(
        model=model,
        processor=processor,
        results_dir=results_dir,
        num_mc_samples=50,
    )
    metrics, df_results = evaluator.evaluate(test_loader)

    print("\n>>> OBJECTIVE 2 PIPELINE COMPLETED SUCCESSFULLY! <<<\n")
    return metrics


if __name__ == "__main__":
    run_objective2_pipeline()
