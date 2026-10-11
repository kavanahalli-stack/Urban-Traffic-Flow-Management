"""
Evaluation and Visualization Module for Uncertainty-Aware LSTM (Objective 2)
Computes MAE, RMSE, MAPE, PICP, MPIW and exports CSV predictions and analytical graphs.
"""

import os
from typing import Dict, Any, List, Tuple
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .model import UncertaintyLSTM
from .dataset import TrafficDataProcessor


class UncertaintyEvaluator:
    """
    Evaluates travel-time predictions and Monte Carlo Dropout uncertainty estimates.
    Exports detailed CSV benchmarks and high-resolution diagnostic plots.
    """

    def __init__(
        self,
        model: UncertaintyLSTM,
        processor: TrafficDataProcessor,
        results_dir: str = "results",
        num_mc_samples: int = 50,
    ):
        self.model = model
        self.processor = processor
        self.results_dir = results_dir
        self.num_mc_samples = num_mc_samples

        self.pred_dir = os.path.join(results_dir, "predictions")
        self.graphs_dir = os.path.join(results_dir, "graphs")
        os.makedirs(self.pred_dir, exist_ok=True)
        os.makedirs(self.graphs_dir, exist_ok=True)

    def evaluate(self, test_loader) -> Tuple[Dict[str, float], pd.DataFrame]:
        """
        Executes Monte Carlo Dropout evaluation across the test set.
        Returns evaluation metrics dictionary and detailed predictions DataFrame.
        """
        device = next(self.model.parameters()).device
        all_means, all_stds, all_ci_low, all_ci_high = [], [], [], []
        all_actuals = []
        metadata_list = test_loader.dataset.metadata

        print(f"[Evaluator] Running Monte Carlo Dropout ({self.num_mc_samples} passes) on {len(test_loader.dataset)} test samples...")

        # Batch-wise MC inference
        start_idx = 0
        for batch_x, batch_y in test_loader:
            batch_x = batch_x.to(device)
            # Scaled predictions
            mean_sc, std_sc, ci_l_sc, ci_u_sc, raw_sc = self.model.predict_with_uncertainty(
                batch_x, num_samples=self.num_mc_samples
            )

            # Invert scaling back to original seconds
            mean_sec = self.processor.inverse_transform_target(mean_sc)
            ci_l_sec = self.processor.inverse_transform_target(ci_l_sc)
            ci_u_sec = self.processor.inverse_transform_target(ci_u_sc)
            # Scale of standard deviation: std * target_scale
            target_scale = float(self.processor.target_scaler.scale_[0])
            std_sec = std_sc * target_scale

            actual_sc = batch_y.squeeze(-1).numpy()
            actual_sec = self.processor.inverse_transform_target(actual_sc)

            all_means.extend(mean_sec)
            all_stds.extend(std_sec)
            all_ci_low.extend(ci_l_sec)
            all_ci_high.extend(ci_u_sec)
            all_actuals.extend(actual_sec)

        # Assemble DataFrame
        df_results = pd.DataFrame({
            "timestamp": [m["timestamp"] for m in metadata_list],
            "edge_id": [m["edge_id"] for m in metadata_list],
            "actual_travel_time": np.round(all_actuals, 2),
            "pred_mean": np.round(all_means, 2),
            "pred_std": np.round(all_stds, 2),
            "ci_lower": np.round(all_ci_low, 2),
            "ci_upper": np.round(all_ci_high, 2),
        })

        # Calculate metrics
        df_results["abs_error"] = np.abs(df_results["actual_travel_time"] - df_results["pred_mean"])
        df_results["sq_error"] = (df_results["actual_travel_time"] - df_results["pred_mean"]) ** 2
        df_results["in_ci"] = (df_results["actual_travel_time"] >= df_results["ci_lower"]) & (
            df_results["actual_travel_time"] <= df_results["ci_upper"]
        )

        mae = float(df_results["abs_error"].mean())
        rmse = float(np.sqrt(df_results["sq_error"].mean()))
        mape = float((df_results["abs_error"] / np.maximum(df_results["actual_travel_time"], 1.0)).mean() * 100.0)
        picp = float(df_results["in_ci"].mean() * 100.0)  # Prediction Interval Coverage Probability (%)
        mpiw = float((df_results["ci_upper"] - df_results["ci_lower"]).mean())  # Mean Interval Width (s)

        metrics = {
            "MAE": round(mae, 3),
            "RMSE": round(rmse, 3),
            "MAPE_percent": round(mape, 2),
            "PICP_percent": round(picp, 2),
            "MPIW_seconds": round(mpiw, 2),
        }

        print("\n=======================================================")
        print(" UNCERTAINTY-AWARE LSTM EVALUATION BENCHMARKS")
        print(f" MAE:  {mae:.3f} seconds")
        print(f" RMSE: {rmse:.3f} seconds")
        print(f" MAPE: {mape:.2f} %")
        print(f" PICP (95% CI Coverage): {picp:.2f} %")
        print(f" MPIW (Mean CI Width):  {mpiw:.2f} seconds")
        print("=======================================================\n")

        # Save to CSV
        p_csv = os.path.join(self.pred_dir, "travel_time_predictions.csv")
        df_results.to_csv(p_csv, index=False)
        print(f" -> Saved {len(df_results)} prediction rows to {p_csv}")

        p_metrics = os.path.join(self.pred_dir, "evaluation_metrics.csv")
        pd.DataFrame([metrics]).to_csv(p_metrics, index=False)
        print(f" -> Saved metrics summary to {p_metrics}")

        # Generate plots
        self._generate_evaluation_plots(df_results, metrics)

        return metrics, df_results

    def _generate_evaluation_plots(self, df: pd.DataFrame, metrics: Dict[str, float]):
        """Generates analytical visualization plots for Objective 2."""
        # -------------------------------------------------------------
        # Plot 1: Travel Time Predictions with Shaded Confidence Bands
        # -------------------------------------------------------------
        # Select 2 distinct edges (one congested corridor, one free-flow corridor)
        edges_by_var = df.groupby("edge_id")["actual_travel_time"].var().sort_values(ascending=False)
        congested_edge = edges_by_var.index[0]
        free_edge = edges_by_var.index[-1]

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 9), sharex=False)
        fig.patch.set_facecolor("#0F172A")

        for ax, eid, title in zip(
            [ax1, ax2],
            [congested_edge, free_edge],
            [f"Arterial Bottleneck Corridor ({congested_edge}) - High Volatility", f"Free-Flow Corridor ({free_edge}) - Low Volatility"]
        ):
            ax.set_facecolor("#1E293B")
            ax.grid(True, color="#334155", linestyle="--", alpha=0.5)
            ax.tick_params(colors="#94A3B8")

            sub = df[df["edge_id"] == eid].sort_values("timestamp")
            if not sub.empty:
                t = sub["timestamp"]
                actual = sub["actual_travel_time"]
                pred = sub["pred_mean"]
                ci_l = sub["ci_lower"]
                ci_u = sub["ci_upper"]

                # Shaded 95% Confidence Interval band
                ax.fill_between(t, ci_l, ci_u, color="#38BDF8", alpha=0.25, label="95% Confidence Interval (MC Dropout)")
                # Predicted Mean
                ax.plot(t, pred, color="#38BDF8", linewidth=2.2, label="Predicted Travel Time (μ)")
                # Actual Ground Truth
                ax.plot(t, actual, color="#F43F5E", linewidth=1.8, linestyle="--", marker="o", markersize=4, label="Actual Observed (SUMO)")

                ax.set_title(title, color="#F8FAFC", fontsize=12, fontweight="bold")
                ax.set_ylabel("Travel Time (s)", color="#F8FAFC", fontsize=11)
                ax.legend(facecolor="#1E293B", edgecolor="#475569", labelcolor="#F8FAFC", loc="upper left")

        ax2.set_xlabel("Simulation Time (Seconds)", color="#F8FAFC", fontsize=11)
        fig.suptitle(
            f"Objective 2: Uncertainty-Aware Travel-Time Prediction (MAE: {metrics['MAE']}s, PICP: {metrics['PICP_percent']}%)",
            color="#F8FAFC",
            fontsize=14,
            fontweight="bold",
            y=0.98,
        )
        plt.tight_layout()

        plot1_path = os.path.join(self.graphs_dir, "uncertainty_prediction_curves.png")
        plt.savefig(plot1_path, dpi=200, bbox_inches="tight", facecolor=fig.get_facecolor())
        plt.close()
        print(f" -> Saved uncertainty prediction curves to {plot1_path}")

        # -------------------------------------------------------------
        # Plot 2: Absolute Error vs Predicted Uncertainty (Calibration)
        # -------------------------------------------------------------
        fig, ax = plt.subplots(figsize=(10, 6))
        fig.patch.set_facecolor("#0F172A")
        ax.set_facecolor("#1E293B")
        ax.grid(True, color="#334155", linestyle="--", alpha=0.5)
        ax.tick_params(colors="#94A3B8")

        scatter = ax.scatter(
            df["pred_std"],
            df["abs_error"],
            c=df["actual_travel_time"],
            cmap="viridis",
            alpha=0.75,
            edgecolors="none",
            s=40,
        )
        cbar = plt.colorbar(scatter, ax=ax)
        cbar.set_label("Actual Travel Time (s)", color="#F8FAFC", fontsize=10)
        cbar.ax.yaxis.set_tick_params(color="#94A3B8")
        plt.setp(plt.getp(cbar.ax.axes, "yticklabels"), color="#94A3B8")

        # Trend line
        z = np.polyfit(df["pred_std"], df["abs_error"], 1)
        p = np.poly1d(z)
        x_vals = np.linspace(df["pred_std"].min(), df["pred_std"].max(), 50)
        ax.plot(x_vals, p(x_vals), color="#EF4444", linestyle="--", linewidth=2, label=f"Uncertainty-Error Fit (slope={z[0]:.2f})")

        ax.set_title(
            "Objective 2: Uncertainty Calibration Analysis\n(Predictive Std Dev σ vs Actual Prediction Error |y - μ|)",
            color="#F8FAFC",
            fontsize=12,
            fontweight="bold",
            pad=12,
        )
        ax.set_xlabel("Predictive Uncertainty (Standard Deviation σ in seconds)", color="#F8FAFC", fontsize=11)
        ax.set_ylabel("Absolute Prediction Error |y - μ| (seconds)", color="#F8FAFC", fontsize=11)
        ax.legend(facecolor="#1E293B", edgecolor="#475569", labelcolor="#F8FAFC")

        plt.tight_layout()
        plot2_path = os.path.join(self.graphs_dir, "prediction_error_and_uncertainty.png")
        plt.savefig(plot2_path, dpi=200, bbox_inches="tight", facecolor=fig.get_facecolor())
        plt.close()
        print(f" -> Saved uncertainty calibration plot to {plot2_path}")
