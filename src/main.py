"""
main.py — Pipeline Orchestrator
=================================
Single entry-point that runs the full MNIST digit recognition pipeline
end-to-end with a single command: ``python src/main.py``.

Pipeline stages (executed in order):
  1.  Dataset Analysis        — load and display dataset statistics & plots
  2.  Preprocessing           — normalise, reshape, and one-hot encode MNIST
  3.  Build MLP Model         — construct and compile the MLP architecture
  4.  Build CNN Model         — construct and compile the CNN architecture
  5.  Train MLP               — fit MLP, save .h5, plot training history
  6.  Train CNN               — fit CNN, save .h5, plot training history
  7.  Evaluate MLP            — accuracy, confusion matrix, classification report
  8.  Evaluate CNN            — accuracy, confusion matrix, classification report
  9.  Prediction Visualizations — prediction demo grids for both models
  10. Comparison Table        — formatted side-by-side metric table
  11. Result Analysis Summary — winner identification, convergence notes,
                                accuracy-threshold warnings

Progress logging format:
  ``[INFO] Starting {stage name}...``
  ``[INFO] {stage name} complete.``

Error handling:
  - Each stage is wrapped in try/except; failures print
    ``[ERROR] Stage '{name}' failed: {e}`` and re-raise.
  - The top-level ``__main__`` block catches any unhandled exception,
    prints an error message, and calls ``sys.exit(1)``.

Public API:
  - run_pipeline() -> None
"""

import sys
import os

# ---------------------------------------------------------------------------
# Add the src/ directory to the path so modules can be imported directly
# when running as ``python src/main.py`` from the project root.
# ---------------------------------------------------------------------------
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import tensorflow as tf

from preprocess import load_and_preprocess, analyse_dataset
from mlp_model import build_mlp_model
from cnn_model import build_cnn_model
from train import train_model
from evaluate import evaluate_model
from visualization import show_predictions, compare_models


# ---------------------------------------------------------------------------
# Helper: stage runner — emits INFO logs and wraps in try/except
# ---------------------------------------------------------------------------

def _run_stage(name: str, fn):
    """Execute *fn* as a named pipeline stage with progress logging.

    Prints ``[INFO] Starting {name}...`` before and ``[INFO] {name} complete.``
    after successful execution.  On exception, prints
    ``[ERROR] Stage '{name}' failed: {e}`` and re-raises (Requirement 11.3).

    Args:
        name: Human-readable stage name used in log messages.
        fn:   Zero-argument callable that executes the stage.

    Returns:
        Whatever *fn* returns.
    """
    print(f"[INFO] Starting {name}...")
    try:
        result = fn()
    except Exception as e:
        print(f"[ERROR] Stage '{name}' failed: {e}")
        raise
    print(f"[INFO] {name} complete.")
    return result


# ---------------------------------------------------------------------------
# Task 10.4 — Comparison Table Generation (Requirement 9.1, 9.2, 9.3)
# ---------------------------------------------------------------------------

def print_comparison_table(metrics_mlp: dict, metrics_cnn: dict) -> None:
    """Print a formatted comparison table of MLP vs. CNN performance metrics.

    Columns: Model Name, Test Accuracy (%), Macro Precision, Macro Recall,
             Macro F1, Total Parameters.

    Uses ``tabulate`` if available; falls back to manual f-string alignment.

    Args:
        metrics_mlp: Metrics dict returned by evaluate_model() for MLP.
        metrics_cnn: Metrics dict returned by evaluate_model() for CNN.
    """
    headers = [
        "Model",
        "Test Accuracy (%)",
        "Macro Precision",
        "Macro Recall",
        "Macro F1",
        "Total Params",
    ]

    rows = [
        [
            "MLP",
            f"{metrics_mlp['accuracy'] * 100:.2f}",
            f"{metrics_mlp['macro_precision']:.4f}",
            f"{metrics_mlp['macro_recall']:.4f}",
            f"{metrics_mlp['macro_f1']:.4f}",
            f"{metrics_mlp['params']:,}",
        ],
        [
            "CNN",
            f"{metrics_cnn['accuracy'] * 100:.2f}",
            f"{metrics_cnn['macro_precision']:.4f}",
            f"{metrics_cnn['macro_recall']:.4f}",
            f"{metrics_cnn['macro_f1']:.4f}",
            f"{metrics_cnn['params']:,}",
        ],
    ]

    print("\n" + "=" * 70)
    print("  MLP vs. CNN — Performance Comparison")
    print("=" * 70)

    try:
        from tabulate import tabulate  # optional dependency
        print(tabulate(rows, headers=headers, tablefmt="grid"))
    except ImportError:
        # Fallback: manual f-string alignment
        col_widths = [max(len(h), max(len(r[i]) for r in rows))
                      for i, h in enumerate(headers)]
        separator = "+-" + "-+-".join("-" * w for w in col_widths) + "-+"
        header_row = "| " + " | ".join(h.ljust(col_widths[i]) for i, h in enumerate(headers)) + " |"
        print(separator)
        print(header_row)
        print(separator)
        for row in rows:
            print("| " + " | ".join(row[i].ljust(col_widths[i]) for i in range(len(headers))) + " |")
        print(separator)

    print()


# ---------------------------------------------------------------------------
# Task 10.6 — Result Analysis Summary (Requirement 10.1, 10.2, 10.3)
# ---------------------------------------------------------------------------

def print_result_summary(
    metrics_mlp: dict,
    metrics_cnn: dict,
    history_mlp,
    history_cnn,
) -> None:
    """Print a textual result analysis summary.

    1. Identifies which model achieved higher accuracy and states the margin
       (Requirement 10.1).
    2. Compares final-epoch training accuracy as a convergence observation
       (Requirement 10.2).
    3. Prints a warning for any model with accuracy < 95 % with remediation
       suggestions (Requirement 10.3).

    Args:
        metrics_mlp:  Metrics dict from evaluate_model() for MLP.
        metrics_cnn:  Metrics dict from evaluate_model() for CNN.
        history_mlp:  Keras History object from train_model() for MLP.
        history_cnn:  Keras History object from train_model() for CNN.
    """
    print("\n" + "=" * 70)
    print("  Result Analysis Summary")
    print("=" * 70)

    acc_mlp = metrics_mlp["accuracy"]
    acc_cnn = metrics_cnn["accuracy"]
    margin = abs(acc_mlp - acc_cnn) * 100

    # --- 1. Winner identification (Requirement 10.1) ---
    if acc_cnn > acc_mlp:
        winner, loser = "CNN", "MLP"
        winner_acc, loser_acc = acc_cnn, acc_mlp
    elif acc_mlp > acc_cnn:
        winner, loser = "MLP", "CNN"
        winner_acc, loser_acc = acc_mlp, acc_cnn
    else:
        winner = None

    if winner:
        print(
            f"\n🏆 Winner: {winner} with {winner_acc * 100:.2f}% accuracy "
            f"(vs {loser} {loser_acc * 100:.2f}%)"
        )
        print(f"   Accuracy margin: {margin:.2f} percentage points")
    else:
        print(f"\n🤝 Tie: Both models achieved {acc_mlp * 100:.2f}% accuracy.")

    # --- 2. Convergence observation (Requirement 10.2) ---
    final_train_acc_mlp = history_mlp.history["accuracy"][-1]
    final_train_acc_cnn = history_cnn.history["accuracy"][-1]
    n_epochs = len(history_mlp.history["accuracy"])

    print(f"\n📈 Convergence (final epoch {n_epochs} training accuracy):")
    print(f"   MLP: {final_train_acc_mlp * 100:.2f}%")
    print(f"   CNN: {final_train_acc_cnn * 100:.2f}%")

    if final_train_acc_cnn > final_train_acc_mlp:
        print("   → CNN converged to a higher training accuracy.")
    elif final_train_acc_mlp > final_train_acc_cnn:
        print("   → MLP converged to a higher training accuracy.")
    else:
        print("   → Both models converged to the same training accuracy.")

    # --- 3. Accuracy threshold warnings (Requirement 10.3) ---
    threshold = 0.95
    remediation = (
        "Suggestions: increase epochs, tune learning rate, add data "
        "augmentation, or adjust regularisation (e.g. Dropout rate)."
    )

    print()
    for model_name, acc in [("MLP", acc_mlp), ("CNN", acc_cnn)]:
        if acc < threshold:
            print(
                f"⚠️  WARNING: {model_name} test accuracy ({acc * 100:.2f}%) "
                f"is below the 95% threshold."
            )
            print(f"   {remediation}")

    print("=" * 70 + "\n")


# ---------------------------------------------------------------------------
# Task 10.1 — Orchestrated Full Pipeline (Requirement 11.1, 11.2, 11.3)
# ---------------------------------------------------------------------------

def run_pipeline() -> None:
    """Run the full MNIST digit recognition pipeline end-to-end.

    Sequentially executes 10 stages, emitting [INFO] progress messages before
    and after each stage, and catching exceptions with [ERROR] messages before
    re-raising them to the top-level handler.

    Stages:
        1.  Dataset Analysis
        2.  Preprocessing
        3.  Build MLP Model
        4.  Build CNN Model
        5.  Train MLP
        6.  Train CNN
        7.  Evaluate MLP
        8.  Evaluate CNN
        9.  Prediction Visualizations
        10. Comparison and Summary
    """

    # ── Stage 1: Dataset Analysis ──────────────────────────────────────────
    def _stage_dataset_analysis():
        (x_train_raw, y_train_raw), (x_test_raw, y_test_raw) = (
            tf.keras.datasets.mnist.load_data()
        )
        analyse_dataset(x_train_raw, y_train_raw, x_test_raw, y_test_raw)
        return x_train_raw, y_train_raw, x_test_raw, y_test_raw

    x_train_raw, y_train_raw, x_test_raw, y_test_raw = _run_stage(
        "Dataset Analysis", _stage_dataset_analysis
    )

    # ── Stage 2: Preprocessing ─────────────────────────────────────────────
    def _stage_preprocessing():
        return load_and_preprocess()

    (
        x_train_mlp,
        x_test_mlp,
        x_train_cnn,
        x_test_cnn,
        y_train_ohe,
        y_test_ohe,
        y_train_raw,
        y_test_raw,
    ) = _run_stage("Preprocessing", _stage_preprocessing)

    # ── Stage 3: Build MLP Model ────────────────────────────────────────────
    mlp_model = _run_stage("Build MLP Model", build_mlp_model)

    # ── Stage 4: Build CNN Model ────────────────────────────────────────────
    cnn_model = _run_stage("Build CNN Model", build_cnn_model)

    # ── Stage 5: Train MLP ──────────────────────────────────────────────────
    def _stage_train_mlp():
        return train_model(
            mlp_model, x_train_mlp, y_train_ohe, model_name="mlp_model"
        )

    history_mlp = _run_stage("Train MLP", _stage_train_mlp)

    # ── Stage 6: Train CNN ──────────────────────────────────────────────────
    def _stage_train_cnn():
        return train_model(
            cnn_model, x_train_cnn, y_train_ohe, model_name="cnn_model"
        )

    history_cnn = _run_stage("Train CNN", _stage_train_cnn)

    # ── Stage 7: Evaluate MLP ───────────────────────────────────────────────
    def _stage_evaluate_mlp():
        return evaluate_model(
            mlp_model, x_test_mlp, y_test_ohe, y_test_raw, model_name="mlp_model"
        )

    metrics_mlp = _run_stage("Evaluate MLP", _stage_evaluate_mlp)

    # ── Stage 8: Evaluate CNN ───────────────────────────────────────────────
    def _stage_evaluate_cnn():
        return evaluate_model(
            cnn_model, x_test_cnn, y_test_ohe, y_test_raw, model_name="cnn_model"
        )

    metrics_cnn = _run_stage("Evaluate CNN", _stage_evaluate_cnn)

    # ── Stage 9: Prediction Visualizations ─────────────────────────────────
    def _stage_visualizations():
        show_predictions(mlp_model, x_test_mlp, y_test_raw, model_name="mlp_model")
        show_predictions(cnn_model, x_test_cnn, y_test_raw, model_name="cnn_model")

    _run_stage("Prediction Visualizations", _stage_visualizations)

    # ── Stage 10: Comparison Table and Result Summary ──────────────────────
    def _stage_comparison_and_summary():
        compare_models(metrics_mlp["per_class"], metrics_cnn["per_class"])
        print_comparison_table(metrics_mlp, metrics_cnn)
        print_result_summary(metrics_mlp, metrics_cnn, history_mlp, history_cnn)

    _run_stage("Comparison and Summary", _stage_comparison_and_summary)


# ---------------------------------------------------------------------------
# Entry point (Requirement 11.1, 11.3)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    try:
        run_pipeline()
    except Exception as exc:
        print(f"[ERROR] Pipeline failed: {exc}")
        sys.exit(1)
