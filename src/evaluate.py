"""
evaluate.py — Model Evaluator
==============================
Responsible for computing and displaying comprehensive classification metrics
for any trained Keras model, without requiring model-specific code paths.

Key responsibilities:
  - Compute overall test accuracy and print it as a percentage with two
    decimal places: ``[{model_name}] Test Accuracy: {acc:.2f}%``
  - Generate and save a 10×10 Seaborn confusion matrix heatmap with digit
    labels (0–9) on both axes
  - Print a full ``sklearn.metrics.classification_report`` including
    per-class Precision, Recall, F1-score, and support
  - Parse macro-averaged metrics and model parameter count into the returned
    metrics dictionary

Returns a dict with keys:
  accuracy, macro_precision, macro_recall, macro_f1, per_class, params

Public API:
  - evaluate_model(model, x_test, y_test_ohe, y_test_raw, model_name,
                   outputs_dir) -> dict[str, float]
"""

import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Use non-interactive backend for saving figures
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix


def evaluate_model(
    model: tf.keras.Model,
    x_test: np.ndarray,
    y_test_ohe: np.ndarray,
    y_test_raw: np.ndarray,
    model_name: str,
    outputs_dir: str = "outputs",
) -> dict[str, float]:
    """Evaluate a trained Keras model and return a metrics dictionary.

    Works with any compiled tf.keras.Model (MLP, CNN, or otherwise) without
    model-type branching.

    Args:
        model:        A compiled and trained ``tf.keras.Model`` instance.
        x_test:       Test input array; shape depends on model type
                      (e.g. ``(N, 784)`` for MLP or ``(N, 28, 28, 1)`` for CNN).
        y_test_ohe:   One-hot encoded test labels of shape ``(N, 10)``.
        y_test_raw:   Integer test labels of shape ``(N,)`` with values in [0, 9].
        model_name:   Human-readable model identifier used in print messages and
                      output filenames (e.g. ``"mlp_model"``).
        outputs_dir:  Directory where the confusion matrix PNG is saved.
                      Created automatically if it does not exist.

    Returns:
        A dict with the following keys:
          - ``"accuracy"``        (float): Overall test accuracy in [0, 1].
          - ``"macro_precision"`` (float): Macro-averaged precision.
          - ``"macro_recall"``    (float): Macro-averaged recall.
          - ``"macro_f1"``        (float): Macro-averaged F1-score.
          - ``"per_class"``       (dict):  Per-class metrics from sklearn's
                                           ``output_dict=True`` report (keys "0"–"9").
          - ``"params"``          (int):   Total trainable parameters via
                                           ``model.count_params()``.
    """

    # ------------------------------------------------------------------
    # 1. Compute test loss and accuracy using the model's compiled metrics
    # ------------------------------------------------------------------
    loss, acc = model.evaluate(x_test, y_test_ohe, verbose=0)
    print(f"[{model_name}] Test Accuracy: {acc * 100:.2f}%")

    # ------------------------------------------------------------------
    # 2. Generate predictions for classification report and confusion matrix
    # ------------------------------------------------------------------
    # Predict class probabilities and convert to integer labels via argmax
    y_pred = np.argmax(model.predict(x_test), axis=1)

    # ------------------------------------------------------------------
    # 3. Confusion matrix heatmap (10×10, Seaborn, fmt='d', labels 0–9)
    # ------------------------------------------------------------------
    digit_labels = [str(i) for i in range(10)]  # axis tick labels: "0" … "9"
    cm = confusion_matrix(y_test_raw, y_pred)

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=digit_labels,
        yticklabels=digit_labels,
        ax=ax,
    )
    ax.set_title(f"{model_name} — Confusion Matrix")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    fig.tight_layout()

    # Ensure the output directory exists before saving
    Path(outputs_dir).mkdir(parents=True, exist_ok=True)
    cm_path = os.path.join(outputs_dir, f"{model_name}_confusion_matrix.png")
    fig.savefig(cm_path)
    plt.close(fig)

    # ------------------------------------------------------------------
    # 4. Full classification report printed to stdout
    # ------------------------------------------------------------------
    report_str = classification_report(
        y_test_raw,
        y_pred,
        target_names=digit_labels,
    )
    print(report_str)

    # ------------------------------------------------------------------
    # 5. Parse macro-averaged metrics from the dict-format report
    # ------------------------------------------------------------------
    report_dict = classification_report(
        y_test_raw,
        y_pred,
        target_names=digit_labels,
        output_dict=True,
    )
    macro_avg = report_dict["macro avg"]

    # Per-class entries are the digit-string keys "0" through "9"
    per_class = {k: v for k, v in report_dict.items() if k in digit_labels}

    # ------------------------------------------------------------------
    # 6. Build and return the metrics dictionary
    # ------------------------------------------------------------------
    metrics: dict[str, float] = {
        "accuracy":        acc,
        "macro_precision": macro_avg["precision"],
        "macro_recall":    macro_avg["recall"],
        "macro_f1":        macro_avg["f1-score"],
        "per_class":       per_class,
        "params":          model.count_params(),
    }
    return metrics
