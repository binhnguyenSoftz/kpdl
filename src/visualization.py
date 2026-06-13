"""
visualization.py — Visualizer
==============================
Responsible for rendering prediction demonstration grids and model comparison
charts, providing intuitive visual insight into model behavior and performance.

Key responsibilities:
  - ``show_predictions``: randomly selects 10 test samples, arranges them in
    a 2-row × 5-column Matplotlib grid, titles each subplot with the true and
    predicted label, and colors the title **green** if correct, **red** if
    incorrect
  - ``compare_models``: generates a grouped bar chart of Precision, Recall,
    and F1-score for each digit class (0–9) side-by-side for MLP and CNN

All figures are saved as PNG files to a configurable output directory
(default: ``outputs/``).

Public API:
  - show_predictions(model, x_test, y_test_raw, model_name,
                     outputs_dir) -> None
  - compare_models(report_mlp, report_cnn, outputs_dir) -> None
"""

import os
import random

import matplotlib
matplotlib.use("Agg")  # non-interactive backend — must be set before pyplot import
import matplotlib.pyplot as plt
import numpy as np


def show_predictions(
    model,
    x_test: np.ndarray,
    y_test_raw: np.ndarray,
    model_name: str,
    outputs_dir: str = "outputs",
) -> None:
    """Render a 2-row x 5-column grid of random test-set predictions.

    Each subplot shows the image with a title of the form
    ``True: {t}  Pred: {p}``.  The title is coloured **green** when the
    prediction is correct (t == p) and **red** when it is incorrect.

    The figure is saved to ``{outputs_dir}/{model_name}_predictions.png``.

    Parameters
    ----------
    model:
        Trained Keras model (MLP or CNN).
    x_test:
        Test images — shape ``(N, 784)`` for MLP or ``(N, 28, 28, 1)`` for CNN.
    y_test_raw:
        Integer ground-truth labels, shape ``(N,)``.
    model_name:
        String identifier used in the output filename (e.g. ``"mlp_model"``).
    outputs_dir:
        Directory where the PNG is saved.  Created if absent.
    """
    os.makedirs(outputs_dir, exist_ok=True)

    # Randomly select 10 sample indices from the test set
    indices = random.sample(range(len(x_test)), 10)

    # Obtain model predictions for the selected samples
    x_selected = x_test[indices]  # shape: (10, 784) or (10, 28, 28, 1)
    y_pred = np.argmax(model.predict(x_selected, verbose=0), axis=1)  # (10,)
    y_true = y_test_raw[indices]                                       # (10,)

    fig, axes = plt.subplots(2, 5, figsize=(12, 5))
    fig.suptitle(f"{model_name} — Prediction Demo", fontsize=14)

    for i, ax in enumerate(axes.flatten()):
        t = int(y_true[i])   # true label
        p = int(y_pred[i])   # predicted label

        # Reshape image to (28, 28) for display regardless of input format
        img = x_selected[i].reshape(28, 28)

        ax.imshow(img, cmap="gray")
        ax.axis("off")

        # Green for correct prediction, red for incorrect
        color = "green" if t == p else "red"
        ax.set_title(f"True: {t}  Pred: {p}", fontsize=9, color=color)

    plt.tight_layout()
    save_path = os.path.join(outputs_dir, f"{model_name}_predictions.png")
    plt.savefig(save_path, dpi=100, bbox_inches="tight")
    plt.close(fig)
    print(f"[INFO] Prediction grid saved to '{save_path}'.")


def compare_models(
    report_mlp: dict,
    report_cnn: dict,
    outputs_dir: str = "outputs",
) -> None:
    """Render a grouped bar chart comparing MLP and CNN per-class metrics.

    Plots Precision, Recall, and F1-score for each digit class (0-9) for
    both MLP and CNN as a grouped bar chart with six bars per class group:
    MLP Precision, MLP Recall, MLP F1, CNN Precision, CNN Recall, CNN F1.

    The figure is saved to ``{outputs_dir}/comparison_chart.png``.

    Parameters
    ----------
    report_mlp:
        Per-class metric dict from
        ``sklearn.metrics.classification_report(..., output_dict=True)``
        for the MLP model.  Keys are string digits ``'0'`` through ``'9'``;
        each maps to a dict with ``'precision'``, ``'recall'``,
        ``'f1-score'`` keys.
    report_cnn:
        Same structure as ``report_mlp`` but for the CNN model.
    outputs_dir:
        Directory where the PNG is saved.  Created if absent.
        Defaults to ``"outputs"``.
    """
    os.makedirs(outputs_dir, exist_ok=True)

    # Digit classes as string keys matching sklearn report dict
    classes = [str(i) for i in range(10)]
    x = np.arange(len(classes))  # numeric positions for the 10 class groups

    # Extract per-class metric arrays for each model
    mlp_precision = np.array([report_mlp[c]["precision"] for c in classes])
    mlp_recall    = np.array([report_mlp[c]["recall"]    for c in classes])
    mlp_f1        = np.array([report_mlp[c]["f1-score"]  for c in classes])

    cnn_precision = np.array([report_cnn[c]["precision"] for c in classes])
    cnn_recall    = np.array([report_cnn[c]["recall"]    for c in classes])
    cnn_f1        = np.array([report_cnn[c]["f1-score"]  for c in classes])

    # 6 bars per class group; compute symmetric offsets around each x position
    bar_width = 0.12
    offsets = np.array([-2.5, -1.5, -0.5, 0.5, 1.5, 2.5]) * bar_width

    fig, ax = plt.subplots(figsize=(16, 6))

    # Draw each of the 6 bar series
    ax.bar(x + offsets[0], mlp_precision, bar_width, label="MLP Precision", color="#4C72B0")
    ax.bar(x + offsets[1], mlp_recall,    bar_width, label="MLP Recall",    color="#55A868")
    ax.bar(x + offsets[2], mlp_f1,        bar_width, label="MLP F1",        color="#C44E52")
    ax.bar(x + offsets[3], cnn_precision, bar_width, label="CNN Precision", color="#8172B2")
    ax.bar(x + offsets[4], cnn_recall,    bar_width, label="CNN Recall",    color="#CCB974")
    ax.bar(x + offsets[5], cnn_f1,        bar_width, label="CNN F1",        color="#64B5CD")

    # Axis and title formatting
    ax.set_xlabel("Digit Class", fontsize=12)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title("MLP vs. CNN — Per-Class Precision, Recall & F1-Score", fontsize=13,
                 fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(classes)
    ax.set_ylim(0.0, 1.05)
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(axis="y", linestyle="--", alpha=0.5)

    plt.tight_layout()
    save_path = os.path.join(outputs_dir, "comparison_chart.png")
    plt.savefig(save_path, dpi=100, bbox_inches="tight")
    plt.close(fig)
    print(f"[INFO] Comparison chart saved to '{save_path}'.")
