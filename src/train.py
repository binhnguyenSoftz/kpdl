"""
train.py — Model Trainer
=========================
Responsible for fitting a compiled Keras model on preprocessed MNIST data,
persisting the trained model artifact to disk, and producing a training
history visualization.

Key responsibilities:
  - Fit the model using ``model.fit()`` with a configurable number of epochs
    and batch size, and a 10 % validation split
  - Save the trained model to ``{models_dir}/{model_name}.h5``
    (gracefully handles file-system errors without terminating the pipeline)
  - Generate and save a 1×2 subplot figure showing:
      * Left  : training vs. validation loss over epochs
      * Right : training vs. validation accuracy over epochs
  - Return the Keras ``History`` object for downstream analysis

Error handling:
  - If the model cannot be saved (``OSError`` / ``IOError``), print:
    ``[ERROR] Could not save model '{model_name}': {reason}`` and continue.

Public API:
  - train_model(model, x_train, y_train, model_name, epochs, batch_size,
                models_dir, outputs_dir) -> tf.keras.callbacks.History
"""

import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Use non-interactive backend for saving figures
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf


def train_model(
    model: tf.keras.Model,
    x_train: np.ndarray,
    y_train: np.ndarray,
    model_name: str,
    epochs: int = 10,
    batch_size: int = 128,
    models_dir: str = "models",
    outputs_dir: str = "outputs",
) -> tf.keras.callbacks.History:
    """
    Fit the model, save it, plot training history, and return the History object.

    Parameters
    ----------
    model : tf.keras.Model
        A compiled Keras model ready for training.
    x_train : np.ndarray
        Preprocessed training feature array (MLP or CNN format).
    y_train : np.ndarray
        One-hot encoded training labels, shape (N, 10).
    model_name : str
        Logical name used for file naming (e.g. ``'mlp_model'``).
    epochs : int, optional
        Number of training epochs (default: 10).
    batch_size : int, optional
        Mini-batch size passed to ``model.fit`` (default: 128).
    models_dir : str, optional
        Directory where the ``.h5`` model file is saved (default: ``'models'``).
    outputs_dir : str, optional
        Directory where the history plot PNG is saved (default: ``'outputs'``).

    Returns
    -------
    tf.keras.callbacks.History
        The Keras History object returned by ``model.fit``, containing
        per-epoch metrics accessible via ``history.history``.
    """
    # ------------------------------------------------------------------
    # 1. Train the model with 10 % of training data held out for validation
    # ------------------------------------------------------------------
    history: tf.keras.callbacks.History = model.fit(
        x_train,
        y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=0.1,  # Requirement 6.1: 10 % validation split
    )

    # ------------------------------------------------------------------
    # 2. Persist the trained model to disk in .h5 format
    #    Requirement 6.2: save to {models_dir}/{model_name}.h5
    #    Requirement 6.4: on OSError/IOError, print error and continue
    # ------------------------------------------------------------------
    Path(models_dir).mkdir(parents=True, exist_ok=True)
    model_path = os.path.join(models_dir, f"{model_name}.h5")
    try:
        model.save(model_path)
    except (OSError, IOError) as exc:
        # Gracefully handle file-system errors without terminating the pipeline
        print(f"[ERROR] Could not save model '{model_name}': {exc}")

    # ------------------------------------------------------------------
    # 3. Generate and save the training history plot
    #    Requirement 6.3: 1×2 subplot figure
    #      - Left  subplot : training vs. validation loss
    #      - Right subplot : training vs. validation accuracy
    # ------------------------------------------------------------------
    Path(outputs_dir).mkdir(parents=True, exist_ok=True)
    history_plot_path = os.path.join(outputs_dir, f"{model_name}_history.png")

    hist_data = history.history  # Dict of metric arrays indexed by epoch

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle(f"Training History — {model_name}", fontsize=14)

    # Left subplot: Loss curves
    axes[0].plot(hist_data["loss"], label="Train Loss")
    axes[0].plot(hist_data["val_loss"], label="Val Loss")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(True)

    # Right subplot: Accuracy curves
    axes[1].plot(hist_data["accuracy"], label="Train Accuracy")
    axes[1].plot(hist_data["val_accuracy"], label="Val Accuracy")
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    axes[1].grid(True)

    plt.tight_layout()
    plt.savefig(history_plot_path, dpi=100, bbox_inches="tight")
    plt.close(fig)  # Free memory; avoid accumulating open figures

    # ------------------------------------------------------------------
    # 4. Return the History object for downstream analysis (Requirement 6.1)
    # ------------------------------------------------------------------
    return history
