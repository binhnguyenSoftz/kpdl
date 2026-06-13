"""
preprocess.py — MNIST Data Preprocessor
========================================
Responsible for loading the MNIST dataset and transforming it into
arrays ready for consumption by both the MLP and CNN architectures.

Public API:
    load_and_preprocess() -> tuple of 8 NumPy arrays
    analyse_dataset(x_train, y_train, x_test, y_test) -> None
"""

import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns


def load_and_preprocess() -> tuple[
    np.ndarray,  # x_train_mlp  shape (60000, 784)       float32
    np.ndarray,  # x_test_mlp   shape (10000, 784)        float32
    np.ndarray,  # x_train_cnn  shape (60000, 28, 28, 1)  float32
    np.ndarray,  # x_test_cnn   shape (10000, 28, 28, 1)  float32
    np.ndarray,  # y_train_ohe  shape (60000, 10)          float32
    np.ndarray,  # y_test_ohe   shape (10000, 10)           float32
    np.ndarray,  # y_train_raw  shape (60000,)              uint8
    np.ndarray,  # y_test_raw   shape (10000,)              uint8
]:
    """Load, normalise, reshape, and encode the MNIST dataset.

    Processing steps:
        1. Download/cache via tf.keras.datasets.mnist.load_data().
        2. Cast pixel values to float32 and normalise to [0.0, 1.0].
        3. Reshape for MLP: flatten each 28×28 image to (784,).
        4. Reshape for CNN: add channel dim → (28, 28, 1).
        5. One-hot encode integer class labels to 10-dimensional vectors.
        6. Return all eight arrays.

    Returns:
        x_train_mlp : np.ndarray, shape (60000, 784),       float32
        x_test_mlp  : np.ndarray, shape (10000, 784),        float32
        x_train_cnn : np.ndarray, shape (60000, 28, 28, 1),  float32
        x_test_cnn  : np.ndarray, shape (10000, 28, 28, 1),  float32
        y_train_ohe : np.ndarray, shape (60000, 10),          float32
        y_test_ohe  : np.ndarray, shape (10000, 10),           float32
        y_train_raw : np.ndarray, shape (60000,),              uint8
        y_test_raw  : np.ndarray, shape (10000,),              uint8
    """

    # ------------------------------------------------------------------ #
    # Step 1 – Load raw MNIST data                                         #
    # Returns four uint8 NumPy arrays: images in [0, 255], labels in [0,9]#
    # ------------------------------------------------------------------ #
    (x_train_raw, y_train_raw), (x_test_raw, y_test_raw) = (
        tf.keras.datasets.mnist.load_data()
    )

    # ------------------------------------------------------------------ #
    # Step 2 – Normalise pixel values to [0.0, 1.0]                        #
    # Cast to float32 first (avoids integer division truncation) then      #
    # divide by 255.0 so every pixel lands in the closed interval [0, 1]. #
    # ------------------------------------------------------------------ #
    x_train: np.ndarray = x_train_raw.astype(np.float32) / 255.0
    x_test: np.ndarray = x_test_raw.astype(np.float32) / 255.0

    # ------------------------------------------------------------------ #
    # Step 3 – MLP reshape: flatten each 28×28 image to a 784-element     #
    # vector; shape becomes (N, 784).                                      #
    # ------------------------------------------------------------------ #
    x_train_mlp: np.ndarray = x_train.reshape(-1, 784)
    x_test_mlp: np.ndarray = x_test.reshape(-1, 784)

    # ------------------------------------------------------------------ #
    # Step 4 – CNN reshape: add a channel dimension so each image has      #
    # shape (28, 28, 1); Conv2D layers expect (H, W, C) inputs.           #
    # ------------------------------------------------------------------ #
    x_train_cnn: np.ndarray = x_train.reshape(-1, 28, 28, 1)
    x_test_cnn: np.ndarray = x_test.reshape(-1, 28, 28, 1)

    # ------------------------------------------------------------------ #
    # Step 5 – One-hot encode labels                                        #
    # to_categorical converts each integer label y ∈ {0,…,9} into a       #
    # 10-dimensional binary vector where only index y is 1 (all others 0). #
    # ------------------------------------------------------------------ #
    y_train_ohe: np.ndarray = tf.keras.utils.to_categorical(
        y_train_raw, num_classes=10
    )
    y_test_ohe: np.ndarray = tf.keras.utils.to_categorical(
        y_test_raw, num_classes=10
    )

    # ------------------------------------------------------------------ #
    # Step 6 – Return all 8 arrays                                         #
    # Raw integer labels are also returned for evaluation utilities that   #
    # need them (e.g. sklearn.metrics.classification_report).              #
    # ------------------------------------------------------------------ #
    return (
        x_train_mlp,
        x_test_mlp,
        x_train_cnn,
        x_test_cnn,
        y_train_ohe,
        y_test_ohe,
        y_train_raw,
        y_test_raw,
    )


def analyse_dataset(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
) -> None:
    """Print dataset statistics and render exploratory visualisations.

    Args:
        x_train: Raw training images, shape (60000, 28, 28), dtype uint8.
        y_train: Integer training labels, shape (60000,).
        x_test:  Raw test images, shape (10000, 28, 28), dtype uint8.
        y_test:  Integer test labels, shape (10000,).
    """

    # ------------------------------------------------------------------ #
    # 1. Print summary statistics                                           #
    # ------------------------------------------------------------------ #
    print(f"Training samples : {x_train.shape[0]:,}")
    print(f"Test samples     : {x_test.shape[0]:,}")
    print(f"Image shape      : {x_train.shape[1:]}")
    print(
        f"Pixel value range: [{int(x_train.min())}, {int(x_train.max())}]"
    )

    # ------------------------------------------------------------------ #
    # 2. Sample image grid (5 columns × 2 rows = 10 images)               #
    # ------------------------------------------------------------------ #
    fig, axes = plt.subplots(2, 5, figsize=(12, 5))
    fig.suptitle("Random MNIST Samples", fontsize=14)
    rng = np.random.default_rng(seed=42)
    indices = rng.choice(len(x_train), size=10, replace=False)
    for ax, idx in zip(axes.flat, indices):
        ax.imshow(x_train[idx], cmap="gray")
        ax.set_title(f"Label: {y_train[idx]}")
        ax.axis("off")
    plt.tight_layout()
    plt.show()

    # ------------------------------------------------------------------ #
    # 3. Class distribution bar charts (train and test side by side)       #
    # ------------------------------------------------------------------ #
    classes = list(range(10))
    train_counts = [int(np.sum(y_train == c)) for c in classes]
    test_counts = [int(np.sum(y_test == c)) for c in classes]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 4))

    sns.barplot(x=classes, y=train_counts, ax=ax1, palette="Blues_d")
    ax1.set_title("Training Set Class Distribution")
    ax1.set_xlabel("Digit Class")
    ax1.set_ylabel("Count")

    sns.barplot(x=classes, y=test_counts, ax=ax2, palette="Greens_d")
    ax2.set_title("Test Set Class Distribution")
    ax2.set_xlabel("Digit Class")
    ax2.set_ylabel("Count")

    plt.tight_layout()
    plt.show()
