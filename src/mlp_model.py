"""
mlp_model.py — Multi-Layer Perceptron (MLP) Model Builder
==========================================================

This module defines and compiles a fully-connected feedforward neural network
(Multi-Layer Perceptron) for classifying handwritten digits from the MNIST dataset.

Architecture overview
---------------------
Input (784 features)
  └─► Flatten       — reshapes the flat 784-vector into the expected 1-D input
  └─► Dense(256)    — first hidden layer with ReLU non-linearity
  └─► Dense(128)    — second hidden layer with ReLU non-linearity
  └─► Dense(10)     — output layer with softmax producing class probabilities

Theoretical notes
-----------------
* **Fully-connected (Dense) layers**: every neuron in one layer is connected to
  every neuron in the next layer, allowing the network to learn arbitrary
  combinations of input features without spatial inductive bias.

* **ReLU (Rectified Linear Unit)**: f(x) = max(0, x).  ReLU introduces
  non-linearity, enabling the network to model complex, non-linear decision
  boundaries.  Unlike sigmoid/tanh, ReLU does not saturate for positive inputs,
  which mitigates the vanishing-gradient problem and speeds up training.

* **Softmax output**: converts raw logits into a probability distribution over
  the 10 digit classes.  Each output value is in (0, 1) and all 10 values sum
  to 1, which aligns naturally with categorical cross-entropy loss.

* **Categorical cross-entropy**: measures the divergence between the predicted
  probability distribution and the true one-hot label distribution.  It
  penalises confident wrong predictions heavily.

* **Adam optimiser**: an adaptive learning-rate algorithm that combines
  momentum and RMSProp, generally converging faster and more reliably than
  plain SGD for classification tasks.

Usage
-----
    from src.mlp_model import build_mlp_model

    model = build_mlp_model()
    model.summary()

Requirements traceability: 4.1, 4.2, 4.3, 4.4
"""

import tensorflow as tf


def build_mlp_model() -> tf.keras.Model:
    """Build, compile, and return the MLP model for MNIST digit classification.

    The model is a ``tf.keras.Sequential`` stack of fully-connected layers.
    After calling this function the returned model is ready for training with
    ``model.fit()``.

    Returns
    -------
    tf.keras.Model
        A compiled Keras model with the MLP architecture described in the
        module docstring.

    Architecture
    ------------
    Flatten  →  Dense(256, ReLU)  →  Dense(128, ReLU)  →  Dense(10, softmax)

    Compilation settings
    --------------------
    * loss      : ``categorical_crossentropy``
    * optimizer : ``adam``
    * metrics   : ``['accuracy']``
    """

    model = tf.keras.Sequential(
        [
            # ── Input / Flatten layer ────────────────────────────────────────
            # The MLP expects a 1-D feature vector.  The preprocessor already
            # produces flat (784,) vectors, but wrapping them in a Flatten
            # layer makes the expected input shape explicit inside the model
            # graph and allows the model to accept (28, 28) images directly
            # if needed in the future.
            tf.keras.layers.Flatten(input_shape=(784,), name="flatten"),

            # ── Hidden layer 1: Dense(256, ReLU) ────────────────────────────
            # 256 neurons, each fully connected to all 784 input features.
            # ReLU (f(x) = max(0, x)) is the activation function:
            #   • Introduces non-linearity so the network can learn complex
            #     mappings beyond simple linear transformations.
            #   • Outputs 0 for negative pre-activations and passes positive
            #     values unchanged, keeping gradients healthy during back-prop.
            tf.keras.layers.Dense(256, activation="relu", name="hidden_1"),

            # ── Hidden layer 2: Dense(128, ReLU) ────────────────────────────
            # 128 neurons — a narrower layer that compresses the representation
            # learned by the first hidden layer into a more abstract encoding.
            # The progressive reduction (784 → 256 → 128) acts as an
            # information bottleneck that forces the network to retain only the
            # most discriminative features.
            tf.keras.layers.Dense(128, activation="relu", name="hidden_2"),

            # ── Output layer: Dense(10, softmax) ────────────────────────────
            # 10 neurons, one per digit class (0–9).
            # Softmax converts the raw logit vector into a probability
            # distribution: each value is in (0, 1) and all 10 values sum to 1.
            # The predicted class is the index with the highest probability
            # (argmax), which aligns naturally with categorical cross-entropy.
            tf.keras.layers.Dense(10, activation="softmax", name="output"),
        ],
        name="mlp_mnist",
    )

    # ── Compilation ──────────────────────────────────────────────────────────
    # loss='categorical_crossentropy':
    #   Appropriate for one-hot-encoded multi-class labels.  It maximises the
    #   log-likelihood of the true class under the predicted distribution.
    #
    # optimizer='adam':
    #   Adaptive Moment Estimation.  Maintains per-parameter learning rates
    #   adjusted via first (momentum) and second (variance) moment estimates,
    #   making it robust across a wide range of hyper-parameter settings.
    #
    # metrics=['accuracy']:
    #   Tracks the fraction of correctly classified samples during training
    #   and evaluation for easy human-readable monitoring.
    model.compile(
        loss="categorical_crossentropy",
        optimizer="adam",
        metrics=["accuracy"],
    )

    return model
