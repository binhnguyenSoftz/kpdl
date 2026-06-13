"""
cnn_model.py — CNN Model Builder
==================================
Defines and compiles the Convolutional Neural Network (CNN) architecture for
MNIST digit classification using the ``tf.keras.Sequential`` API.

Architecture overview:
  - Conv2D(32, 3x3, ReLU)  : input (28,28,1) - learns local spatial patterns
                               such as edges, curves, and basic shapes via
                               learnable convolutional filters
  - MaxPooling2D(2x2)       : reduces spatial dimensions by half; provides
                               translation invariance to small shifts
  - Conv2D(64, 3x3, ReLU)  : learns higher-order features (corners, loops)
                               from the pooled feature maps
  - MaxPooling2D(2x2)       : further spatial compression of feature maps
  - Flatten                 : converts 2-D feature maps to a 1-D vector
  - Dense(128, ReLU)        : fully-connected classification head
  - Dropout(0.5)            : regularization - randomly zeroes 50 % of
                               activations during training to prevent
                               co-adaptation of neurons (reduces overfitting)
  - Dense(10, Softmax)      : class probability output over 10 digit classes

Compilation settings:
  - Loss      : categorical_crossentropy
  - Optimizer : adam
  - Metrics   : accuracy

Public API:
  - build_cnn_model() -> tf.keras.Model
"""

import tensorflow as tf


def build_cnn_model() -> tf.keras.Model:
    """Build and compile the CNN architecture for MNIST digit classification.

    The network uses two convolutional blocks to extract hierarchical spatial
    features from 28x28 greyscale images before passing them through a
    fully-connected classification head.

    Returns
    -------
    tf.keras.Model
        A compiled Keras Sequential model ready for training with
        ``model.fit()``.
    """

    model = tf.keras.Sequential(
        [
            # ------------------------------------------------------------------
            # Block 1: First convolutional + pooling block
            # ------------------------------------------------------------------

            # Conv2D — 32 convolutional filters of size 3x3 scan the input
            # image.  Each filter is a small learnable weight matrix that
            # produces one feature map by computing a dot product at every
            # spatial position.  With 32 filters the layer learns 32 distinct
            # local patterns (horizontal/vertical edges, diagonal strokes,
            # blobs, etc.).  The ReLU activation introduces non-linearity by
            # zeroing all negative activations, enabling the network to learn
            # complex, non-linear decision boundaries.
            tf.keras.layers.Conv2D(
                filters=32,
                kernel_size=(3, 3),
                activation="relu",
                input_shape=(28, 28, 1),  # single-channel greyscale MNIST images
                name="conv1",
            ),

            # MaxPooling2D — takes the maximum value in each non-overlapping
            # 2x2 window, reducing the 26x26 feature maps down to 13x13.
            # This spatial down-sampling achieves translation invariance: a
            # digit feature detected slightly off-centre still produces a
            # strong activation after pooling.  It also reduces the number of
            # parameters and computations in subsequent layers.
            tf.keras.layers.MaxPooling2D(pool_size=(2, 2), name="pool1"),

            # ------------------------------------------------------------------
            # Block 2: Second convolutional + pooling block
            # ------------------------------------------------------------------

            # Conv2D — 64 filters of size 3x3 now operate on the 13x13
            # feature maps produced by Block 1.  Because these filters act on
            # *already-abstract* representations, they learn higher-order
            # compositions of the first-block features (corners, arcs, loops,
            # digit sub-structures).  Doubling the filter count allows the
            # model to capture a richer vocabulary of mid-level features.
            tf.keras.layers.Conv2D(
                filters=64,
                kernel_size=(3, 3),
                activation="relu",
                name="conv2",
            ),

            # MaxPooling2D — reduces the 11x11 feature maps to 5x5, providing
            # a further level of spatial compression and translation invariance
            # before the transition to the fully-connected classification head.
            tf.keras.layers.MaxPooling2D(pool_size=(2, 2), name="pool2"),

            # ------------------------------------------------------------------
            # Transition: flatten feature maps to a 1-D vector
            # ------------------------------------------------------------------

            # Flatten — reshapes the 5x5x64 = 1 600-element 3-D tensor into a
            # flat 1-D vector so it can be consumed by Dense layers.  No
            # learnable parameters; purely a shape transformation.
            tf.keras.layers.Flatten(name="flatten"),

            # ------------------------------------------------------------------
            # Classification head
            # ------------------------------------------------------------------

            # Dense(128, relu) — a fully-connected layer that learns a compact,
            # non-linear combination of the 1 600-dimensional feature vector.
            # ReLU again introduces non-linearity, allowing the classification
            # head to learn complex boundaries in the feature space.
            tf.keras.layers.Dense(units=128, activation="relu", name="fc1"),

            # Dropout(0.5) — during each training mini-batch, independently
            # zeroes each of the 128 activations with probability 0.5.  This
            # stochastic regularization technique prevents neurons from
            # co-adapting (i.e., relying on specific partners being present)
            # and effectively trains an ensemble of 2^128 thinned networks
            # simultaneously.  At inference time Dropout is disabled and all
            # weights are used (scaled by 1 - rate internally by Keras).
            tf.keras.layers.Dropout(rate=0.5, name="dropout"),

            # Dense(10, softmax) — the output layer has one unit per digit
            # class (0-9).  The softmax activation normalises the raw logits
            # into a valid probability distribution that sums to 1.0; the
            # class with the highest probability is the network's prediction.
            tf.keras.layers.Dense(units=10, activation="softmax", name="output"),
        ],
        name="cnn_mnist",
    )

    # Compile the model with:
    # - categorical_crossentropy: standard loss for multi-class problems with
    #   one-hot encoded targets; equivalent to the negative log-likelihood of
    #   the predicted probability assigned to the true class.
    # - adam: adaptive learning-rate optimizer combining momentum and RMSProp;
    #   converges reliably with minimal hyperparameter tuning.
    # - accuracy: human-interpretable classification metric logged on both the
    #   training set and the validation split during model.fit().
    model.compile(
        loss="categorical_crossentropy",
        optimizer="adam",
        metrics=["accuracy"],
    )

    return model
