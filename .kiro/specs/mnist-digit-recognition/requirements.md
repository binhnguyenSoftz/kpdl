# Requirements Document

## Introduction

This feature implements a full end-to-end Handwritten Digit Recognition pipeline using the MNIST dataset, built for a Data Mining course project. The system trains and evaluates two deep learning models — a Multi-Layer Perceptron (MLP) and a Convolutional Neural Network (CNN) — using TensorFlow/Keras. The pipeline covers data loading and preprocessing, model architecture definition, training with visualization, evaluation with classification metrics, prediction demos, and a comparative analysis between MLP and CNN. All components are organized under a clean `src/` layout and are production-ready, fully commented, and executable from a single entry point (`src/main.py`).

## Glossary

- **Pipeline**: The complete sequence of steps from data loading through evaluation and comparison.
- **MLP (Multi-Layer Perceptron)**: A fully-connected feedforward neural network architecture used for digit classification.
- **CNN (Convolutional Neural Network)**: A neural network architecture using convolutional and pooling layers suited for image recognition tasks.
- **MNIST**: A standard benchmark dataset of 70,000 grayscale 28×28 handwritten digit images (0–9).
- **Preprocessor**: The component (`src/preprocess.py`) responsible for loading, normalizing, one-hot encoding, and reshaping the MNIST dataset.
- **MLP Model**: The Keras Sequential model defined in `src/mlp_model.py`.
- **CNN Model**: The Keras Sequential model defined in `src/cnn_model.py`.
- **Trainer**: The component (`src/train.py`) responsible for fitting models, saving them, and plotting training history.
- **Evaluator**: The component (`src/evaluate.py`) responsible for computing and printing classification metrics.
- **Visualizer**: The component (`src/visualization.py`) responsible for prediction demos and comparison plots.
- **Orchestrator**: The entry-point script (`src/main.py`) that coordinates the full pipeline.
- **Saved Model**: A persisted model artifact stored in `.h5` or TensorFlow SavedModel format.
- **Classification Report**: A printed summary including Precision, Recall, F1-score, and support per class.
- **Confusion Matrix**: A 10×10 matrix showing predicted versus true digit labels.
- **Comparison Table**: A printed or displayed table summarizing MLP vs. CNN metric results side-by-side.

---

## Requirements

### Requirement 1: Project Structure

**User Story:** As a developer, I want a clean, organized project layout, so that all modules are discoverable and the codebase follows production-like standards.

#### Acceptance Criteria

1. THE Pipeline SHALL be organized with a top-level `src/` directory containing `preprocess.py`, `mlp_model.py`, `cnn_model.py`, `train.py`, `evaluate.py`, `visualization.py`, and `main.py`.
2. THE Pipeline SHALL include a `requirements.txt` file at the project root listing all required dependencies with pinned or minimum version constraints.
3. THE Pipeline SHALL document the required Python version (3.10 or higher) in `requirements.txt` or a companion `README` comment.
4. THE Pipeline SHALL follow Pythonic code style with type hints on all public function signatures, inline comments, and module-level docstrings across all source files.

---

### Requirement 2: Dataset Analysis

**User Story:** As a data scientist, I want an MNIST dataset analysis script, so that I can understand the dataset's structure and class distribution before training.

#### Acceptance Criteria

1. WHEN the dataset analysis script is executed, THE Preprocessor SHALL load the MNIST dataset via `tf.keras.datasets.mnist`.
2. WHEN the MNIST dataset is loaded, THE Preprocessor SHALL print the total number of training samples, test samples, image shape, and pixel value range to standard output.
3. WHEN the MNIST dataset is loaded, THE Preprocessor SHALL display a sample grid of at least 10 example digit images with their true labels using Matplotlib.
4. WHEN the MNIST dataset is loaded, THE Preprocessor SHALL compute and display the class distribution (count per digit 0–9) for both the training and test splits using a bar chart rendered with Seaborn or Matplotlib.

---

### Requirement 3: Data Preprocessing

**User Story:** As a developer, I want a preprocessing module, so that the raw MNIST data is correctly normalized, encoded, and reshaped for both MLP and CNN inputs.

#### Acceptance Criteria

1. WHEN `src/preprocess.py` is invoked, THE Preprocessor SHALL normalize pixel values from the range [0, 255] to the range [0.0, 1.0] using float32 division.
2. WHEN preprocessing for MLP, THE Preprocessor SHALL reshape each 28×28 image into a flat vector of shape `(784,)`.
3. WHEN preprocessing for CNN, THE Preprocessor SHALL reshape each 28×28 image into shape `(28, 28, 1)` to represent a single-channel grayscale image.
4. WHEN preprocessing labels, THE Preprocessor SHALL apply one-hot encoding to convert integer class labels (0–9) into 10-dimensional binary vectors using `tf.keras.utils.to_categorical`.
5. THE Preprocessor SHALL return separate preprocessed arrays for MLP input, CNN input, one-hot-encoded training labels, and one-hot-encoded test labels from a single callable function.

---

### Requirement 4: MLP Model Definition

**User Story:** As a developer, I want an MLP model module with theory comments, so that the architecture is clearly understandable and reproducible.

#### Acceptance Criteria

1. THE MLP Model SHALL be defined in `src/mlp_model.py` using the `tf.keras.Sequential` API.
2. THE MLP Model SHALL consist of the following ordered layers: `Flatten` (input shape `(784,)`), `Dense(256, activation='relu')`, `Dense(128, activation='relu')`, `Dense(10, activation='softmax')`.
3. THE MLP Model SHALL include module-level and inline docstrings or comments explaining the theoretical role of each layer (e.g., ReLU activation, softmax output, fully-connected structure).
4. WHEN `build_mlp_model()` is called, THE MLP Model SHALL return a compiled `tf.keras.Model` instance with `categorical_crossentropy` loss, `adam` optimizer, and `accuracy` metric.

---

### Requirement 5: CNN Model Definition

**User Story:** As a developer, I want a CNN model module with theory comments, so that the convolutional architecture is documented and reproducible.

#### Acceptance Criteria

1. THE CNN Model SHALL be defined in `src/cnn_model.py` using the `tf.keras.Sequential` API.
2. THE CNN Model SHALL consist of the following ordered layers: `Conv2D` (32 filters, 3×3 kernel, ReLU, input shape `(28, 28, 1)`), `MaxPooling2D` (2×2), `Conv2D` (64 filters, 3×3 kernel, ReLU), `MaxPooling2D` (2×2), `Flatten`, `Dense` (128, ReLU), `Dropout` (0.5), `Dense` (10, softmax).
3. THE CNN Model SHALL include module-level and inline docstrings or comments explaining the theoretical role of convolutional filters, pooling, dropout regularization, and the softmax output layer.
4. WHEN `build_cnn_model()` is called, THE CNN Model SHALL return a compiled `tf.keras.Model` instance with `categorical_crossentropy` loss, `adam` optimizer, and `accuracy` metric.

---

### Requirement 6: Model Training

**User Story:** As a developer, I want a training module that fits, saves, and plots results for both models, so that training is reproducible and results are visually inspectable.

#### Acceptance Criteria

1. WHEN `src/train.py` is executed for a given model, THE Trainer SHALL fit the model using the preprocessed training data with a configurable number of epochs (default: 10) and batch size (default: 128), using 10% of training data as a validation split.
2. WHEN training completes, THE Trainer SHALL save the trained model to disk in `.h5` format (e.g., `models/mlp_model.h5`, `models/cnn_model.h5`).
3. WHEN training completes, THE Trainer SHALL generate and save a training history plot showing training and validation loss curves and training and validation accuracy curves across epochs as a single figure with two subplots.
4. IF model saving fails due to a file system error, THEN THE Trainer SHALL print an error message including the failure reason and continue pipeline execution without terminating.

---

### Requirement 7: Model Evaluation

**User Story:** As a data scientist, I want an evaluation module that computes and displays classification metrics, so that model performance is thoroughly quantified and comparable.

#### Acceptance Criteria

1. WHEN `src/evaluate.py` is executed for a given trained model, THE Evaluator SHALL compute and print the overall test accuracy as a percentage with two decimal places.
2. WHEN `src/evaluate.py` is executed, THE Evaluator SHALL generate and display a Confusion Matrix as a heatmap using Seaborn, with digit labels (0–9) on both axes.
3. WHEN `src/evaluate.py` is executed, THE Evaluator SHALL print a full Classification Report including per-class Precision, Recall, F1-score, and support using `sklearn.metrics.classification_report`.
4. THE Evaluator SHALL accept both MLP and CNN model instances as input through the same function interface, without requiring model-specific code paths.

---

### Requirement 8: Visualization and Prediction Demo

**User Story:** As a developer, I want a visualization module that demonstrates predictions on random samples, so that model behavior is intuitively verifiable.

#### Acceptance Criteria

1. WHEN `src/visualization.py` is invoked for a trained model, THE Visualizer SHALL randomly select 10 samples from the test set and display each image alongside its true label and predicted label in a single Matplotlib figure grid (2 rows × 5 columns).
2. WHEN displaying a prediction, THE Visualizer SHALL color the title label green if the prediction is correct and red if the prediction is incorrect.
3. WHEN both the MLP model and CNN model have been evaluated, THE Visualizer SHALL generate a side-by-side comparison bar chart plotting Precision, Recall, and F1-score for each digit class (0–9) for both models.
4. THE Visualizer SHALL save all generated figures to a configurable output directory (default: `outputs/`) as PNG files with descriptive filenames.

---

### Requirement 9: MLP vs. CNN Comparison Table

**User Story:** As a data scientist, I want a printed comparison table of MLP and CNN performance metrics, so that I can objectively assess the trade-offs between the two architectures.

#### Acceptance Criteria

1. WHEN the full pipeline completes, THE Orchestrator SHALL print a formatted comparison table to standard output containing at minimum: Model Name, Test Accuracy (%), Macro Precision, Macro Recall, Macro F1-score, and Total Parameters.
2. THE Orchestrator SHALL compute the Total Parameters for each model by calling `model.count_params()`.
3. THE Orchestrator SHALL format the comparison table with aligned columns and clear header row, using plain text or the `tabulate` library.

---

### Requirement 10: Runtime Result Analysis Summary

**User Story:** As a developer, I want a printed analysis summary at the end of the pipeline, so that key findings are surfaced without requiring manual inspection of plots.

#### Acceptance Criteria

1. WHEN the full pipeline completes, THE Orchestrator SHALL print a textual result analysis summary identifying which model achieved higher test accuracy and by what margin.
2. WHEN the full pipeline completes, THE Orchestrator SHALL print observations about training time or convergence (e.g., which model converged faster based on epoch count vs. accuracy).
3. WHEN a model achieves a test accuracy below 95%, THEN THE Orchestrator SHALL print a warning message indicating the accuracy threshold was not met and suggest potential remediation steps (e.g., increase epochs, tune learning rate).

---

### Requirement 11: Orchestrated Full Pipeline

**User Story:** As a developer, I want a single entry-point script that runs the full pipeline end-to-end, so that the entire project can be executed with one command.

#### Acceptance Criteria

1. WHEN `python src/main.py` is executed, THE Orchestrator SHALL sequentially invoke: dataset analysis, preprocessing, MLP model building, CNN model building, MLP training, CNN training, MLP evaluation, CNN evaluation, prediction visualization, comparison table generation, and result analysis summary.
2. WHEN `python src/main.py` is executed, THE Orchestrator SHALL print progress messages to standard output at the start and end of each major pipeline stage (e.g., `[INFO] Starting MLP training...`, `[INFO] MLP training complete.`).
3. IF any pipeline stage raises an unhandled exception, THEN THE Orchestrator SHALL catch the exception, print an error message with the stage name and exception details, and terminate with a non-zero exit code.
