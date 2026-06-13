# Design Document

## Overview

This document describes the architecture and implementation design for the MNIST Handwritten Digit Recognition pipeline. The system trains and evaluates two neural network architectures — a Multi-Layer Perceptron (MLP) and a Convolutional Neural Network (CNN) — on the MNIST dataset using TensorFlow/Keras. The pipeline is organized under a clean `src/` layout with a single orchestrating entry-point (`src/main.py`) that runs all stages end-to-end.

The design prioritizes:
- **Modularity**: Each pipeline concern lives in its own module.
- **Reproducibility**: All parameters (epochs, batch size, output paths) are configurable.
- **Observability**: Progress logging and rich visual outputs at every stage.
- **Robustness**: Graceful error handling at the trainer and orchestrator levels.

---

## Architecture

The pipeline follows a linear data-flow architecture:

```
MNIST Dataset
     │
     ▼
[preprocess.py]  ── normalise, reshape (MLP + CNN), one-hot encode labels
     │
     ├──► [mlp_model.py]  ── build & compile MLP
     │
     └──► [cnn_model.py]  ── build & compile CNN
               │
               ▼
          [train.py]  ── fit, save .h5, plot history
               │
               ▼
         [evaluate.py]  ── accuracy, confusion matrix, classification report
               │
               ▼
      [visualization.py]  ── prediction demo grid, comparison bar chart
               │
               ▼
          [main.py]  ── comparison table, result analysis summary
```

All inter-module communication is via plain Python return values (NumPy arrays, Keras model instances, Python dicts). No global mutable state is used.

---

## Component Design

### 1. `src/preprocess.py` — Preprocessor

**Responsibility**: Load and transform raw MNIST data into arrays ready for MLP and CNN consumption.

**Public API**:

```python
def load_and_preprocess() -> tuple[
    np.ndarray,   # x_train_mlp  shape (60000, 784)      float32
    np.ndarray,   # x_test_mlp   shape (10000, 784)       float32
    np.ndarray,   # x_train_cnn  shape (60000, 28, 28, 1) float32
    np.ndarray,   # x_test_cnn   shape (10000, 28, 28, 1) float32
    np.ndarray,   # y_train_ohe  shape (60000, 10)        float32
    np.ndarray,   # y_test_ohe   shape (10000, 10)        float32
    np.ndarray,   # y_train_raw  shape (60000,)            uint8
    np.ndarray,   # y_test_raw   shape (10000,)            uint8
]: ...

def analyse_dataset(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
) -> None: ...
```

**Processing steps inside `load_and_preprocess`**:
1. Load via `tf.keras.datasets.mnist.load_data()`.
2. Cast pixels to `float32` and divide by `255.0`.
3. MLP reshape: `x.reshape(-1, 784)`.
4. CNN reshape: `x.reshape(-1, 28, 28, 1)`.
5. One-hot encode labels: `tf.keras.utils.to_categorical(y, num_classes=10)`.
6. Return all eight arrays.

**`analyse_dataset`** prints dataset statistics (sample counts, shape, pixel range) and renders:
- A `5 × 2` grid of random sample images with true labels.
- Side-by-side bar charts of class distribution for train and test splits.

---

### 2. `src/mlp_model.py` — MLP Model Builder

**Responsibility**: Define and compile the MLP architecture.

**Public API**:

```python
def build_mlp_model() -> tf.keras.Model: ...
```

**Architecture**:

| Layer | Config | Theoretical Role |
|-------|--------|-----------------|
| `Flatten` | input `(784,)` | Presents the flat pixel vector to the network |
| `Dense` | 256 units, ReLU | First hidden layer; ReLU introduces non-linearity |
| `Dense` | 128 units, ReLU | Second hidden layer; compresses representation |
| `Dense` | 10 units, softmax | Output layer; softmax converts logits to class probabilities |

**Compilation**: `loss='categorical_crossentropy'`, `optimizer='adam'`, `metrics=['accuracy']`.

---

### 3. `src/cnn_model.py` — CNN Model Builder

**Responsibility**: Define and compile the CNN architecture.

**Public API**:

```python
def build_cnn_model() -> tf.keras.Model: ...
```

**Architecture**:

| Layer | Config | Theoretical Role |
|-------|--------|-----------------|
| `Conv2D` | 32 filters, 3×3, ReLU, input `(28,28,1)` | Learns local spatial patterns (edges, curves) |
| `MaxPooling2D` | 2×2 | Reduces spatial dimension; provides translation invariance |
| `Conv2D` | 64 filters, 3×3, ReLU | Learns higher-order features from pooled feature maps |
| `MaxPooling2D` | 2×2 | Further spatial compression |
| `Flatten` | — | Converts feature maps to a 1-D vector |
| `Dense` | 128 units, ReLU | Fully-connected classification head |
| `Dropout` | rate=0.5 | Regularization; prevents co-adaptation of neurons |
| `Dense` | 10 units, softmax | Class probability output |

**Compilation**: same as MLP.

---

### 4. `src/train.py` — Trainer

**Responsibility**: Fit a model, persist it, and plot its training history.

**Public API**:

```python
def train_model(
    model: tf.keras.Model,
    x_train: np.ndarray,
    y_train: np.ndarray,
    model_name: str,
    epochs: int = 10,
    batch_size: int = 128,
    models_dir: str = "models",
    outputs_dir: str = "outputs",
) -> tf.keras.callbacks.History: ...
```

**Behavior**:
1. Call `model.fit(x_train, y_train, epochs=epochs, batch_size=batch_size, validation_split=0.1)`.
2. Save model to `{models_dir}/{model_name}.h5` using `model.save(...)`.  
   - On `OSError` / `IOError`: print `[ERROR] Could not save model '{model_name}': {reason}` and continue.
3. Generate a 1×2 subplot figure:
   - Left: training vs. validation **loss** over epochs.
   - Right: training vs. validation **accuracy** over epochs.
4. Save figure to `{outputs_dir}/{model_name}_history.png`.
5. Return the `History` object.

---

### 5. `src/evaluate.py` — Evaluator

**Responsibility**: Compute and display classification metrics for any trained model.

**Public API**:

```python
def evaluate_model(
    model: tf.keras.Model,
    x_test: np.ndarray,
    y_test_ohe: np.ndarray,
    y_test_raw: np.ndarray,
    model_name: str,
    outputs_dir: str = "outputs",
) -> dict[str, float]: ...
```

**Returns** a metrics dict with keys: `accuracy`, `macro_precision`, `macro_recall`, `macro_f1`.

**Behavior**:
1. Compute `loss, acc = model.evaluate(x_test, y_test_ohe, verbose=0)`.
2. Print: `[{model_name}] Test Accuracy: {acc * 100:.2f}%`.
3. Compute predictions: `y_pred = np.argmax(model.predict(x_test), axis=1)`.
4. Plot confusion matrix as a Seaborn heatmap (10×10, `fmt='d'`, axis labels 0–9).
5. Save heatmap to `{outputs_dir}/{model_name}_confusion_matrix.png`.
6. Print `sklearn.metrics.classification_report(y_test_raw, y_pred, target_names=[str(i) for i in range(10)])`.
7. Parse macro averages from `classification_report(..., output_dict=True)` and include in return dict.

The function signature accepts any `tf.keras.Model` — no model-type branching.

---

### 6. `src/visualization.py` — Visualizer

**Responsibility**: Render prediction demo grids and model comparison charts.

**Public API**:

```python
def show_predictions(
    model: tf.keras.Model,
    x_test: np.ndarray,
    y_test_raw: np.ndarray,
    model_name: str,
    outputs_dir: str = "outputs",
) -> None: ...

def compare_models(
    report_mlp: dict,
    report_cnn: dict,
    outputs_dir: str = "outputs",
) -> None: ...
```

**`show_predictions`**:
- Randomly select 10 indices from `x_test`.
- Arrange in a 2-row × 5-column Matplotlib grid.
- Title each subplot with `True: {t}  Pred: {p}`; color **green** if `t == p`, **red** otherwise.
- Save to `{outputs_dir}/{model_name}_predictions.png`.

**`compare_models`**:
- Input: per-class Precision, Recall, F1-score dicts from `classification_report(..., output_dict=True)` for both models.
- Render a grouped bar chart (x-axis: digit classes 0–9; bars per class: MLP Precision, MLP Recall, MLP F1, CNN Precision, CNN Recall, CNN F1).
- Save to `{outputs_dir}/comparison_chart.png`.

---

### 7. `src/main.py` — Orchestrator

**Responsibility**: Run the full pipeline end-to-end, print progress, handle errors, and emit the final comparison table and analysis summary.

**Execution Flow**:

```python
def run_pipeline() -> None:
    # Stage 1: Dataset Analysis
    # Stage 2: Preprocessing
    # Stage 3: Build Models
    # Stage 4: Train MLP
    # Stage 5: Train CNN
    # Stage 6: Evaluate MLP
    # Stage 7: Evaluate CNN
    # Stage 8: Prediction Visualizations
    # Stage 9: Comparison Table
    # Stage 10: Result Analysis Summary

if __name__ == "__main__":
    try:
        run_pipeline()
    except Exception as e:
        print(f"[ERROR] Pipeline failed: {e}")
        sys.exit(1)
```

Each stage is wrapped in a `try/except` block that prints `[ERROR] Stage '{name}' failed: {e}` and re-raises to allow the top-level handler to exit with code 1.

**Progress logging format**:
```
[INFO] Starting {stage name}...
[INFO] {stage name} complete.
```

**Comparison Table** (printed to stdout, formatted with `tabulate` or manual f-string alignment):

| Model | Test Accuracy (%) | Macro Precision | Macro Recall | Macro F1 | Total Params |
|-------|:-----------------:|:---------------:|:------------:|:--------:|:------------:|
| MLP   | …                 | …               | …            | …        | …            |
| CNN   | …                 | …               | …            | …        | …            |

**Result Analysis Summary**:
1. Identify the model with higher accuracy; print the margin.
2. Note convergence: compare final training accuracy at epoch 10.
3. If any model accuracy < 95 %: print warning + remediation suggestions.

---

## Data Models

### Preprocessed Data Bundle

All arrays returned by `load_and_preprocess()`:

| Name | Shape | Dtype | Description |
|------|-------|-------|-------------|
| `x_train_mlp` | `(60000, 784)` | float32 | Normalized flat pixel vectors for MLP |
| `x_test_mlp` | `(10000, 784)` | float32 | Test flat pixel vectors for MLP |
| `x_train_cnn` | `(60000, 28, 28, 1)` | float32 | Normalized channel images for CNN |
| `x_test_cnn` | `(10000, 28, 28, 1)` | float32 | Test channel images for CNN |
| `y_train_ohe` | `(60000, 10)` | float32 | One-hot encoded training labels |
| `y_test_ohe` | `(10000, 10)` | float32 | One-hot encoded test labels |
| `y_train_raw` | `(60000,)` | uint8 | Integer training labels |
| `y_test_raw` | `(10000,)` | uint8 | Integer test labels |

### Metrics Dict (returned by `evaluate_model`)

```python
{
    "accuracy":         float,   # overall test accuracy in [0, 1]
    "macro_precision":  float,   # macro-avg precision
    "macro_recall":     float,   # macro-avg recall
    "macro_f1":         float,   # macro-avg F1-score
    "per_class":        dict,    # sklearn output_dict per-class entries
    "params":           int,     # model.count_params()
}
```

---

## Error Handling

| Scenario | Handler | Behaviour |
|----------|---------|-----------|
| Model `.h5` save fails | `train_model` | Print `[ERROR] Could not save model …` and continue |
| Any stage exception in pipeline | `run_pipeline` stage wrapper | Print `[ERROR] Stage '…' failed: …` and re-raise |
| Top-level unhandled exception | `__main__` block | Print error and `sys.exit(1)` |
| Accuracy below 95% | `main.py` summary | Print warning and remediation suggestions |

---

## File & Directory Layout

```
project_root/
├── requirements.txt
├── README.md           (optional)
├── models/
│   ├── mlp_model.h5
│   └── cnn_model.h5
├── outputs/
│   ├── mlp_history.png
│   ├── cnn_history.png
│   ├── mlp_confusion_matrix.png
│   ├── cnn_confusion_matrix.png
│   ├── mlp_predictions.png
│   ├── cnn_predictions.png
│   └── comparison_chart.png
└── src/
    ├── preprocess.py
    ├── mlp_model.py
    ├── cnn_model.py
    ├── train.py
    ├── evaluate.py
    ├── visualization.py
    └── main.py
```

---

## Technology Stack

| Concern | Library / Version |
|---------|------------------|
| Deep learning | TensorFlow ≥ 2.12 / Keras (tf.keras) |
| Numerical arrays | NumPy ≥ 1.23 |
| Visualisation | Matplotlib ≥ 3.7, Seaborn ≥ 0.12 |
| Metrics | Scikit-learn ≥ 1.2 |
| Table formatting | tabulate ≥ 0.9 (optional; plain f-string fallback) |
| Python | 3.10+ |

---

## Correctness Properties

*A property is a characteristic or behavior that should hold true across all valid executions of a system — essentially, a formal statement about what the system should do. Properties serve as the bridge between human-readable specifications and machine-verifiable correctness guarantees.*

---

### Property 1: Pixel Normalization Range

*For any* array of raw MNIST pixel values (integers in [0, 255]), after applying the preprocessor's normalization step every element of the resulting float32 array SHALL be in the closed interval [0.0, 1.0].

**Validates: Requirements 3.1**

---

### Property 2: MLP Input Shape Invariant

*For any* batch of N images of shape (28, 28), the MLP preprocessing step SHALL produce an output array of shape (N, 784) — each image is flattened to exactly 784 values without loss of elements.

**Validates: Requirements 3.2**

---

### Property 3: CNN Input Shape Invariant

*For any* batch of N images of shape (28, 28), the CNN preprocessing step SHALL produce an output array of shape (N, 28, 28, 1) — the spatial dimensions are preserved and a single channel dimension is appended.

**Validates: Requirements 3.3**

---

### Property 4: One-Hot Encoding Round-Trip

*For any* array of integer digit labels with values in [0, 9], applying one-hot encoding and then taking the argmax over the class axis SHALL recover the original integer labels exactly.

**Validates: Requirements 3.4**

---

### Property 5: Accuracy Formatting Precision

*For any* floating-point accuracy value in [0.0, 1.0], the evaluator's formatted accuracy string SHALL contain a numeric value expressed to exactly two decimal places (e.g., `"98.76%"`).

**Validates: Requirements 7.1**

---

### Property 6: Prediction Color Correctness

*For any* pair of (true_label, predicted_label) drawn from [0, 9], the visualizer SHALL assign a **green** title color if and only if `true_label == predicted_label`, and a **red** title color otherwise.

**Validates: Requirements 8.2**

---

### Property 7: Comparison Table Completeness and Alignment

*For any* pair of model metric dictionaries, the formatted comparison table string SHALL (a) contain all required column headers (Model Name, Test Accuracy, Macro Precision, Macro Recall, Macro F1, Total Parameters) and their corresponding values, and (b) have all data rows and the header row of equal display width (aligned columns).

**Validates: Requirements 9.1, 9.3**

---

### Property 8: Accuracy Winner Identification

*For any* two test accuracy values `a_mlp` and `a_cnn` in [0.0, 1.0], the result analysis summary SHALL correctly identify the model with the higher accuracy and SHALL state the margin as `|a_mlp - a_cnn|` rounded to two decimal percentage points.

**Validates: Requirements 10.1**

---

### Property 9: Accuracy Threshold Warning

*For any* model test accuracy value `a` in [0.0, 1.0], the orchestrator SHALL print a warning message if and only if `a < 0.95`. For any `a ≥ 0.95` no warning SHALL be emitted for that model.

**Validates: Requirements 10.3**

---

### Property 10: Progress Message Emission

*For any* pipeline stage that executes successfully, the orchestrator SHALL emit a `[INFO] Starting {stage}...` message before the stage begins and a `[INFO] {stage} complete.` message after it finishes — both messages SHALL appear in standard output in that order.

**Validates: Requirements 11.2**

---

### Property 11: Pipeline Exception Exit Code

*For any* pipeline stage that raises an unhandled exception, the orchestrator SHALL terminate the process with a non-zero exit code and SHALL print an error message that includes both the failing stage name and the exception details before exiting.

**Validates: Requirements 11.3**
