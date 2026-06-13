# Implementation Plan: MNIST Handwritten Digit Recognition

## Overview

Implement a full end-to-end MNIST digit recognition pipeline in Python using TensorFlow/Keras. The implementation follows a modular `src/` layout with separate modules for preprocessing, model definitions, training, evaluation, visualization, and a single orchestrating entry-point. Two architectures — MLP and CNN — are trained, evaluated, and compared. Property-based tests validate core correctness properties defined in the design.

## Tasks

- [x] 1. Set up project structure and dependencies
  - Create the directory layout: `src/`, `models/`, `outputs/`
  - Create `requirements.txt` at the project root with pinned minimum versions for TensorFlow (≥2.12), NumPy (≥1.23), Matplotlib (≥3.7), Seaborn (≥0.12), Scikit-learn (≥1.2), tabulate (≥0.9), and a Python 3.10+ note
  - Add module-level docstring stubs to all seven `src/` files
  - _Requirements: 1.1, 1.2, 1.3, 1.4_

- [x] 2. Implement `src/preprocess.py` — Preprocessor
  - [x] 2.1 Implement `load_and_preprocess()`
    - Load MNIST via `tf.keras.datasets.mnist.load_data()`
    - Cast to float32 and divide by 255.0
    - MLP reshape: `x.reshape(-1, 784)`
    - CNN reshape: `x.reshape(-1, 28, 28, 1)`
    - One-hot encode labels with `tf.keras.utils.to_categorical`
    - Return all 8 arrays (x_train_mlp, x_test_mlp, x_train_cnn, x_test_cnn, y_train_ohe, y_test_ohe, y_train_raw, y_test_raw)
    - Add type hints and inline comments on each step
    - _Requirements: 2.1, 3.1, 3.2, 3.3, 3.4, 3.5_

  - [ ]* 2.2 Write property test for pixel normalization (Property 1)
    - **Property 1: Pixel Normalization Range**
    - Generate random integer arrays in [0, 255] of varying sizes; apply the normalization step; assert all elements are in [0.0, 1.0]
    - **Validates: Requirements 3.1**

  - [ ]* 2.3 Write property test for MLP input shape invariant (Property 2)
    - **Property 2: MLP Input Shape Invariant**
    - For random N and batch of N (28×28) images, assert output shape is exactly (N, 784)
    - **Validates: Requirements 3.2**

  - [ ]* 2.4 Write property test for CNN input shape invariant (Property 3)
    - **Property 3: CNN Input Shape Invariant**
    - For random N and batch of N (28×28) images, assert output shape is exactly (N, 28, 28, 1)
    - **Validates: Requirements 3.3**

  - [ ]* 2.5 Write property test for one-hot encoding round-trip (Property 4)
    - **Property 4: One-Hot Encoding Round-Trip**
    - For random integer arrays with values in [0, 9], apply `to_categorical` then `argmax`; assert recovered labels equal originals exactly
    - **Validates: Requirements 3.4**

  - [x] 2.6 Implement `analyse_dataset()`
    - Print total training samples, test samples, image shape, pixel value range
    - Render a 5×2 grid of random sample images with true labels using Matplotlib
    - Render side-by-side bar charts of class distribution (train and test) using Matplotlib/Seaborn
    - _Requirements: 2.2, 2.3, 2.4_

- [x] 3. Implement `src/mlp_model.py` — MLP Model Builder
  - [x] 3.1 Implement `build_mlp_model()`
    - Define `tf.keras.Sequential` with layers: Flatten (input 784), Dense(256, relu), Dense(128, relu), Dense(10, softmax)
    - Compile with `categorical_crossentropy`, `adam`, `accuracy`
    - Add module-level docstring and inline comments explaining ReLU non-linearity, softmax output, and fully-connected structure
    - Return compiled model
    - _Requirements: 4.1, 4.2, 4.3, 4.4_

- [x] 4. Implement `src/cnn_model.py` — CNN Model Builder
  - [x] 4.1 Implement `build_cnn_model()`
    - Define `tf.keras.Sequential` with layers: Conv2D(32, 3×3, relu, input (28,28,1)), MaxPooling2D(2×2), Conv2D(64, 3×3, relu), MaxPooling2D(2×2), Flatten, Dense(128, relu), Dropout(0.5), Dense(10, softmax)
    - Compile with `categorical_crossentropy`, `adam`, `accuracy`
    - Add module-level docstring and inline comments explaining convolutional filters, pooling (translation invariance), dropout regularization, and softmax output
    - Return compiled model
    - _Requirements: 5.1, 5.2, 5.3, 5.4_

- [x] 5. Checkpoint — Verify model builds
  - Ensure all tests pass, ask the user if questions arise.

- [x] 6. Implement `src/train.py` — Trainer
  - [x] 6.1 Implement `train_model()`
    - Accept model, x_train, y_train, model_name, epochs=10, batch_size=128, models_dir="models", outputs_dir="outputs"
    - Call `model.fit` with validation_split=0.1
    - Save model to `{models_dir}/{model_name}.h5`; on OSError/IOError print `[ERROR] Could not save model '{model_name}': {reason}` and continue without terminating
    - Generate 1×2 subplot figure (left: loss curves, right: accuracy curves) and save to `{outputs_dir}/{model_name}_history.png`
    - Return the `History` object
    - _Requirements: 6.1, 6.2, 6.3, 6.4_

- [x] 7. Implement `src/evaluate.py` — Evaluator
  - [x] 7.1 Implement `evaluate_model()`
    - Accept model, x_test, y_test_ohe, y_test_raw, model_name, outputs_dir="outputs"
    - Compute and print: `[{model_name}] Test Accuracy: {acc:.2f}%`
    - Compute y_pred via `np.argmax(model.predict(x_test), axis=1)`
    - Plot 10×10 Seaborn confusion matrix heatmap (fmt='d', labels 0–9) and save to `{outputs_dir}/{model_name}_confusion_matrix.png`
    - Print full `sklearn.metrics.classification_report`
    - Parse macro averages and `model.count_params()` into the returned metrics dict (keys: accuracy, macro_precision, macro_recall, macro_f1, per_class, params)
    - Works with both MLP and CNN — no model-type branching
    - _Requirements: 7.1, 7.2, 7.3, 7.4_

  - [ ]* 7.2 Write property test for accuracy formatting (Property 5)
    - **Property 5: Accuracy Formatting Precision**
    - For any float in [0.0, 1.0], assert the formatted accuracy string matches exactly two decimal places (e.g., `"98.76%"`)
    - **Validates: Requirements 7.1**

- [x] 8. Implement `src/visualization.py` — Visualizer
  - [x] 8.1 Implement `show_predictions()`
    - Randomly select 10 indices from x_test
    - Arrange in a 2-row × 5-column Matplotlib grid
    - Title each subplot `True: {t}  Pred: {p}`; color green if correct, red if incorrect
    - Save to `{outputs_dir}/{model_name}_predictions.png`
    - _Requirements: 8.1, 8.2, 8.4_

  - [ ]* 8.2 Write property test for prediction color correctness (Property 6)
    - **Property 6: Prediction Color Correctness**
    - For any (true_label, predicted_label) pair in [0, 9]×[0, 9], assert color is green iff true_label == predicted_label, red otherwise
    - **Validates: Requirements 8.2**

  - [x] 8.3 Implement `compare_models()`
    - Accept per-class metric dicts (from sklearn output_dict) for MLP and CNN
    - Render grouped bar chart (x: digit classes 0–9; bars: MLP Precision/Recall/F1, CNN Precision/Recall/F1)
    - Save to `{outputs_dir}/comparison_chart.png`
    - _Requirements: 8.3, 8.4_

- [x] 9. Checkpoint — Verify evaluate and visualize modules
  - Ensure all tests pass, ask the user if questions arise.

- [x] 10. Implement `src/main.py` — Orchestrator
  - [x] 10.1 Implement pipeline stages with progress logging and error handling
    - Implement `run_pipeline()` with 10 sequentially ordered stages (dataset analysis, preprocessing, build MLP, build CNN, train MLP, train CNN, evaluate MLP, evaluate CNN, prediction visualizations, comparison table + result summary)
    - Wrap each stage in try/except; on exception print `[ERROR] Stage '{name}' failed: {e}` and re-raise
    - Emit `[INFO] Starting {stage}...` and `[INFO] {stage} complete.` around each stage
    - Add `if __name__ == "__main__"` guard with top-level try/except and `sys.exit(1)` on failure
    - _Requirements: 11.1, 11.2, 11.3_

  - [ ]* 10.2 Write property test for progress message emission (Property 10)
    - **Property 10: Progress Message Emission**
    - For any stage that executes successfully, assert both `[INFO] Starting {stage}...` and `[INFO] {stage} complete.` appear in stdout in that order
    - **Validates: Requirements 11.2**

  - [ ]* 10.3 Write property test for pipeline exception exit code (Property 11)
    - **Property 11: Pipeline Exception Exit Code**
    - For any stage that raises an unhandled exception, assert process exits with non-zero code and error message includes stage name and exception details
    - **Validates: Requirements 11.3**

  - [x] 10.4 Implement comparison table generation
    - Print formatted table (using `tabulate` or f-string alignment) with columns: Model Name, Test Accuracy (%), Macro Precision, Macro Recall, Macro F1, Total Parameters
    - Call `model.count_params()` for Total Parameters
    - Aligned columns, clear header row
    - _Requirements: 9.1, 9.2, 9.3_

  - [ ]* 10.5 Write property test for comparison table completeness (Property 7)
    - **Property 7: Comparison Table Completeness and Alignment**
    - For any pair of metric dicts, assert the table string contains all required column headers and values, and all rows (header + data) have equal display width
    - **Validates: Requirements 9.1, 9.3**

  - [x] 10.6 Implement result analysis summary
    - Print which model achieved higher accuracy and the margin
    - Print convergence observation (final epoch training accuracy comparison)
    - If any model accuracy < 95%: print warning + remediation suggestions
    - _Requirements: 10.1, 10.2, 10.3_

  - [ ]* 10.7 Write property test for accuracy winner identification (Property 8)
    - **Property 8: Accuracy Winner Identification**
    - For any two accuracy values in [0.0, 1.0], assert the summary correctly identifies the higher-accuracy model and states margin as |a_mlp - a_cnn| rounded to two decimal percentage points
    - **Validates: Requirements 10.1**

  - [ ]* 10.8 Write property test for accuracy threshold warning (Property 9)
    - **Property 9: Accuracy Threshold Warning**
    - For any accuracy value in [0.0, 1.0], assert a warning is printed iff the value < 0.95; assert no warning for values ≥ 0.95
    - **Validates: Requirements 10.3**

- [x] 11. Final checkpoint — Ensure all tests pass
  - Ensure all tests pass, ask the user if questions arise.

## Notes

- Tasks marked with `*` are optional and can be skipped for faster MVP
- Each task references specific requirements for traceability
- Property-based tests use a library such as `hypothesis` to generate random inputs and verify universal properties
- Unit tests validate specific examples and edge cases
- Checkpoints ensure incremental validation before proceeding to dependent modules
- The `models/` and `outputs/` directories are created at runtime; no manual creation needed
- All figures are saved as PNG files to the `outputs/` directory with descriptive filenames

## Task Dependency Graph

```json
{
  "waves": [
    { "id": 0, "tasks": ["2.1", "3.1", "4.1"] },
    { "id": 1, "tasks": ["2.2", "2.3", "2.4", "2.5", "2.6", "6.1"] },
    { "id": 2, "tasks": ["7.1", "8.1", "8.3"] },
    { "id": 3, "tasks": ["7.2", "8.2", "10.1"] },
    { "id": 4, "tasks": ["10.2", "10.3", "10.4", "10.6"] },
    { "id": 5, "tasks": ["10.5", "10.7", "10.8"] }
  ]
}
```
