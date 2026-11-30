from pathlib import Path
# pathlib provides the Path class for portable filesystem paths.
# It is used here to locate the project, dataset, model, and output folders.

import matplotlib.pyplot as plt
# Matplotlib creates the training curves, confusion matrices, and prediction images.
# pyplot supplies the figure, save, close, and plotting operations.
import numpy as np
# NumPy provides arrays, shape conversion, indexing, and numerical calculations.
# It is used for image pixels, predictions, and confusion-matrix values.
import pandas as pd
# pandas reads the CSV datasets and creates/export metrics tables.
# DataFrames make label and pixel-column validation easier.
import seaborn as sns
# seaborn adds the styled heatmaps used to visualize confusion matrices.
from sklearn.model_selection import train_test_split
# train_test_split reserves a stratified validation partition from the training rows.
from sklearn.metrics import classification_report, confusion_matrix
# classification_report produces precision, recall, F1, and support metrics.
# confusion_matrix counts true and predicted class combinations.
from sklearn.preprocessing import LabelBinarizer
# LabelBinarizer converts numeric labels to one-hot vectors and stores label order.
from tensorflow.keras import Sequential
# Sequential constructs the CNN as an ordered stack of layers.
from tensorflow.keras.layers import Conv2D, Dense, Dropout, Flatten, Input, MaxPooling2D
# These classes provide convolution, pooling, flattening, dense, input, and dropout layers.
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
# These callbacks stop poor runs early and reduce learning rate when progress stalls.
from tensorflow.keras.layers import RandomRotation, RandomZoom
# These layers add small training-time rotations and zoom variations.


BASE_DIR = Path(__file__).resolve().parent
# Resolves the project directory relative to this script file.
OUTPUT_DIR = BASE_DIR / "test_outputs"
# Defines the folder that receives plots and metric files.
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
# Creates test_outputs before any generated file is saved.

DATA_DIR_CANDIDATES = (
# These candidates allow the script to support alternate dataset folder layouts.
    BASE_DIR / "sign_mnist_data",
    BASE_DIR / "Sign Language Dataset",
)
MODEL_PATH = BASE_DIR / "sign_language_cnn.h5"
# Stores the trained CNN at the project root.
IMAGE_SHAPE = (28, 28, 1)
# Represents a 28x28 grayscale image with one channel.


def find_dataset_dir() -> Path:
# Finds the first folder that contains both required Sign Language MNIST CSV files.
# Raises an informative error when neither supported location contains the dataset.
    for directory in DATA_DIR_CANDIDATES:
        if (
            (directory / "sign_mnist_train.csv").is_file()
            and (directory / "sign_mnist_test.csv").is_file()
        ):
            return directory

    searched = "\n".join(f"  - {directory}" for directory in DATA_DIR_CANDIDATES)
    raise FileNotFoundError(
        "Could not find both Sign Language MNIST CSV files. "
        f"Expected them in one of:\n{searched}"
    )


def load_dataset(data_dir: Path):
# Loads training/test CSVs, validates them, normalizes pixels, and encodes labels.
    train_df = pd.read_csv(data_dir / "sign_mnist_train.csv")
# Reads the 27,455-row training table and its label/pixel columns.
    test_df = pd.read_csv(data_dir / "sign_mnist_test.csv")
# Reads the separate test table for final unbiased evaluation.

    if "label" not in train_df.columns or "label" not in test_df.columns:
        raise ValueError("Both CSV files must contain a 'label' column.")

    train_pixels = train_df.drop(columns="label")
    test_pixels = test_df.drop(columns="label")
    if train_pixels.shape[1] != 784 or test_pixels.shape[1] != 784:
        raise ValueError(
            "Expected exactly 784 pixel columns per CSV; "
            f"found {train_pixels.shape[1]} in training and "
            f"{test_pixels.shape[1]} in test data."
        )
    if not train_pixels.columns.equals(test_pixels.columns):
        raise ValueError("Training and test CSV pixel columns must match.")

    x_train = (
        train_pixels.to_numpy(dtype=np.float32, copy=True).reshape(-1, *IMAGE_SHAPE)
        / 255.0
    )
    x_test = (
        test_pixels.to_numpy(dtype=np.float32, copy=True).reshape(-1, *IMAGE_SHAPE)
        / 255.0
    )

    label_binarizer = LabelBinarizer()
    y_train = label_binarizer.fit_transform(train_df["label"])
    known_labels = set(label_binarizer.classes_)
    test_labels = set(test_df["label"].unique())
    unknown_labels = test_labels - known_labels
    if unknown_labels:
        raise ValueError(
            f"Test data contains labels absent from training data: "
            f"{sorted(unknown_labels)}"
        )
    y_test = label_binarizer.transform(test_df["label"])

    return x_train, y_train, x_test, y_test, label_binarizer.classes_


def build_model(num_classes: int) -> Sequential:
# Constructs and compiles the CNN architecture used for sign classification.
    model = Sequential(
# Adds the input and feature-learning layers in execution order.
        [
            Input(shape=IMAGE_SHAPE),
# Declares 28x28 grayscale input tensors for each training and test image.
            # Augment the 28x28 training images so the CNN becomes less sensitive
            # to small differences in position, scale, and left/right orientation.
            RandomRotation(0.08),
            RandomZoom(0.10),
            Conv2D(32, (3, 3), activation="relu"),
            MaxPooling2D((2, 2)),
            Conv2D(64, (3, 3), activation="relu"),
            MaxPooling2D((2, 2)),
            Flatten(),
            Dense(128, activation="relu"),
            Dropout(0.5),
            Dense(num_classes, activation="softmax"),
        ]
    )
    model.compile(
# Configures the optimizer, training loss, and reported metric.
        optimizer="adam",
# Adam adapts learning rates while the network trains.
        loss="categorical_crossentropy",
# Cross-entropy compares the predicted class distribution with one-hot labels.
        metrics=["accuracy"],
# Accuracy reports the fraction of correctly classified examples.
    )
    return model
# Returns the compiled model so main() can train and evaluate it.


def main() -> None:
# Coordinates dataset loading, training, evaluation, model saving, and plots.
    data_dir = find_dataset_dir()
    x_train, y_train, x_test, y_test, classes = load_dataset(data_dir)
    print(f"Loaded {len(x_train)} training and {len(x_test)} test images.")
    print(f"Labels represented: {classes.tolist()}")

    # Reserve a separate, stratified validation set before training.
    # It is kept out of training and used to stop or tune the model reliably.
    train_indices = np.argmax(y_train, axis=1)
    x_train, x_val, y_train, y_val = train_test_split(
        x_train,
        y_train,
        test_size=0.10,
        random_state=42,
        stratify=train_indices,
    )
    print(
        f"Training split: {len(x_train)} images; "
        f"validation split: {len(x_val)} images."
    )

    model = build_model(num_classes=len(classes))
    history = model.fit(
        x_train,
        y_train,
        epochs=30,
        batch_size=64,
        verbose=2,
        validation_data=(x_val, y_val),
        callbacks=[
            # Restore the model weights from the epoch with the best validation
            # accuracy instead of keeping the weights from the last epoch.
            EarlyStopping(
                monitor="val_accuracy",
                patience=5,
                restore_best_weights=True,
                mode="max",
            ),
            # Reduce the learning rate when validation loss stops improving.
            ReduceLROnPlateau(
                monitor="val_loss",
                factor=0.5,
                patience=2,
                min_lr=1e-6,
            ),
        ],
    )

    # Validation accuracy measures fitting quality during development.
    # Test accuracy is reported separately and must be measured only after training.
    val_loss, val_accuracy = model.evaluate(x_val, y_val, verbose=0)
    print(f"Validation loss: {val_loss:.4f}")
    print(f"Validation accuracy: {val_accuracy:.4f}")

    test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=0)
    print(f"Test loss: {test_loss:.4f}")
    print(f"Test accuracy: {test_accuracy:.4f}")

    model.save(MODEL_PATH)
    print(f"Saved model to {MODEL_PATH}")

    # Generate predictions for classification report and visualizations
    y_pred_probs = model.predict(x_test, verbose=0)
    y_pred_idx = np.argmax(y_pred_probs, axis=1)
    y_true_idx = np.argmax(y_test, axis=1)

    # Map label indices (0-8, 10-24) to letters (A-I, K-Y)
    y_true_labels = [classes[i] for i in y_true_idx]
    y_pred_labels = [classes[i] for i in y_pred_idx]

    y_true_letters = [chr(ord("A") + lbl) for lbl in y_true_labels]
    y_pred_letters = [chr(ord("A") + lbl) for lbl in y_pred_labels]
    letter_labels = [chr(ord("A") + lbl) for lbl in classes]

    y_true_arr = np.array(y_true_letters)
# Converts the letter arrays to NumPy arrays for vectorized one-vs-all calculations.
    y_pred_arr = np.array(y_pred_letters)
# Uses NumPy arrays so each class can be compared against all predictions.

    test_report = classification_report(
# Calculates per-class and aggregate metrics while retaining them as a dictionary.
        y_true_letters,
        y_pred_letters,
        labels=letter_labels,
        target_names=letter_labels,
        output_dict=True,
        zero_division=0,
    )
    test_report_text = classification_report(
# Calculates the human-readable per-class test report printed in the terminal.
        y_true_letters,
        y_pred_letters,
        labels=letter_labels,
        target_names=letter_labels,
        zero_division=0,
    )
    macro_scores = test_report["macro avg"]
# Obtains equally weighted average precision, recall, and F1 across classes.
    weighted_scores = test_report["weighted avg"]
# Obtains support-weighted averages that account for class sample counts.
    metrics_report_text = (
# Builds the terminal summary containing accuracy and aggregate test metrics.
        "TEST SET OVERALL METRICS\n"
        + "=" * 60
        + f"\nAccuracy: {test_accuracy:.4%}"
        + f"\nMacro precision: {macro_scores['precision']:.4f}"
        + f"\nMacro recall: {macro_scores['recall']:.4f}"
        + f"\nMacro F1-score: {macro_scores['f1-score']:.4f}"
        + f"\nWeighted precision: {weighted_scores['precision']:.4f}"
        + f"\nWeighted recall: {weighted_scores['recall']:.4f}"
        + f"\nWeighted F1-score: {weighted_scores['f1-score']:.4f}"
    )
    print("\nPer-class test metrics:")
# Prints a blank line before the detailed class metrics.
    print(test_report_text)
# Displays precision, recall, F1, and support for every represented letter.
    print("\n" + metrics_report_text)
# Prints the overall and aggregate test metrics.

    # 1. Training Curves (Accuracy & Loss side-by-side with Overfitting / Underfitting Diagnosis)
    epochs_range = range(1, len(history.history["accuracy"]) + 1)
# Creates an epoch-number sequence for the x-axis of the training plots.
    train_acc = history.history["accuracy"]
# Retrieves augmented training accuracy recorded after each epoch.
    val_acc = history.history["val_accuracy"]
# Retrieves validation accuracy recorded after each epoch.
    train_loss = history.history["loss"]
# Retrieves augmented training loss recorded after each epoch.
    val_loss = history.history["val_loss"]
# Retrieves validation loss recorded after each epoch.

    final_augmented_train_acc = train_acc[-1]
# Reads the last epoch's augmented training accuracy.
    final_val_acc = val_acc[-1]
# Reads the last epoch's validation accuracy.
    final_augmented_train_loss = train_loss[-1]
# Reads the last epoch's augmented training loss.
    final_val_loss = val_loss[-1]
# Reads the last epoch's validation loss.
    # Keras records training metrics while augmentation is active, but validation
    # metrics use original images. Evaluate the training split without augmentation
    # for a fair train-versus-validation comparison in the diagnostic.
    train_eval_loss, train_eval_acc = model.evaluate(x_train, y_train, verbose=0)
# Evaluates the training split without augmentation for an even comparison.
    acc_gap = train_eval_acc - final_val_acc
# Calculates the difference between unaugmented training and final validation accuracy.

    # Diagnose overfitting from a widening train/validation gap or validation
    # performance declining; line connectivity itself is not evidence of it.
    validation_accuracy_drop = max(val_acc) - final_val_acc
# Measures how far final validation accuracy fell from its peak.
    if train_eval_acc < 0.80 and final_val_acc < 0.80:
# Marks underfitting when both training and validation accuracy remain below 80 percent.
        fit_status = "Underfitting Detected"
# Stores the diagnostic label shown in the plot and terminal.
        status_desc = "The model has not learned sufficient visual features (Accuracy < 80%)."
# Explains that the network did not learn enough visual information.
        status_color = "#c0392b"
        # Red highlights the underfitting diagnostic.
    elif acc_gap > 0.08 or (
# Checks for a large accuracy gap or a meaningful validation decline.
        validation_accuracy_drop > 0.05 and train_eval_acc > final_val_acc
    ):
        fit_status = "Overfitting Detected (Memorization)"
        status_desc = (
            f"Training/validation accuracy gap: {acc_gap * 100:.1f}%; "
            f"validation accuracy fell {validation_accuracy_drop * 100:.1f} "
            "points from its peak."
        )
        status_color = "#e67e22"
        # Orange highlights an overfitting or validation-generalization warning.
    elif final_val_acc - test_accuracy > 0.05:
# Checks whether validation accuracy is more than five points above independent test accuracy.
        fit_status = "Validation/Test Generalization Gap"
        status_desc = (
            f"Validation accuracy ({final_val_acc * 100:.1f}%) exceeds "
            f"independent test accuracy ({test_accuracy * 100:.1f}%) by "
            f"{(final_val_acc - test_accuracy) * 100:.1f} points."
        )
        status_color = "#e67e22"
        # Orange highlights a validation-versus-test generalization gap.
    else:
# Uses the normal-fit branch when no specific warning threshold is exceeded.
        fit_status = "No Clear Overfitting Signal"
        status_desc = (
            f"Unaugmented train/validation accuracy gap: "
            f"{acc_gap * 100:.1f}%; independent test accuracy: "
            f"{test_accuracy * 100:.1f}%."
        )
        status_color = "#1e8449"
        # Green indicates that no clear fitting problem was detected.

    print("\n" + "=" * 70)
# Prints a visual separator before the training diagnostic.
    print("TRAINING DIAGNOSTIC: OVERFITTING / UNDERFITTING ASSESSMENT")
# Prints the diagnostic section heading.
    print("=" * 70)
    print(f"Final Augmented Training Accuracy: {final_augmented_train_acc * 100:.2f}%")
    print(f"Training Accuracy (no augmentation): {train_eval_acc * 100:.2f}%")
    print(f"Final Validation Accuracy  : {final_val_acc * 100:.2f}%")
    print(f"Generalization Accuracy Gap: {acc_gap * 100:.2f}%")
    print(f"Training Loss (no augmentation): {train_eval_loss:.4f}")
    print(f"Final Augmented Training Loss: {final_augmented_train_loss:.4f}")
    print(f"Final Validation Loss      : {final_val_loss:.4f}")
    print(f"Independent Test Accuracy  : {test_accuracy * 100:.2f}%")
    print(f"Diagnostic Status          : {fit_status}")
    print(f"Interpretation             : {status_desc}")
    print("=" * 70 + "\n")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
# Creates side-by-side accuracy and loss charts in one 14x6-inch figure.

    # Connect observed epoch measurements to show how each metric changes
    # throughout training; overfitting is assessed from metric divergence.
    ax1.plot(
        epochs_range,
        train_acc,
        "b-o",
        linewidth=2,
        markersize=6,
        label=f"Training Accuracy - augmented ({final_augmented_train_acc:.1%})",
    )
    ax1.plot(
        epochs_range,
        val_acc,
        "r--s",
        linewidth=2,
        markersize=6,
        label=f"Validation Accuracy ({final_val_acc:.1%})",
    )
    ax1.set_title("Training vs. Validation Accuracy", fontsize=13, weight="bold")
    ax1.set_xlabel("Epoch", fontsize=11, weight="bold")
    ax1.set_ylabel("Accuracy", fontsize=11, weight="bold")
    ax1.set_xticks(list(epochs_range))
    ax1.grid(True, linestyle="--", alpha=0.6)
    ax1.legend(loc="lower right", fontsize=10)

    # Connect loss measurements for the same epoch-by-epoch view.
    ax2.plot(
        epochs_range,
        train_loss,
        "b-o",
        linewidth=2,
        markersize=6,
        label=f"Training Loss - augmented ({final_augmented_train_loss:.4f})",
    )
    ax2.plot(
        epochs_range,
        val_loss,
        "r--s",
        linewidth=2,
        markersize=6,
        label=f"Validation Loss ({final_val_loss:.4f})",
    )
    ax2.set_title("Training vs. Validation Loss", fontsize=13, weight="bold")
    ax2.set_xlabel("Epoch", fontsize=11, weight="bold")
    ax2.set_ylabel("Loss", fontsize=11, weight="bold")
    ax2.set_xticks(list(epochs_range))
    ax2.grid(True, linestyle="--", alpha=0.6)
    ax2.legend(loc="upper right", fontsize=10)

    # Prominent header mentioning the Overfitting / Underfitting diagnosis
    fig.suptitle(
        f"Training Assessment: {fit_status}\n{status_desc}",
        fontsize=13,
        weight="bold",
        color=status_color,
        y=1.02,
    )

    plt.tight_layout()
    curves_path = OUTPUT_DIR / "training_curves.png"
    plt.savefig(curves_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved training curves to {curves_path}")

    # 2. Confusion Matrix Plot (Full 24x24)
    cm = confusion_matrix(y_true_letters, y_pred_letters, labels=letter_labels)
# Counts actual-versus-predicted pairs for every letter, including zero-valued cells.
    plt.figure(figsize=(14, 12))
# Creates a large matrix so all supported letters remain readable.
    sns.heatmap(
# Displays the matrix as a blue annotated heatmap.
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=letter_labels,
        yticklabels=letter_labels,
    )
    plt.title("Confusion Matrix (Sign Language MNIST)", fontsize=16, weight="bold", pad=12)
    plt.xlabel("Predicted Letter", fontsize=12, weight="bold")
    plt.ylabel("True Letter", fontsize=12, weight="bold")
    plt.tight_layout()
    cm_path = OUTPUT_DIR / "confusion_matrix.png"
    plt.savefig(cm_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved confusion matrix plot to {cm_path}")

    # 3. Standalone 2x2 Matrix for Letter 'T' (One-vs-All)
    target_letter = "T"
# Selects T as the positive class for the focused binary matrix.
    tp_t = int(np.sum((y_true_arr == target_letter) & (y_pred_arr == target_letter)))
# Counts correct T predictions.
    fn_t = int(np.sum((y_true_arr == target_letter) & (y_pred_arr != target_letter)))
# Counts T signs incorrectly predicted as another letter.
    fp_t = int(np.sum((y_true_arr != target_letter) & (y_pred_arr == target_letter)))
# Counts non-T signs incorrectly predicted as T.
    tn_t = int(np.sum((y_true_arr != target_letter) & (y_pred_arr != target_letter)))
# Counts all non-T signs correctly identified as not T.

    cm_2x2 = np.array([[tp_t, fn_t], [fp_t, tn_t]])
# Builds the conventional T/not-T confusion-matrix layout.
    annot_2x2 = [
# Adds descriptive metric labels inside each heatmap cell.
        [f"TP\n{tp_t:,}", f"FN\n{fn_t:,}"],
        [f"FP\n{fp_t:,}", f"TN\n{tn_t:,}"],
    ]

    plt.figure(figsize=(7, 6))
    sns.heatmap(
        cm_2x2,
        annot=np.array(annot_2x2),
        fmt="",
        cmap="Blues",
        cbar=True,
        xticklabels=["Predicted: T", "Predicted: Not T"],
        yticklabels=["Actual: T", "Actual: Not T"],
        annot_kws={"size": 14, "weight": "bold"},
    )
    plt.title(f"One-vs-All Confusion Matrix: Letter '{target_letter}'", fontsize=14, weight="bold", pad=12)
    plt.xlabel("Predicted Class", fontsize=12, weight="bold")
    plt.ylabel("Actual Class", fontsize=12, weight="bold")
    plt.tight_layout()
    cm_2x2_path = OUTPUT_DIR / "confusion_matrix_2x2.png"
    plt.savefig(cm_2x2_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved 2x2 confusion matrix to {cm_2x2_path}")

    # 4. Per-Class Confusion Matrix Metrics Table & CSV
    table_data = []
# Accumulates one metrics row per supported ASL letter.
    for letter in letter_labels:
# Calculates binary TP, FP, FN, and TN counts separately for this letter.
        is_true = y_true_arr == letter
# Identifies test examples whose true class equals this letter.
        is_pred = y_pred_arr == letter
# Identifies test examples whose prediction equals this letter.
        c_tp = int(np.sum(is_true & is_pred))
# Counts correct predictions for this letter.
        c_fn = int(np.sum(is_true & ~is_pred))
# Counts actual examples for this letter that the model missed.
        c_fp = int(np.sum(~is_true & is_pred))
# Counts other letters wrongly predicted as this letter.
        c_tn = int(np.sum(~is_true & ~is_pred))
# Counts examples correctly excluded from this letter.
        actual = c_tp + c_fn
# Calculates the number of actual examples belonging to this letter.
        prec = c_tp / (c_tp + c_fp) if (c_tp + c_fp) > 0 else 0.0
# Calculates precision, guarding against division by zero.
        rec = c_tp / actual if actual > 0 else 0.0
# Calculates recall, guarding against division by zero.
        f1 = (
# Calculates harmonic mean of precision and recall.
            2 * prec * rec / (prec + rec)
            if (prec + rec) > 0
            else 0.0
        )
        table_data.append(
            {
                "Letter": letter,
                "Actual (TP+FN)": actual,
                "TP": c_tp,
                "FP": c_fp,
                "FN": c_fn,
                "TN": c_tn,
                "Precision": round(prec, 4),
                "Recall": round(rec, 4),
                "F1-score": round(f1, 4),
            }
        )

    metrics_df = pd.DataFrame(table_data)
# Converts the per-letter metrics list into a structured table.
    csv_path = OUTPUT_DIR / "confusion_matrix_metrics.csv"
# Defines the CSV destination under test_outputs.
    metrics_df.to_csv(csv_path, index=False)
# Writes metric values without an extra dataframe index column.
    print(f"Saved metrics CSV to {csv_path}")

    # Render formatted table as confusion_matrix_table.png
    fig, ax = plt.subplots(figsize=(10, 11))
    ax.axis("off")
    ax.axis("tight")

    display_rows = [
# Converts stored values into display-friendly strings for the table image.
        [
            row["Letter"],
            f"{row['Actual (TP+FN)']:,}",
            f"{row['TP']:,}",
            f"{row['FP']:,}",
            f"{row['FN']:,}",
            f"{row['TN']:,}",
            f"{row['Precision']:.4f}",
            f"{row['Recall']:.4f}",
            f"{row['F1-score']:.4f}",
        ]
        for row in table_data
    ]
    table_columns = [
# Labels each column in the rendered metrics table.
        "Letter",
        "Actual (TP+FN)",
        "TP",
        "FP",
        "FN",
        "TN",
        "Precision",
        "Recall",
        "F1-score",
    ]
    table = ax.table(
# Builds the formatted table on the Matplotlib axis.
        cellText=display_rows,
        colLabels=table_columns,
        loc="center",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.15, 1.45)

    for (r_idx, c_idx), cell in table.get_celld().items():
# Styles each table header, alternate row, and cell border.
        if r_idx == 0:
            cell.set_text_props(weight="bold", color="white")
            cell.set_facecolor("#2c3e50")
        elif r_idx % 2 == 0:
            cell.set_facecolor("#f4f6f7")
        else:
            cell.set_facecolor("#ffffff")
        cell.set_edgecolor("#bdc3c7")

    plt.title(
        "Per-Class Confusion Matrix Metrics (ASL Alphabet)",
        fontsize=14,
        weight="bold",
        pad=12,
    )
    plt.tight_layout()
    table_img_path = OUTPUT_DIR / "confusion_matrix_table.png"
    plt.savefig(table_img_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved table image to {table_img_path}")

    # 5. Representative Test Predictions (show errors as well as correct results)
    sample_count = min(25, len(x_test))
# Creates at most a 5x5 grid from the available test images.
    mismatch_indices = np.flatnonzero(y_true_idx != y_pred_idx)
# Finds test examples that the model predicted incorrectly.
    correct_indices = np.flatnonzero(y_true_idx == y_pred_idx)
# Finds test examples that the model predicted correctly.
    rng = np.random.default_rng(42)
# Uses a fixed random seed so the displayed sample selection is reproducible.

    # Put up to half the available slots toward actual test errors so a small
    # preview does not hide model mistakes just because early rows are easy.
    error_count = min((sample_count + 1) // 2, len(mismatch_indices))
# Reserves up to half of the grid for visible mistakes.
    selected_errors = (
        rng.choice(mismatch_indices, size=error_count, replace=False)
        if error_count
        else np.array([], dtype=int)
    )
    correct_count = min(sample_count - error_count, len(correct_indices))
    selected_correct = (
        rng.choice(correct_indices, size=correct_count, replace=False)
        if correct_count
        else np.array([], dtype=int)
    )
    sample_indices = np.concatenate((selected_errors, selected_correct))
# Combines selected error and correct rows into one preview list.
    rng.shuffle(sample_indices)
# Randomizes preview order so errors and correct predictions are mixed.

    plt.figure(figsize=(12, 12))
# Creates a 12x12-inch canvas for a 5x5 prediction preview.
    for plot_index, test_index in enumerate(sample_indices):
# Iterates through the sampled test indexes and grid positions.
        plt.subplot(5, 5, plot_index + 1)
# Creates one subplot for each representative test image.
        # Keep the original 28x28 pixels visible without interpolation blur.
        plt.imshow(
            x_test[test_index].reshape(28, 28),
            cmap="gray",
            interpolation="nearest",
        )
        true_char = y_true_letters[test_index]
# Gets the true letter for this preview image.
        pred_char = y_pred_letters[test_index]
# Gets the predicted letter for this preview image.
        color = "green" if true_char == pred_char else "red"
# Uses green for correct predictions and red for mistakes.
        confidence = float(np.max(y_pred_probs[test_index])) * 100.0
# Converts the top predicted probability to percentage confidence.
        plt.title(
            f"True: {true_char} | Pred: {pred_char}\n"
            f"Confidence: {confidence:.1f}%",
            color=color,
            fontsize=9,
            weight="bold",
        )
        plt.axis("off")
    plt.suptitle(
        "Representative Test Predictions (errors and correct)",
        fontsize=16,
        weight="bold",
    )
    plt.tight_layout()
# Prevents subplot titles and labels from overlapping.
    sample_path = OUTPUT_DIR / "sample_predictions.png"
# Defines the image output path for representative predictions.
    plt.savefig(sample_path, dpi=300, bbox_inches="tight")
# Saves the preview at high resolution with tight layout bounds.
    plt.close()
# Releases the Matplotlib figure and memory.
    print(f"Saved sample predictions plot to {sample_path}")
# Reports that the representative prediction image was saved.


if __name__ == "__main__":
# Runs training and evaluation only when train_model.py is executed directly.
    main()
# Starts the complete model-training workflow.
