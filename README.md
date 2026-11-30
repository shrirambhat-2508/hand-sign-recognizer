# Hand Sign Recognizer 🤟

A real-time American Sign Language (ASL) letter recognition system built with a Convolutional Neural Network (CNN) and MediaPipe hand landmark detection.

## Project Structure

```
hand-sign-recognizer/
├── train_model.py        # Train the CNN on Sign Language MNIST dataset
├── live_demo.py          # Real-time webcam ASL recognition using MediaPipe
├── .gitignore
└── README.md
```

## How It Works

1. **Training (`train_model.py`)** — Trains a CNN on the Sign Language MNIST dataset (28×28 grayscale images of 24 ASL letters, A–Y excluding J and Z). Outputs training curves, confusion matrix, and sample predictions to `test_outputs/`.

2. **Live Demo (`live_demo.py`)** — Uses MediaPipe to detect hand landmarks from your webcam in real time. The detected hand region is cropped, preprocessed, and fed into the trained CNN. An 8-frame temporal consensus buffer, confidence and margin checks, and a stable-hold interval help prevent flickering. Session outputs are saved to `live_outputs/`.

## Architecture and Flow

### Training architecture

```mermaid
flowchart LR
    trainCsv["sign_mnist_train.csv"] --> load["Load, validate, normalize<br/>and encode labels"]
    testCsv["sign_mnist_test.csv"] --> load
    load --> split["Stratified 90/10<br/>train-validation split"]
    split --> cnn["CNN training<br/>augmentation + callbacks"]
    cnn --> model["sign_language_cnn.h5"]
    split --> validation["Validation evaluation"]
    cnn --> validation
    cnn --> test["Independent test evaluation"]
    testCsv --> test
    model --> test
    test --> metrics["Classification metrics<br/>and predictions"]
    validation --> curves["Training curves<br/>and fit diagnostic"]
    cnn --> curves
    metrics --> outputs["test_outputs/<br/>confusion matrices, metrics CSV,<br/>sample predictions"]
    curves --> outputs
```

### Training flow

```mermaid
flowchart TD
    start([Run train_model.py]) --> locate["Find both dataset CSV files"]
    locate --> found{Dataset files<br/>found?}
    found -- No --> error["Raise FileNotFoundError"]
    found -- Yes --> validate["Validate label and 784-pixel columns"]
    validate --> preprocess["Normalize pixels and one-hot encode labels"]
    preprocess --> split["Create stratified train and validation sets"]
    split --> build["Build and compile augmented CNN"]
    build --> fit["Train with early stopping<br/>and learning-rate reduction"]
    fit --> eval["Evaluate validation and independent test sets"]
    eval --> save["Save trained CNN"]
    save --> metrics["Predict test labels; calculate metrics"]
    metrics --> plots["Generate curves, confusion matrices,<br/>metrics table, and sample predictions"]
    plots --> done([Finish])
```

### Live-demo architecture

```mermaid
flowchart LR
    camera["Webcam"] --> frames["OpenCV frames"]
    frames --> detector["MediaPipe Hand Landmarker<br/>(hand_landmarker.task)"]
    detector --> landmarks["Hand landmarks"]
    landmarks --> crop["Crop hand; grayscale,<br/>resize to 28×28, normalize"]
    crop --> cnn["Trained CNN<br/>(sign_language_cnn.h5)"]
    cnn --> predictions["Per-frame letter,<br/>confidence, and margin"]
    predictions --> consensus["Rolling temporal consensus<br/>and stability checks"]
    consensus --> display["OpenCV annotated preview"]
    consensus --> log["Confirmed sign-event log"]
    display --> capture["Optional SPACE snapshot<br/>and crop"]
    log --> reports["On quit: CSV, text summary,<br/>and detection chart"]
    capture --> outputs["live_outputs/"]
    reports --> outputs
```

### Live-demo flow

```mermaid
flowchart TD
    start([Run live_demo.py]) --> check{"CNN and<br/>MediaPipe files exist?"}
    check -- No --> error["Raise FileNotFoundError"]
    check -- Yes --> load["Load CNN and MediaPipe landmarker"]
    load --> webcam{"Webcam opened?"}
    webcam -- No --> cameraError["Raise RuntimeError"]
    webcam -- Yes --> read["Read webcam frame"]
    read --> frame{"Frame read?"}
    frame -- No --> cleanup["Release camera and close windows"]
    frame -- Yes --> detect["Detect hand landmarks"]
    detect --> hand{"Hand detected?"}
    hand -- No --> clear["Clear temporal and stability state"]
    clear --> preview["Draw and display preview"]
    hand -- Yes --> crop["Crop and preprocess hand"]
    crop --> predict["CNN predicts letter, confidence,<br/>and confidence margin"]
    predict --> gates{"Enough recent predictions<br/>and consensus/confidence gates pass?"}
    gates -- No --> recheck["Show rechecking state;<br/>reset stable hold"]
    gates -- Yes --> hold{"Same sign held<br/>for 0.75 seconds?"}
    hold -- No --> amber["Show holding state"]
    hold -- Yes --> verified["Show verified sign;<br/>log once per stable sign"]
    recheck --> preview
    amber --> preview
    verified --> preview
    preview --> key{"Key pressed?"}
    key -- "SPACE with prediction" --> snapshot["Save frame and 28×28 crop"]
    snapshot --> continue{"Q pressed?"}
    key -- "SPACE without prediction" --> continue
    key -- "Other or no key" --> continue
    continue -- No --> read
    continue -- Yes --> cleanup
    cleanup --> report["Save session CSV, text report,<br/>and chart when detections exist"]
    report --> done([Finish])
```

## Setup

### 1. Install dependencies

```bash
pip install tensorflow mediapipe opencv-python scikit-learn matplotlib pandas numpy
```

### 2. Dataset

The Sign Language MNIST CSV files and reference images are included in the repository:
```
Sign Language Dataset/sign_mnist_train.csv
Sign Language Dataset/sign_mnist_test.csv
```
The dataset is also available from [Kaggle](https://www.kaggle.com/datasets/datamunge/sign-language-mnist).

### 3. Download the MediaPipe Hand Landmarker model

```python
import urllib.request
urllib.request.urlretrieve(
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
    "hand_landmarker.task"
)
```

### 4. Train the model

```bash
python train_model.py
```

Outputs saved to `test_outputs/`:
- `training_curves.png` — Accuracy & loss curves with overfitting diagnosis
- `confusion_matrix.png` — Full 24-class confusion matrix
- `confusion_matrix_2x2.png` — Simplified 2×2 confusion matrix
- `confusion_matrix_table.png` — Metrics table (Precision, Recall, F1)
- `confusion_matrix_metrics.csv` — Per-class metrics CSV
- `sample_predictions.png` — Sample test image predictions

The trained model is saved as `sign_language_cnn.h5` in the project root.

### 5. Run the live demo

```bash
python live_demo.py
```

| Key | Action |
|-----|--------|
| `SPACE` | Save a snapshot and the current 28×28 hand crop when a prediction is available |
| `Q` | Quit and save session reports to `live_outputs/` (if confirmed detections were logged) |

**Visual indicators:**
- 🔴 Red — No hand detected
- 🟡 Amber — Rechecking confidence
- 🟢 Green — Letter verified

## Model Architecture

| Layer | Details |
|-------|---------|
| Conv2D | 32 filters, 3×3, ReLU |
| MaxPooling2D | 2×2 |
| Conv2D | 64 filters, 3×3, ReLU |
| MaxPooling2D | 2×2 |
| Flatten | — |
| Dense | 128 units, ReLU |
| Dropout | 0.5 |
| Dense (output) | 24 units, Softmax |

**Test accuracy: ~93.8%**

## ASL Letters Supported

A B C D E F G H I K L M N O P Q R S T U V W X Y  
*(J and Z excluded — they require motion)*

## Notes

- `sign_language_cnn.h5` and `hand_landmarker.task` are **not** tracked in git (too large / auto-generated).
- A local backup of key source files is kept in `backup_working/` (also excluded from git).
