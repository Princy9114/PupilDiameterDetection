# Pupil Diameter Detection

A Windows webcam prototype that uses MediaPipe Face Landmarker to find iris landmarks. The notebook contains the regression and classification model-training workflow.

> **Measurement note:** The current script finds landmarks 468 and 473 and displays the distance between them in image pixels. This is not a calibrated pupil diameter or a physical measurement.

## What it does

- Reads frames from a webcam using OpenCV.
- Detects face landmarks with the included MediaPipe task model.
- Calculates the pixel distance between the two iris-center landmarks.
- Displays the measured pixel distance.
- Trains regression and classification models in `pupil.ipynb`.

## Project files

| File | Purpose |
| --- | --- |
| `run.py` | Webcam landmark-detection entry point |
| `pupil.ipynb` | Data preparation and model-training notebook |
| `dataset.csv` | Labeled pupil-measurement dataset used by the notebook |
| `face_landmarker_v2_with_blendshapes.task` | MediaPipe face-landmarker model |
| `regression_model.pkl` | Pretrained regression model |
| `classification_model.pkl` | Pretrained classification model |
| `label_encoder.pkl` | Maps predicted class IDs to labels |
| `requirements.txt` | Python dependencies |

The MediaPipe task file is loaded relative to `run.py`, so keep it beside the script. The `.pkl` files are outputs from the notebook; the webcam script does not currently use them because it cannot produce the same valid input features used during training.

## Setup

Use Python 3.12 on Windows, create a virtual environment, and install the dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell prevents activation, you can invoke the environment's Python directly:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Run

From the project directory:

```powershell
python run.py
```

Allow camera access when prompted. Press **q** while the video window is focused to quit. The script currently opens camera index `0` with the Windows DirectShow backend; if you have multiple cameras, change the index in `cv2.VideoCapture(0, cv2.CAP_DSHOW)` in `run.py`.

## Model and measurement limitations

- The notebook loads `dataset.csv` from the current folder, with a fallback to `/kaggle/input/pupil-dataset/dataset.csv` on Kaggle. It normalizes capitalization in the `Alignment` and `light` columns before mapping categories.
- The classifier labels are generated from thresholds on `Average` (`constricted` below 2.5, `dilated` above 4.5, otherwise `normal`). It trains on measured left/right pupil diameters plus absolute and relative asymmetry; it excludes random or unrelated context inputs. The notebook splits the original data before applying SMOTE to training data only. Rerun it to create updated model files and a held-out report.
- Because labels are defined from `Average`, model scores measure how well the classifier reproduces those thresholds; they do not establish an independent health or driver-state assessment.
- `run.py` does not display classification labels: its iris-center landmarks do not provide the separate measured pupil diameters required by the classifier. Earlier random placeholder inputs produced unreliable predictions, so live classification remains withheld until compatible measurements are available.
- The displayed distance is in pixels and changes with camera distance, resolution, and face position. It is not a calibrated pupil-size measurement.
- The current webcam measurement is the distance between iris centers, not the diameter of either pupil.
- A webcam is required. If no video appears, check Windows camera permissions, close other camera applications, and try another camera index.
