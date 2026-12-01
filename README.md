# Hand Sign Tracker

A real-time computer vision project that recognizes hand signs from a webcam and displays a matching image over the video feed. It combines MediaPipe hand tracking with a custom k-nearest neighbors classifier trained on collected hand poses.

The supported signs include two poses inspired by *Jujutsu Kaisen*, Gojo and Sukuna domain hand signs, along with thumbs up and thumbs down.

## Features

- Track up to two hands and draw their landmarks, connections, and point numbers.
- Collect labeled pose samples using keyboard controls or a three-second timer.
- Train and evaluate a classifier on your own landmark data.
- Recognize signs live and display a corresponding image in the upper-right corner.
- Reject predictions that fail hand-count, neighbor-agreement, or distance checks.

## Supported signs

| Collection key | Sign | Required hands | Display image |
| --- | --- | --- | --- |
| `1` | Infinite Void | 1 | `images/Gojo_Domain.gif` |
| `2` | Malevolent Shrine | 2 | `images/Sukuna_Domain.gif` |
| `3` | thumbs up | 1 | `images/thumbs-up.jpg` |
| `4` | thumbs down | 1 | `images/thumbs-down.jpg` |

## Tech stack

- **Python** for data collection, training, and recognition.
- **OpenCV** for webcam capture, drawing, and image overlays.
- **MediaPipe Tasks** for hand landmark detection and tracking.
- **scikit-learn** for the k-nearest neighbors classifier and evaluation.
- **Joblib** for saving and loading the trained classifier.

## Setup

The project's existing environment uses Python 3.12. Run these commands in PowerShell from the project folder:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

These commands call the virtual environment directly, so activation is optional.

Before running the camera scripts, make sure these files are present:

- `Models/hand_landmarker.task`: the pretrained MediaPipe hand landmark model. If missing, obtain the model through the [official MediaPipe Hand Landmarker guide](https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker) and save it at this exact path.
- `Models/sign_classifier.joblib`: the project's trained sign classifier. Use the included file or generate it with `train.py`.
- The four image files listed in the supported-signs table.

The scripts load these files locally; they do not download missing assets automatically.

## Quick test: run recognize.py

Just want to try it? After completing the setup above, run `recognize.py` with the included trained classifier. You do not need to collect samples or run `train.py` first.

Open PowerShell in the project folder and run:

```powershell
.\.venv\Scripts\python.exe recognize.py
```

Make one of the supported signs in front of the camera. The preview mirrors the video, draws the hand landmarks, and shows an image when a prediction passes the acceptance checks. The bottom of the preview displays the candidate label, neighbor distance, vote agreement, and expected hand count.

Focus the preview window and press lowercase **Q** to quit.

## Collect training samples

```powershell
.\.venv\Scripts\python.exe camera_basics.py
```

With the preview window focused:

1. Press **1–4** to select a sign label.
2. Make the selected sign with the required number of hands visible.
3. Press **S** to save the current pose, or **T** to start a three-second countdown and save one pose when it finishes.
4. Repeat with varied hand positions, distances, and angles.
5. Press lowercase **Q** to quit.

Each successful capture appends a row to `data/sample.csv`. A capture is skipped if the number of visible hands is wrong or the pose cannot be measured. Collection saves landmark measurements and labels, rather than camera images.

Collect multiple examples of every class. Keep your full hands visible and aim for a balanced dataset.

## Train the classifier

```powershell
.\.venv\Scripts\python.exe train.py
```

The training script:

1. Reads `data/sample.csv` and checks that each sample has 129 columns.
2. Uses a stratified 75% training / 25% test split with `random_state=42`.
3. Trains a `KNeighborsClassifier` with three neighbors.
4. Prints a confusion matrix and the number of correct test predictions.
5. Fits the classifier again on the complete dataset and saves it to `Models/sign_classifier.joblib`, replacing the previous model.

`data/test.csv` is not used by the current training script. The test examples come from the split of `sample.csv`.

## How it works

```text
Webcam frame → MediaPipe landmarks → Normalized pose features
             → KNN classification → Acceptance checks → Image overlay
```

MediaPipe returns 21 landmarks per detected hand. For each landmark, the project subtracts the wrist position and divides the coordinates by the 2D distance between the wrist and the base of the middle finger. This makes the features relative to the wrist and reduces the effect of changes in hand size within the frame.

Hands are sorted from left to right in the mirrored frame. Each hand occupies a slot with one presence flag and 63 coordinate values. A missing second hand is represented by a zero flag and 63 zeros, giving every frame **128 numeric features**. The CSV adds a label column for a total of **129 columns**.

During live recognition, an image appears only when:

- The detected hand count matches the predicted sign.
- All three nearest neighbors agree on the label.
- The distance to the third neighbor is at most `MAX_DIST`, currently `1.0` in `recognize.py`.

These checks reduce unwanted matches, but do not guarantee that a prediction is correct.

## Project structure

```text
hand-sign-tracker/
├── camera_basics.py          # Collect labeled landmark samples
├── find_camera.py            # Test camera indexes 0 through 4
├── recognize.py              # Live classification and image overlays
├── train.py                  # Evaluate, train, and save the classifier
├── requirements.txt
├── Models/
│   ├── hand_landmarker.task  # Pretrained hand landmark model
│   └── sign_classifier.joblib
├── data/
│   ├── sample.csv            # Training and evaluation source data
│   └── test.csv              # Not read by the current scripts
└── images/
    ├── Gojo_Domain.gif
    ├── Sukuna_Domain.gif
    ├── thumbs-up.jpg
    └── thumbs-down.jpg
```

## Troubleshooting

**The wrong camera opens, or no frames appear**

```powershell
.\.venv\Scripts\python.exe find_camera.py
```

This prints the camera indexes that return a frame. Both `camera_basics.py` and `recognize.py` currently use `cv2.VideoCapture(0)`. Change that number in each script to the working index. There is no command-line camera option yet. If Camo opens, it is being exposed as a camera device; choose the physical webcam's working index when it is available. Close other apps using the camera and check that the webcam is connected and enabled.

**A model or image cannot be loaded**

Check the filenames and folder structure above. Run `train.py` if the classifier is missing. The scripts resolve asset paths relative to their own location.

**Training fails during the stratified split**

Collect more examples for each sign. Each class needs enough samples for both the training and test portions; one example per class is insufficient.

**A sign is detected but no image appears**

Check the diagnostic text at the bottom of the preview. The hand count, unanimous vote, and distance threshold must all pass. Add more varied training examples and retrain. You can adjust `MAX_DIST` in `recognize.py`; increasing it also permits less similar poses.

## Current limitations

- Recognition covers the four configured static signs; it is not a general sign-language translator.
- Feature normalization does not remove hand rotation or differences in camera viewpoint.
- Predictions are evaluated frame by frame, so the overlay can flicker without temporal smoothing.
- GIF files are loaded with `cv2.imread` and shown as still images; animated playback is not implemented.
- A random split of similar captured poses may overestimate performance on new users or recording sessions. Use separately collected data to assess generalization.
- Dependencies in `requirements.txt` are not pinned to specific versions.
