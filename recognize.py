import cv2
import time
from pathlib import Path

import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

import csv
import math

import joblib;

MAX_DIST = 1.0

#finding the model
model_path = (Path(__file__).resolve().parent/ "Models" / "hand_landmarker.task")
#how to run the model
options = vision.HandLandmarkerOptions(base_options=python.BaseOptions(model_asset_path=str(model_path)),
    running_mode=vision.RunningMode.VIDEO,num_hands=2
)

landmarker = vision.HandLandmarker.create_from_options(options)
last_timestamp = -1

labels = {
    1 : "Infinite Void",
    2 : "Malevolent Shrine",
    3 : "thumbs up",
    4 : "thumbs down",
}
data_folder = Path(__file__).resolve().parent / "data"
data_folder.mkdir(exist_ok=True)
csv_path = data_folder / "sample.csv"


feature_names = [
    f"hand{hand_num}_point{point_num}_{axis}"
    for hand_num in (1,2)
    for point_num in range(21)
    for axis in ("x","y","z")
    
]
csv_header = (
    ["label", "hand1_present"]
    + feature_names[:63]
    + ["hand2_present"]
    + feature_names[63:]
)

def hand_features(hand):
    wrist = hand[0]
    middle_base = hand[9]

    #everyones ands are different size so use scale for accuracy
    scale = math.hypot(middle_base.x - wrist.x, middle_base.y - wrist.y)

    if scale < .00001:
        return None
    features = []
    for point in hand:
        features.extend([(point.x - wrist.x)/scale,(point.y - wrist.y)/scale,(point.z - wrist.z)/scale, ])
    return features




root = Path(__file__).resolve().parent
classifier = joblib.load(root / "Models" / "sign_classifier.joblib")

image_files = {
    "Infinite Void": "Gojo_Domain.gif",
    "Malevolent Shrine": "Sukuna_Domain.gif",
    "thumbs down": "thumbs-down.jpg",
    "thumbs up": "thumbs-up.jpg",
}

pictures = {}
for label, filename in image_files.items():
    path = root / "images" / filename
    picture = cv2.imread(str(path))
    if picture is None:
        raise FileNotFoundError(f"Couldn't read this picture: {path}")
    pictures[label] = picture
camera = cv2.VideoCapture(0) #stores camera connect. 0 is usually default. My webcam unfortunately does not work



print(camera.isOpened()) #returns True if camera opened false otherwise
while True:
    success, frame = camera.read() #(bool, captured image)

    if not success:
        print("Could not capture frame.")
        break
    frame = cv2.flip(frame, 1)

    height, width = frame.shape[:2]
    #convert Open CV's BGR colors into RGB for MediaPipe
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

    #VIDEO mode needs increasing timestamps in milliseconds.
    timestamp_ms = max(last_timestamp + 1,time.monotonic_ns() // 1_000_000)  
    last_timestamp = timestamp_ms
    result = landmarker.detect_for_video(mp_image, timestamp_ms)

    for hand in result.hand_landmarks:
        points = []
        #connvert the landmarks into pixel coordinates
        for landmark in hand:
            x = int(landmark.x * width)
            y = int(landmark.y * height)
            points.append((x,y))
        #draws the lines(connection) between the joints
        for connection in vision.HandLandmarksConnections.HAND_CONNECTIONS:
            start = points[connection.start]
            end = points[connection.end]

            cv2.line(frame, start, end, (0, 255,0),2)

        for index, position in enumerate(points):
            color = (0, 255, 255)

            if index == 4:
                color = (0, 0, 255)  # Highlight the thumb tip.

            cv2.circle(frame, position, 5, color, -1)

            cv2.putText(
            frame, str(index), position,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4, (255, 255, 255), 1, cv2.LINE_AA
        )
        thumb_tip = hand[4]

        thumb_x = int(thumb_tip.x * width)
        thumb_y = int(thumb_tip.y * height)


       # 1. Put the hands in the same left-to-right order used during training.
    hands = sorted(
        result.hand_landmarks,
        key=lambda hand: sum(point.x for point in hand) / len(hand)
    )

    # 2. Build one sample for this frame.
    predicted_label = None
    if hands:
        slots = [hand_features(hand) for hand in hands]

        if all(features is not None for features in slots):
            row = []
            for features in slots:
                row.append(1)          # This hand is present.
                row.extend(features)   # Its 63 landmark measurements.

            if len(slots) == 1:
                row.append(0)          # Second hand is absent.
                row.extend([0.0] * 63)

            candidate = classifier.predict([row])[0]

            # Find the three training poses closest to this live pose
            distance, filler = classifier.kneighbors([row], n_neighbors=3)
            third_dist = distance[0][-1]

            #1.0 means all 3 neighbors voted the same
            votes = classifier.predict_proba([row])[0]
            agree = votes.max()
            expected_hands = 2 if candidate == "Malevolent Shrine" else 1
            if (len(hands) == expected_hands and agree == 1.0 and third_dist <= MAX_DIST):
                predicted_label = candidate
            #temp figure out max distance
            cv2.putText(frame, f"{candidate} | distance: {third_dist:.2f}/{MAX_DIST:.2f}"
                        f"Vote: {agree:.2f} Hands OK: {expected_hands} ",
                        (10, height - 15), cv2.FONT_HERSHEY_SIMPLEX,
                        0.45, (255, 255, 255), 1, cv2.LINE_AA)


    # 3. Use the predicted label to choose and draw its picture.
    if predicted_label is not None:
        picture = pictures[predicted_label]
        pic_h, pic_w = picture.shape[:2]

        scale = min((width / 3) / pic_w, (height / 3) / pic_h)
        w = max(1, int(pic_w * scale))
        h = max(1, int(pic_h * scale))
        frame[0:h, width - w:width] = cv2.resize(picture, (w, h))

    status = predicted_label if predicted_label is not None else "Make a hand sign"
    cv2.putText(frame, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (0, 255, 255), 2, cv2.LINE_AA)

    cv2.imshow("My camera", frame)
    if cv2.waitKey(1) == ord("q"):
        break





camera.release() #closes connects and frees webcam
landmarker.close()
cv2.destroyAllWindows() #closes window