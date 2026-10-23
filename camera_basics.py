import cv2
import time
from pathlib import Path

import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

#finding the model
model_path = (Path(__file__).resolve().parent/ "Models" / "hand_landmarker.task")
#how to run the model
options = vision.HandLandmarkerOptions(base_options=python.BaseOptions(model_asset_path=str(model_path)),
    running_mode=vision.RunningMode.VIDEO,num_hands=2
)

landmarker = vision.HandLandmarker.create_from_options(options)
last_timestamp = -1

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
        for points in hand:
            x = int(points.x * width)
            y = int(points.y * height)

            cv2.circle(frame, (x,y),4,(0,255,255), -1)


    left = width//4
    right = width *3 // 4
    top = height // 6
    bottom = height *5//6

    cv2.rectangle(frame, (left, top), (right, bottom), (0,0,255),3)  #creates a red border (point1, point 2, color, thickness)
    cv2.circle(frame, (width//2, height//2), 5, (0, 255, 0), -1) #tiny circle
    cv2.putText(frame, "put your hand here",  (left, top - 15),cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255),1, cv2.LINE_AA)

 #creates a green border (point1, point 2, color, thickness)
    cv2.imshow("My camera", frame)
    key = cv2.waitKey(1)

    if key == ord("q"):
        break




camera.release() #closes connects and frees webcam
landmarker.close()
cv2.destroyAllWindows() #closes window