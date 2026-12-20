import cv2
import numpy as np
import time
from pathlib import Path
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

PROJECT_DIR = Path(__file__).resolve().parent

# MediaPipe setup
BaseOptions = mp.tasks.BaseOptions
FaceLandmarker = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = FaceLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path=str(PROJECT_DIR / "face_landmarker_v2_with_blendshapes.task")
    ),
    running_mode=VisionRunningMode.VIDEO
)

# Start video capture
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

with FaceLandmarker.create_from_options(options) as landmarker:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print("Failed to capture video frame.")
            break

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        timestamp = int(time.time() * 1000)

        results = landmarker.detect_for_video(mp_image, timestamp)

        if results.face_landmarks and len(results.face_landmarks) > 0:
            landmarks = results.face_landmarks[0]

            if len(landmarks) > 473:
                # Get iris-center landmarks
                left_pupil = landmarks[468]
                right_pupil = landmarks[473]

                # Convert to pixel coordinates
                left_x, left_y = int(left_pupil.x * frame.shape[1]), int(left_pupil.y * frame.shape[0])
                right_x, right_y = int(right_pupil.x * frame.shape[1]), int(right_pupil.y * frame.shape[0])

                iris_center_distance = np.linalg.norm(
                    [left_x - right_x, left_y - right_y]
                )

                # Display info
                cv2.putText(
                    frame,
                    f"Iris-center distance: {iris_center_distance:.2f} px",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2,
                )
                cv2.putText(
                    frame,
                    "Classification unavailable: valid input features required",
                    (20, 70),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 255),
                    2,
                )

                # Draw circles
                cv2.circle(frame, (left_x, left_y), 3, (255, 0, 0), -1)
                cv2.circle(frame, (right_x, right_y), 3, (0, 0, 255), -1)
            else:
                print("⚠️ Not enough landmarks detected.")
        else:
            print("⚠️ No face or landmarks found.")

        cv2.imshow("Pupil Diameter Detection", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()