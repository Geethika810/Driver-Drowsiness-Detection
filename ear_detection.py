import cv2
import mediapipe as mp
import numpy as np

from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# --------------------------------------------------
# 1. Load MediaPipe Face Landmarker
# --------------------------------------------------

model_path = "models/face_landmarker.task"

base_options = python.BaseOptions(
    model_asset_path=model_path
)

options = vision.FaceLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_faces=1
)

landmarker = vision.FaceLandmarker.create_from_options(options)


# --------------------------------------------------
# 2. Eye landmark indices
# --------------------------------------------------

LEFT_EYE = [33, 160, 158, 133, 153, 144]

RIGHT_EYE = [362, 385, 387, 263, 373, 380]


# --------------------------------------------------
# 3. Function to calculate EAR
# --------------------------------------------------

def calculate_ear(eye_points):

    # Convert points to NumPy array
    points = np.array(eye_points)

    # Vertical distance 1
    vertical_1 = np.linalg.norm(
        points[1] - points[5]
    )

    # Vertical distance 2
    vertical_2 = np.linalg.norm(
        points[2] - points[4]
    )

    # Horizontal distance
    horizontal = np.linalg.norm(
        points[0] - points[3]
    )

    # EAR formula
    ear = (
        vertical_1 + vertical_2
    ) / (2.0 * horizontal)

    return ear


# --------------------------------------------------
# 4. Open webcam
# --------------------------------------------------

camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("Error: Could not access camera")
    exit()

print("EAR detection started!")
print("Press Q to quit.")


frame_timestamp = 0


# --------------------------------------------------
# 5. Process video
# --------------------------------------------------

while True:

    success, frame = camera.read()

    if not success:
        print("Could not read frame")
        break

    # Convert BGR → RGB
    rgb_frame = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    # Convert to MediaPipe image
    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb_frame
    )

    # Detect landmarks
    result = landmarker.detect_for_video(
        mp_image,
        frame_timestamp
    )

    frame_timestamp += 1

    # --------------------------------------------------
    # 6. Calculate EAR
    # --------------------------------------------------

    if result.face_landmarks:

        face_landmarks = result.face_landmarks[0]

        height, width, _ = frame.shape

        left_points = []
        right_points = []

        # Get left eye coordinates
        for index in LEFT_EYE:

            landmark = face_landmarks[index]

            x = landmark.x * width
            y = landmark.y * height

            left_points.append([x, y])

        # Get right eye coordinates
        for index in RIGHT_EYE:

            landmark = face_landmarks[index]

            x = landmark.x * width
            y = landmark.y * height

            right_points.append([x, y])

        # Calculate EAR
        left_ear = calculate_ear(left_points)
        right_ear = calculate_ear(right_points)

        # Average EAR
        average_ear = (
            left_ear + right_ear
        ) / 2.0

        # --------------------------------------------------
        # 7. Display EAR
        # --------------------------------------------------

        cv2.putText(
            frame,
            f"Left EAR: {left_ear:.2f}",
            (30, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"Right EAR: {right_ear:.2f}",
            (30, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"Average EAR: {average_ear:.2f}",
            (30, 100),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

    # Display camera
    cv2.imshow(
        "Driver Drowsiness - EAR Detection",
        frame
    )

    # Press Q to quit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


# --------------------------------------------------
# 8. Clean up
# --------------------------------------------------

camera.release()
cv2.destroyAllWindows()

landmarker.close()

print("EAR detection stopped.")