import cv2
import mediapipe as mp
import numpy as np
import time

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
# 3. Settings
# --------------------------------------------------

EAR_THRESHOLD = 0.25

# Eyes must remain closed for this many seconds
DROWSINESS_TIME = 1.5

# Stores the time when eyes first became closed
eyes_closed_start = None


# --------------------------------------------------
# 4. Calculate EAR
# --------------------------------------------------

def calculate_ear(eye_points):

    points = np.array(eye_points)

    vertical_1 = np.linalg.norm(
        points[1] - points[5]
    )

    vertical_2 = np.linalg.norm(
        points[2] - points[4]
    )

    horizontal = np.linalg.norm(
        points[0] - points[3]
    )

    ear = (
        vertical_1 + vertical_2
    ) / (2.0 * horizontal)

    return ear


# --------------------------------------------------
# 5. Open camera
# --------------------------------------------------

camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("Error: Could not access camera")
    exit()

print("Time-based drowsiness detection started!")
print("Press Q to quit.")

frame_timestamp = 0


# --------------------------------------------------
# 6. Main loop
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

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb_frame
    )

    # Detect face landmarks
    result = landmarker.detect_for_video(
        mp_image,
        frame_timestamp
    )

    frame_timestamp += 1


    # --------------------------------------------------
    # 7. Process detected face
    # --------------------------------------------------

    if result.face_landmarks:

        face_landmarks = result.face_landmarks[0]

        height, width, _ = frame.shape

        left_points = []
        right_points = []


        # Left eye
        for index in LEFT_EYE:

            landmark = face_landmarks[index]

            x = landmark.x * width
            y = landmark.y * height

            left_points.append([x, y])


        # Right eye
        for index in RIGHT_EYE:

            landmark = face_landmarks[index]

            x = landmark.x * width
            y = landmark.y * height

            right_points.append([x, y])


        # Calculate EAR
        left_ear = calculate_ear(left_points)
        right_ear = calculate_ear(right_points)

        average_ear = (
            left_ear + right_ear
        ) / 2.0


        # --------------------------------------------------
        # 8. Time-based drowsiness detection
        # --------------------------------------------------

        current_time = time.time()


        if average_ear < EAR_THRESHOLD:

            # Eyes have just become closed
            if eyes_closed_start is None:

                eyes_closed_start = current_time

            # Calculate how long eyes have been closed
            closed_duration = (
                current_time - eyes_closed_start
            )

        else:

            # Eyes opened again
            eyes_closed_start = None
            closed_duration = 0


        # --------------------------------------------------
        # 9. Determine status
        # --------------------------------------------------

        if closed_duration >= DROWSINESS_TIME:

            status = "DROWSINESS DETECTED!"

        elif closed_duration > 0:

            status = "EYES CLOSED"

        else:

            status = "ALERT"


        # --------------------------------------------------
        # 10. Display information
        # --------------------------------------------------

        cv2.putText(
            frame,
            f"EAR: {average_ear:.2f}",
            (30, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2
        )

        cv2.putText(
            frame,
            f"Closed: {closed_duration:.1f} sec",
            (30, 75),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        cv2.putText(
            frame,
            f"Status: {status}",
            (30, 115),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2
        )


    # Display camera
    cv2.imshow(
        "Driver Drowsiness Detection",
        frame
    )


    # Press Q to quit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


# --------------------------------------------------
# 11. Clean up
# --------------------------------------------------

camera.release()
cv2.destroyAllWindows()

landmarker.close()

print("Drowsiness detection stopped.")