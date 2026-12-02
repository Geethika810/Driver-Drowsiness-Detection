import cv2
import mediapipe as mp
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

# Six important points for the left eye
LEFT_EYE = [33, 160, 158, 133, 153, 144]

# Six important points for the right eye
RIGHT_EYE = [362, 385, 387, 263, 373, 380]


# --------------------------------------------------
# 3. Open webcam
# --------------------------------------------------

camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("Error: Could not access camera")
    exit()

print("Eye landmark detection started!")
print("Press Q to quit.")


# --------------------------------------------------
# 4. Process video
# --------------------------------------------------

frame_timestamp = 0

while True:

    success, frame = camera.read()

    if not success:
        print("Could not read frame")
        break

    # OpenCV → BGR
    # MediaPipe → RGB
    rgb_frame = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    # Convert to MediaPipe image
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
    # 5. Draw eye landmarks
    # --------------------------------------------------

    if result.face_landmarks:

        face_landmarks = result.face_landmarks[0]

        height, width, _ = frame.shape

        # Draw left eye points
        for index in LEFT_EYE:

            landmark = face_landmarks[index]

            x = int(landmark.x * width)
            y = int(landmark.y * height)

            cv2.circle(
                frame,
                (x, y),
                4,
                (0, 255, 0),
                -1
            )

        # Draw right eye points
        for index in RIGHT_EYE:

            landmark = face_landmarks[index]

            x = int(landmark.x * width)
            y = int(landmark.y * height)

            cv2.circle(
                frame,
                (x, y),
                4,
                (0, 255, 0),
                -1
            )

    # Display
    cv2.imshow(
        "Driver Drowsiness - Eye Landmarks",
        frame
    )

    # Press Q to quit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


# --------------------------------------------------
# 6. Release resources
# --------------------------------------------------

camera.release()
cv2.destroyAllWindows()

landmarker.close()

print("Eye landmark detection stopped.")