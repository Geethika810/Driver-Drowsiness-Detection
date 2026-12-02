import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# --------------------------------------------------
# 1. Load the MediaPipe Face Landmarker model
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
# 2. Open the laptop camera
# --------------------------------------------------

camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("Error: Could not access the camera")
    exit()

print("Face landmark detection started!")
print("Press Q to quit.")


# --------------------------------------------------
# 3. Process the camera frames
# --------------------------------------------------

frame_timestamp = 0

while True:

    success, frame = camera.read()

    if not success:
        print("Could not read frame")
        break

    # OpenCV uses BGR.
    # MediaPipe expects RGB.
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Convert OpenCV image to MediaPipe Image
    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb_frame
    )

    # Detect facial landmarks
    result = landmarker.detect_for_video(
        mp_image,
        frame_timestamp
    )

    frame_timestamp += 1

    # --------------------------------------------------
    # 4. Draw facial landmarks
    # --------------------------------------------------

    if result.face_landmarks:

        for face_landmarks in result.face_landmarks:

            height, width, _ = frame.shape

            for landmark in face_landmarks:

                x = int(landmark.x * width)
                y = int(landmark.y * height)

                cv2.circle(
                    frame,
                    (x, y),
                    1,
                    (0, 255, 0),
                    -1
                )

    # Display the result
    cv2.imshow(
        "Driver Drowsiness - Face Landmarks",
        frame
    )

    # Press Q to quit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


# --------------------------------------------------
# 5. Release resources
# --------------------------------------------------

camera.release()
cv2.destroyAllWindows()

landmarker.close()

print("Face landmark detection stopped.")