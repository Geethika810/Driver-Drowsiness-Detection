import streamlit as st
import cv2
import time
import numpy as np
import mediapipe as mp
import winsound
import threading

from streamlit_webrtc import webrtc_streamer, VideoProcessorBase


# =========================================================
# PAGE SETTINGS
# =========================================================

st.set_page_config(
    page_title="Driver Drowsiness Detection",
    page_icon="🚗",
    layout="wide"
)

st.title("🚗 Driver Drowsiness Detection System")

st.write(
    "Real-time driver monitoring using MediaPipe "
    "and Eye Aspect Ratio (EAR)."
)


# =========================================================
# SIDEBAR SETTINGS
# =========================================================

st.sidebar.header("⚙️ Detection Settings")

EAR_THRESHOLD = st.sidebar.slider(
    "EAR Threshold",
    min_value=0.15,
    max_value=0.40,
    value=0.25,
    step=0.01
)

DROWSINESS_TIME = st.sidebar.slider(
    "Drowsiness Duration",
    min_value=0.5,
    max_value=5.0,
    value=1.5,
    step=0.1
)


# =========================================================
# MEDIAPIPE
# =========================================================

MODEL_PATH = "models/face_landmarker.task"

BaseOptions = mp.tasks.BaseOptions

FaceLandmarker = mp.tasks.vision.FaceLandmarker

FaceLandmarkerOptions = (
    mp.tasks.vision.FaceLandmarkerOptions
)

VisionRunningMode = (
    mp.tasks.vision.RunningMode
)


# =========================================================
# EYE LANDMARK INDICES
# =========================================================

LEFT_EYE = [
    33,
    160,
    158,
    133,
    153,
    144
]

RIGHT_EYE = [
    362,
    385,
    387,
    263,
    373,
    380
]


# =========================================================
# EAR CALCULATION
# =========================================================

def calculate_ear(
    landmarks,
    eye_indices,
    width,
    height
):

    points = []

    for index in eye_indices:

        x = int(
            landmarks[index].x * width
        )

        y = int(
            landmarks[index].y * height
        )

        points.append(
            np.array([x, y])
        )

    p1, p2, p3, p4, p5, p6 = points

    vertical_1 = np.linalg.norm(
        p2 - p6
    )

    vertical_2 = np.linalg.norm(
        p3 - p5
    )

    horizontal = np.linalg.norm(
        p1 - p4
    )

    if horizontal == 0:
        return 0.0

    ear = (
        vertical_1 + vertical_2
    ) / (2 * horizontal)

    return ear


# =========================================================
# ALARM THREAD
# =========================================================

def alarm_loop(stop_event):

    while not stop_event.is_set():

        winsound.Beep(
            1000,
            400
        )

        if stop_event.wait(0.1):
            break

        winsound.Beep(
            1200,
            400
        )

        if stop_event.wait(0.1):
            break


# =========================================================
# VIDEO PROCESSOR
# =========================================================

class DrowsinessProcessor(VideoProcessorBase):

    def __init__(self):

        # Eye closure timer
        self.closed_start_time = None

        # Alarm control
        self.alarm_active = False

        self.alarm_stop_event = threading.Event()

        self.alarm_thread = None

        # MediaPipe timestamp
        self.timestamp = 0


        # ---------------------------------------------
        # MediaPipe Face Landmarker
        # ---------------------------------------------

        options = FaceLandmarkerOptions(

            base_options=BaseOptions(
                model_asset_path=MODEL_PATH
            ),

            running_mode=VisionRunningMode.VIDEO,

            num_faces=1
        )

        self.landmarker = (
            FaceLandmarker.create_from_options(
                options
            )
        )


    # =====================================================
    # START ALARM
    # =====================================================

    def start_alarm(self):

        if self.alarm_active:
            return

        self.alarm_active = True

        # Clear stop signal
        self.alarm_stop_event.clear()

        # Create alarm thread
        self.alarm_thread = threading.Thread(
            target=alarm_loop,
            args=(self.alarm_stop_event,),
            daemon=True
        )

        self.alarm_thread.start()


    # =====================================================
    # STOP ALARM
    # =====================================================

    def stop_alarm(self):

        if not self.alarm_active:
            return

        self.alarm_active = False

        # Tell alarm thread to stop
        self.alarm_stop_event.set()


    # =====================================================
    # PROCESS VIDEO FRAME
    # =====================================================

    def recv(self, frame):

        # Convert frame to OpenCV
        img = frame.to_ndarray(
            format="bgr24"
        )

        height, width, _ = img.shape


        # ---------------------------------------------
        # BGR → RGB
        # ---------------------------------------------

        rgb_image = cv2.cvtColor(
            img,
            cv2.COLOR_BGR2RGB
        )


        # ---------------------------------------------
        # MediaPipe image
        # ---------------------------------------------

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_image
        )


        # ---------------------------------------------
        # Timestamp
        # ---------------------------------------------

        self.timestamp += 33


        # ---------------------------------------------
        # Face detection
        # ---------------------------------------------

        result = self.landmarker.detect_for_video(
            mp_image,
            self.timestamp
        )


        # =================================================
        # DEFAULT VALUES
        # =================================================

        ear_value = 0.0

        closed_time = 0.0

        status = "DRIVER ALERT"

        status_color = (
            0,
            255,
            0
        )


        # =================================================
        # FACE DETECTED
        # =================================================

        if result.face_landmarks:

            landmarks = result.face_landmarks[0]


            # ---------------------------------------------
            # Calculate EAR
            # ---------------------------------------------

            left_ear = calculate_ear(
                landmarks,
                LEFT_EYE,
                width,
                height
            )

            right_ear = calculate_ear(
                landmarks,
                RIGHT_EYE,
                width,
                height
            )


            # Average EAR

            ear_value = (
                left_ear + right_ear
            ) / 2


            # =================================================
            # DRAW EYE LANDMARKS
            # =================================================

            for index in LEFT_EYE:

                x = int(
                    landmarks[index].x * width
                )

                y = int(
                    landmarks[index].y * height
                )

                cv2.circle(
                    img,
                    (x, y),
                    3,
                    (0, 255, 0),
                    -1
                )


            for index in RIGHT_EYE:

                x = int(
                    landmarks[index].x * width
                )

                y = int(
                    landmarks[index].y * height
                )

                cv2.circle(
                    img,
                    (x, y),
                    3,
                    (0, 255, 0),
                    -1
                )


            # =================================================
            # EYE CLOSURE DETECTION
            # =================================================

            if ear_value < EAR_THRESHOLD:

                # Start timer
                if self.closed_start_time is None:

                    self.closed_start_time = time.time()


                # Calculate duration
                closed_time = (
                    time.time()
                    - self.closed_start_time
                )


                # =================================================
                # DROWSINESS
                # =================================================

                if closed_time >= DROWSINESS_TIME:

                    status = (
                        "DROWSINESS DETECTED!"
                    )

                    status_color = (
                        0,
                        0,
                        255
                    )

                    # Start alarm
                    self.start_alarm()


                else:

                    status = "EYES CLOSED"

                    status_color = (
                        0,
                        255,
                        255
                    )


            # =================================================
            # EYES OPEN
            # =================================================

            else:

                self.closed_start_time = None

                closed_time = 0.0

                status = "DRIVER ALERT"

                status_color = (
                    0,
                    255,
                    0
                )

                # Stop alarm
                self.stop_alarm()


        # =================================================
        # FACE NOT DETECTED
        # =================================================

        else:

            status = "FACE NOT DETECTED"

            status_color = (
                255,
                165,
                0
            )

            self.closed_start_time = None

            # Stop alarm
            self.stop_alarm()


        # =================================================
        # DISPLAY EAR
        # =================================================

        cv2.putText(
            img,
            f"EAR: {ear_value:.2f}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (255, 255, 255),
            2
        )


        # =================================================
        # DISPLAY CLOSED TIME
        # =================================================

        cv2.putText(
            img,
            f"Eyes Closed: {closed_time:.1f}s",
            (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2
        )


        # =================================================
        # DISPLAY STATUS
        # =================================================

        cv2.putText(
            img,
            status,
            (20, 125),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            status_color,
            3
        )


        # =================================================
        # ALARM INDICATOR
        # =================================================

        if self.alarm_active:

            cv2.putText(
                img,
                "!!! ALARM ON !!!",
                (20, 165),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 0, 255),
                3
            )


        # =================================================
        # RETURN FRAME
        # =================================================

        return frame.from_ndarray(
            img,
            format="bgr24"
        )


# =========================================================
# LIVE CAMERA
# =========================================================

st.subheader("📷 Live Camera")

webrtc_streamer(

    key="driver-drowsiness",

    video_processor_factory=DrowsinessProcessor,

    media_stream_constraints={
        "video": True,
        "audio": False
    },

    async_processing=True
)


# =========================================================
# INFORMATION
# =========================================================

st.markdown("---")

st.subheader("🧠 How the System Works")

st.write(
    """
    The webcam captures the driver's face.

    MediaPipe detects facial landmarks.

    The system extracts eye landmarks and calculates
    the Eye Aspect Ratio (EAR).

    When the EAR falls below the threshold, the eyes
    are considered closed.

    If the eyes remain closed for the configured
    duration, drowsiness is detected and an alarm
    starts.

    When the driver opens their eyes again, the alarm
    stops automatically.
    """
)