import cv2

# Open the laptop webcam
camera = cv2.VideoCapture(0)

# Check whether the camera opened successfully
if not camera.isOpened():
    print("Error: Could not access the camera")
    exit()

print("Camera started successfully!")
print("Press Q to quit.")

while True:

    # Capture one frame
    success, frame = camera.read()

    # Check if frame was captured
    if not success:
        print("Error: Could not read frame")
        break

    # Display the frame
    cv2.imshow("Driver Drowsiness Detection - Camera Test", frame)

    # Press Q to stop
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release the camera
camera.release()

# Close all OpenCV windows
cv2.destroyAllWindows()

print("Camera stopped.")