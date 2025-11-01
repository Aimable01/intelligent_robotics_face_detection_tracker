import cv2
import time
import numpy as np
from collections import deque

# Enhanced Face Direction & Speed Tracker

# Initialize face detector
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

# Try to use a more accurate face detector if available
try:
    face_detector = cv2.FaceDetectorYN.create(
        "face_detection_yunet_2023mar.onnx",
        "",
        (320, 320),
        0.9,  # score threshold
        0.3,  # nms threshold
        5000  # top_k
    )
    print("[INFO] Using YuNet face detector for better accuracy")
    use_yunet = True
except:
    print("[INFO] YuNet not available, using Haar cascade")
    use_yunet = False

cap = cv2.VideoCapture(0)

# Set camera resolution for better detection
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

# Smoothing parameters
SMOOTHING_WINDOW = 5  # Number of frames for moving average
center_history = deque(maxlen=SMOOTHING_WINDOW)
direction_history = deque(maxlen=3)  # For direction consistency

# State variables
prev_center = None
prev_time = time.time()
direction = "Center"
speed = 0
frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# Thresholds for direction detection
DIRECTION_THRESHOLD = 15  # Minimum movement in pixels to change direction
SPEED_SMOOTHING = 0.2  # Exponential smoothing factor for speed

print("[INFO] Starting Enhanced Face Direction Tracker...")

while True:
    ret, frame = cap.read()
    if not ret:
        print("[ERROR] Camera not accessible.")
        break

    # Flip frame horizontally for mirror effect
    frame = cv2.flip(frame, 1)

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    current_time = time.time()
    dt = current_time - prev_time

    # Skip processing if time difference is too small
    if dt < 0.001:
        continue

    faces = []

    if use_yunet:
        # Use YuNet face detector (more accurate)
        faces_yunet = face_detector.detect(frame)
        if faces_yunet[1] is not None:
            for detection in faces_yunet[1]:
                x, y, w, h = int(detection[0]), int(detection[1]), int(detection[2]), int(detection[3])
                faces.append((x, y, w, h))
    else:
        # Use Haar cascade with optimized parameters
        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30),
            flags=cv2.CASCADE_SCALE_IMAGE
        )

    if len(faces) > 0:
        # Use the largest face (closest to camera)
        faces = sorted(faces, key=lambda x: x[2] * x[3], reverse=True)
        x, y, w, h = faces[0]

        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cx, cy = x + w // 2, y + h // 2
        cv2.circle(frame, (cx, cy), 4, (255, 0, 0), -1)

        # Add center to history for smoothing
        center_history.append((cx, cy))

        # Calculate smoothed center using moving average
        if len(center_history) > 0:
            smooth_cx = int(np.mean([c[0] for c in center_history]))
            smooth_cy = int(np.mean([c[1] for c in center_history]))
            cv2.circle(frame, (smooth_cx, smooth_cy), 6, (0, 0, 255), 2)

        if prev_center and len(center_history) >= 2:
            # Use smoothed positions for calculations
            dx = smooth_cx - prev_center[0]

            # Calculate raw speed
            distance = abs(dx)
            raw_speed = distance / dt

            # Apply exponential smoothing to speed
            speed = SPEED_SMOOTHING * raw_speed + (1 - SPEED_SMOOTHING) * speed

            # Determine direction with hysteresis
            if abs(dx) > DIRECTION_THRESHOLD:
                new_direction = "Right" if dx > 0 else "Left"
            else:
                new_direction = "Center"

            # Add to direction history
            direction_history.append(new_direction)

            # Use most frequent direction in history for consistency
            if len(direction_history) > 0:
                direction_counts = {}
                for d in direction_history:
                    direction_counts[d] = direction_counts.get(d, 0) + 1
                direction = max(direction_counts, key=direction_counts.get)

            prev_center = (smooth_cx, smooth_cy)
        else:
            prev_center = (smooth_cx, smooth_cy)

        prev_time = current_time

        # Draw subtle center line only
        cv2.line(frame, (frame_width // 2, 0), (frame_width // 2, frame_height), (100, 100, 100), 1)

        # Display information with clear direction indication
        direction_color = (0, 255, 0) if direction == "Center" else (
            (0, 0, 255) if direction == "Left" else (255, 0, 0))

        # Large direction text at top center
        cv2.putText(frame, f"DIRECTION: {direction.upper()}",
                    (frame_width // 2 - 150, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, direction_color, 3)

        # Speed and position info
        cv2.putText(frame, f"Speed: {speed:.1f} px/s",
                    (20, frame_height - 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

        cv2.putText(frame, f"Position: {smooth_cx}",
                    (20, frame_height - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

        # Visual direction indicator (arrow)
        if direction == "Left":
            cv2.arrowedLine(frame, (smooth_cx + 30, smooth_cy - 40), (smooth_cx, smooth_cy - 40), direction_color, 4,
                            tipLength=0.5)
        elif direction == "Right":
            cv2.arrowedLine(frame, (smooth_cx - 30, smooth_cy - 40), (smooth_cx, smooth_cy - 40), direction_color, 4,
                            tipLength=0.5)
        else:  # Center
            cv2.circle(frame, (smooth_cx, smooth_cy - 40), 15, direction_color, 3)

    else:
        # No face detected
        direction_history.clear()
        center_history.clear()
        prev_center = None
        speed = 0
        direction = "No Face"

        cv2.putText(frame, "NO FACE DETECTED",
                    (frame_width // 2 - 150, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)

    cv2.imshow("Enhanced Face Direction Tracker", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        print("[INFO] Exiting...")
        break

cap.release()
cv2.destroyAllWindows()