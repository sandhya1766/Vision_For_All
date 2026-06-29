import cv2
import numpy as np


def capture_frame_from_webcam(camera_index: int = 0):
    """Capture a single frame from webcam. Returns (success, frame)."""
    cap = cv2.VideoCapture(camera_index)
    success, frame = cap.read()
    cap.release()
    return success, frame


def live_camera_loop(process_fn, display: bool = True) -> None:
    """
    Run a live camera loop. process_fn is called on each frame.
    Press 'q' to quit.
    """
    cap = cv2.VideoCapture(0)
    print("Live camera started. Press 'q' to quit.")
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        result_frame = process_fn(frame)
        if display:
            cv2.imshow("Vision For All - Live Braille Reader", result_frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()
