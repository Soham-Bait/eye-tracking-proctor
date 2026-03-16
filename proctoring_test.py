import cv2

from camera import Camera
from face_mesh import FaceMeshDetector
from eye_tracker import EyeTracker, LEFT_EYE
from gaze_estimator import GazeEstimator
from proctor_monitor import ProctorMonitor


camera = Camera()
detector = FaceMeshDetector()
tracker = EyeTracker()
gaze = GazeEstimator()
monitor = ProctorMonitor()

frame_count = 0


while True:

    frame = camera.get_frame()

    if frame is None:
        break

    # Resize frame for consistent UI
    frame = cv2.resize(frame, (960, 720))

    frame_count += 1

    # Skip frames to reduce computation
    if frame_count % 3 != 0:

        cv2.imshow("Proctor Monitor", frame)

        if cv2.waitKey(1) & 0xFF == 27:
            break

        continue


    results = detector.detect(frame)

    if results.face_landmarks:

        for face_landmarks in results.face_landmarks:

            eye = tracker.get_eye_region(
                frame,
                face_landmarks,
                LEFT_EYE
            )

            if eye.size != 0:

                direction = gaze.estimate(eye)

                alert = monitor.check_attention(direction)

                # ---- STATUS TEXT ----
                cv2.putText(
                    frame,
                    f"Gaze: {direction}",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (0,255,0),
                    2
                )

                cv2.putText(
                    frame,
                    "Status: ATTENTIVE",
                    (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (0,255,0),
                    2
                )

                # ---- ALERT ----
                if alert:

                    cv2.putText(
                        frame,
                        "WARNING: LOOK AT THE SCREEN",
                        (20, 130),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.9,
                        (0,0,255),
                        2
                    )

    else:

        cv2.putText(
            frame,
            "NO FACE DETECTED",
            (20,40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0,0,255),
            2
        )

    cv2.imshow("Proctor Monitor", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break


camera.release()