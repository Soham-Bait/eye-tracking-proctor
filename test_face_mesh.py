import cv2
from camera import Camera
from face_mesh import FaceMeshDetector


camera = Camera()
detector = FaceMeshDetector()

# Create resizable window
cv2.namedWindow("Face Landmarks Test", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Face Landmarks Test", 900, 700)

while True:

    frame = camera.get_frame()

    if frame is None:
        break

    results = detector.detect(frame)

    if results.face_landmarks:

        h, w, _ = frame.shape

        for face_landmarks in results.face_landmarks:

            for landmark in face_landmarks:

                x = int(landmark.x * w)
                y = int(landmark.y * h)

                cv2.circle(frame, (x, y), 1, (0,255,0), -1)

    cv2.imshow("Face Landmarks Test", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break


camera.release()