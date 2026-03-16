import cv2
import dlib


class FaceMeshDetector:

    def __init__(self):

        self.detector = dlib.get_frontal_face_detector()

        self.predictor = dlib.shape_predictor(
            "shape_predictor_68_face_landmarks.dat"
        )


    def detect(self, frame):

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        faces = self.detector(gray)

        results = []

        for face in faces:

            landmarks = self.predictor(gray, face)

            points = []

            for i in range(68):

                x = landmarks.part(i).x
                y = landmarks.part(i).y

                points.append((x, y))

            results.append(points)

        return results