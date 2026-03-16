import cv2
import numpy as np


LEFT_EYE = [36, 37, 38, 39, 40, 41]
RIGHT_EYE = [42, 43, 44, 45, 46, 47]


class EyeTracker:

    def get_eye_region(self, frame, landmarks, eye_indices):

        points = []

        for idx in eye_indices:

            x, y = landmarks[idx]

            points.append((x, y))

        points = np.array(points)

        x, y, w, h = cv2.boundingRect(points)

        eye = frame[y:y+h, x:x+w]

        return eye