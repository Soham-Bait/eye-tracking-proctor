import cv2
import numpy as np


LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]


class EyeTracker:

    def get_eye_region(self, frame, landmarks, eye_indices):

        h, w, _ = frame.shape

        points = []

        for idx in eye_indices:
            x = int(landmarks[idx].x * w)
            y = int(landmarks[idx].y * h)
            points.append((x, y))

        points = np.array(points)

        x, y, w, h = cv2.boundingRect(points)

        eye = frame[y:y+h, x:x+w]

        return eye