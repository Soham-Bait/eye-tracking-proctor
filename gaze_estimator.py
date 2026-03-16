import cv2
import numpy as np


class GazeEstimator:

    def estimate(self, eye_frame):

        if eye_frame is None or eye_frame.size == 0:
            return "unknown"

        gray = cv2.cvtColor(eye_frame, cv2.COLOR_BGR2GRAY)

        gray = cv2.GaussianBlur(gray, (7,7), 0)

        _, thresh = cv2.threshold(gray, 50, 255, cv2.THRESH_BINARY_INV)

        contours, _ = cv2.findContours(
            thresh,
            cv2.RETR_TREE,
            cv2.CHAIN_APPROX_SIMPLE
        )

        if len(contours) == 0:
            return "unknown"

        contour = max(contours, key=cv2.contourArea)

        x, y, w, h = cv2.boundingRect(contour)

        pupil_center = x + w/2

        ratio = pupil_center / eye_frame.shape[1]

        if ratio < 0.35:
            return "LEFT"

        elif ratio > 0.65:
            return "RIGHT"

        else:
            return "CENTER"
        