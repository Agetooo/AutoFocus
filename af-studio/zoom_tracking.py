"""Register live frames to the fixed frame captured when tracking starts."""

from zoom_roi import matrix_for, project_lanes, project_with_matrix
from functools import lru_cache


class LensPositionTracker:
    """Project reference ROIs after two matching lens position readings."""

    def __init__(self, profile, calibration, read_position):
        self.profile = profile
        self.calibration = calibration
        self.read_position = read_position
        self.previous = None
        if calibration.get("mode") == "mock" or not calibration.get("validation"):
            raise ValueError("Select a measured and validated zoom calibration")
        grid = profile["grid"]
        matrix_for(calibration, calibration["reference_zoom"], (grid["width"], grid["height"]),
                   profile.get("zoom_calibration_mode", calibration["mode"]))

    def update(self, _image):
        position = int(self.read_position())
        if position != self.previous:
            self.previous = position
            raise ValueError(f"Zoom {position} · waiting for position to stabilize")
        return self.project(position), position

    @lru_cache(maxsize=128)
    def project(self, position):
        return project_lanes(self.profile, self.calibration, position, self.calibration["mode"])

    def require_position(self, expected):
        actual = int(self.read_position())
        if actual != expected:
            raise ValueError(f"Zoom moved from {expected} to {actual} during autofocus")


class LiveZoomTracker:
    def __init__(self, profile, image):
        import cv2
        import numpy as np

        self.cv = cv2
        self.np = np
        self.profile = profile
        self.size = (800, max(1, round(800 * image.height / image.width)))
        self.detector = cv2.SIFT_create(1400)
        self.matcher = cv2.BFMatcher()
        self.reference, self.descriptors = self.features(image)
        if self.descriptors is None or len(self.reference) < 30:
            raise ValueError("Choose a reference frame with more stationary detail")

    def features(self, image):
        gray = self.np.asarray(image.convert("L").resize(self.size))
        return self.detector.detectAndCompute(gray, None)

    def estimate(self, image):
        cv, np = self.cv, self.np
        current, descriptors = self.features(image)
        if descriptors is None or len(current) < 2:
            raise ValueError("Insufficient image detail")
        pairs = self.matcher.knnMatch(self.descriptors, descriptors, k=2)
        matches = [pair[0] for pair in pairs if len(pair) == 2 and pair[0].distance < .72 * pair[1].distance]
        if len(matches) < 18:
            raise ValueError("Insufficient overlap with reference frame")
        a = np.float32([self.reference[m.queryIdx].pt for m in matches])
        b = np.float32([current[m.trainIdx].pt for m in matches])
        matrix, inliers = cv.findHomography(a, b, cv.RANSAC, 3)
        if matrix is None or abs(matrix[2, 2]) < 1e-8:
            raise ValueError("Could not match reference geometry")
        accepted = inliers.ravel().astype(bool)
        if (accepted.sum() < 15 or accepted.mean() < .55
                or cv.contourArea(cv.convexHull(a[accepted])) < .025 * self.size[0] * self.size[1]):
            raise ValueError("Reference matches are too sparse or inconsistent")
        matrix /= matrix[2, 2]
        grid = self.profile["grid"]
        scale = np.diag([self.size[0] / grid["width"], self.size[1] / grid["height"], 1])
        raw = np.linalg.inv(scale) @ matrix @ scale
        return raw.ravel().tolist(), int(accepted.sum())

    def update(self, image):
        matrix, inliers = self.estimate(image)
        return project_with_matrix(self.profile, matrix), inliers
