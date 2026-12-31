"""Fit calibration knots from manually measured RAWFE point correspondences."""

import argparse
import json
from pathlib import Path

from zoom_roi import IDENTITY, matrix_for, project_point


def calibrate(spec):
    import cv2
    import numpy as np

    threshold = float(spec["max_validation_px"])
    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError("Validation threshold must be positive")
    reference = spec["reference_zoom"]
    knots = [{"zoom": reference, "h": IDENTITY}]
    for sample in spec["samples"]:
        source = np.asarray(sample["reference_points"], dtype=np.float64)
        target = np.asarray(sample["current_points"], dtype=np.float64)
        if (source.ndim != 2 or source.shape[1] != 2 or source.shape != target.shape
                or len(source) < 8 or not np.isfinite(source).all() or not np.isfinite(target).all()):
            raise ValueError("Each measured knot needs at least eight finite point pairs")
        matrix, inliers = cv2.findHomography(source, target, cv2.RANSAC, threshold)
        if matrix is None or not np.isfinite(matrix).all() or abs(matrix[2, 2]) < 1e-10 or inliers.sum() < 6:
            raise ValueError("Homography fit failed or has too few inliers")
        knots.append({"zoom": sample["zoom"], "h": (matrix / matrix[2, 2]).ravel().tolist(),
                      "focus_position": sample.get("focus_position"),
                      "approach": sample.get("approach"),
                      "inliers": int(inliers.sum())})
    calibration = {"version": 1, "mode": spec["mode"], "frame_size": spec["frame_size"],
                   "reference_zoom": reference, "knots": sorted(knots, key=lambda x: x["zoom"]),
                   "provenance": "measured-correspondences", "metadata": spec["metadata"]}
    validations = spec["validation"]
    if not any(not any(item["zoom"] == knot["zoom"] for knot in knots) for item in validations):
        raise ValueError("Validation requires at least one zoom between knots")
    results = []
    for item in validations:
        source, target = item["reference_points"], item["current_points"]
        if len(source) < 4 or len(source) != len(target):
            raise ValueError("Expected at least four held-out point pairs")
        h = matrix_for(calibration, item["zoom"], spec["frame_size"], spec["mode"])
        errors = np.linalg.norm(np.asarray([project_point(h, p) for p in source]) - target, axis=1)
        if not np.isfinite(errors).all() or errors.max() > threshold:
            raise ValueError(f'Validation exceeds {threshold:g} px at zoom {item["zoom"]}')
        results.append({"zoom": item["zoom"], "max_px": float(errors.max()),
                        "rms_px": float(np.sqrt(np.mean(errors ** 2)))})
    return dict(calibration, validation=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("measurements", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    model = calibrate(json.loads(args.measurements.read_text(encoding="utf-8")))
    args.output.write_text(json.dumps(model, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
