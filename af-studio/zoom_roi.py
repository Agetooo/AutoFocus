"""Reference ROI projection using versioned, mode-specific calibration knots."""

from math import isfinite


IDENTITY = (1, 0, 0, 0, 1, 0, 0, 0, 1)


def clip(points, axis, boundary, direction):
    result = []
    for start, end in zip(points[-1:] + points[:-1], points):
        a = direction * (start[axis] - boundary)
        b = direction * (end[axis] - boundary)
        if (a >= 0) != (b >= 0):
            ratio = a / (a - b)
            result.append([x + ratio * (y - x) for x, y in zip(start, end)])
        if b >= 0:
            result.append(end)
    return result


def area(points):
    return abs(sum(a[0] * b[1] - a[1] * b[0]
                   for a, b in zip(points, points[1:] + points[:1]))) / 2


def clipped(points, left, top, right, bottom):
    for axis, edge, direction in ((0, left, 1), (0, right, -1),
                                   (1, top, 1), (1, bottom, -1)):
        points = clip(points, axis, edge, direction)
    return points


def matrix_for(calibration, zoom, size, mode):
    if calibration.get("version") != 1 or calibration["frame_size"] != list(size) or calibration["mode"] != mode:
        raise ValueError("Calibration does not match image dimensions or pipeline mode")
    if zoom is None or not isfinite(zoom):
        raise ValueError("Zoom position is unavailable")
    knots = calibration["knots"]
    if len(knots) < 2:
        raise ValueError("Expected two or more zoom calibration knots")
    for item in knots:
        matrix = item["h"]
        if (not isfinite(item["zoom"]) or len(matrix) != 9 or matrix[-1] != 1
                or not all(isfinite(x) for x in matrix)):
            raise ValueError("Invalid calibration knot or homography normalization")
    if any(a["zoom"] >= b["zoom"] for a, b in zip(knots, knots[1:])):
        raise ValueError("Calibration zoom positions must increase")
    if not any(k["zoom"] == calibration["reference_zoom"] and tuple(k["h"]) == IDENTITY for k in knots):
        raise ValueError("Reference zoom requires an identity knot")
    for a, b in zip(knots, knots[1:]):
        if a["zoom"] <= zoom <= b["zoom"]:
            ratio = (zoom - a["zoom"]) / (b["zoom"] - a["zoom"])
            return tuple(x + ratio * (y - x) for x, y in zip(a["h"], b["h"]))
    raise ValueError("Zoom is outside the calibrated range")


def project_point(matrix, point):
    x, y = point
    a, b, c, d, e, f, g, h, i = matrix
    divisor = g * x + h * y + i
    if divisor <= 1e-8:
        raise ValueError("Projection crosses the homography horizon")
    return [(a * x + b * y + c) / divisor, (d * x + e * y + f) / divisor]


def project_lanes(profile, calibration, zoom, mode):
    grid = profile["grid"]
    return project_with_matrix(
        profile, matrix_for(calibration, zoom, (grid["width"], grid["height"]), mode))


def project_with_matrix(profile, matrix):
    grid = profile["grid"]
    width, height = grid["width"], grid["height"]
    a, b, c, d, e, f, g, h, i = matrix
    if a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g) <= 1e-8:
        raise ValueError("Singular or orientation-reversing projection")
    results = []
    for lane in profile["lanes"]:
        projected = [project_point(matrix, point) for point in lane["vertices"]]
        if not all(isfinite(value) for point in projected for value in point):
            raise ValueError("Non-finite projected ROI")
        full_area = area(projected)
        visible = clipped(projected, 0, 0, width, height)
        visible_area = area(visible)
        covered = clipped(visible, grid["x"], grid["y"],
                          grid["x"] + grid["columns"] * grid["cell_width"],
                          grid["y"] + grid["rows"] * grid["cell_height"])
        coverage = area(covered) / visible_area if visible_area else 0
        visibility = visible_area / full_area if full_area else 0
        # Prototype thresholds; field calibration must determine production values.
        valid = visible_area >= 128 and visibility >= 0.25 and coverage >= 0.50
        results.append(dict(lane, vertices=visible, valid=valid, visibility=visibility,
                            coverage=coverage))
    return results


def demo_calibration(grid):
    w, h = grid["width"], grid["height"]
    return {"version": 1, "mode": "mock", "frame_size": [w, h], "reference_zoom": 1,
            "knots": [
                {"zoom": .75, "h": (.75, -.004, .13*w, .004, .76, .12*h, 0, 0, 1)},
                {"zoom": 1, "h": IDENTITY},
                {"zoom": 1.5, "h": (1.5, .012, -.24*w, -.01, 1.49, -.23*h, 0, 0, 1)},
                {"zoom": 2, "h": (2, .022, -.48*w, -.018, 1.97, -.45*h, .015/w, 0, 1)},
            ]}
