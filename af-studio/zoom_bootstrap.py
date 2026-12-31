"""Build a table around the initial zoom and validate it at intermediate positions."""

import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
import time

from camera_ssh import studio_request
from live_focus import LensConnect
from zoom_roi import IDENTITY, matrix_for, project_point
from zoom_tracking import LiveZoomTracker


def table_path(profile, settings):
    keys = ("ip", "user", "ssh_port", "lens_device", "interface", "rtp_destination",
            "rtp_port", "rtp_width", "rtp_height")
    identity = ([settings.get(key) for key in keys], profile["grid"],
                [lane["vertices"] for lane in profile["lanes"]])
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:20]
    directory = Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "AF Studio"
    return directory / f"zoom-{digest}.json"


def save_table(path, table):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     delete=False) as scratch:
        name = Path(scratch.name)
        try:
            json.dump(table, scratch, indent=2, allow_nan=False)
        except BaseException:
            scratch.close()
            name.unlink(missing_ok=True)
            raise
    try:
        name.replace(path)
    finally:
        name.unlink(missing_ok=True)


def load_focus_history(path):
    try:
        entries = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(entries, dict):
        return {}
    return {code: point for code, point in entries.items()
            if code.lstrip("-").isdigit() and isinstance(point, dict)
            and type(point.get("position")) is int
            and isinstance(point.get("scores"), list) and 1 <= len(point["scores"]) <= 8
            and all(type(score) in (int, float) and math.isfinite(score) and score > 0
                    for score in point["scores"])}


def focus_hint_for(history, position):
    if not history:
        return None
    nearest = min(history, key=lambda code: abs(int(code) - position))
    point = history[nearest]
    return point["position"], point["scores"] if int(nearest) == position else None


def build_table(profile, reference, minimum, maximum, measure):
    """Measure edge knots and hold out one independent midpoint per direction."""
    if not minimum <= reference <= maximum:
        raise ValueError("Reference zoom is outside LensConnect range")
    grid = profile["grid"]
    size = [grid["width"], grid["height"]]
    mode = profile.get("zoom_calibration_mode", "live-reference")
    radius = max(2, (maximum - minimum) // 5)
    edges = [p for p in (max(minimum, reference - radius), min(maximum, reference + radius))
             if abs(p - reference) >= 2]
    if not edges:
        raise ValueError("Zoom range is too small to calibrate and validate")
    knots = [{"zoom": reference, "h": IDENTITY}]
    table = {"version": 1, "mode": mode, "frame_size": size, "reference_zoom": reference,
             "knots": knots,
             "provenance": "live-reference", "validation": []}
    points = [point for lane in profile["lanes"] for point in lane["vertices"]]
    failures = []
    for edge in edges:
        for _ in range(4):
            midpoint = (edge + reference) // 2
            if midpoint in (edge, reference):
                break
            try:
                knot = {"zoom": edge, "h": measure(edge)}
                measured = measure(midpoint)
                candidate = sorted([*knots, knot], key=lambda item: item["zoom"])
                estimated = matrix_for(dict(table, knots=candidate), midpoint, size, mode)
                error = max(math.dist(project_point(measured, p), project_point(estimated, p))
                            for p in points)
                if error > 12:
                    raise ValueError(f"Calibration at zoom {midpoint} differs by {error:.1f} RAWFE pixels")
            except ValueError as failure:
                failures.append(str(failure))
                edge = midpoint
            else:
                knots.append(knot)
                table["validation"].append({"zoom": midpoint, "max_px": error})
                break
    if not table["validation"]:
        raise ValueError("No zoom range passed calibration: " + "; ".join(dict.fromkeys(failures)))
    knots.sort(key=lambda item: item["zoom"])
    return table


def move_zoom(settings, position):
    prefix = LensConnect.device_command(settings)
    studio_request(settings, prefix + f'target={position:d}; read low high < zoom_range; '
                   'test "$target" -ge "$low"; test "$target" -le "$high"; '
                   'printf "%s\n" "$target" > zoom_position; '
                   'for n in 1 2 3 4 5 6 7 8 9 10; do '
                   'if [ "$(cat zoom_position)" = "$target" ]; then exit 0; fi; sleep 0.2; done; '
                   'echo "Zoom motor did not reach requested position" >&2; exit 1')


def nudge_zoom(settings, direction):
    low, high, current = map(int, studio_request(
        settings, LensConnect.device_command(settings) + "cat zoom_range zoom_position").split())
    if not low <= current <= high or direction not in (-1, 1):
        raise ValueError("Invalid zoom range or direction")
    step = max(1, (high - low) // 40)
    target = min(high, max(low, current + direction * step))
    if target != current:
        move_zoom(settings, target)
    return current, target


def capture_table(profile, settings, preview):
    """Move the verified LensConnect zoom motor and always attempt restoration."""
    from PIL import Image

    prefix = LensConnect.device_command(settings)

    def request(command):
        return studio_request(settings, prefix + command)

    minimum, maximum, reference = map(int, request("cat zoom_range zoom_position").split())
    if not minimum <= reference <= maximum:
        raise ValueError("Invalid LensConnect zoom range")

    def move(position):
        if not minimum <= position <= maximum:
            raise ValueError("Zoom outside LensConnect range")
        move_zoom(settings, position)

    def capture(expected, moved=False):
        received, pixels = preview.wait_frame(time.monotonic() + (1.0 if moved else 0), 8)
        if moved:
            _, pixels = preview.wait_frame(received + .2, 8)
        if int(request("cat zoom_position")) != expected:
            raise ValueError("Zoom changed during calibration capture")
        return Image.frombytes("RGB", preview.size, pixels)

    tracker = LiveZoomTracker(profile, capture(reference))

    def measure(position):
        move(position)
        matrix, _ = tracker.estimate(capture(position, moved=True))
        return matrix

    try:
        return build_table(profile, reference, minimum, maximum, measure)
    finally:
        move(reference)
