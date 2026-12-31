"""One-shot focus using the live H.264 picture and the CBC LensConnect driver."""

import argparse
import json
import re
import shlex
import sys
import time
from pathlib import Path
from statistics import median

from camera_ssh import studio_request
from live_preview import LivePreview


FINE_RADIUS = 10


class FocusVerificationError(ValueError):
    pass


class LensConnect:
    @staticmethod
    def device_command(settings):
        device = settings.get("lens_device", "6-0020")
        if not re.fullmatch(r"[0-9]+-[0-9a-f]{4}", device):
            raise ValueError("Invalid LensConnect I2C device identifier")
        path = shlex.quote("/sys/bus/i2c/devices/" + device)
        return f'set -eu; cd {path}; test "$(basename "$(readlink driver)")" = lensconnect; '

    def __init__(self, settings):
        self.settings = settings
        self.prefix = self.device_command(settings)
        self.minimum, self.maximum, self.original = map(
            int, self.request("cat focus_range focus_position").split())
        if not self.minimum <= self.original <= self.maximum or self.minimum >= self.maximum:
            raise ValueError("Invalid LensConnect range or initial position")

    def request(self, command):
        return studio_request(self.settings, self.prefix + command)

    def move(self, position):
        if not self.minimum <= position <= self.maximum:
            raise ValueError("Requested focus outside LensConnect range")
        result = self.request(
            f'target={position:d}; read low high < focus_range; '
            'test "$target" -ge "$low"; test "$target" -le "$high"; '
            'printf "%s\n" "$target" > focus_position; '
            'for n in 1 2 3 4 5 6 7 8 9 10; do '
            'actual=$(cat focus_position); '
            'if [ "$actual" = "$target" ]; then echo "$actual"; exit 0; fi; sleep 0.2; done; '
            'echo "Lens position readback did not reach target" >&2; exit 1')
        if int(result) != position:
            raise OSError("Unexpected LensConnect position")


def run_live_focus(profile, settings, report=print, preview=None, check_zoom=None,
                   focus_hint=None, on_lock=None):
    import cv2
    import numpy as np

    grid = profile["grid"]
    width = 960
    height = round(width * grid["height"] / grid["width"])
    masks = []
    for lane in profile["lanes"]:
        polygon = np.asarray(lane["vertices"]) * [width / grid["width"], height / grid["height"]]
        mask = np.zeros((height, width), dtype=np.uint8)
        cv2.fillConvexPoly(mask, np.rint(polygon).astype(np.int32), 1)
        interior = cv2.erode(mask, np.ones((3, 3), dtype=np.uint8)).astype(bool)
        if int(interior.sum()) < 128:
            raise ValueError("ROI is too small for live picture focus")
        masks.append(interior)
    lens = LensConnect(settings)
    stream = preview if preview is not None else LivePreview(settings, width, height)
    frame_width, frame_height = stream.size
    moved = False
    locked = False
    samples = {}

    def measure(position):
        nonlocal moved
        if check_zoom is not None:
            check_zoom()
        moved = True
        lens.move(position)
        # Allow for lens and video buffer lag, then sample newly decoded frames.
        time.sleep(1.6)
        after = time.monotonic()
        burst = []
        for _ in range(5):
            received, frame = stream.wait_frame(after, 8)
            after = received + 0.12
            rgb = np.frombuffer(frame, dtype=np.uint8).reshape(frame_height, frame_width, 3)
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            if stream.size != (width, height):
                gray = cv2.resize(gray, (width, height), interpolation=cv2.INTER_AREA)
            edges = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0))
            edges += np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1))
            np.minimum(edges, 128, out=edges)
            burst.append([float(edges[mask].mean()) for mask in masks])
        if check_zoom is not None:
            check_zoom()
        values = tuple(median(lane) for lane in zip(*burst))
        report(f"Focus {position}: Sobel " + ", ".join(f"{score:.2f}" for score in values))
        return values

    def rank(position, references):
        relative = tuple(score / ref for score, ref in zip(samples[position], references))
        acceptable = all(score >= lane["floor"] for score, lane in zip(relative, profile["lanes"]))
        return acceptable, min(relative), sum(relative), -abs(position - lens.original)

    def sample(positions):
        for position in sorted(set(positions) - samples.keys()):
            samples[position] = measure(position)

    def references():
        return tuple(max(scores) for scores in zip(*samples.values()))

    def verify(best, peaks, cached_scores=None):
        confirmed = measure(best)
        if any(abs(a - b) > 0.15 * b for a, b in zip(confirmed, samples[best])):
            confirmed = measure(best)
        relative = tuple(score / ref for score, ref in zip(confirmed, peaks))
        if any(score < lane["floor"] for score, lane in zip(relative, profile["lanes"])):
            raise FocusVerificationError("Verification below the configured lane threshold")
        if any(abs(a - b) > 0.15 * b for a, b in zip(confirmed, samples[best])):
            raise FocusVerificationError("At least one ROI changed by more than 15% across both verification attempts")
        if any(score < 0.90 * base for score, base in zip(confirmed, samples[lens.original])):
            raise FocusVerificationError("Verification degraded a lane versus the original lens position")
        if cached_scores and any(score < .85 * old for score, old in zip(confirmed, cached_scores)):
            raise FocusVerificationError("Focus fell below the previously verified quality at this zoom")
        if check_zoom is not None:
            check_zoom()
        return confirmed, relative

    try:
        stream.wait_frame(time.monotonic(), 15)
        result = None
        if focus_hint is not None:
            center, cached_scores = focus_hint
            if lens.minimum <= center <= lens.maximum:
                low = max(lens.minimum, center - FINE_RADIUS)
                high = min(lens.maximum, center + FINE_RADIUS)
                local = sorted({low, high, center, *range(low, high + 1, 5)})
                report(f"Warm start at {center}; testing {low}..{high}")
                sample([lens.original, *local])
                peaks = references()
                if min(peaks) >= 2:
                    best = max(local, key=lambda p: rank(p, peaks))
                    if low < best < high or best in (lens.minimum, lens.maximum):
                        near = range(max(low, best - 2), min(high, best + 2) + 1)
                        sample(near)
                        peaks = references()
                        best = max(set(local).union(near), key=lambda p: rank(p, peaks))
                        if low < best < high or best in (lens.minimum, lens.maximum):
                            try:
                                result = verify(best, peaks, cached_scores)
                            except FocusVerificationError as error:
                                report(f"Warm start rejected: {error}")
        if result is None:
            span = lens.maximum - lens.minimum
            coarse = sorted({lens.original, *(lens.minimum + round(i * span / 6) for i in range(7))})
            report(f"Wide scan {lens.minimum}..{lens.maximum}")
            sample(coarse)
            peaks = references()
            if min(peaks) < 2:
                raise ValueError("At least one ROI lacks enough texture for live focus")
            center = max(samples, key=lambda p: rank(p, peaks))
            fine = range(center - FINE_RADIUS, center + FINE_RADIUS + 1, 5)
            sample(p for p in fine if lens.minimum <= p <= lens.maximum)
            peaks = references()
            best = max(samples, key=lambda p: rank(p, peaks))
            sample(range(max(lens.minimum, best - 2), min(lens.maximum, best + 2) + 1))
            peaks = references()
            best = max(samples, key=lambda p: rank(p, peaks))
            result = verify(best, peaks)
        confirmed, relative = result
        locked = True
        message = f"LIVE VIDEO LOCK position={best} Q=" + ",".join(f"{q:.3f}" for q in relative)
        if on_lock is not None:
            try:
                on_lock(best, confirmed)
            except OSError as error:
                message += f" · could not save focus cache: {error}"
        return message
    finally:
        try:
            if moved and not locked:
                try:
                    lens.move(lens.original)
                    report(f"Restored focus {lens.original}")
                except Exception as error:
                    raise OSError(f"Could not restore focus {lens.original}: {error}") from error
        finally:
            if preview is None:
                stream.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", type=Path, help="Studio .debug.json with RGB camera mapping")
    args = parser.parse_args()
    try:
        profile = json.loads(args.profile.read_text(encoding="utf-8"))
        print(run_live_focus(profile, {"ssh_port": 22, **profile["preview"]}))
    except (OSError, ValueError, KeyError, ImportError) as error:
        print(f"LIVE FOCUS FAILED: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
