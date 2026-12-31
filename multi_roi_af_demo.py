"""Demo Multi-ROI One-Shot AF với Bayer và lens mô phỏng."""

import argparse
from statistics import median

from af_algorithm_demo import H3AAF, synth_frame


PAXEL = 16
ORIGIN = 16
COLS, ROWS = 9, 3
WIDTH, HEIGHT = 176, 80
COARSE_STEP = 20
LENS_MAX = 100
LANES = ((18, 18, 62, 59), (66, 20, 110, 62), (114, 16, 158, 64))


def roi_weights(rect):
    """Tính diện tích giao với từng paxel trên cùng một lưới."""
    left, top, right, bottom = rect
    weights = []
    for row in range(ROWS):
        for col in range(COLS):
            x = ORIGIN + col * PAXEL
            y = ORIGIN + row * PAXEL
            width = max(0, min(right, x + PAXEL) - max(left, x))
            height = max(0, min(bottom, y + PAXEL) - max(top, y))
            weights.append(width * height)
    if not any(weights):
        raise ValueError("ROI không giao với lưới paxel")
    return weights


class SimulatedCamera:
    """Ba chart độc lập có điểm nét riêng và một outlier giữa mỗi burst."""

    def __init__(self, peaks=(20, 50, 80)):
        self.peaks = peaks
        self.position = None
        self.locked = False
        self.moves = 0
        self.grid = H3AAF(PAXEL, PAXEL, COLS, ROWS,
                          roi=(ORIGIN, ORIGIN), peak=False, metric="grad")
        self.weights = [roi_weights(rect) for rect in LANES]
        # Các chart rộng bằng ba cột paxel, được làm mờ độc lập.
        self.charts = [synth_frame(48, HEIGHT, blur) for blur in range(5)]
        self.reference = self.scores((0, 0, 0))

    def scores(self, blur_by_lane):
        image = []
        for y in range(HEIGHT):
            row = [128] * ORIGIN
            for blur in blur_by_lane:
                row.extend(self.charts[blur][y])
            row.extend([128] * (WIDTH - len(row)))
            image.append(row)
        per_paxel, _ = self.grid.compute(image, WIDTH, HEIGHT)
        flattened = [value for row in per_paxel for value in row]
        return tuple(sum(fv * area for fv, area in zip(flattened, weights))
                     / sum(weights) for weights in self.weights)

    def move(self, position):
        if self.locked:
            raise RuntimeError("Lens đã khóa")
        if not 0 <= position <= LENS_MAX:
            raise ValueError("Vị trí lens ngoài dải demo")
        if self.position != position:
            self.moves += 1
        self.position = position

    def capture(self, sample):
        blur = tuple(min(4, round(abs(self.position - peak) / 20))
                     for peak in self.peaks)
        raw = self.scores((4, 4, 4) if sample == 1 else blur)
        return tuple(value / reference for value, reference in zip(raw, self.reference))


def measure(camera, position):
    camera.move(position)
    frames = [camera.capture(sample) for sample in range(3)]
    return tuple(median(lane_frames) for lane_frames in zip(*frames))


def autofocus(camera, strategy, floor):
    def objective(scores):
        weighted = sum(value * weight for value, weight in zip(scores, (0.2, 0.6, 0.2)))
        if strategy == "single":
            return scores[1], min(scores)
        if strategy == "weighted":
            return weighted, min(scores)
        return min(scores), weighted

    samples = {}
    coarse = range(0, LENS_MAX + 1, COARSE_STEP)
    for position in coarse:
        samples[position] = measure(camera, position)

    def ranked_positions():
        return sorted(samples, key=lambda p: (objective(samples[p]), -abs(p - 50)),
                      reverse=True)

    candidates = sorted({p for center in ranked_positions()[:2]
                         for p in range(max(0, center - COARSE_STEP),
                                        min(LENS_MAX, center + COARSE_STEP) + 1, 5)})
    for position in candidates:
        if position not in samples:
            samples[position] = measure(camera, position)

    for position in ranked_positions():
        if min(samples[position]) < floor:
            continue
        verified = measure(camera, position)
        if min(verified) >= floor and all(
                abs(a - b) <= 0.05 for a, b in zip(verified, samples[position])):
            camera.locked = True
            return position, verified
    return None


def selftest():
    camera = SimulatedCamera()
    blurred_middle = camera.scores((0, 4, 0))
    if (blurred_middle[1] >= 0.2 * camera.reference[1]
            or blurred_middle[0] != camera.reference[0]
            or blurred_middle[2] != camera.reference[2]):
        raise AssertionError("Blur ở làn giữa phải làm giảm riêng FV làn giữa")
    if measure(SimulatedCamera(peaks=(50, 50, 50)), 50) != (1.0, 1.0, 1.0):
        raise AssertionError("Median phải loại được frame outlier")
    print("[PASS] ROI isolation and median outlier rejection")

    for strategy in ("single", "weighted", "worst-case"):
        camera = SimulatedCamera()
        result = autofocus(camera, strategy, floor=0.2)
        if result is None or not camera.locked:
            raise AssertionError("%s không khóa được" % strategy)
        position, scores = result
        if not 35 <= position <= 65 or min(scores) < 0.2:
            raise AssertionError("%s chọn sai vùng focus: %r" % (strategy, result))
        print("[PASS] %-10s position=%3d Q=%s moves=%d" %
              (strategy, position, tuple(round(v, 3) for v in scores), camera.moves))
    camera = SimulatedCamera()
    if autofocus(camera, "worst-case", floor=0.95) is not None or camera.locked:
        raise AssertionError("Lens đã khóa khi không thể đạt sàn nét cả ba làn")
    print("[PASS] No lock when the three-lane threshold cannot be met")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strategy", choices=("single", "weighted", "worst-case"),
                        default="worst-case")
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args()
    if args.selftest:
        selftest()
        return 0
    camera = SimulatedCamera()
    result = autofocus(camera, args.strategy, floor=0.2)
    if result is None:
        print("INSUFFICIENT_FOCUS")
        return 1
    position, scores = result
    print("LOCK position=%d Q=%s moves=%d" %
          (position, tuple(round(v, 3) for v in scores), camera.moves))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
