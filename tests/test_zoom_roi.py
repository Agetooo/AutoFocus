import copy
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "af-studio"))

import studio
from zoom_calibrate import calibrate
from zoom_roi import demo_calibration, project_lanes


class ZoomTests(unittest.TestCase):
    def setUp(self):
        self.profile = studio.default_profile()
        self.cal = demo_calibration(self.profile["grid"])

    def project(self, zoom, mode="mock"):
        return project_lanes(self.profile, self.cal, zoom, mode)

    def test_anchors_interpolation_and_round_trip(self):
        original = copy.deepcopy(self.profile)
        at_reference = self.project(1)
        for z in (1.5, 1.75, 2, 1.5):
            self.assertNotEqual(self.project(z), at_reference)
        self.assertEqual(self.project(1), at_reference)
        self.assertEqual(self.profile, original)

    def test_clipping_and_lost_lane(self):
        lanes = self.project(2)
        self.assertTrue(any(lane["visibility"] < 1 for lane in lanes))
        for lane in lanes:
            self.assertTrue(all(0 <= x <= 320 and 0 <= y <= 192 for x, y in lane["vertices"]))
        self.cal["knots"][-1]["h"] = [1, 0, 400, 0, 1, 0, 0, 0, 1]
        lanes = self.project(2)
        self.assertTrue(all(not lane["valid"] and not lane["vertices"] for lane in lanes))
        with self.assertRaises(ValueError):
            studio.encode_profile(self.profile, projected_lanes=lanes)

    def test_wrong_zoom_and_mode(self):
        for z, mode in ((None, "mock"), (2.1, "mock"), (1, "crop")):
            with self.assertRaises(ValueError):
                self.project(z, mode)
        self.profile["grid"]["height"] += 4
        with self.assertRaises(ValueError):
            self.project(1)

    def test_runtime_binary_uses_new_weights(self):
        baseline, _ = studio.encode_profile(self.profile)
        binary, debug = studio.encode_profile(self.profile, projected_lanes=self.project(1.1))
        self.assertNotEqual(binary, baseline)
        self.assertEqual(debug["lanes"], self.profile["lanes"])
        self.assertTrue(all(lane["paxel_weights"] for lane in debug["projected_lanes"]))
        runtime = pathlib.Path(__file__).resolve().parents[1] / "build" / "af_runtime.exe"
        if runtime.exists():
            import subprocess
            import tempfile
            with tempfile.TemporaryDirectory() as directory:
                path = pathlib.Path(directory) / "snapshot.afcfg"
                path.write_bytes(binary)
                result = subprocess.run([str(runtime), "--simulate", str(path)],
                                        capture_output=True, text=True)
                self.assertIn(result.returncode, (0, 1), result.stderr)
                self.assertIn("SIMULATED", result.stdout)

    def test_live_registration_tracks_both_directions(self):
        import cv2
        import numpy as np
        from PIL import Image
        from zoom_roi import project_with_matrix
        from zoom_tracking import LiveZoomTracker

        rng = np.random.default_rng(192)
        gray = cv2.GaussianBlur(rng.integers(0, 256, (480, 800), dtype=np.uint8), (7, 7), 1)
        tracker = LiveZoomTracker(self.profile, Image.fromarray(gray))
        scale = np.diag([2.5, 2.5, 1])
        for zoom in (1.35, .74, 1.0):
            h = np.array([[zoom, 0, 400*(1-zoom)+3], [0, zoom, 240*(1-zoom)-4], [0, 0, 1]])
            frame = Image.fromarray(cv2.warpPerspective(gray, h, (800, 480)))
            actual, _ = tracker.update(frame)
            expected = project_with_matrix(self.profile, (np.linalg.inv(scale) @ h @ scale).ravel())
            for a, b in zip(actual, expected):
                np.testing.assert_allclose(a["vertices"], b["vertices"], atol=2)
        with self.assertRaises(ValueError):
            tracker.update(Image.new("L", (800, 480)))

    def test_lens_codes_project_both_directions_without_images(self):
        from zoom_tracking import LensPositionTracker

        self.cal.update(mode="camera", reference_zoom=100, validation=[{"max_px": 1}])
        for key, code in zip(self.cal["knots"], (50, 100, 200, 300)):
            key["zoom"] = code
        positions = iter((100, 100, 200, 200, 50, 50, 400, 400))
        tracker = LensPositionTracker(self.profile, self.cal, lambda: next(positions))
        outputs = []
        for code in (100, 200, 50):
            with self.assertRaisesRegex(ValueError, "stabilize"):
                tracker.update(None)
            lanes, actual = tracker.update(None)
            self.assertEqual(actual, code)
            outputs.append(lanes[1]["vertices"])
        self.assertNotEqual(outputs[0], outputs[1])
        self.assertNotEqual(outputs[0], outputs[2])
        with self.assertRaisesRegex(ValueError, "stabilize"):
            tracker.update(None)
        with self.assertRaisesRegex(ValueError, "outside"):
            tracker.update(None)

    def test_focus_restores_lens_if_zoom_changes_during_measurement(self):
        from unittest.mock import Mock, patch
        import live_focus

        lens = Mock(minimum=0, maximum=100, original=43)
        preview = Mock(size=(320, 192))
        preview.wait_frame.return_value = (100, bytes(320 * 192 * 3))
        check_zoom = Mock(side_effect=[None, ValueError("Zoom moved")])
        with patch.object(live_focus, "LensConnect", return_value=lens), patch.object(
                live_focus.time, "sleep"):
            with self.assertRaisesRegex(ValueError, "Zoom moved"):
                live_focus.run_live_focus(self.profile, {}, report=Mock(), preview=preview,
                                          check_zoom=check_zoom)
        self.assertEqual([move.args[0] for move in lens.move.call_args_list], [0, 43])
        preview.close.assert_not_called()

    def test_warm_focus_uses_local_scan_or_falls_back(self):
        from unittest.mock import Mock, patch
        import numpy as np
        import live_focus
        import studio

        profile = studio.default_profile()
        _, columns = np.indices((192, 320))
        for target in (50, 75):
            position = 48
            lens = Mock(minimum=0, maximum=100, original=48)
            preview = Mock(size=(320, 192))

            def move(value):
                nonlocal position
                position = value

            def frame(after, _timeout):
                contrast = max(3, 30 - abs(position - target))
                image = 100 + (columns % 8 < 4).astype(np.uint8) * contrast
                return after + .2, np.repeat(image[..., None], 3, axis=2).tobytes()

            lens.move.side_effect = move
            preview.wait_frame.side_effect = frame
            report = Mock()
            on_lock = Mock()
            with patch.object(live_focus, "LensConnect", return_value=lens), patch.object(
                    live_focus.time, "sleep"):
                result = live_focus.run_live_focus(profile, {}, report=report, preview=preview,
                                                   focus_hint=(50, None), on_lock=on_lock)
            positions = [call.args[0] for call in lens.move.call_args_list]
            self.assertIn(f"position={target}", result)
            self.assertEqual(on_lock.call_args.args[0], target)
            self.assertEqual(any(call.args[0].startswith("Wide scan") for call in report.call_args_list),
                             target == 75)
            if target == 50:
                self.assertTrue(all(40 <= point <= 60 for point in positions))

    def test_bootstrap_saves_fixed_reference_and_validates_both_sides(self):
        from tempfile import TemporaryDirectory
        from zoom_bootstrap import build_table, save_table
        from zoom_tracking import LensPositionTracker
        import json

        measured = []
        def sample(position):
            measured.append(position)
            return [1, 0, position - 50, 0, 1, 0, 0, 0, 1]

        table = build_table(self.profile, 50, 0, 100, sample)
        self.assertEqual(measured, [30, 40, 70, 60])
        with TemporaryDirectory() as folder:
            path = pathlib.Path(folder) / "table.json"
            save_table(path, table)
            persisted = json.loads(path.read_text(encoding="utf-8"))
        position = 60
        tracker = LensPositionTracker(self.profile, persisted, lambda: position)
        with self.assertRaises(ValueError):
            tracker.update(None)
        right, _ = tracker.update(None)
        position = 40
        with self.assertRaises(ValueError):
            tracker.update(None)
        left, _ = tracker.update(None)
        self.assertAlmostEqual(right[1]["vertices"][0][0] - left[1]["vertices"][0][0], 20)

    def test_measured_knot_fit_and_validation(self):
        pairs = [[10, 10], [50, 10], [90, 12], [10, 50],
                 [50, 58], [90, 50], [10, 90], [90, 90]]
        held = [[20, 23], [37, 41], [67, 32], [77, 79]]
        spec = dict(mode="test", frame_size=[320, 192], reference_zoom=1,
                    max_validation_px=.1, metadata={"fixture": True},
                    samples=[dict(zoom=2, reference_points=pairs,
                                  current_points=[[1.6*x+12, 1.6*y-5] for x,y in pairs])],
                    validation=[dict(zoom=1.5, reference_points=held,
                                     current_points=[[1.3*x+6, 1.3*y-2.5] for x,y in held])])
        self.assertLess(calibrate(spec)["validation"][0]["max_px"], .01)
        spec["validation"][0]["current_points"][0][0] += 10
        with self.assertRaises(ValueError):
            calibrate(spec)


if __name__ == "__main__":
    unittest.main()
