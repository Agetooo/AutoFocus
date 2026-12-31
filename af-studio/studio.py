"""PC editor and exporter for the AFCF 1.0 simulation profile."""

import argparse
import copy
import csv
import json
import queue
import struct
import sys
import threading
import time
import zlib
from functools import lru_cache
from pathlib import Path

from camera_ssh import ssh_args, studio_request, upload_request
from zoom_roi import area, clip
from zoom_tracking import LensPositionTracker

MAX_ROIS = 8


def default_profile():
    return {
        "revision": 1,
        "coordinate_space": "RAWFE",
        "grid": dict(width=320, height=192, x=16, y=16, cell_width=32,
                     cell_height=32, columns=9, rows=5, row_step=2),
        "search": dict(minimum=0, maximum=100, step=1, fallback=50, coarse=20,
                       fine=5, burst=3, settle_ms=30, timeout_ms=5000),
        "strategy": "worst-case",
        "lanes": [
            {"vertices": [[x + 22, 32], [x + 74, 32], [x + 94, 160], [x + 2, 160]],
             "priority": 1, "floor": 0.4, "reference": 1}
            for x in (16, 112, 208)
        ],
    }


def weights(grid, vertices):
    layout = tuple(grid[k] for k in ("x", "y", "cell_width", "cell_height", "rows", "columns"))
    return list(cached_weights(layout, tuple(tuple(point) for point in vertices)))


def valid_polygon(vertices, width, height):
    if (not 3 <= len(vertices) <= 8 or len({tuple(p) for p in vertices}) != len(vertices)
            or not all(0 <= x <= width and 0 <= y <= height for x, y in vertices)):
        return False
    turns = [(b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
             for a, b in zip(vertices, vertices[1:] + vertices[:1]) for c in vertices]
    return ((min(turns) >= 0 and max(turns) > 0) or
            (max(turns) <= 0 and min(turns) < 0))


@lru_cache(maxsize=384)
def cached_weights(layout, vertices):
    grid_x, grid_y, w, h, rows, columns = layout
    result = []
    for row in range(rows):
        for col in range(columns):
            x, y = grid_x + col * w, grid_y + row * h
            points = vertices
            for axis, boundary, direction in ((0, x, 1), (0, x + w, -1),
                                              (1, y, 1), (1, y + h, -1)):
                points = clip(points, axis, boundary, direction)
            fraction = min(65535, round(65535 * area(points) / (w * h)))
            if fraction:
                result.append((row * columns + col, fraction))
    return tuple(result)


def compare_image(path, profile):
    """So sánh A/B/C bằng cùng một bản đồ năng lượng Sobel trên PC."""
    import cv2
    import numpy as np

    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    grid = profile["grid"]
    if image is None or image.shape != (grid["height"], grid["width"]):
        raise ValueError("Image dimensions must match the RAWFE profile")
    cropped = image[grid["y"]:grid["y"] + grid["rows"] * grid["cell_height"],
                    grid["x"]:grid["x"] + grid["columns"] * grid["cell_width"]]
    gx = cv2.Sobel(image, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(image, cv2.CV_32F, 0, 1)
    energy = np.abs(gx) + np.abs(gy)
    x, y, w, h = (grid[k] for k in ("x", "y", "cell_width", "cell_height"))
    band = energy[y:y + cropped.shape[0], x:x + cropped.shape[1]]
    averages = band.reshape(grid["rows"], h, grid["columns"], w).mean(axis=(1, 3)).ravel()
    scores = []
    for lane in profile["lanes"]:
        vertices = lane["vertices"]
        polygon = np.asarray(vertices, dtype=np.float32)
        entries = weights(grid, vertices)
        centers = []
        for index, _ in entries:
            row, col = divmod(index, grid["columns"])
            if cv2.pointPolygonTest(polygon, (x + (col + .5) * w, y + (row + .5) * h), False) >= 0:
                centers.append(index)
        center = float(averages[centers].mean()) if centers else None
        area = (sum(float(averages[i]) * f for i, f in entries) /
                sum(f for _, f in entries)) if entries else None
        mask = np.zeros(band.shape, dtype=np.uint8)
        cv2.fillConvexPoly(mask, np.rint(polygon - [x, y]).astype(np.int32), 1)
        pixel = float(band[mask != 0].mean()) if mask.any() else None
        scores.append((center, area, pixel))
    return scores


def encode_profile(profile, *, projected_lanes=None):
    # Ordered fields are the AFCF 1.0 wire contract, independent of JSON order.
    grid, search = profile["grid"], profile["search"]
    count = len(profile["lanes"])
    if profile["coordinate_space"] != "RAWFE" or not 1 <= count <= MAX_ROIS:
        raise ValueError("Expected 1–8 ROIs in RAWFE coordinates")
    if profile["strategy"] not in ("worst-case", "weighted"):
        raise ValueError("Unknown search strategy")
    if not (2 <= grid["columns"] <= 36 and 1 <= grid["rows"] <= 128
            and grid["columns"] * grid["rows"] <= 768
            and 32 <= grid["cell_width"] <= 512 and grid["cell_width"] % 2 == 0
            and 2 <= grid["cell_height"] <= 256 and grid["cell_height"] % 2 == 0
            and 2 <= grid["row_step"] <= 32 and grid["row_step"] % 2 == 0
            and 2 <= grid["x"] and grid["x"] % 2 == 0
            and 2 <= grid["y"] and grid["y"] % 2 == 0
            and grid["x"] + grid["columns"] * grid["cell_width"] <= grid["width"] - 2
            and grid["y"] + grid["rows"] * grid["cell_height"] <= grid["height"] - 2
            and grid["width"] <= 4096 and grid["height"] <= 4096):
        raise ValueError("Invalid HFV grid")
    grid_keys = ("width", "height", "x", "y", "cell_width", "cell_height",
                 "columns", "rows", "row_step")
    search_keys = ("minimum", "maximum", "step", "fallback", "coarse", "fine",
                   "burst", "settle_ms", "timeout_ms")
    minor = int(count != 3)
    body = bytearray(struct.pack("<H", count) if minor else b"")
    body.extend(struct.pack("<18H", *(grid[k] for k in grid_keys), *(search[k] for k in search_keys)))
    debug_lanes = []
    if projected_lanes is not None and (len(projected_lanes) != count or not all(
            lane["valid"] for lane in projected_lanes)):
        raise ValueError("All projected ROIs must be valid before export")
    for lane in profile["lanes"] if projected_lanes is None else projected_lanes:
        if projected_lanes is None:
            if not valid_polygon(lane["vertices"], grid["width"], grid["height"]):
                raise ValueError("Expected ordered vertices forming a convex ROI inside the image")
        entries = weights(grid, lane["vertices"])
        if not entries:
            raise ValueError("Every ROI must intersect the grid")
        body.extend(struct.pack("<HHIH", round(lane["priority"] * 65535),
                                round(lane["floor"] * 65535),
                                round(lane["reference"] * 1000), len(entries)))
        for index, fraction in entries:
            body.extend(struct.pack("<HH", index, fraction))
        debug_lanes.append(dict(lane, paxel_weights=[
            {"index": index, "area_fraction": fraction / 65535}
            for index, fraction in entries]))
    binary = bytearray(struct.pack("<4sHHHHIII", b"AFCF", 1, minor, 24,
                                   profile["strategy"] == "weighted",
                                   24 + len(body), 0, profile["revision"]))
    binary.extend(body)
    struct.pack_into("<I", binary, 16, zlib.crc32(binary))
    if projected_lanes is not None:
        return bytes(binary), dict(profile, projected_lanes=debug_lanes)
    return bytes(binary), dict(profile, lanes=debug_lanes)


def export(profile, destination):
    binary, debug = encode_profile(profile)
    destination = Path(destination)
    destination.write_bytes(binary)
    destination.with_suffix(".debug.json").write_text(
        json.dumps(debug, indent=2), encoding="utf-8")


def open_editor(profile, auto_live=False):
    import tkinter as tk
    from tkinter import filedialog, messagebox

    root = tk.Tk()
    root.title("AF Studio")
    grid = profile["grid"]
    scale = min(3, 1000 / grid["width"], 650 / grid["height"])
    canvas = tk.Canvas(root, width=round(grid["width"] * scale),
                       height=round(grid["height"] * scale), bg="#15212e")
    selected = None
    roi_visible = tk.BooleanVar(value=True)
    grid_visible = tk.BooleanVar(value=True)
    photo = None
    source_image = None
    image_path = None
    origin_x = origin_y = 0
    display_size = (round(grid["width"] * scale), round(grid["height"] * scale))
    view_zoom = 1.0
    view_left = view_top = 0.0
    pan_anchor = None
    view_label = tk.StringVar(value="1×")
    preview = None
    paused = False
    preview_size = (0, 0)
    status = tk.StringVar(value="")
    connection = tk.StringVar(value="SSH disconnected")
    connected = None
    jobs = queue.Queue()
    busy = False
    focus_active = False
    measuring_lanes = None
    tracker = None
    tracked_lanes = None
    tracking_results = queue.Queue()
    tracking_pending = False
    tracked_zoom = None
    manual_tracked_zoom = None
    manual_tracking_deadline = None
    tracking_after = 0
    scale_roi_on_manual_zoom = tk.BooleanVar(value=True)
    last_auto_zoom = None
    auto_focus_after_zoom = tk.BooleanVar(value=True)
    last_tracking_frame = 0
    live_frame_time = 0
    tracking_status = tk.StringVar()
    colors = ("#60d7ff", "#ffd066", "#bba7ff")

    def draw_image():
        nonlocal photo
        if source_image is None:
            canvas.delete("background")
            photo = None
            return
        from PIL import Image, ImageTk
        display_image = source_image
        if view_zoom != 1 or source_image.size != display_size:
            width, height = source_image.size
            left = view_left * width / grid["width"]
            top = view_top * height / grid["height"]
            box = (left, top, min(width, left + width / view_zoom),
                   min(height, top + height / view_zoom))
            display_image = source_image.resize(display_size, Image.Resampling.BILINEAR, box=box)
        photo = ImageTk.PhotoImage(display_image)
        if canvas.find_withtag("background"):
            canvas.coords("background", origin_x, origin_y)
            canvas.itemconfigure("background", image=photo)
        else:
            canvas.create_image(origin_x, origin_y, image=photo, anchor="nw", tags="background")
            canvas.tag_lower("background")

    def canvas_point(x, y):
        view_width, view_height = grid["width"] / view_zoom, grid["height"] / view_zoom
        return (origin_x + (x - view_left) * display_size[0] / view_width,
                origin_y + (y - view_top) * display_size[1] / view_height)

    def image_point(x, y):
        return (view_left + (x - origin_x) * grid["width"] / (display_size[0] * view_zoom),
                view_top + (y - origin_y) * grid["height"] / (display_size[1] * view_zoom))

    def set_viewport(left, top):
        nonlocal view_left, view_top
        view_left = min(max(0, left), grid["width"] * (1 - 1 / view_zoom))
        view_top = min(max(0, top), grid["height"] * (1 - 1 / view_zoom))
        redraw()
        draw_image()

    def change_view_zoom(factor=None, event=None):
        nonlocal view_zoom, selected
        x = event.x if event else origin_x + display_size[0] / 2
        y = event.y if event else origin_y + display_size[1] / 2
        x = min(origin_x + display_size[0], max(origin_x, x))
        y = min(origin_y + display_size[1], max(origin_y, y))
        anchor_x, anchor_y = image_point(x, y)
        view_zoom = 1.0 if factor is None else min(6.0, max(1.0, view_zoom * factor))
        selected = None
        view_label.set(f"{view_zoom:.2f}".rstrip("0").rstrip(".") + "×")
        set_viewport(anchor_x - (x - origin_x) * grid["width"] / (display_size[0] * view_zoom),
                     anchor_y - (y - origin_y) * grid["height"] / (display_size[1] * view_zoom))

    def begin_pan(event):
        nonlocal pan_anchor
        pan_anchor = event.x, event.y, view_left, view_top

    def pan_view(event):
        if pan_anchor is not None:
            x, y, left, top = pan_anchor
            set_viewport(left - (event.x - x) * grid["width"] / (display_size[0] * view_zoom),
                         top - (event.y - y) * grid["height"] / (display_size[1] * view_zoom))

    def redraw():
        canvas.delete("overlay")
        x, y, w, h = (grid[k] for k in ("x", "y", "cell_width", "cell_height"))
        if grid_visible.get():
            right, bottom = canvas_point(grid["width"], grid["height"])
            for column in range(x % w, grid["width"], w):
                line_x, _ = canvas_point(column, 0)
                _, first_y = canvas_point(0, 0)
                canvas.create_line(line_x, first_y, line_x, bottom, fill="#657488",
                                   tags=("overlay", "grid"))
            for row in range(y % h, grid["height"], h):
                _, line_y = canvas_point(0, row)
                first_x, _ = canvas_point(0, 0)
                canvas.create_line(first_x, line_y, right, line_y, fill="#657488",
                                   tags=("overlay", "grid"))
            canvas.create_rectangle(*canvas_point(x, y),
                                    *canvas_point(x + grid["columns"] * w, y + grid["rows"] * h),
                                    outline="#a2afbf", tags=("overlay", "grid"))
        if measuring_lanes is not None:
            lanes = measuring_lanes
        else:
            lanes = profile["lanes"] if tracker is None else (tracked_lanes or [])
        for i, lane in enumerate(lanes if roi_visible.get() else []):
            if len(lane["vertices"]) < 3:
                continue
            color = colors[i % len(colors)] if lane.get("valid", True) else "#ff7474"
            for index, fraction in weights(grid, lane["vertices"]):
                row, col = divmod(index, grid["columns"])
                canvas.create_text(*canvas_point(x + (col + .5) * w,
                                                y + (row + .35 + i * .15) * h),
                                   text="%.2f" % (fraction / 65535), fill=color, tags="overlay")
            xy = [v for p in lane["vertices"] for v in canvas_point(*p)]
            canvas.create_polygon(xy, outline=color, fill="", width=2, tags="overlay")
            if tracker is None and measuring_lanes is None:
                for px, py in zip(xy[::2], xy[1::2]):
                    canvas.create_oval(px - 5, py - 5, px + 5, py + 5, fill=color, tags="overlay")
        right, bottom = origin_x + display_size[0], origin_y + display_size[1]
        canvas_width, canvas_height = canvas.winfo_width(), canvas.winfo_height()
        for left, top, end_x, end_y in (
            (0, 0, canvas_width, origin_y), (0, bottom, canvas_width, canvas_height),
            (0, origin_y, origin_x, bottom), (right, origin_y, canvas_width, bottom),
        ):
            if left < end_x and top < end_y:
                canvas.create_rectangle(left, top, end_x, end_y, fill=canvas["bg"],
                                        outline="", tags="overlay")

    def resize_preview(event):
        nonlocal scale, origin_x, origin_y, display_size
        scale = min(event.width / grid["width"], event.height / grid["height"])
        display_size = (max(1, round(grid["width"] * scale)), max(1, round(grid["height"] * scale)))
        origin_x = (event.width - display_size[0]) // 2
        origin_y = (event.height - display_size[1]) // 2
        redraw()
        draw_image()

    def fullscreen(enabled=None):
        if enabled is None:
            enabled = not root.attributes("-fullscreen")
        root.attributes("-fullscreen", enabled)

    def apply_roi_visibility():
        nonlocal selected
        selected = None
        redraw()

    def toggle_roi():
        roi_visible.set(not roi_visible.get())
        apply_roi_visibility()

    def toggle_grid():
        grid_visible.set(not grid_visible.get())
        redraw()

    def press(event):
        nonlocal selected
        if (not roi_visible.get() or tracker is not None or focus_active
                or not origin_x <= event.x <= origin_x + display_size[0]
                or not origin_y <= event.y <= origin_y + display_size[1]):
            return
        choices = [(abs(event.x - px) + abs(event.y - py), i, j)
                   for i, lane in enumerate(profile["lanes"])
                   for j, point in enumerate(lane["vertices"])
                   for px, py in [canvas_point(*point)]]
        distance, lane, point = min(choices)
        selected = (lane, point) if distance < 16 else None

    def drag(event):
        if selected is None or focus_active:
            return
        i, j = selected
        points = profile["lanes"][i]["vertices"]
        raw_x, raw_y = image_point(event.x, event.y)
        x = min(grid["width"], max(0, round(raw_x)))
        y = min(grid["height"], max(0, round(raw_y)))
        candidate = points.copy()
        candidate[j] = [x, y]
        if valid_polygon(candidate, grid["width"], grid["height"]):
            points[j] = [x, y]
            redraw()

    def add_roi():
        nonlocal selected
        if tracker is not None or focus_active or busy:
            messagebox.showinfo("ROI", "Stop tracking or autofocus before editing the ROI list.")
            return
        lanes = profile["lanes"]
        if len(lanes) >= MAX_ROIS:
            messagebox.showinfo("ROI", "Maximum 8 ROIs.")
            return
        width = grid["columns"] * grid["cell_width"]
        height = grid["rows"] * grid["cell_height"]
        left = grid["x"] + width * (1 + len(lanes)) // (MAX_ROIS + 3)
        top = grid["y"] + height // 4
        right = min(grid["x"] + width, left + max(2, width // 5))
        bottom = min(grid["y"] + height, top + max(2, height // 2))
        lanes.append({"vertices": [[left, top], [right, top], [right, bottom], [left, bottom]],
                      "priority": 1, "floor": .4, "reference": 1})
        selected = (len(lanes) - 1, 0)
        redraw()

    def remove_roi():
        nonlocal selected
        if tracker is not None or focus_active or busy:
            messagebox.showinfo("ROI", "Stop tracking or autofocus before editing the ROI list.")
            return
        lanes = profile["lanes"]
        if len(lanes) <= 1:
            messagebox.showinfo("ROI", "Keep at least one ROI for autofocus.")
            return
        del lanes[selected[0] if selected is not None else -1]
        selected = None
        redraw()

    def image():
        nonlocal source_image, image_path
        if focus_active:
            return
        path = filedialog.askopenfilename(filetypes=[("Images", "*.png *.gif *.ppm *.pgm")])
        if not path:
            return
        try:
            from PIL import Image
            with Image.open(path) as candidate:
                if candidate.size != (grid["width"], grid["height"]):
                    raise ValueError("Image dimensions must match the RAWFE profile")
                source_image = candidate.convert("RGB")
            stop_preview()
            image_path = path
            draw_image()
        except (OSError, ValueError, ImportError) as error:
            messagebox.showerror("Image", str(error))

    def save():
        path = filedialog.asksaveasfilename(defaultextension=".afcfg")
        if path:
            try:
                export(profile, path)
            except (ValueError, OSError, struct.error) as error:
                messagebox.showerror("Export", str(error))

    def zoom_demo():
        from zoom_dialog import open_zoom_demo
        open_zoom_demo(root, copy.deepcopy(profile), source_image, weights, encode_profile)

    def toggle_zoom_tracking(by_position=False):
        nonlocal tracker, tracked_lanes, selected, last_tracking_frame, tracked_zoom, last_auto_zoom, focus_active
        nonlocal manual_tracked_zoom, tracking_after, manual_tracking_deadline
        if focus_active or busy:
            return
        tracked_zoom = last_auto_zoom = manual_tracked_zoom = None
        manual_tracking_deadline = None
        tracking_after = 0
        if tracker is not None:
            tracker = None
            tracked_lanes = None
            tracking_status.set("")
        else:
            if (preview is None or source_image is None or paused or focus_active
                    or time.monotonic() - live_frame_time > 2):
                messagebox.showinfo("Track live zoom", "Start live preview and align the reference ROIs first.")
                return
            from zoom_tracking import LiveZoomTracker
            try:
                if by_position:
                    from live_focus import LensConnect
                    from zoom_bootstrap import capture_table, save_table, table_path
                    if connected is None:
                        return
                    settings = connected
                    path = (Path(profile["zoom_calibration_file"]) if profile.get("zoom_calibration_file")
                            else table_path(profile, settings))

                    def read_position():
                        return studio_request(settings, LensConnect.device_command(settings)
                                              + "cat zoom_position")

                    if path.is_file() or profile.get("zoom_calibration_file"):
                        calibration = json.loads(path.read_text(encoding="utf-8"))
                        tracker = LensPositionTracker(copy.deepcopy(profile), calibration, read_position)
                    else:
                        snapshot, stream = copy.deepcopy(profile), preview
                        selected = None
                        focus_active = True
                        tracking_status.set("First run · measuring zoom positions around the reference…")

                        def calibrate():
                            calibration = capture_table(snapshot, settings, stream)
                            model = LensPositionTracker(snapshot, calibration, read_position)
                            save_table(path, calibration)
                            return model

                        def finish(model, error):
                            nonlocal focus_active, tracker
                            focus_active = False
                            if error:
                                tracking_status.set("Zoom table was not saved")
                                messagebox.showerror("Zoom calibration", error)
                                return
                            tracker = model
                            tracking_status.set(f"Zoom table saved · reference {model.calibration['reference_zoom']}")
                            redraw()

                        run_ssh(calibrate, finish)
                        return
                else:
                    tracker = LiveZoomTracker(copy.deepcopy(profile), source_image)
            except (ValueError, ImportError, KeyError, OSError) as error:
                messagebox.showerror("Track live zoom", str(error))
                return
            tracking_status.set("Reading lens zoom position…" if by_position
                                else "Matching live frame to reference…")
            last_tracking_frame = 0
            selected = None
        redraw()

    def finish_tracking(use_projection=True, status_message="ROI editing enabled"):
        nonlocal manual_tracking_deadline
        if focus_active or busy:
            return
        if use_projection and tracked_lanes and all(lane["valid"] for lane in tracked_lanes):
            polygons = [[list(point) for point in dict.fromkeys(
                tuple(p) for p in lane["vertices"])] for lane in tracked_lanes]
            if all(valid_polygon(points, grid["width"], grid["height"]) for points in polygons):
                for lane, points in zip(profile["lanes"], polygons):
                    lane["vertices"] = points
            else:
                status_message = "Projection could not be saved · adjust the ROI manually"
        manual_tracking_deadline = None
        if tracker is not None:
            toggle_zoom_tracking()
        tracking_status.set(status_message)

    def update_zoom_tracking():
        nonlocal tracked_lanes, tracking_pending, last_tracking_frame, tracked_zoom, last_auto_zoom
        if measuring_lanes is not None:
            root.after(350, update_zoom_tracking)
            return
        try:
            owner, measured_frame, result, position, error = tracking_results.get_nowait()
        except queue.Empty:
            pass
        else:
            tracking_pending = False
            if owner is tracker and measured_frame > tracking_after:
                tracked_lanes = result
                if isinstance(owner, LensPositionTracker):
                    tracked_zoom = position
                else:
                    tracked_zoom = manual_tracked_zoom if result is not None else None
                tracking_status.set(error or (
                    f"Zoom tracking · {sum(lane['valid'] for lane in result)}/{len(result)} ROIs covered"))
                redraw()
                if tracked_zoom is not None and all(lane["valid"] for lane in result):
                    if manual_tracking_deadline is not None and (
                            not auto_focus_after_zoom.get() or tracked_zoom == last_auto_zoom):
                        finish_tracking()
                    elif last_auto_zoom is None or not auto_focus_after_zoom.get():
                        last_auto_zoom = tracked_zoom
                    elif tracked_zoom != last_auto_zoom and not busy and not paused:
                        last_auto_zoom = tracked_zoom
                        export_to_camera(apply_focus=True, automatic=True)
        if manual_tracking_deadline is not None and not busy and time.monotonic() >= manual_tracking_deadline:
            finish_tracking(False, "Could not match post-zoom ROI · adjust it manually")
        if tracker is not None and not paused and time.monotonic() - live_frame_time > 2:
            if tracked_lanes is not None:
                tracked_lanes = None
                redraw()
            tracking_status.set("Waiting for fresh live video")
        elif (tracker is not None and not paused and not busy and not tracking_pending
              and live_frame_time > tracking_after and live_frame_time != last_tracking_frame):
            owner, frame = tracker, source_image
            measured_frame = live_frame_time
            tracking_pending = True
            last_tracking_frame = live_frame_time

            def work():
                try:
                    lanes, position = owner.update(frame)
                except Exception as error:
                    tracking_results.put((owner, measured_frame, None, None, str(error)))
                else:
                    tracking_results.put((owner, measured_frame, lanes, position, None))

            threading.Thread(target=work, daemon=True).start()
        root.after(350, update_zoom_tracking)

    def show_trace():
        path = filedialog.askopenfilename(filetypes=[("CSV trace", "*.csv")])
        if not path:
            return
        try:
            with open(path, newline="", encoding="utf-8") as source:
                samples = [(int(r["position"]), [float(r["q%d" % i]) for i in (1, 2, 3)],
                            r["source"]) for r in csv.DictReader(source)]
            if not samples:
                raise ValueError("Trace is empty")
        except (ValueError, KeyError, OSError) as error:
            messagebox.showerror("Trace", str(error))
            return
        window = tk.Toplevel(root)
        window.title("Focus scores — " + samples[0][2])
        plot = tk.Canvas(window, width=650, height=300, bg="#15212e")
        plot.pack()
        plot.create_line(45, 20, 45, 260, 630, 260, fill="white")
        plot.create_text(20, 20, text="1.0", fill="white")
        plot.create_text(330, 280, text="Lens position", fill="white")
        low, high = min(r[0] for r in samples), max(r[0] for r in samples)
        for lane, color in enumerate(colors):
            plot.create_text(90 + lane * 75, 16, text="Lane %d" % (lane + 1), fill=color)
            for position, scores, _ in samples:
                x = 45 + 580 * (position - low) / max(1, high - low)
                y = 260 - 240 * scores[lane]
                plot.create_oval(x - 3, y - 3, x + 3, y + 3, fill=color, outline="")

    def show_comparison():
        if image_path is None:
            messagebox.showinfo("Sobel comparison", "Open a sample image first.")
            return
        try:
            result = compare_image(image_path, profile)
        except ImportError:
            messagebox.showerror("Sobel comparison", "Install opencv-python on the PC.")
            return
        except (ValueError, OSError) as error:
            messagebox.showerror("Sobel comparison", str(error))
            return
        lines = ["Simulated Sobel FV on grid coverage", "Lane | Center | Area | Pixel mask"]
        for i, values in enumerate(result, 1):
            lines.append("%d | %s" % (i, " | ".join(
                "n/a" if value is None else "%.2f" % value for value in values)))
        messagebox.showinfo("Sobel comparison", "\n".join(lines))

    def stop_preview():
        nonlocal preview, paused
        if tracker is not None:
            toggle_zoom_tracking()
        if preview is not None:
            preview.close()
            preview = None
        paused = False
        status.set("")

    def toggle_preview():
        nonlocal preview, paused, source_image, image_path, preview_size
        if preview is not None:
            paused = not paused
            status.set("Preview paused" if paused else "Live preview")
            return
        if connected is None:
            connection_dialog()
            return
        try:
            from live_preview import LivePreview
            import PIL.ImageTk  # Check the PC dependency before opening SSH.
            decode_scale = min(1, 960 / grid["width"], 650 / grid["height"])
            preview_size = (int(connected.get("rtp_width", round(grid["width"] * decode_scale))),
                            int(connected.get("rtp_height", round(grid["height"] * decode_scale))))
            if not all(1 <= value <= 4096 for value in preview_size):
                raise ValueError("Invalid RTP preview dimensions")
            preview = LivePreview(connected, *preview_size)
        except (OSError, ValueError, ImportError, KeyError) as error:
            messagebox.showerror("Live preview", str(error))
            return
        source_image = None
        image_path = None
        draw_image()
        status.set("Waiting for camera video…")

    def run_ssh(operation, finished):
        nonlocal busy
        if busy:
            return
        busy = True
        connect_button.config(state="disabled")
        tools_menu.entryconfigure("Export to camera", state="disabled")
        focus_button.config(state="disabled")

        def work():
            try:
                result = operation()
            except Exception as error:
                jobs.put((finished, None, str(error)))
            else:
                jobs.put((finished, result, None))

        threading.Thread(target=work, daemon=True).start()

    def manual_zoom(direction):
        nonlocal focus_active, tracked_lanes, tracked_zoom, manual_tracked_zoom, tracking_after, manual_tracking_deadline
        if connected is None or busy:
            return
        if tracker is None and scale_roi_on_manual_zoom.get():
            toggle_zoom_tracking()
            if tracker is None:
                return
        from zoom_bootstrap import nudge_zoom
        settings = connected
        focus_active = True
        tracked_lanes = tracked_zoom = None
        manual_tracked_zoom = None
        tracking_after = time.monotonic()
        redraw()
        connection.set("Moving zoom…")

        def finish(position, error):
            nonlocal focus_active, manual_tracked_zoom, tracking_after, last_auto_zoom, manual_tracking_deadline
            focus_active = False
            before, target = position if not error else (None, None)
            if tracker is not None:
                tracking_after = time.monotonic() + 1
                manual_tracked_zoom = target
                if before != target:
                    last_auto_zoom = before
                tracking_status.set("Waiting for post-zoom video to update ROIs…")
                if not isinstance(tracker, LensPositionTracker):
                    if error:
                        finish_tracking(False)
                    else:
                        manual_tracking_deadline = tracking_after + 8
            connection.set(f'Zoom {target} · {settings["ip"]}' if not error else "Zoom move failed")
            if error:
                messagebox.showerror("Manual zoom", error)

        run_ssh(lambda: nudge_zoom(settings, direction), finish)

    def connect_camera(settings):
        nonlocal connected
        if busy:
            return
        stop_preview()
        connected = None
        connection.set(f'Connecting to {settings["user"]}@{settings["ip"]}…')

        def finish(architecture, error):
            nonlocal connected
            if error:
                connection.set("SSH disconnected")
                messagebox.showerror("Connect camera", error)
                return
            connected = settings
            profile["preview"] = settings
            connection.set(f'SSH {settings["user"]}@{settings["ip"]}:{settings["ssh_port"]} ({architecture})')
            toggle_preview()

        run_ssh(lambda: studio_request(settings, "uname -m"), finish)

    def connection_dialog():
        if busy:
            return
        window = tk.Toplevel(root)
        window.title("Connect camera")
        window.transient(root)
        window.grab_set()
        fields = (
            ("ip", "Camera SSH IP", ""),
            ("user", "SSH user", "root"),
            ("ssh_port", "SSH port", 22),
            ("identity", "Private key (optional)", ""),
            ("interface", "Camera network interface", "eth0"),
            ("rtp_destination", "Current RTP destination IP", ""),
            ("rtp_port", "RTP port", 5000),
            ("payload_type", "H.264 RTP payload type", 96),
            ("remote_config", "Export path on camera", "/tmp/af-studio/lanes.afcfg"),
        )
        saved = profile.get("preview", {})
        entries = {}
        for row, (key, label, default) in enumerate(fields):
            tk.Label(window, text=label).grid(row=row, column=0, sticky="e", padx=8, pady=3)
            entry = tk.Entry(window, width=39)
            entry.insert(0, saved.get(key, default))
            entry.grid(row=row, column=1, padx=8, pady=3)
            entries[key] = entry

        def submit():
            settings = {**saved, **{key: entry.get().strip() for key, entry in entries.items()}}
            try:
                for key in ("ssh_port", "rtp_port", "payload_type"):
                    settings[key] = int(settings[key])
                ssh_args(settings["ip"], settings["user"], settings["ssh_port"], batch=True)
                upload_request(settings["remote_config"], b"")
            except (ValueError, argparse.ArgumentTypeError) as error:
                messagebox.showerror("Camera settings", str(error), parent=window)
                return
            window.destroy()
            connect_camera(settings)

        tk.Button(window, text="Connect and preview", command=submit).grid(
            row=len(fields), column=1, sticky="e", padx=8, pady=8)
        entries["ip"].focus_set()
        window.bind("<Return>", lambda event: submit())

    def export_to_camera(apply_focus=False, automatic=False):
        nonlocal focus_active, measuring_lanes, selected
        if connected is None or busy:
            return
        if tracker is not None and (paused or tracked_lanes is None
                                    or time.monotonic() - live_frame_time > 2):
            messagebox.showinfo("Track live zoom", "Wait for a valid projection on fresh video.")
            return
        numeric_position = tracked_zoom if isinstance(tracker, LensPositionTracker) else manual_tracked_zoom
        if apply_focus and tracker is not None and numeric_position is None:
            messagebox.showinfo("Live autofocus", "Use the Studio zoom buttons or Track zoom position before AF on projected ROIs.")
            return
        if apply_focus and preview is None:
            toggle_preview()
            if preview is None:
                return
        focus_preview = preview if apply_focus else None
        settings = connected
        destination = settings.get("remote_config", "/tmp/af-studio/lanes.afcfg")
        try:
            payload, _ = encode_profile(profile, projected_lanes=tracked_lanes)
            command = upload_request(destination, payload)
        except (ValueError, argparse.ArgumentTypeError, struct.error) as error:
            messagebox.showerror("Export to camera", str(error))
            return
        # Create only the Studio staging directory. Custom paths must already exist.
        if destination == "/tmp/af-studio/lanes.afcfg":
            command = "umask 077; mkdir -p /tmp/af-studio && " + command
        connection.set(f'{"Exporting and measuring live focus on" if apply_focus else "Uploading to"} {settings["ip"]}…')
        snapshot = copy.deepcopy(profile) if apply_focus else None
        check_zoom = None
        if snapshot is not None and tracked_lanes is not None:
            snapshot["lanes"] = copy.deepcopy(tracked_lanes)
            owner, position = tracker, numeric_position

            def check_zoom():
                if isinstance(owner, LensPositionTracker):
                    owner.require_position(position)
                else:
                    from live_focus import LensConnect
                    actual = int(studio_request(settings, LensConnect.device_command(settings) + "cat zoom_position"))
                    if actual != position:
                        raise ValueError(f"Zoom changed from {position} to {actual} during autofocus")

        focus_active = apply_focus
        if snapshot is not None:
            measuring_lanes = snapshot["lanes"]
            selected = None
            redraw()

        def finish(result, error):
            nonlocal focus_active, measuring_lanes
            focus_active = False
            measuring_lanes = None
            if apply_focus and manual_tracking_deadline is not None:
                zoom_changed = error and ("Zoom changed" in error or "Zoom moved" in error)
                finish_tracking(not zoom_changed, "ROI editing enabled after zoom")
            redraw()
            connection.set(f'SSH {settings["user"]}@{settings["ip"]}:{settings["ssh_port"]}')
            if automatic:
                connection.set(f"Auto AF · {error or result}")
                return
            if error:
                messagebox.showerror("Live autofocus" if apply_focus else "Export to camera", error)
            else:
                message = f'Saved to {settings["ip"]}:{destination}'
                if result:
                    message += f"\n{result}"
                messagebox.showinfo("Live autofocus" if apply_focus else "Export to camera", message)

        def apply():
            if check_zoom is not None:
                check_zoom()
            studio_request(settings, command, payload)
            if snapshot is not None:
                from live_focus import run_live_focus
                if check_zoom is not None:
                    from zoom_bootstrap import focus_hint_for, load_focus_history, save_table, table_path
                    path = table_path(owner.profile, settings).with_suffix(".focus.json")
                    history = load_focus_history(path)
                    hint = focus_hint_for(history, position)

                    def save_focus(best, scores):
                        code = str(position)
                        history.pop(code, None)
                        history[code] = {"position": best, "scores": scores}
                        save_table(path, dict(list(history.items())[-64:]))

                    return run_live_focus(snapshot, settings, report=lambda _: None,
                                          preview=focus_preview, check_zoom=check_zoom,
                                          focus_hint=hint, on_lock=save_focus)
                return run_live_focus(snapshot, settings, report=lambda _: None,
                                      preview=focus_preview)
            return None

        run_ssh(apply, finish)

    def refresh_preview():
        nonlocal source_image, busy, live_frame_time
        try:
            finished, output, error = jobs.get_nowait()
        except queue.Empty:
            pass
        else:
            busy = False
            finished(output, error)
            connect_button.config(state="normal")
            tools_menu.entryconfigure("Export to camera", state="normal" if connected else "disabled")
            focus_button.config(state="normal" if connected else "disabled")
        if preview is not None:
            from PIL import Image
            if preview.error:
                error = preview.error
                stop_preview()
                status.set(error)
            elif not paused:
                try:
                    frame = preview.frames.get_nowait()
                except queue.Empty:
                    pass
                else:
                    source_image = Image.frombytes("RGB", preview_size, frame)
                    live_frame_time = time.monotonic()
                    draw_image()
                    status.set("Live preview")
        root.after(25, refresh_preview)

    def close():
        if focus_active:
            messagebox.showinfo("Live autofocus", "Wait for focus verification or lens restoration to finish.")
            return
        stop_preview()
        root.destroy()

    controls = tk.Frame(root)
    controls.pack(fill="x")
    connect_button = tk.Button(controls, text="Connect SSH", command=connection_dialog)
    connect_button.pack(side="left")
    focus_button = tk.Button(controls, text="Export + Focus", state="disabled",
                             command=lambda: export_to_camera(apply_focus=True))
    focus_button.pack(side="left")
    for label, action in (("Live / Pause", toggle_preview), ("Fullscreen (F11)", fullscreen)):
        tk.Button(controls, text=label, command=action).pack(side="left")
    tools_button = tk.Menubutton(controls, text="Tools", relief="raised")
    tools_menu = tk.Menu(tools_button, tearoff=False)
    tools_button.configure(menu=tools_menu)
    tools_button.pack(side="left")
    tools_menu.add_command(label="Export to camera", command=export_to_camera, state="disabled")
    for label, action in (("Open image", image), ("Export profile", save),
                          ("Compare Sobel FV", show_comparison), ("Open FV trace", show_trace),
                          ("Zoom ROI", zoom_demo), ("Track live zoom", toggle_zoom_tracking),
                          ("Track zoom position", lambda: toggle_zoom_tracking(by_position=True)),
                          ("Stop preview", lambda: None if focus_active else stop_preview())):
        tools_menu.add_command(label=label, command=action)
    tk.Label(root, textvariable=connection, anchor="w").pack(fill="x")
    tk.Checkbutton(controls, text="ROI (R)", variable=roi_visible,
                   command=apply_roi_visibility).pack(side="left")
    tk.Checkbutton(controls, text="Grid (G)", variable=grid_visible,
                   command=redraw).pack(side="left")
    zoom_controls = tk.Frame(root)
    zoom_controls.pack(fill="x")
    tk.Button(zoom_controls, text="Add ROI", command=add_roi).pack(side="left")
    tk.Button(zoom_controls, text="Remove ROI", command=remove_roi).pack(side="left")
    tk.Button(zoom_controls, text="Edit ROI", command=finish_tracking).pack(side="left")
    tk.Button(zoom_controls, text="Zoom −", command=lambda: manual_zoom(-1)).pack(side="left")
    tk.Button(zoom_controls, text="Zoom +", command=lambda: manual_zoom(1)).pack(side="left")
    tk.Checkbutton(zoom_controls, text="Scale ROI with zoom", variable=scale_roi_on_manual_zoom).pack(side="left")
    tk.Checkbutton(zoom_controls, text="Auto AF after zoom",
                   variable=auto_focus_after_zoom).pack(side="left")
    tk.Label(zoom_controls, text="View zoom").pack(side="left", padx=(12, 0))
    tk.Button(zoom_controls, text="−", command=lambda: change_view_zoom(1 / 1.25)).pack(side="left")
    tk.Button(zoom_controls, textvariable=view_label, command=change_view_zoom).pack(side="left")
    tk.Button(zoom_controls, text="+", command=lambda: change_view_zoom(1.25)).pack(side="left")
    tk.Label(root, textvariable=status, anchor="w").pack(fill="x")
    tk.Label(root, textvariable=tracking_status, anchor="w").pack(fill="x")
    canvas.pack(fill="both", expand=True)
    canvas.bind("<Configure>", resize_preview)
    canvas.bind("<Button-1>", press)
    canvas.bind("<B1-Motion>", drag)
    canvas.bind("<MouseWheel>", lambda event: change_view_zoom(1.25 if event.delta > 0 else 1/1.25, event))
    canvas.bind("<ButtonPress-2>", begin_pan)
    canvas.bind("<B2-Motion>", pan_view)
    root.bind("<F11>", lambda event: fullscreen())
    root.bind("<Escape>", lambda event: fullscreen(False))
    root.bind("<KeyPress-r>", lambda event: toggle_roi())
    root.bind("<KeyPress-g>", lambda event: toggle_grid())
    redraw()
    root.protocol("WM_DELETE_WINDOW", close)
    root.after(25, refresh_preview)
    root.after(350, update_zoom_tracking)
    if auto_live:
        if "preview" in profile:
            root.after(0, lambda: connect_camera({"ssh_port": 22, **profile["preview"]}))
        else:
            root.after(0, connection_dialog)
    root.mainloop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, help="Load JSON profile")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--gui", action="store_true")
    mode.add_argument("--export", type=Path)
    parser.add_argument("--live", action="store_true", help="Start camera preview when opening the GUI")
    frozen = getattr(sys, "frozen", False)
    args = parser.parse_args(["--gui", "--live"] if frozen and len(sys.argv) == 1 else None)
    profile_path = args.profile
    if profile_path is None and frozen:
        profile_path = Path(__file__).with_name("lanes.debug.json")
    profile = (json.loads(profile_path.read_text(encoding="utf-8"))
               if profile_path else default_profile())
    if args.gui:
        open_editor(profile, args.live)
    else:
        export(profile, args.export)


if __name__ == "__main__":
    main()
