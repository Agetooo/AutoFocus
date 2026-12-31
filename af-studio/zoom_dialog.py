"""Studio preview of zoom-adaptive mapping. Has no lens or network side effects."""

import json
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox

from zoom_roi import demo_calibration, matrix_for, project_lanes


def open_zoom_demo(root, profile, reference_image, weights, encode_profile):
    window = tk.Toplevel(root)
    window.title("Zoom ROI — simulation")
    grid = profile["grid"]
    size = grid["width"], grid["height"]
    scale = min(960 / size[0], 540 / size[1])
    dimensions = tuple(round(value * scale) for value in size)
    canvas = tk.Canvas(window, width=dimensions[0], height=dimensions[1], bg="#17232f")
    canvas.pack()
    calibration = demo_calibration(grid)
    zoom = tk.DoubleVar(value=1)
    status = tk.StringVar()
    tk.Label(window, textvariable=status, justify="left").pack(anchor="w")
    photo = None
    image = None
    if reference_image is not None:
        import cv2
        import numpy as np
        from PIL import Image, ImageTk
        image = np.array(reference_image.resize(dimensions))

    def draw(_=None):
        nonlocal photo
        z = zoom.get()
        lanes = project_lanes(profile, calibration, z, "mock")
        canvas.delete("all")
        if image is not None:
            h = np.array(matrix_for(calibration, z, size, "mock")).reshape(3, 3)
            s = np.diag([scale, scale, 1])
            warped = cv2.warpPerspective(image, s @ h @ np.linalg.inv(s), dimensions)
            photo = ImageTk.PhotoImage(Image.fromarray(warped), master=window)
            canvas.create_image(0, 0, image=photo, anchor="nw")
        x, y, w, h = (grid[k] for k in ("x", "y", "cell_width", "cell_height"))
        lines = [f"Simulated calibration · {z:.2f}× · no lens or H3A commands"]
        colors = ("#47d9ff", "#ffcb70", "#cfadff")
        for index, lane in enumerate(lanes, 1):
            color = colors[(index - 1) % len(colors)]
            entries = weights(grid, lane["vertices"]) if lane["vertices"] else []
            for cell, _ in entries:
                row, column = divmod(cell, grid["columns"])
                left, top = x + column*w, y + row*h
                canvas.create_rectangle(left*scale, top*scale, (left+w)*scale, (top+h)*scale,
                                        outline=color, stipple="gray50")
            if len(lane["vertices"]) >= 3:
                canvas.create_polygon([v * scale for p in lane["vertices"] for v in p],
                                      outline=color, fill="", width=2)
            lines.append(f"Lane {index} · {'valid' if lane['valid'] else 'invalid'} · "
                         f"visible {lane['visibility']:.0%} · H3A coverage {lane['coverage']:.0%} · {len(entries)} cells")
        status.set("\n".join(lines))
        save_button.configure(state="normal" if all(lane["valid"] for lane in lanes) else "disabled")

    def save():
        path = filedialog.asksaveasfilename(parent=window, defaultextension=".afcfg")
        if not path:
            return
        try:
            lanes = project_lanes(profile, calibration, zoom.get(), "mock")
            binary, debug = encode_profile(profile, projected_lanes=lanes)
            debug["zoom_simulation"] = {"zoom": zoom.get(), "calibration": calibration}
            target = Path(path)
            target.write_bytes(binary)
            target.with_suffix(".debug.json").write_text(json.dumps(debug, indent=2), encoding="utf-8")
        except (OSError, ValueError) as error:
            messagebox.showerror("Zoom ROI", str(error), parent=window)

    slider = tk.Scale(window, from_=.75, to=2, resolution=.01, orient="horizontal",
                      variable=zoom, command=draw)
    slider.pack(fill="x")
    save_button = tk.Button(window, text="Export simulated snapshot", command=save)
    save_button.pack(anchor="e")
    draw()
