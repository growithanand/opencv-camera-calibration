"""Write the side-by-side comparison from the same predictions used for scoring."""

import json

import cv2 as cv
import numpy as np

from calibrate import write_image


ERROR_SCALE = 60
INK = (50, 44, 33)
BLUE = (205, 114, 22)
GREEN = (94, 146, 25)
ORANGE = (15, 100, 220)
PANEL_WIDTH = 390
PANEL_HEIGHT = 285


def label(image, text, point, scale=0.58, color=INK, thickness=1):
    cv.putText(image, text, point, cv.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv.LINE_AA)


def checkerboard_panel(frame, image_size, corners):
    """Crop all three panels to the board and convert pixel positions into panel coordinates."""
    left, top = np.maximum(np.floor(corners.min(axis=0)).astype(int) - 20, 0)
    right, bottom = np.minimum(
        np.ceil(corners.max(axis=0)).astype(int) + 21, image_size
    )
    height, width = bottom - top, right - left
    scale = min(PANEL_WIDTH / width, PANEL_HEIGHT / height)
    display_width, display_height = max(1, round(width * scale)), max(1, round(height * scale))
    x, y = (PANEL_WIDTH - display_width) // 2, (PANEL_HEIGHT - display_height) // 2
    panel = np.full((PANEL_HEIGHT, PANEL_WIDTH, 3), 242, dtype=np.uint8)
    if frame is not None:
        crop = frame[top:bottom, left:right]
        resized = cv.resize(crop, (display_width, display_height), interpolation=cv.INTER_LINEAR)
        panel[y:y + display_height, x:x + display_width] = cv.addWeighted(
            resized, 0.60, np.full_like(resized, 255), 0.40, 0
        )
    display_scale = np.array([display_width / width, display_height / height])
    positions = (corners - [left, top]) * display_scale + [x, y]
    return panel, positions, display_scale


def draw_comparison(photo, image_size, measured, anchors, estimates, rms, name):
    panel, positions, scale = checkerboard_panel(photo, image_size, measured)
    detected = panel.copy()
    for position, used_for_pose in zip(positions, anchors):
        point = tuple(np.rint(position).astype(int))
        color = BLUE if used_for_pose else GREEN
        cv.circle(detected, point, 5, (255, 255, 255), 2, cv.LINE_AA)
        cv.circle(detected, point, 4, color, -1, cv.LINE_AA)

    panels = [detected]
    for predicted, color in zip(estimates, (BLUE, ORANGE)):
        marked = panel.copy()
        ends = positions[~anchors] + (predicted - measured[~anchors]) * scale * ERROR_SCALE
        for start, end in zip(positions[~anchors], ends):
            start, end = tuple(np.rint(start).astype(int)), tuple(np.rint(end).astype(int))
            cv.arrowedLine(marked, start, end, (255, 255, 255), 4, cv.LINE_AA, tipLength=0.32)
            cv.arrowedLine(marked, start, end, color, 2, cv.LINE_AA, tipLength=0.32)
            cv.circle(marked, start, 2, (255, 255, 255), -1, cv.LINE_AA)
        panels.append(marked)

    canvas = np.full((455, 1230, 3), (247, 249, 252), dtype=np.uint8)
    label(canvas, "One held-out view, two camera models", (20, 37), 0.9, thickness=2)
    label(canvas, f"{name} | RMS values are for this view", (20, 64), 0.52)
    titles = ("Detected corners", f"OpenCV  |  {rms[0]:.3f} px RMS",
              f"Neural lens  |  {rms[1]:.3f} px RMS")
    for i, (marked, title) in enumerate(zip(panels, titles)):
        x, y = 20 + i * 400, 108
        label(canvas, title, (x, 96), 0.62, thickness=2)
        canvas[y:y + PANEL_HEIGHT, x:x + PANEL_WIDTH] = marked
    label(canvas, "Blue: pose corners", (20, 421), color=BLUE)
    label(canvas, "Green: scored corners", (205, 421), color=GREEN)
    label(canvas, f"Arrows: from detection to prediction (offset magnified {ERROR_SCALE}x).",
          (448, 421), 0.59)
    return canvas


def save_comparison(output, photo, measured, anchors, estimates, reports):
    """Write aggregate and per-view error summaries and a plot of the first held-out view."""
    opencv, neural = reports
    names = ("opencv", "neural")
    methods = {
        name: {key: report[key] for key in ("rms_px", "p95_px")}
        for name, report in zip(names, reports)
    }
    views = [
        {
            "image": baseline["image"],
            "scored_corners": baseline["scored_corners"],
            "opencv_rms_px": baseline["rms_px"],
            "neural_rms_px": learned["rms_px"],
        }
        for baseline, learned in zip(opencv["views"], neural["views"], strict=True)
    ]
    summary = {
        "image_size": opencv["image_size"],
        "board_pattern": opencv["board_pattern"],
        "training_images": opencv["training_images"],
        "test_images": opencv["test_images"],
        "pose_corners_per_test_photo": opencv["pose_corners_per_test_photo"],
        "total_scored_corners": opencv["total_scored_corners"],
        "neural_steps": neural["model"]["steps"],
        "methods": methods,
        "views": views,
    }
    first = views[0]
    rms = first["opencv_rms_px"], first["neural_rms_px"]
    canvas = draw_comparison(photo, opencv["image_size"], measured, anchors, estimates, rms, first["image"])
    write_image(output / "comparison.png", canvas)
    (output / "comparison.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"\nComparison saved to {output}")
