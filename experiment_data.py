"""Frozen checkerboard measurements and the report format for this experiment."""

import hashlib
from html import escape
import json
from pathlib import Path
from string import Template

import cv2 as cv
import numpy as np

from calibrate import read_image


def load_dataset(path, photos=None):
    """Load frozen corners and verify the hashes when local photos are provided."""
    data = json.loads(path.read_text(encoding="utf-8"))
    train, test = data["training_images"], data["test_images"]
    names = train + test
    if not train or not test or len(set(names)) != len(names) or set(names) != set(data["views"]):
        raise ValueError("The two splits must be nonempty, disjoint, and cover the recorded views.")
    board = np.asarray(data["board_points_xyz"], dtype=np.float32)
    cols, rows = data["board_pattern"]
    if board.shape != (cols * rows, 3) or not np.isfinite(board).all():
        raise ValueError("The recorded 3D points must be finite and match the board size.")
    width, height = data["image_size"]
    if any(type(size) is not int or size <= 0 for size in (width, height)):
        raise ValueError("The image width and height must be positive integers.")
    points = {}
    for name in names:
        if Path(name).name != name:
            raise ValueError(f"Expected a bare filename in the dataset, got {name}.")
        view = data["views"][name]
        if photos is not None:
            digest = hashlib.sha256((photos / name).read_bytes()).hexdigest()
            if digest != view["sha256"]:
                raise ValueError(f"{name} differs from the image used to measure its corners.")
        measured = np.asarray(view["pixels_xy"], dtype=np.float32)
        if (measured.shape != (len(board), 2) or not np.isfinite(measured).all()
                or (measured < 0).any() or (measured >= [width, height]).any()):
            raise ValueError(f"Invalid corner measurements for {name}.")
        points[name] = measured

    anchors = np.zeros(len(board), dtype=bool)
    indices = data["pose_corner_indices"]
    if (len(set(indices)) != len(indices) or len(indices) < 6 or len(indices) >= len(board)
            or any(type(index) is not int or not 0 <= index < len(board) for index in indices)):
        raise ValueError("The dataset needs pose corners and separate scoring corners.")
    anchors[indices] = True
    return data, board, points, anchors


def estimate_pose(board, observed, matrix, distortion):
    success, rotation, translation = cv.solvePnP(board, observed, matrix, distortion)
    if not success:
        raise ValueError("Could not estimate a test photo's board pose from the pose corners.")
    return rotation, translation


def write_overlay(photo, image_size, measured, predicted, output):
    """Plot the measured scoring corners and exaggerate prediction offsets for visibility."""
    left, top = np.maximum(np.floor(measured.min(axis=0)).astype(int) - 32, 0)
    right, bottom = np.minimum(np.ceil(measured.max(axis=0)).astype(int) + 33, image_size)
    width = 720
    height = max(1, round((bottom - top) * width / (right - left)))
    if photo is None:
        display = np.full((height, width, 3), 245, dtype=np.uint8)
    else:
        crop = photo[top:bottom, left:right]
        display = cv.resize(crop, (width, height), interpolation=cv.INTER_LINEAR)
        display = cv.addWeighted(display, 0.66, np.full_like(display, 255), 0.34, 0)
    scale = [width / (right - left), height / (bottom - top)]
    starts = (measured - [left, top]) * scale
    ends = starts + (predicted - measured) * scale * 60
    for start, end in zip(starts, ends):
        start = tuple(np.rint(start).astype(int))
        end = tuple(np.rint(end).astype(int))
        cv.arrowedLine(display, start, end, (35, 99, 213), 2, cv.LINE_AA, tipLength=0.3)
        cv.circle(display, start, 3, (255, 255, 255), -1, cv.LINE_AA)
        cv.circle(display, start, 3, (43, 43, 43), 1, cv.LINE_AA)
    success, encoded = cv.imencode(".png", display)
    if not success:
        raise OSError(f"Could not encode {output}")
    output.write_bytes(encoded.tobytes())


def save_results(output, photos, data, points, anchors, predictions, method, model):
    """Score the reserved corners and save a readable report plus machine-readable results."""
    output.mkdir(parents=True, exist_ok=True)
    views = []
    all_errors = []
    for name in data["test_images"]:
        measured = points[name][~anchors]
        predicted = predictions[name]
        if predicted.shape != measured.shape or not np.isfinite(predicted).all():
            raise ValueError(f"Invalid predicted pixels for {name}.")
        errors = np.linalg.norm(predicted - measured, axis=1)
        all_errors.append(errors)
        views.append({
            "image": name,
            "rms_px": float(np.sqrt(np.mean(errors ** 2))),
            "scored_corners": int(len(errors)),
        })
    errors = np.concatenate(all_errors)
    first = data["test_images"][0]
    photo = read_image(photos / first) if photos is not None else None
    write_overlay(
        photo, data["image_size"], points[first][~anchors], predictions[first],
        output / "corner-errors.png",
    )
    report = {
        "method": method, "image_size": data["image_size"], "board_pattern": data["board_pattern"],
        "training_images": data["training_images"], "test_images": data["test_images"],
        "pose_corners_per_test_photo": int(anchors.sum()), "total_scored_corners": int(len(errors)),
        "rms_px": float(np.sqrt(np.mean(errors ** 2))), "p95_px": float(np.percentile(errors, 95)),
        "views": views, "model": model,
    }
    (output / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    write_report(output, report)

    print(f"\n{method}")
    print(f"Fit on {len(data['training_images'])} photos. Tested on {len(views)} other photos.")
    print(f"RMS: {report['rms_px']:.3f} px across {len(errors)} scored corners")
    print(f"95th-percentile error: {report['p95_px']:.3f} px")
    for view in views:
        print(f"  {view['rms_px']:.3f} px  {view['image']}")
    print(f"\nOpen {output / 'report.html'}")
    return report


def write_report(output, report):
    """Fill the browser report template with the saved results."""
    templates = Path(__file__).with_name("report_templates")
    page_template = Template((templates / "report.html").read_text(encoding="utf-8"))
    row_template = Template((templates / "photo_row.html").read_text(encoding="utf-8").strip())

    rows = "\n".join(
        row_template.substitute(
            photo=escape(view["image"]),
            scored_corners=view["scored_corners"],
            rms_px=f"{view['rms_px']:.3f}",
        )
        for view in report["views"]
    )
    model = report["model"]
    width, height = report["image_size"]
    matrix = "\n".join(
        "   ".join(f"{value:9.3f}" for value in row) for row in model["camera_matrix"]
    )
    page = page_template.substitute(
        title=escape(report["method"]),
        rms_px=f"{report['rms_px']:.3f}",
        p95_px=f"{report['p95_px']:.3f}",
        total_scored_corners=report["total_scored_corners"],
        training_count=len(report["training_images"]),
        test_count=len(report["test_images"]),
        pose_corners=report["pose_corners_per_test_photo"],
        scored_corners=report["views"][0]["scored_corners"],
        first=escape(report["test_images"][0]),
        rows=rows,
        description=escape(model["description"]),
        width=width,
        height=height,
        matrix=matrix,
    )
    (output / "report.html").write_text(page, encoding="utf-8")
