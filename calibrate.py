"""Capture checkerboard views, estimate camera intrinsics, and correct distortion."""

import argparse
from contextlib import contextmanager
from datetime import datetime
import json
import math
from pathlib import Path
import sys
from uuid import uuid4

try:
    import cv2 as cv
    import numpy as np
except ImportError as exc:
    raise SystemExit("Install the dependencies with: python -m pip install -r requirements.txt") from exc


# A board with 10 × 7 squares has 9 × 6 inner corners. OpenCV takes columns first.
DEFAULT_PATTERN = (9, 6)
# Require several views before fitting. In practice, aim for 15–25 varied views.
MIN_VIEWS = 6
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def read_image(path):
    """Decode an image as a BGR array using the filesystem path."""
    image = cv.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), cv.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not decode {path}")
    return image


def write_image(path, image):
    """Use the filename extension to choose the image format, then save it."""
    success, encoded = cv.imencode(path.suffix, image)
    if not success:
        raise OSError(f"Could not encode {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(encoded.tobytes())


def make_board(args):
    """Create the checkerboard target for a screen or printout."""
    # One square of white padding on every side helps corner detection.
    cols, rows = args.cols + 1, args.rows + 1
    square = 100
    board = np.full(((rows + 2) * square, (cols + 2) * square), 255, dtype=np.uint8)
    for row in range(rows):
        for col in range(row % 2, cols, 2):
            y, x = (row + 1) * square, (col + 1) * square
            board[y:y + square, x:x + square] = 0
    write_image(args.output, board)
    print(f"Saved {args.output} ({cols} x {rows} squares, {args.cols} x {args.rows} inner corners).")


def object_grid(pattern, square_size):
    """Build the known 3D coordinates of the inner corners in the board frame.

    The first corner is (0, 0, 0). X runs across the board, Y runs down it,
    and Z is zero because the board is flat in its own frame. With unit square
    spacing, the first row is (0, 0, 0), (1, 0, 0), (2, 0, 0), and so on.
    """
    cols, rows = pattern
    grid = np.zeros((cols * rows, 3), dtype=np.float32)
    # Read across X before moving to the next Y row, matching the detector order.
    grid[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square_size
    return grid


def find_corners(frame, pattern):
    """Return measured image coordinates in pixels, or None for an incomplete grid."""
    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
    # The SB detector returns subpixel corner positions with shape (N, 1, 2).
    found, corners = cv.findChessboardCornersSB(gray, pattern, cv.CALIB_CB_NORMALIZE_IMAGE)
    return corners if found else None


@contextmanager
def open_camera(index, size):
    """Request a webcam mode and release the camera when the caller exits."""
    camera = cv.VideoCapture(index)
    try:
        if not camera.isOpened():
            raise OSError(f"Could not open camera {index}. Check Windows camera access, close other camera apps, or try --camera 1.")
        # The driver can negotiate a different size. The actual frame determines it.
        camera.set(cv.CAP_PROP_FRAME_WIDTH, size[0])
        camera.set(cv.CAP_PROP_FRAME_HEIGHT, size[1])
        yield camera
    finally:
        camera.release()
        cv.destroyAllWindows()


def read_frame(camera):
    success, frame = camera.read()
    if not success or frame is None:
        raise OSError("The camera stopped delivering frames.")
    return frame


def draw_label(image, label):
    """Draw a white label with a dark outline so it stays legible over video."""
    cv.putText(image, label, (14, 32), cv.FONT_HERSHEY_SIMPLEX, 0.68, (0, 0, 0), 4, cv.LINE_AA)
    cv.putText(image, label, (14, 32), cv.FONT_HERSHEY_SIMPLEX, 0.68, (255, 255, 255), 1, cv.LINE_AA)


def save_capture(path, frame, pattern, corners):
    """Save the original frame and a marked copy for inspecting the detection."""
    annotated = frame.copy()
    cv.drawChessboardCorners(annotated, pattern, corners, True)
    annotated_path = path.parent / "annotated" / path.name
    try:
        write_image(annotated_path, annotated)
        write_image(path, frame)
    except (OSError, cv.error):
        # Remove a partial pair if saving either copy fails.
        path.unlink(missing_ok=True)
        annotated_path.unlink(missing_ok=True)
        raise
    return annotated_path


def capture(args):
    """Save one raw calibration view per Space press when the board is detected."""
    pattern = (args.cols, args.rows)
    args.images.mkdir(parents=True, exist_ok=True)
    count = 0
    status = "Hold the full checkerboard in view."
    window = "Capture calibration views - Space to save, Q to finish"

    with open_camera(args.camera, (args.width, args.height)) as camera:
        frame = read_frame(camera)
        print(f"Camera {args.camera}: {frame.shape[1]} x {frame.shape[0]}. Focus the preview window before pressing Space.")
        cv.namedWindow(window, cv.WINDOW_NORMAL)
        while True:
            # Annotate a copy so the status text stays out of the saved calibration image.
            preview = frame.copy()
            draw_label(preview, f"{count} saved | {status}")
            cv.imshow(window, preview)
            key = cv.waitKey(1) & 0xFF
            if key in (ord("q"), 27) or cv.getWindowProperty(window, cv.WND_PROP_VISIBLE) < 1:
                break
            if key == ord(" "):
                corners = find_corners(frame, pattern)
                if corners is None:
                    status = "No full grid found. Hold steady and check for glare."
                else:
                    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    path = args.images / f"view_{stamp}_{uuid4().hex[:8]}.png"
                    annotated_path = save_capture(path, frame, pattern, corners)
                    count += 1
                    status = "Saved. Change the target angle or position."
                    print(f"Saved {path}")
                    print(f"Corners marked in {annotated_path}")
            frame = read_frame(camera)
    print(f"Saved {count} new views in {args.images}.")


def calibrate(args):
    """Fit shared camera intrinsics and distortion, plus a separate pose per view.

    Known (X, Y, 0) on board ──┐
                               ├── fit K, distortion, and each board pose
    Detected (u, v) in photo ──┘

    Each 3D point is paired with the pixel of the same corner in that photo.
    """
    pattern = (args.cols, args.rows)
    # Square size sets the translation units. K still describes the image in pixels.
    square_size = args.square_mm if args.square_mm is not None else 1.0
    units = "mm" if args.square_mm is not None else "squares"
    # Read the top-level images. The marked copies live in the annotated subfolder.
    paths = sorted(path for path in args.images.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES)
    if not paths:
        raise ValueError(f"No supported images in {args.images}.")

    # All views show the same physical board, so they share this 3D point array.
    board_points = object_grid(pattern, square_size)
    image_size = None
    image_points = []
    used_paths = []
    skipped = []
    for path in paths:
        try:
            frame = read_image(path)
        except (ValueError, OSError, cv.error):
            skipped.append({"image": path.name, "reason": "unreadable image"})
            print(f"Skipped {path.name}: unreadable image.")
            continue
        corners = find_corners(frame, pattern)
        if corners is None:
            skipped.append({"image": path.name, "reason": "checkerboard not detected"})
            print(f"Skipped {path.name}: checkerboard not detected.")
            continue

        # NumPy stores rows first. OpenCV's image size argument is (width, height).
        size = (frame.shape[1], frame.shape[0])
        if image_size is not None and size != image_size:
            raise ValueError(f"{path.name} has size {size}; expected {image_size}. Use one camera at one resolution per folder.")
        image_size = size
        # The pixel array and filename stay in the same order as the returned poses.
        image_points.append(corners)
        used_paths.append(path)
        print(f"Found all corners in {path.name}")

    if len(image_points) < MIN_VIEWS:
        raise ValueError(f"Found {len(image_points)} usable views. Capture at least {MIN_VIEWS} different views; aim for 15 to 25.")

    # Tilting the board gives different constraints on K. Moving it toward the
    # image edges gives the distortion model measurements far from the center.
    # Supply one list entry per usable view. The two None values leave the initial
    # camera matrix and distortion unspecified. With this planar board, OpenCV
    # initializes intrinsics from the view homographies, then jointly refines the
    # camera and each view's pose by minimizing squared pixel reprojection error.
    # matrix is K (focal lengths and principal point). The distortion coefficients
    # are shared across views. Each rvec and tvec maps the board into that view's
    # camera frame, with rvec encoding rotation in axis-angle form.
    rms, matrix, distortion, rotations, translations = cv.calibrateCamera(
        [board_points] * len(image_points), image_points, image_size, None, None
    )
    if not np.isfinite(matrix).all() or not np.isfinite(distortion).all() or not math.isfinite(rms):
        raise ValueError("The fit produced invalid parameters. Capture more varied views of the board.")

    # Measure how far the projected corners land from the detections used in the fit.
    # This is a pixel fit on these views. Checking a fresh view tests generalization.
    views = []
    for path, observed, rotation, translation in zip(used_paths, image_points, rotations, translations):
        # projectPoints applies the pose, divides by depth, distorts the normalized
        # coordinates, and uses K to predict the pixel for every board corner.
        predicted, _ = cv.projectPoints(board_points, rotation, translation, matrix, distortion)
        delta = (predicted - observed).reshape(-1, 2)
        # Square each corner's 2D distance, average over corners, and take the root.
        error = float(np.sqrt(np.mean(np.sum(delta ** 2, axis=1))))
        views.append({
            "image": path.name,
            "rms_px": error,
            "rvec": rotation.ravel().tolist(),
            "tvec": translation.ravel().tolist(),
        })

    result = {
        "image_size": list(image_size),
        "board": {"inner_corners": list(pattern), "square_size": square_size, "units": units},
        "camera_matrix": matrix.tolist(),
        # The k terms are radial. The p terms are tangential.
        "distortion_order": ["k1", "k2", "p1", "p2", "k3"],
        "distortion_coefficients": distortion.ravel().tolist(),
        "rms_px": rms,
        "views": views,
        "skipped": skipped,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"\nUsed {len(views)} views at {image_size[0]} x {image_size[1]}.")
    print(f"Camera matrix K (pixels):\n{matrix}")
    print(f"Distortion [k1, k2, p1, p2, k3]: {distortion.ravel()}")
    print(f"Overall reprojection RMS: {rms:.3f} px. Largest per-view errors:")
    for view in sorted(views, key=lambda item: item["rms_px"], reverse=True)[:3]:
        print(f"  {view['rms_px']:.3f} px  {view['image']}")
    print(f"Saved {args.output}")


def load_correction(path):
    """Load calibration and precompute the pixel lookup used for undistortion."""
    try:
        result = json.loads(path.read_text(encoding="utf-8"))
        size = tuple(result["image_size"])
        matrix = np.asarray(result["camera_matrix"], dtype=np.float64)
        distortion = np.asarray(result["distortion_coefficients"], dtype=np.float64)
        if (
            len(size) != 2 or any(type(value) is not int or value <= 0 for value in size)
            or matrix.shape != (3, 3) or distortion.shape != (5,)
            or not np.isfinite(matrix).all() or not np.isfinite(distortion).all()
            or matrix[0, 0] <= 0 or matrix[1, 1] <= 0
        ):
            raise ValueError("Invalid image size, camera matrix, or distortion coefficients.")
    except (ValueError, KeyError, TypeError) as exc:
        raise ValueError(f"Invalid calibration file {path}: {exc}") from exc
    # For each corrected output pixel, compute where to sample the raw image.
    # Use the same K for the output and no rectification rotation (the None argument).
    # The map depends on the calibration and image size, so the live preview builds it once.
    maps = cv.initUndistortRectifyMap(matrix, distortion, None, matrix, size, cv.CV_16SC2)
    return size, maps


def correct_frame(frame, size, maps):
    """Apply the pixel lookup to an image in the calibrated camera mode."""
    actual = (frame.shape[1], frame.shape[0])
    if actual != size:
        raise ValueError(f"Image is {actual[0]} x {actual[1]}; calibration expects {size[0]} x {size[1]}. Use the calibrated camera mode.")
    # Source positions can lie between pixels, so sample with bilinear interpolation.
    return cv.remap(frame, *maps, cv.INTER_LINEAR)


def undistort(args):
    """Correct one saved image using the calibration report."""
    size, maps = load_correction(args.calibration)
    corrected = correct_frame(read_image(args.image), size, maps)
    write_image(args.output, corrected)
    print(f"Saved {args.output}")


def preview(args):
    """Show the raw and corrected versions of each frame side by side."""
    size, maps = load_correction(args.calibration)
    window = "Camera calibration - raw vs undistorted (Q to close)"
    with open_camera(args.camera, size) as camera:
        cv.namedWindow(window, cv.WINDOW_NORMAL)
        scale = min(1.0, 1200 / (size[0] * 2))
        cv.resizeWindow(window, int(size[0] * 2 * scale), int(size[1] * scale))
        while True:
            raw = read_frame(camera)
            corrected = correct_frame(raw, size, maps)
            draw_label(raw, "Raw webcam")
            draw_label(corrected, "Undistorted")
            cv.imshow(window, np.hstack((raw, corrected)))
            if cv.waitKey(1) & 0xFF in (ord("q"), 27) or cv.getWindowProperty(window, cv.WND_PROP_VISIBLE) < 1:
                break


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def positive_float(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("must be a positive finite number")
    return number


def add_pattern_arguments(parser):
    parser.add_argument("--cols", type=positive_int, default=DEFAULT_PATTERN[0], help="inner corners across (default: 9)")
    parser.add_argument("--rows", type=positive_int, default=DEFAULT_PATTERN[1], help="inner corners down (default: 6)")


def main(argv=None):
    """Register each command and dispatch to its handler."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    board_parser = commands.add_parser("board", help="generate a checkerboard PNG")
    add_pattern_arguments(board_parser)
    board_parser.add_argument("--output", type=Path, default=Path("checkerboard.png"))
    board_parser.set_defaults(run=make_board)

    capture_parser = commands.add_parser("capture", help="save usable checkerboard frames from the webcam")
    add_pattern_arguments(capture_parser)
    capture_parser.add_argument("--images", type=Path, default=Path("captures"))
    capture_parser.add_argument("--camera", type=int, default=0)
    capture_parser.add_argument("--width", type=positive_int, default=1280)
    capture_parser.add_argument("--height", type=positive_int, default=720)
    capture_parser.set_defaults(run=capture)

    fit_parser = commands.add_parser("calibrate", help="estimate intrinsics and distortion from saved frames")
    add_pattern_arguments(fit_parser)
    fit_parser.add_argument("--images", type=Path, default=Path("captures"))
    fit_parser.add_argument("--square-mm", type=positive_float, help="physical width of one square on the target")
    fit_parser.add_argument("--output", type=Path, default=Path("calibration.json"))
    fit_parser.set_defaults(run=calibrate)

    preview_parser = commands.add_parser("preview", help="show raw and corrected webcam video side by side")
    preview_parser.add_argument("--calibration", type=Path, default=Path("calibration.json"))
    preview_parser.add_argument("--camera", type=int, default=0)
    preview_parser.set_defaults(run=preview)

    image_parser = commands.add_parser("undistort", help="save a corrected copy of one image")
    image_parser.add_argument("--calibration", type=Path, default=Path("calibration.json"))
    image_parser.add_argument("--image", type=Path, required=True)
    image_parser.add_argument("--output", type=Path, default=Path("undistorted.png"))
    image_parser.set_defaults(run=undistort)

    args = parser.parse_args(argv)
    if hasattr(args, "cols") and min(args.cols, args.rows) < 3:
        parser.error("the checkerboard needs at least 3 inner corners in each direction")
    if hasattr(args, "camera") and args.camera < 0:
        parser.error("--camera must be a nonnegative camera index")
    try:
        args.run(args)
    except (ValueError, OSError, cv.error) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
