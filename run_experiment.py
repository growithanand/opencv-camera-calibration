"""Fit and evaluate OpenCV and neural lens models on the same checkerboard views."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np

from calibrate import read_image
from experiment_data import estimate_pose, load_dataset, save_results


ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET = ROOT / "data" / "webcam-corners.json"
DEFAULT_OUTPUTS = {"opencv": "experiment", "neural": "neural", "both": "comparison"}


def predict_opencv_corners(board, observed, anchors, matrix, distortion):
    """Use the pose corners to fit the board pose while holding the camera fixed."""
    rotation, translation = estimate_pose(board[anchors], observed[anchors], matrix, distortion)
    projected, _ = cv.projectPoints(board[~anchors], rotation, translation, matrix, distortion)
    return projected.reshape(-1, 2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--dataset", type=Path, help="corner measurements JSON without source photos")
    inputs.add_argument("--images", type=Path, help="local photo directory containing dataset.json")
    parser.add_argument("--method", choices=DEFAULT_OUTPUTS, default="opencv")
    parser.add_argument("--output", type=Path, help="override the default report directory under results/")
    parser.add_argument("--steps", type=int, default=2000, help="neural training steps (default: 2000)")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    needs_neural = args.method in ("neural", "both")
    if needs_neural:
        try:
            from neural_lens import fit_neural, predict_neural_corners, save_neural_model
        except ModuleNotFoundError as exc:
            if exc.name != "torch":
                raise
            parser.error("Install the neural dependencies with python -m pip install -r requirements-neural.txt")

    cv.setNumThreads(1)
    dataset_path = args.images / "dataset.json" if args.images else args.dataset or DEFAULT_DATASET
    output = args.output or ROOT / "results" / DEFAULT_OUTPUTS[args.method]
    data, board, points, anchors = load_dataset(dataset_path, args.images)
    train = [points[name] for name in data["training_images"]]
    training_rms, matrix, distortion, rotations, translations = cv.calibrateCamera(
        [board] * len(train), train, tuple(data["image_size"]), None, None
    )

    if args.method in ("opencv", "both"):
        opencv_predictions = {
            name: predict_opencv_corners(board, points[name], anchors, matrix, distortion)
            for name in data["test_images"]
        }
        opencv_output = output / "opencv" if args.method == "both" else output
        opencv_model = {
            "description": "OpenCV fits focal length, principal point, and five radial and tangential distortion coefficients.",
            "training_rms_px": training_rms,
            "camera_matrix": matrix.tolist(),
            "distortion_coefficients": distortion.ravel().tolist(),
            "distortion_order": ["k1", "k2", "p1", "p2", "k3"],
        }
        opencv_report = save_results(
            opencv_output, args.images, data, points, anchors, opencv_predictions, "OpenCV calibration", opencv_model
        )

    if needs_neural:
        lens, neural_matrix = fit_neural(board, np.stack(train), matrix, rotations, translations, args.steps)
        neural_predictions = {
            name: predict_neural_corners(board, points[name], anchors, lens, neural_matrix)
            for name in data["test_images"]
        }
        neural_output = output / "neural" if args.method == "both" else output
        model = save_neural_model(neural_output, lens, neural_matrix, args.steps)
        neural_report = save_results(
            neural_output, args.images, data, points, anchors, neural_predictions, "Neural lens calibration", model
        )

    if args.method == "both":
        from comparison import save_comparison

        name = data["test_images"][0]
        photo = None
        if args.images is not None:
            photo = read_image(args.images / name)
        elif dataset_path.resolve() == DEFAULT_DATASET:
            capture = ROOT / "docs" / "captures" / f"{name}.png"
            if capture.is_file():
                photo = read_image(capture)
        save_comparison(
            output, photo, points[name], anchors,
            (opencv_predictions[name], neural_predictions[name]), (opencv_report, neural_report),
        )


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError, cv.error) as exc:
        raise SystemExit(f"Error: {exc}") from None
