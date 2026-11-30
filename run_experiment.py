"""Fit classical OpenCV calibration on the training photos and score the held-out photos."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np

from experiment_data import estimate_pose, load_dataset, save_results


ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--dataset", type=Path, help="corner measurements JSON without source photos")
    inputs.add_argument("--images", type=Path, help="local photo directory containing dataset.json")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "experiment",
                        help="report directory (default: results/experiment)")
    args = parser.parse_args()
    cv.setNumThreads(1)
    if args.images is not None:
        dataset_path = args.images / "dataset.json"
    else:
        dataset_path = args.dataset or ROOT / "data" / "webcam-corners.json"
    data, board, points, anchors = load_dataset(dataset_path, args.images)

    train = [points[name] for name in data["training_images"]]
    training_rms, K, distortion, _, _ = cv.calibrateCamera(
        [board] * len(train), train, tuple(data["image_size"]), None, None
    )

    predictions = {}
    for name in data["test_images"]:
        # Fit the new board pose from the designated anchors, with K and distortion fixed.
        rvec, tvec = estimate_pose(board[anchors], points[name][anchors], K, distortion)
        predicted, _ = cv.projectPoints(board[~anchors], rvec, tvec, K, distortion)
        predictions[name] = predicted.reshape(-1, 2)

    save_results(args.output, args.images, data, points, anchors, predictions, "OpenCV calibration", {
        "description": "The classical model fits focal length, principal point, and five radial and tangential distortion coefficients.",
        "training_rms_px": training_rms,
        "camera_matrix": K.tolist(),
        "distortion_coefficients": np.asarray(distortion).ravel().tolist(),
        "distortion_order": ["k1", "k2", "p1", "p2", "k3"],
    })


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError, cv.error) as exc:
        raise SystemExit(f"Error: {exc}") from None
