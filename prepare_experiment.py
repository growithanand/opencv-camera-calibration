"""Detect checkerboard corners once and record a reproducible train/test split."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from calibrate import DEFAULT_PATTERN, IMAGE_SUFFIXES, find_corners, object_grid, read_image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, default=Path(__file__).resolve().parent / "captures")
    parser.add_argument("--cols", type=int, default=DEFAULT_PATTERN[0])
    parser.add_argument("--rows", type=int, default=DEFAULT_PATTERN[1])
    args = parser.parse_args()
    pattern = args.cols, args.rows
    if min(pattern) < 3:
        parser.error("Use at least three inner corners along each board axis.")

    views, image_size = {}, None
    for path in sorted(args.images.iterdir()):
        if not path.is_file() or path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        image = read_image(path)
        corners = find_corners(image, pattern)
        if corners is None:
            print(f"Skipped {path.name}. Full board not detected.")
            continue
        size = image.shape[1::-1]
        if image_size is not None and image_size != size:
            raise ValueError("Use captures from the same camera mode and resolution.")
        image_size = size
        views[path.name] = {
            "pixels_xy": corners.reshape(-1, 2).tolist(),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    if len(views) < 10:
        raise ValueError("Capture at least 10 usable views before making a train/test split.")

    names = list(views)
    order = np.random.default_rng(17).permutation(len(names))
    test, train = np.split(order, [max(2, len(names) // 4)])
    # Corner parity creates a spread of pose points and scoring points over the same board.
    anchor_mask = np.indices((args.rows, args.cols)).sum(axis=0).ravel() % 2 == 0
    dataset = {
        "image_size": list(image_size),
        "board_pattern": list(pattern),
        "board_points_xyz": object_grid(pattern, 1.0).tolist(),
        "board_units": "checkerboard square widths",
        "training_images": [names[index] for index in train],
        "test_images": [names[index] for index in test],
        "pose_corner_indices": np.flatnonzero(anchor_mask).tolist(),
        "views": views,
    }
    output = args.images / "dataset.json"
    output.write_text(json.dumps(dataset, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved measurements for {len(train)} training and {len(test)} test photos to {output}.")


if __name__ == "__main__":
    main()
