"""Fit the webcam experiment's NeuroLens-inspired geometric distortion model."""

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiment_data import estimate_pose


class NeuralLens(nn.Module):
    """Learn a displacement in normalized camera coordinates.

    Input: ideal (x, y), from perspective division.
    Output: distorted (x, y), still on the normalized plane.
    The model has one shared set of weights for all views of this camera.
    """

    def __init__(self, width=24):
        super().__init__()
        # Two input coordinates -> 24 hidden features -> two offsets (dx, dy).
        self.hidden = nn.Linear(2, width)
        self.output = nn.Linear(width, 2, bias=False)
        # At initialization the offset is zero everywhere, so the lens is identity.
        nn.init.zeros_(self.output.weight)

    def residual(self, points):
        """Evaluate the displacement g(points) with a Lipschitz bound below one."""
        hidden = self.hidden.weight
        output = self.output.weight
        # Bound the effective weight norms on every call. The Frobenius norm
        # upper-bounds each matrix's operator norm.
        hidden = hidden * (4 / hidden.norm().clamp_min(4))
        output = output * (0.05 / output.norm().clamp_min(0.05))
        bias = self.hidden.bias
        at_zero = bias.tanh()
        # Remove the value and first-order slope at the optical axis (0, 0).
        # This lets K describe the principal point and first-order scale there.
        # The two terms that vary with the input each have slope at most one
        # in feature space, giving g a Lipschitz bound of 2 * 4 * 0.05 = 0.4.
        linear = F.linear(points, hidden)
        features = (linear + bias).tanh() - at_zero - linear * (1 - at_zero.square())
        return F.linear(features, output)

    def forward(self, ideal):
        """Add the predicted offset to implement D(q) = q + g(q)."""
        return ideal + self.residual(ideal)

    def inverse(self, distorted, iterations=24):
        """Recover an ideal point by solving q = distorted - g(q)."""
        # Start at the distorted point. Each update uses the same learned offset
        # function as projection. Its bound below one makes the updates converge.
        ideal = distorted
        for _ in range(iterations):
            ideal = distorted - self.residual(ideal)
        return ideal


def rotation_matrices(rotation):
    """Turn two trainable 3D rows per view into a right-handed rotation matrix."""
    # Gram–Schmidt makes the first two rows orthonormal. Their cross product
    # gives the third row, so gradient updates still produce a valid rotation.
    first = F.normalize(rotation[:, 0], dim=-1)
    second = rotation[:, 1] - (rotation[:, 1] * first).sum(-1, keepdim=True) * first
    second = F.normalize(second, dim=-1)
    return torch.stack((first, second, torch.linalg.cross(first, second)), dim=-2)


def fit_neural(board, measured, K, rvecs, tvecs, steps):
    """Fit the camera by projecting known board points onto detected training pixels.

    For V training photos and N corners, board is (N, 3) and measured is
    (V, N, 2). These are fixed observations. Adam updates one shared lens, one
    shared K, and one board-to-camera pose per photo.
    """
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(17)
    lens = NeuralLens().double()
    # Start the neural fit at the focal lengths and principal point from OpenCV.
    # Store four adjustable offsets so the zero vector represents that initial K.
    base_focal = torch.tensor([K[0, 0], K[1, 1]])
    base_center = torch.tensor(K[:2, 2].copy())
    intrinsics = nn.Parameter(torch.zeros(4, dtype=torch.float64))
    # Rodrigues turns each OpenCV rotation vector into a matrix. Keep two rows
    # as parameters and reconstruct the full matrix during each forward pass.
    rotations = nn.Parameter(torch.tensor(np.stack([cv.Rodrigues(r)[0][:2] for r in rvecs])))
    translations = nn.Parameter(torch.tensor(np.stack(tvecs).reshape(-1, 3)))
    points = torch.tensor(board, dtype=torch.float64)
    pixels = torch.tensor(measured, dtype=torch.float64)

    def intrinsics_values():
        # Use relative offsets for focal length and pixel offsets for the center.
        # The exponential keeps both focal lengths positive during optimization.
        return base_focal * (0.02 * intrinsics[:2]).exp(), base_center + 10 * intrinsics[2:]

    # The pose parameters use a smaller learning rate than the lens and K.
    optimizer = torch.optim.Adam([
        {"params": lens.parameters(), "lr": 0.005},
        {"params": [rotations, translations], "lr": 0.0004},
        {"params": [intrinsics], "lr": 0.005},
    ])
    for step in range(steps):
        optimizer.zero_grad()
        focal, center = intrinsics_values()
        # 1. Transform the same 3D board grid using each photo's rotation and
        #    translation. The result has shape (V, N, 3).
        camera_points = points @ rotation_matrices(rotations).transpose(-1, -2) + translations[:, None, :]
        # 2. Divide by depth to get the ideal normalized coordinates (Xc/Zc, Yc/Zc).
        ideal = camera_points[..., :2] / camera_points[..., 2:]
        # 3. Move the ideal point through the lens. Apply K as componentwise focal
        #    scaling and a principal-point shift. The result is a pixel (u, v).
        predicted = lens(ideal) * focal + center
        # 4. Square the pixel error along u and v, then average the resulting
        #    squared distances across corners and photos.
        squared_error = (predicted - pixels).square().sum(dim=-1).mean()
        if not torch.isfinite(squared_error):
            raise ValueError("The neural fit diverged. Check the calibration views.")
        # Keep K near its initial estimate with a small penalty. Backpropagation
        # follows the projection back to the lens weights, K, and training poses.
        loss = squared_error + 0.001 * intrinsics.square().sum()
        loss.backward()
        optimizer.step()
        if step in {0, steps // 2, steps - 1}:
            print(f"Step {step + 1}/{steps} | training pixel RMS {squared_error.sqrt().item():.3f}", flush=True)

    with torch.no_grad():
        # Pack the optimized focal lengths and principal point into a 3x3 K.
        focal, center = intrinsics_values()
        matrix = np.eye(3)
        matrix[0, 0], matrix[1, 1] = focal.tolist()
        matrix[:2, 2] = center.tolist()
    return lens.eval(), matrix


@torch.no_grad()
def predict_neural_corners(board, observed, anchors, lens, neural_K):
    """Estimate only the board pose on a test photo, then predict its scoring corners.

    The designated anchor pixels estimate pose. The paired 3D coordinates of the
    other corners are used to predict pixels. Their measured pixels are scored
    later by save_results().
    """
    anchor_pixels = observed[anchors].copy()
    target = board[~anchors].copy()
    # Undo K to get distorted normalized points, then invert the lens to get the
    # ideal points. These describe camera-frame ray directions (x, y, 1).
    focal = np.diag(neural_K)[:2]
    center = neural_K[:2, 2]
    normalized = torch.tensor((anchor_pixels - center) / focal)
    ideal_anchors = lens.inverse(normalized).numpy()
    # These points are already ideal and normalized, so solvePnP takes identity K
    # and no distortion coefficients. It estimates the test photo's R and t.
    rotation, translation = estimate_pose(board[anchors], ideal_anchors, np.eye(3), None)
    # Project the reserved 3D corners through the same trained lens and K.
    camera = target @ cv.Rodrigues(rotation)[0].T + translation.ravel()
    ideal = torch.tensor(camera[:, :2] / camera[:, 2:])
    return lens(ideal).numpy() * focal + center


@torch.no_grad()
def save_neural_model(output, lens, matrix, steps):
    """Save the fit and record a forward/inverse consistency check."""
    grid = torch.tensor([[-1., -1.], [-0.4, 0.5], [0., 0.], [0.6, -0.7], [1., 1.]], dtype=torch.float64)
    round_trip = (lens.inverse(lens(grid)) - grid).abs().max().item()
    output.mkdir(parents=True, exist_ok=True)
    filename = "neural_lens.pt"
    torch.save({"lens": lens.state_dict(), "camera_matrix": matrix.tolist()}, output / filename)
    return {
        "description": "A small NeuroLens-inspired network learns an invertible distortion map alongside the intrinsics and training poses.",
        "camera_matrix": matrix.tolist(),
        "round_trip_max_abs_normalized": round_trip,
        "steps": steps,
        "checkpoint": filename,
    }
