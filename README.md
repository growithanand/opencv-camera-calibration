# OpenCV Camera Calibration

Calibrate a webcam from checkerboard views, correct lens distortion, and measure how well the calibration predicts corner locations in new views. The included experiment achieved **0.121 px held-out reprojection RMS** across **162 scored corners** from six 1280 × 720 views.

![Held-out checkerboard corner errors](docs/held-out-corner-errors.png)

Each dot marks a measured corner in one test view. Each orange arrow points toward its prediction, with the offset magnified 60× for visibility.

## Reproduce the result

With Python 3 installed, run these commands from the repository root in PowerShell.

```powershell
python -m venv .venv
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install -r requirements.txt
& $python run_experiment.py
```

On macOS or Linux, use `./.venv/bin/python` for the last two commands. This experiment runs without a webcam. Open `results/experiment/report.html` for per-view errors, the corner plot, and the camera matrix. `results/experiment/metrics.json` contains the numeric results and lens distortion coefficients.

| Measurement | Result |
| --- | ---: |
| Training views | 18 |
| Held-out views | 6 |
| Scored corners per held-out view | 27 |
| Training reprojection RMS | 0.100 px |
| Held-out reprojection RMS | 0.121 px |
| Held-out 95th-percentile error | 0.220 px |

Verified with Python 3.13.16, OpenCV 4.14.0, and NumPy 2.5.4.

## Calibration and evaluation

```text
                                     image plane
                                          │                  ● P  (board frame)
                                          │             ╱         board X →, Y ↓, Z = 0
                                          ● p      ╱  viewing ray C → P
                                    ╱     │
                              ╱           │
camera center C ●─────────────────────────┼────────→ Z_cam (optical axis)
                ↓ Y_cam
                X_cam points out of the sketch
```

Each checkerboard corner supplies a known board coordinate and a detected image location. OpenCV fits one intrinsic matrix `K` and five lens coefficients (`k1, k2, p1, p2, k3`) across the 18 training views. It also fits a separate rotation and translation from the board frame to the camera frame for each view. `K` contains the two focal lengths and principal point in pixels.

```text
18 training views → calibrateCamera → fixed K and lens distortion
                                               ↓
6 held-out views  → 27 corners for solvePnP → project and score the other 27
```

For each held-out view, `solvePnP` estimates board pose from 27 alternating corners. `projectPoints` predicts where the other 27 corners should land. The RMS is the square root of the mean squared 2D distance between predicted and measured locations, in pixels. [The bundled dataset](data/webcam-corners.json) contains the original measured coordinates and split under anonymized view IDs.

The result describes one webcam, one resolution, and one checkerboard capture session. It measures image-space agreement with the detected corners. Camera mode, focus, and coverage across the image affect how well a calibration transfers to future frames.

## Calibrate your own camera

Display [the checkerboard](checkerboard.png) on a phone or mount a printout flat. The pattern has **9 × 6 inner corners**, arranged in 10 × 7 squares. Preserve the white border and keep the camera, resolution, zoom, and focus consistent.

```powershell
& $python calibrate.py capture
& $python calibrate.py calibrate
& $python calibrate.py preview
```

Click the preview window and press **Space** to save a detected view or **Q** to finish. Capture 15–25 sharp views with varied tilt, distance, and coverage near the edges. The capture command saves original frames in `captures/` and marked copies in `captures/annotated/`. Use `--camera 1` for a second webcam, or `--width` and `--height` to request another capture mode.

For existing photos, pass `--images path/to/photos` to `calibrate.py calibrate`. Use `--cols` and `--rows` for another checkerboard pattern, and `--square-mm` when you have measured the square width and want translations in millimeters. To correct a saved image from the same calibration mode, run `calibrate.py undistort --image path/to/photo.png --output undistorted.png`.

To evaluate a new collection, generate its frozen measurements and run the held-out experiment against them. The input directory and generated results are intended for local use.

```powershell
& $python prepare_experiment.py --images captures
& $python run_experiment.py --images captures --output results/my-camera
```
