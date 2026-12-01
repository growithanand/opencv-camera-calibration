# Webcam Calibration with OpenCV and a Neural Lens

I held a checkerboard up to my webcam, tilted it, and moved it around the frame until I had 24 usable views. I wanted to see how a small learned distortion model would compare with OpenCV on the same camera. OpenCV scored **0.121 px RMS** and the neural lens scored **0.138 px RMS** on six held-out views.

The neural experiment adapts the invertible lens distortion idea from [*Neural Lens Modeling* (CVPR 2023)](#research-paper).

![The detected corners and the OpenCV and neural lens prediction errors for the same held-out view](docs/comparison.png)

The blue and green dots in the left panel identify the pose and scoring corners. The arrows in the other panels point from the measured corners toward the predictions, with the offsets magnified 60×. The image shows one test view. The table covers all six.

| Model | Held-out RMS | 95th-percentile error |
| --- | ---: | ---: |
| OpenCV, five distortion coefficients | **0.121 px** | **0.220 px** |
| NeuroLens-inspired residual network | 0.138 px | 0.253 px |

[Per-view errors and run details](docs/comparison.json)

## The calibration dance

| Tilt the checkerboard | Try a steeper angle | Move it toward the edge |
| :---: | :---: | :---: |
| ![Anand holding a tilted checkerboard above his face in a held-out webcam view](docs/captures/view-06.png) | ![Anand raising the phone at a steep angle on the right of the webcam image](docs/captures/view-20.png) | ![Anand holding the checkerboard near the lower-left image edge](docs/captures/view-24.png) |

These are three original frames from the 1280 × 720 session. The phone was the target, and the webcam took the pictures. Varying the tilt and distance gave the fit different views of the board. Moving it around the frame put corners at different distances from the optical axis, where the effect of lens distortion changes.

## How I compared the models

```text
                                     image plane
                                          │                  ● P  (checkerboard frame)
                                          │             ╱         board X →, Y ↓, Z = 0
                                          ● p      ╱  viewing ray C → P
                                    ╱     │
                              ╱           │
camera center C ●─────────────────────────┼────────→ Z_cam (optical axis)
                ↓ Y_cam
                X_cam points out of the sketch
```

The sketch shows the ideal projection of board point `P` onto pixel `p`. The two models predict how the actual lens shifts that projection. The intrinsic matrix `K` gives the focal lengths and principal point in pixels. The board pose changes with each view.

- **OpenCV** fits `K`, a pose for every training view, and five distortion coefficients. Three model radial distortion and two model tangential distortion.
- **Neural lens** starts from the OpenCV intrinsics and training poses. A small PyTorch network learns a 2D offset in normalized camera coordinates. The fit updates the lens, intrinsics, and training poses together. The offset is constrained so that fixed-point iteration can invert the mapping when recovering viewing rays.

I fit both models on **18 views**. On each of the **six held-out views**, I froze the fitted camera parameters and estimated the board pose from 27 alternating corners. I then projected the other 27 corners and compared the predictions with their measured pixel positions. That gives **162 scored corners**. The RMS is the square root of the mean squared 2D pixel distance.

Each fit uses the same [recorded corner measurements and split](data/webcam-corners.json). OpenCV had the lower overall error for this webcam session. The six held-out views share the same camera, resolution, and capture conditions, so the results describe this setup.

## Research paper

Wenqi Xian, Aljaž Božič, Noah Snavely, and Christoph Lassner. **Neural Lens Modeling.** *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, pp. 8435–8445, 2023. [CVF proceedings](https://openaccess.thecvf.com/content/CVPR2023/html/Xian_Neural_Lens_Modeling_CVPR_2023_paper.html) · [Paper PDF](https://openaccess.thecvf.com/content/CVPR2023/papers/Xian_Neural_Lens_Modeling_CVPR_2023_paper.pdf)

For this experiment, I used a small PyTorch residual network with a fixed-point inverse and evaluated geometric calibration on my webcam checkerboard views. The original paper also studies vignetting, calibration targets, and lens refinement during 3D reconstruction. [Authors’ project page](https://neural-lens.github.io/)

## Reproduce both runs

Use Python 3.13 and run from the repository root. In PowerShell:

```powershell
python -m venv .venv
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install -r requirements-neural.txt
& $python run_experiment.py --method both
```

On macOS or Linux, use `./.venv/bin/python` in place of `& $python`. The neural fit runs on CPU for 2,000 steps. The saved results were reproduced with Python 3.13.16, OpenCV 4.14.0, NumPy 2.5.4, and PyTorch 2.15.0+cpu.

The command writes `comparison.png` and `comparison.json` in `results/comparison/`. Open `opencv/report.html` or `neural/report.html` there to see details for each method. The neural run also saves its fitted weights. The bundled corner measurements let you rerun the comparison without a webcam.

For the OpenCV-only run, install `requirements.txt` and run `python run_experiment.py` with that environment’s Python. Its report is in `results/experiment/`.

## Calibrate your own webcam

Display the [checkerboard](checkerboard.png) flat on a screen or print it. It has **9 × 6 inner corners**. Keep the white border visible, keep the same camera mode, and aim for 15–25 sharp views with different angles, distances, and positions in the image.

```powershell
& $python calibrate.py capture
& $python calibrate.py calibrate
& $python calibrate.py preview
```

In the capture window, **Space** saves a frame when the board is detected and **Q** finishes. Check the marked copies in `captures/annotated/` to see where OpenCV found the corners. `calibrate` fits all usable views for everyday correction. `preview` shows the raw and corrected feeds side by side.

Use `--camera 1` for a second device, or pass `--images path/to/photos` to fit from existing files. For a different checkerboard, pass `--cols` and `--rows` to both capture and calibration. Use `--square-mm` if you measured the square width and want translations in millimeters. To correct a saved image from the same camera mode, run `calibrate.py undistort --image path/to/photo.png`.

To run the held-out comparison on your own captures with the default board:

```powershell
& $python prepare_experiment.py --images captures
& $python run_experiment.py --method both --images captures --output results/my-camera
```
