# Invisibility Cloak

A minimal Python webcam application that displays a live camera feed. This is
the camera-pipeline foundation for the planned invisibility cloak effect;
background calibration and cloak compositing are not implemented yet.

## Requirements

- Python 3
- A webcam

Install the dependencies:

```powershell
python -m pip install -r requirements.txt
```

## Run

From the project directory:

```powershell
python main.py
```

The application requests a 1280 × 720 camera feed and displays it in an
OpenCV window. Press `Q` or `Esc` to quit. If the camera cannot be opened or a
frame cannot be captured, the application prints a camera error.

On Windows, the application tries the DirectShow backend first and falls back
to OpenCV's default backend if DirectShow cannot open the camera.
