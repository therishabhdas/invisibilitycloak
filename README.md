# Invisibility Cloak

A Python webcam application with persistent background calibration profiles.
The live preview and profile selection are implemented; cloak colour detection
and compositing are not implemented yet.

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

At startup, choose a saved background, create a profile, recalibrate an
existing profile, or exit. New backgrounds are captured as the median of 40
camera frames after a 3-second countdown. Recalibration requires typing `YES`
before the existing PNG is replaced. Press `Q` or `Esc` in the OpenCV window
to quit.

Background PNG files are stored in `backgrounds/`, using the profile name as
the filename. This directory is git-ignored to avoid committing personal room
images. Profiles must match the connected camera's captured resolution and
framing; a mismatch is reported and the profile can be recalibrated from the
startup menu.

On Windows, the camera tries the DirectShow backend first and falls back to
OpenCV's default backend if DirectShow cannot open it.
