# Invisibility Cloak

A Python webcam application with persistent background calibration profiles
and configurable HSV cloak-colour detection. It displays the camera feed, raw
detection mask, refined mask, and composited invisibility output.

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

The initial HSV values in `config.py` are placeholders. Adjust
`CLOAK_HSV_RANGES` to match the cloak colour and lighting; provide multiple
lower/upper HSV pairs for colours spanning the hue boundary. Mask opening,
closing, segmentation blur, expansion, and compositing feathering are
configurable there. Kernel sizes must be positive odd integers.

Background PNG files are stored in `backgrounds/`, using the profile name as
the filename. This directory is git-ignored to avoid committing personal room
images. Profiles must match the connected camera's captured resolution and
framing; a mismatch is reported and the profile can be recalibrated from the
startup menu.

The invisibility output blends the selected background into detected cloak
pixels using the refined mask as a soft alpha mask. A configurable mask
expansion (`MASK_EXPANSION_PIXELS`, currently 9 pixels) dilates the mask before
compositing to reduce green fringe. `MASK_FEATHER_KERNEL_SIZE` (currently 7)
controls Gaussian edge feathering; the expanded mask interior remains fully
opaque. Enclosed mask holes are preserved to avoid replacing objects such as a
hand in front of the cloak.

Keep the camera stationary between calibration and use so the background
aligns with the live scene. Capture the background without anyone in frame and
remove objects that may move before calibration. The cloak fabric must be
detected accurately; missed cloak pixels remain visible, while other pixels
within the detected colour range may also be replaced.

Edges may remain imperfect due to mask boundaries, lighting changes, shadows,
or differences between calibration and live conditions. Any body parts not
covered by the cloak remain visible; this effect does not make the entire
person invisible.

On Windows, the camera tries the DirectShow backend first and falls back to
OpenCV's default backend if DirectShow cannot open it.
