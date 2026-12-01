"""Application configuration."""

from pathlib import Path

CAMERA_INDEX = 0
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720
WINDOW_NAME = "Invisibility Cloak"
CALIBRATION_FRAMES = 40
CALIBRATION_DELAY = 3
BACKGROUND_DIRECTORY = Path(__file__).resolve().parent / "backgrounds"

# PLACEHOLDER: adjust these HSV bounds for the cloak fabric and lighting.
# Each pair is (lower HSV, upper HSV); add pairs for hue-wrapping colours.
CLOAK_HSV_RANGES = (
    ((35, 80, 40), (85, 255, 255)),
)

MASK_OPENING_KERNEL_SIZE = 5
MASK_CLOSING_KERNEL_SIZE = 5
MASK_BLUR_KERNEL_SIZE = 3
MASK_EXPANSION_PIXELS = 9
MASK_FEATHER_KERNEL_SIZE = 7
