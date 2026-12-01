"""Application configuration."""

from pathlib import Path

CAMERA_INDEX = 0
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720
WINDOW_NAME = "Invisibility Cloak"
CALIBRATION_FRAMES = 40
CALIBRATION_DELAY = 3
BACKGROUND_DIRECTORY = Path(__file__).resolve().parent / "backgrounds"
