"""Persistent PNG storage for calibrated background profiles."""

import re
from pathlib import Path

import cv2
import numpy as np


_PROFILE_NAME_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9 _-]{0,63}\Z")


class BackgroundStorage:
    """Save, list, and load named background profiles."""

    def __init__(self, directory):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _validate_profile_name(profile_name):
        if not isinstance(profile_name, str):
            raise ValueError("Profile name must be text.")

        profile_name = profile_name.strip()
        if not _PROFILE_NAME_PATTERN.fullmatch(profile_name):
            raise ValueError(
                "Profile names must be 1-64 letters, numbers, spaces, "
                "underscores, or hyphens, and must start with a letter or number."
            )
        return profile_name

    @staticmethod
    def _validate_background(background):
        if (
            not isinstance(background, np.ndarray)
            or background.dtype != np.uint8
            or background.ndim != 3
            or background.shape[2] != 3
            or background.shape[0] == 0
            or background.shape[1] == 0
        ):
            raise ValueError(
                "Background must be a non-empty uint8 colour image with 3 channels."
            )

    def _profile_path(self, profile_name):
        profile_name = self._validate_profile_name(profile_name)
        return self.directory / "{}.png".format(profile_name)

    def profile_exists(self, profile_name):
        """Return whether a validly named profile file exists."""
        return self._profile_path(profile_name).is_file()

    def list_profiles(self):
        """Return saved PNG profile names in case-insensitive sorted order."""
        profiles = []
        for path in self.directory.glob("*.png"):
            if not path.is_file():
                continue
            try:
                profiles.append(self._validate_profile_name(path.stem))
            except ValueError:
                continue
        return sorted(profiles, key=str.casefold)

    def save(self, profile_name, background, replace=False):
        """Save a PNG profile, refusing replacement unless explicitly allowed."""
        path = self._profile_path(profile_name)
        self._validate_background(background)

        exists = path.is_file()
        if exists and not replace:
            raise FileExistsError(
                "Background profile '{}' already exists.".format(path.stem)
            )
        if replace and not exists:
            raise FileNotFoundError(
                "Cannot replace missing background profile '{}'.".format(path.stem)
            )

        try:
            saved = cv2.imwrite(str(path), background)
        except cv2.error as exc:
            raise OSError(
                "Could not save background profile '{}': {}".format(path.stem, exc)
            ) from exc
        if not saved:
            raise OSError(
                "Could not save background profile '{}'.".format(path.stem)
            )
        return path

    def load(self, profile_name, expected_shape=None):
        """Load and validate a profile, optionally checking (height, width, ...)."""
        path = self._profile_path(profile_name)
        if not path.is_file():
            raise FileNotFoundError(
                "Background profile '{}' was not found.".format(path.stem)
            )

        try:
            background = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        except cv2.error as exc:
            raise OSError(
                "Could not read background profile '{}': {}".format(path.stem, exc)
            ) from exc

        if background is None:
            raise ValueError(
                "Background profile '{}' is unreadable or corrupted.".format(path.stem)
            )
        self._validate_background(background)

        if expected_shape is not None:
            if (
                not isinstance(expected_shape, (tuple, list))
                or len(expected_shape) != 3
                or expected_shape[2] != 3
                or expected_shape[0] <= 0
                or expected_shape[1] <= 0
            ):
                raise ValueError("Expected camera frame shape must be (height, width, 3).")
            if background.shape[:2] != tuple(expected_shape[:2]):
                raise ValueError(
                    "Background profile '{}' has dimensions {}x{}, but the camera "
                    "is capturing {}x{}. Recalibrate this profile for the current "
                    "camera framing and resolution.".format(
                        path.stem,
                        background.shape[1],
                        background.shape[0],
                        expected_shape[1],
                        expected_shape[0],
                    )
                )
        return background
