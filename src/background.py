"""Capture and calculate a stable background from webcam frames."""

import time

import cv2
import numpy as np


class BackgroundCalibrator:
    """Create a temporal median background using a camera-like object."""

    def __init__(self, camera, frame_count=40, delay=3, sleep=time.sleep):
        if not isinstance(frame_count, int) or isinstance(frame_count, bool):
            raise ValueError("Calibration frame count must be a positive integer.")
        if frame_count <= 0:
            raise ValueError("Calibration frame count must be a positive integer.")
        if not isinstance(delay, int) or isinstance(delay, bool) or delay < 0:
            raise ValueError("Calibration delay must be a non-negative integer.")

        self.camera = camera
        self.frame_count = frame_count
        self.delay = delay
        self.sleep = sleep

    def calibrate(self):
        """Capture the configured number of valid frames and return their median."""
        for remaining in range(self.delay, 0, -1):
            print("Calibration starts in {}...".format(remaining))
            self.sleep(1)

        frames = []
        expected_shape = None
        for frame_number in range(1, self.frame_count + 1):
            try:
                frame = self.camera.read()
            except StopIteration as exc:
                raise RuntimeError(
                    "Insufficient frames: received {} of {}.".format(
                        len(frames), self.frame_count
                    )
                ) from exc
            except (RuntimeError, cv2.error) as exc:
                raise RuntimeError(
                    "Calibration stopped while capturing frame {} of {}: {}"
                    .format(frame_number, self.frame_count, exc)
                ) from exc

            if (
                not isinstance(frame, np.ndarray)
                or frame.dtype != np.uint8
                or frame.ndim != 3
                or frame.shape[2] != 3
                or frame.shape[0] == 0
                or frame.shape[1] == 0
            ):
                raise RuntimeError(
                    "Camera returned an invalid colour frame during calibration."
                )

            if expected_shape is None:
                expected_shape = frame.shape
            elif frame.shape != expected_shape:
                raise RuntimeError(
                    "Camera frame dimensions changed during calibration."
                )

            frames.append(frame)

        return np.median(np.stack(frames, axis=0), axis=0).astype(np.uint8)
