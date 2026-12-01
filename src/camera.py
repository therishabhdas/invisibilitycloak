"""Webcam capture wrapper."""

import sys

import cv2


class Camera:
    """Open and read frames from a webcam."""

    def __init__(self, index, width, height):
        self.index = index
        self._capture = None
        errors = []
        capture = None

        if sys.platform == "win32":
            try:
                capture = cv2.VideoCapture(index, cv2.CAP_DSHOW)
            except cv2.error as exc:
                errors.append("DirectShow: {}".format(exc))

            if capture is not None and not capture.isOpened():
                capture.release()
                capture = None

        if capture is None:
            try:
                capture = cv2.VideoCapture(index)
            except cv2.error as exc:
                errors.append("Default backend: {}".format(exc))

        if capture is None or not capture.isOpened():
            if capture is not None:
                capture.release()
            detail = " ({})".format("; ".join(errors)) if errors else ""
            raise RuntimeError(
                "Unable to open camera {}. Check that it is connected and "
                "not being used by another application.{}".format(index, detail)
            )

        self._capture = capture
        try:
            self._capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self._capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        except cv2.error as exc:
            self.release()
            raise RuntimeError(
                "Unable to configure camera {}: {}".format(index, exc)
            ) from exc

    def read(self):
        """Return the next frame, or raise an error if capture fails."""
        success, frame = self._capture.read()
        if not success or frame is None:
            raise RuntimeError(
                "Failed to capture a frame from camera {}.".format(self.index)
            )
        return frame

    def release(self):
        """Release the webcam if it is open."""
        if self._capture is not None:
            self._capture.release()
            self._capture = None
