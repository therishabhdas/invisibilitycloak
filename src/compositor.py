"""Blend a stored background into cloak pixels in a live frame."""

import numpy as np


class InvisibilityCompositor:
    """Replace detected cloak pixels with the corresponding background pixels."""

    @staticmethod
    def _validate_image(image, name):
        if image is None:
            raise ValueError("{} is required.".format(name))
        if not isinstance(image, np.ndarray):
            raise ValueError("{} must be a NumPy array.".format(name))
        if image.dtype != np.uint8:
            raise ValueError("{} must have dtype uint8.".format(name))
        if (
            image.ndim != 3
            or image.shape[2] != 3
            or image.shape[0] == 0
            or image.shape[1] == 0
        ):
            raise ValueError(
                "{} must be a non-empty BGR image with 3 channels.".format(name)
            )

    def composite(self, frame=None, background=None, refined_mask=None):
        """Return a blended uint8 BGR frame using the refined mask as alpha."""
        self._validate_image(frame, "Frame")
        self._validate_image(background, "Background")

        if frame.shape != background.shape:
            raise ValueError(
                "Frame and background dimensions must match; got {} and {}."
                .format(frame.shape, background.shape)
            )

        if refined_mask is None:
            raise ValueError("Refined mask is required.")
        if not isinstance(refined_mask, np.ndarray):
            raise ValueError("Refined mask must be a NumPy array.")
        if refined_mask.dtype != np.uint8:
            raise ValueError("Refined mask must have dtype uint8.")
        if refined_mask.ndim != 2 or refined_mask.shape != frame.shape[:2]:
            raise ValueError(
                "Refined mask must be a 2D image matching the frame dimensions."
            )

        alpha = refined_mask.astype(np.float32) / 255.0
        alpha = alpha[..., np.newaxis]
        result = (
            background.astype(np.float32) * alpha
            + frame.astype(np.float32) * (1.0 - alpha)
        )
        return np.clip(result, 0, 255).astype(np.uint8)
