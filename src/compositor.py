"""Blend a stored background into cloak pixels in a live frame."""

import cv2
import numpy as np


class InvisibilityCompositor:
    """Replace detected cloak pixels with the corresponding background pixels."""

    def __init__(self, mask_expansion_pixels=0, feather_kernel_size=7):
        if (
            not isinstance(mask_expansion_pixels, int)
            or isinstance(mask_expansion_pixels, bool)
            or mask_expansion_pixels < 0
        ):
            raise ValueError("Mask expansion must be a non-negative integer.")
        if (
            not isinstance(feather_kernel_size, int)
            or isinstance(feather_kernel_size, bool)
            or feather_kernel_size <= 0
            or feather_kernel_size % 2 == 0
        ):
            raise ValueError("Feather kernel size must be a positive odd integer.")

        self.mask_expansion_pixels = mask_expansion_pixels
        self.feather_kernel_size = feather_kernel_size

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

    @staticmethod
    def _find_enclosed_holes(mask):
        binary_mask = np.where(mask >= 128, 255, 0).astype(np.uint8)
        padded_mask = cv2.copyMakeBorder(
            binary_mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0
        )
        flood_filled = padded_mask.copy()
        cv2.floodFill(flood_filled, None, (0, 0), 127)
        return flood_filled[1:-1, 1:-1] == 0

    def _expand_mask(self, refined_mask):
        if self.mask_expansion_pixels == 0:
            return refined_mask

        radius = self.mask_expansion_pixels
        kernel_size = radius * 2 + 1
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (kernel_size, kernel_size)
        )
        expanded_mask = cv2.dilate(refined_mask, kernel)
        enclosed_holes = self._find_enclosed_holes(refined_mask)
        expanded_mask[enclosed_holes] = refined_mask[enclosed_holes]
        return expanded_mask

    def _create_alpha_mask(self, expanded_mask, refined_mask):
        if self.feather_kernel_size > 1:
            alpha_mask = cv2.GaussianBlur(
                expanded_mask,
                (self.feather_kernel_size, self.feather_kernel_size),
                0,
            )
            foreground = np.where(expanded_mask >= 255, 255, 0).astype(np.uint8)
            core_kernel = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE,
                (self.feather_kernel_size, self.feather_kernel_size),
            )
            opaque_core = cv2.erode(foreground, core_kernel)
            alpha_mask[opaque_core == 255] = 255
        else:
            alpha_mask = expanded_mask

        enclosed_holes = self._find_enclosed_holes(refined_mask)
        alpha_mask[enclosed_holes] = refined_mask[enclosed_holes]
        return alpha_mask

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

        expanded_mask = self._expand_mask(refined_mask)
        alpha = self._create_alpha_mask(
            expanded_mask, refined_mask
        ).astype(np.float32) / 255.0
        alpha = alpha[..., np.newaxis]
        result = (
            background.astype(np.float32) * alpha
            + frame.astype(np.float32) * (1.0 - alpha)
        )
        return np.clip(result, 0, 255).astype(np.uint8)
