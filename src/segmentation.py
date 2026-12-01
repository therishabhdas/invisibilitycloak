"""HSV cloak colour detection and binary mask refinement."""

import cv2
import numpy as np


class CloakSegmenter:
    """Detect configured HSV colour ranges and refine the resulting mask."""

    def __init__(
        self,
        hsv_ranges,
        opening_kernel_size=3,
        closing_kernel_size=5,
        blur_kernel_size=5,
    ):
        self.hsv_ranges = self._validate_hsv_ranges(hsv_ranges)
        self.opening_kernel = self._make_kernel(
            opening_kernel_size, "opening"
        )
        self.closing_kernel = self._make_kernel(
            closing_kernel_size, "closing"
        )
        self.blur_kernel_size = self._validate_kernel_size(
            blur_kernel_size, "blur"
        )

    @staticmethod
    def _validate_hsv_ranges(hsv_ranges):
        if not isinstance(hsv_ranges, (tuple, list)) or not hsv_ranges:
            raise ValueError("At least one HSV range is required.")

        validated = []
        for color_range in hsv_ranges:
            if not isinstance(color_range, (tuple, list)) or len(color_range) != 2:
                raise ValueError(
                    "Each HSV range must contain lower and upper HSV triplets."
                )
            lower, upper = color_range
            if (
                not isinstance(lower, (tuple, list))
                or not isinstance(upper, (tuple, list))
                or len(lower) != 3
                or len(upper) != 3
            ):
                raise ValueError(
                    "Each HSV range must contain lower and upper HSV triplets."
                )

            bounds = []
            for triplet in (lower, upper):
                if any(not isinstance(value, int) or isinstance(value, bool) for value in triplet):
                    raise ValueError("HSV bounds must be integers.")
                if not 0 <= triplet[0] <= 179:
                    raise ValueError("Hue bounds must be between 0 and 179.")
                if any(not 0 <= value <= 255 for value in triplet[1:]):
                    raise ValueError("Saturation and value bounds must be between 0 and 255.")
                bounds.append(tuple(triplet))

            if bounds[0][1] > bounds[1][1] or bounds[0][2] > bounds[1][2]:
                raise ValueError("Lower saturation and value bounds must not exceed upper bounds.")
            validated.append((bounds[0], bounds[1]))
        return tuple(validated)

    @staticmethod
    def _validate_kernel_size(size, name):
        if (
            not isinstance(size, int)
            or isinstance(size, bool)
            or size <= 0
            or size % 2 == 0
        ):
            raise ValueError(
                "{} kernel size must be a positive odd integer.".format(name.capitalize())
            )
        return size

    @classmethod
    def _make_kernel(cls, size, name):
        size = cls._validate_kernel_size(size, name)
        return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))

    def process(self, frame):
        """Return (raw_mask, refined_mask) for a BGR uint8 colour image."""
        if (
            not isinstance(frame, np.ndarray)
            or frame.dtype != np.uint8
            or frame.ndim != 3
            or frame.shape[2] != 3
            or frame.shape[0] == 0
            or frame.shape[1] == 0
        ):
            raise ValueError(
                "Frame must be a non-empty uint8 BGR colour image with 3 channels."
            )

        hsv_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        raw_mask = np.zeros(frame.shape[:2], dtype=np.uint8)
        for lower, upper in self.hsv_ranges:
            if lower[0] <= upper[0]:
                range_mask = cv2.inRange(
                    hsv_frame, np.array(lower, dtype=np.uint8), np.array(upper, dtype=np.uint8)
                )
            else:
                # Split hue-wrap ranges because inRange does not wrap hue itself.
                lower_segment = cv2.inRange(
                    hsv_frame,
                    np.array((0, lower[1], lower[2]), dtype=np.uint8),
                    np.array(upper, dtype=np.uint8),
                )
                upper_segment = cv2.inRange(
                    hsv_frame,
                    np.array(lower, dtype=np.uint8),
                    np.array((179, upper[1], upper[2]), dtype=np.uint8),
                )
                range_mask = cv2.bitwise_or(lower_segment, upper_segment)
            raw_mask = cv2.bitwise_or(raw_mask, range_mask)

        opened_mask = cv2.morphologyEx(
            raw_mask, cv2.MORPH_OPEN, self.opening_kernel
        )
        closed_mask = cv2.morphologyEx(
            opened_mask, cv2.MORPH_CLOSE, self.closing_kernel
        )
        refined_mask = cv2.GaussianBlur(
            closed_mask, (self.blur_kernel_size, self.blur_kernel_size), 0
        )
        return raw_mask, refined_mask
