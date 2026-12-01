"""Tests for smooth background compositing."""

import unittest

import numpy as np

from src.compositor import InvisibilityCompositor


class InvisibilityCompositorTests(unittest.TestCase):
    def setUp(self):
        self.compositor = InvisibilityCompositor()
        self.frame = np.full((2, 3, 3), 20, dtype=np.uint8)
        self.background = np.full((2, 3, 3), 220, dtype=np.uint8)

    def test_black_mask_preserves_live_frame(self):
        mask = np.zeros((2, 3), dtype=np.uint8)

        result = self.compositor.composite(self.frame, self.background, mask)

        np.testing.assert_array_equal(result, self.frame)

    def test_white_mask_produces_background(self):
        mask = np.full((2, 3), 255, dtype=np.uint8)

        result = self.compositor.composite(self.frame, self.background, mask)

        np.testing.assert_array_equal(result, self.background)

    def test_partial_alpha_blends_live_and_background_pixels(self):
        frame = np.zeros((1, 1, 3), dtype=np.uint8)
        background = np.full((1, 1, 3), 200, dtype=np.uint8)
        mask = np.full((1, 1), 128, dtype=np.uint8)

        result = self.compositor.composite(frame, background, mask)

        np.testing.assert_array_equal(result, np.full((1, 1, 3), 100, dtype=np.uint8))

    def test_boundary_blending_is_smooth(self):
        compositor = InvisibilityCompositor(feather_kernel_size=1)
        frame = np.zeros((1, 5, 3), dtype=np.uint8)
        background = np.full((1, 5, 3), 200, dtype=np.uint8)
        mask = np.array([[0, 64, 128, 192, 255]], dtype=np.uint8)

        result = compositor.composite(frame, background, mask)

        expected = np.array([[0, 50, 100, 150, 200]], dtype=np.uint8)
        np.testing.assert_array_equal(result[0, :, 0], expected[0])
        self.assertTrue(np.all(np.diff(result[0, :, 0]) > 0))

    def test_output_dimensions_and_dtype(self):
        result = self.compositor.composite(
            self.frame, self.background, np.zeros((2, 3), dtype=np.uint8)
        )

        self.assertEqual(result.shape, self.frame.shape)
        self.assertEqual(result.dtype, np.uint8)

    def test_mask_expansion_covers_fringe_and_softens_outer_edge(self):
        compositor = InvisibilityCompositor(
            mask_expansion_pixels=8, feather_kernel_size=7
        )
        frame = np.zeros((61, 61, 3), dtype=np.uint8)
        background = np.full((61, 61, 3), 255, dtype=np.uint8)
        mask = np.zeros((61, 61), dtype=np.uint8)
        mask[20:41, 20:41] = 255

        result = compositor.composite(frame, background, mask)
        alpha_line = result[30, :, 0]

        self.assertEqual(alpha_line[30], 255)
        self.assertGreater(alpha_line[12], 0)
        self.assertLess(alpha_line[12], 255)
        self.assertGreater(alpha_line[10], 0)
        self.assertLess(alpha_line[10], 255)
        self.assertEqual(alpha_line[8], 0)

    def test_expansion_preserves_enclosed_non_cloak_hand_region(self):
        compositor = InvisibilityCompositor(
            mask_expansion_pixels=8, feather_kernel_size=7
        )
        frame = np.full((61, 61, 3), 40, dtype=np.uint8)
        background = np.full((61, 61, 3), 220, dtype=np.uint8)
        mask = np.zeros((61, 61), dtype=np.uint8)
        mask[10:51, 10:51] = 255
        mask[25:36, 25:36] = 0

        result = compositor.composite(frame, background, mask)

        np.testing.assert_array_equal(result[25:36, 25:36], frame[25:36, 25:36])

    def test_expansion_size_must_be_non_negative_integer(self):
        for value in (-1, 1.5, True):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    InvisibilityCompositor(mask_expansion_pixels=value)

    def test_feather_kernel_size_must_be_positive_and_odd(self):
        for value in (0, 4, True):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    InvisibilityCompositor(feather_kernel_size=value)

    def test_mismatched_frame_and_background_dimensions_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "dimensions must match"):
            self.compositor.composite(
                self.frame,
                np.zeros((3, 3, 3), dtype=np.uint8),
                np.zeros((2, 3), dtype=np.uint8),
            )

    def test_invalid_mask_dimensions_are_rejected(self):
        invalid_masks = (
            np.zeros((3, 2), dtype=np.uint8),
            np.zeros((2, 3, 1), dtype=np.uint8),
        )
        for mask in invalid_masks:
            with self.subTest(shape=mask.shape):
                with self.assertRaisesRegex(ValueError, "2D image"):
                    self.compositor.composite(self.frame, self.background, mask)

    def test_invalid_inputs_are_rejected(self):
        valid_mask = np.zeros((2, 3), dtype=np.uint8)
        with self.assertRaisesRegex(ValueError, "Frame is required"):
            self.compositor.composite()

        invalid_cases = (
            (None, self.background, valid_mask, "Frame is required"),
            (self.frame, None, valid_mask, "Background is required"),
            (self.frame, self.background, None, "Refined mask is required"),
            (self.frame.tolist(), self.background, valid_mask, "Frame must be a NumPy"),
            (self.frame.astype(np.float32), self.background, valid_mask, "Frame must have dtype"),
            (self.frame, self.background.astype(np.float32), valid_mask, "Background must have dtype"),
            (self.frame, self.background, valid_mask.astype(np.float32), "Refined mask must have dtype"),
            (np.zeros((2, 3), dtype=np.uint8), self.background, valid_mask, "Frame must be a non-empty BGR"),
            (self.frame, np.zeros((2, 3, 4), dtype=np.uint8), valid_mask, "Background must be a non-empty BGR"),
        )

        for frame, background, mask, message in invalid_cases:
            with self.subTest(message=message):
                with self.assertRaisesRegex(ValueError, message):
                    self.compositor.composite(frame, background, mask)


if __name__ == "__main__":
    unittest.main()
