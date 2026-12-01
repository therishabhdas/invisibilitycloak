"""Synthetic image tests for HSV cloak segmentation and mask refinement."""

import unittest

import cv2
import numpy as np
from unittest.mock import patch

from src.segmentation import CloakSegmenter
import main as application


def bgr_from_hsv(hue, saturation=255, value=255):
    hsv_pixel = np.array([[[hue, saturation, value]]], dtype=np.uint8)
    return cv2.cvtColor(hsv_pixel, cv2.COLOR_HSV2BGR)[0, 0]


class CloakSegmenterTests(unittest.TestCase):
    def test_converts_bgr_frame_and_detects_configured_colour(self):
        segmenter = CloakSegmenter([((55, 180, 100), (65, 255, 255))])
        target = bgr_from_hsv(60)
        frame = np.full((8, 8, 3), target, dtype=np.uint8)

        raw_mask, refined_mask = segmenter.process(frame)

        self.assertTrue(np.all(raw_mask == 255))
        self.assertEqual(raw_mask.dtype, np.uint8)
        self.assertEqual(refined_mask.dtype, np.uint8)

    def test_excludes_unrelated_colours(self):
        segmenter = CloakSegmenter([((55, 180, 100), (65, 255, 255))])
        frame = np.full((8, 8, 3), bgr_from_hsv(120), dtype=np.uint8)

        raw_mask, _ = segmenter.process(frame)

        self.assertFalse(np.any(raw_mask))

    def test_supports_multiple_hsv_ranges(self):
        segmenter = CloakSegmenter(
            [
                ((55, 180, 100), (65, 255, 255)),
                ((115, 180, 100), (125, 255, 255)),
            ]
        )
        frame = np.array(
            [[bgr_from_hsv(60), bgr_from_hsv(120), bgr_from_hsv(90)]],
            dtype=np.uint8,
        )

        raw_mask, _ = segmenter.process(frame)

        np.testing.assert_array_equal(raw_mask, [[255, 255, 0]])

    def test_detects_hue_wrapping_range(self):
        segmenter = CloakSegmenter([((170, 150, 100), (10, 255, 255))])
        frame = np.array(
            [[bgr_from_hsv(175), bgr_from_hsv(5), bgr_from_hsv(90)]],
            dtype=np.uint8,
        )

        raw_mask, _ = segmenter.process(frame)

        np.testing.assert_array_equal(raw_mask, [[255, 255, 0]])

    def test_opening_removes_isolated_noise(self):
        segmenter = CloakSegmenter(
            [((55, 180, 100), (65, 255, 255))],
            opening_kernel_size=3,
            closing_kernel_size=1,
            blur_kernel_size=1,
        )
        frame = np.full((15, 15, 3), bgr_from_hsv(120), dtype=np.uint8)
        frame[7, 7] = bgr_from_hsv(60)

        raw_mask, refined_mask = segmenter.process(frame)

        self.assertEqual(raw_mask[7, 7], 255)
        self.assertEqual(refined_mask[7, 7], 0)

    def test_closing_fills_a_small_gap(self):
        segmenter = CloakSegmenter(
            [((55, 180, 100), (65, 255, 255))],
            opening_kernel_size=1,
            closing_kernel_size=3,
            blur_kernel_size=1,
        )
        frame = np.full((15, 15, 3), bgr_from_hsv(120), dtype=np.uint8)
        frame[4:11, 4:11] = bgr_from_hsv(60)
        frame[7, 7] = bgr_from_hsv(120)

        raw_mask, refined_mask = segmenter.process(frame)

        self.assertEqual(raw_mask[7, 7], 0)
        self.assertEqual(refined_mask[7, 7], 255)

    def test_mask_dimensions_and_dtype(self):
        segmenter = CloakSegmenter([((55, 180, 100), (65, 255, 255))])
        frame = np.full((9, 13, 3), bgr_from_hsv(60), dtype=np.uint8)

        raw_mask, refined_mask = segmenter.process(frame)

        self.assertEqual(raw_mask.shape, (9, 13))
        self.assertEqual(refined_mask.shape, (9, 13))
        self.assertEqual(raw_mask.dtype, np.uint8)
        self.assertEqual(refined_mask.dtype, np.uint8)

    def test_invalid_frame_is_rejected(self):
        segmenter = CloakSegmenter([((55, 180, 100), (65, 255, 255))])
        invalid_frames = (
            np.zeros((5, 5), dtype=np.uint8),
            np.zeros((5, 5, 4), dtype=np.uint8),
            np.zeros((5, 5, 3), dtype=np.float32),
            np.zeros((0, 5, 3), dtype=np.uint8),
        )

        for frame in invalid_frames:
            with self.subTest(shape=frame.shape, dtype=frame.dtype):
                with self.assertRaises(ValueError):
                    segmenter.process(frame)

    def test_invalid_hsv_bounds_and_kernels_are_rejected(self):
        with self.assertRaises(ValueError):
            CloakSegmenter([])
        with self.assertRaises(ValueError):
            CloakSegmenter([((180, 0, 0), (179, 255, 255))])
        with self.assertRaises(ValueError):
            CloakSegmenter([((0, 0, 0), (179, 255, 255))], blur_kernel_size=2)

    def test_application_displays_feed_and_both_masks(self):
        frame = np.zeros((4, 5, 3), dtype=np.uint8)
        background = np.full((4, 5, 3), 100, dtype=np.uint8)
        raw_mask = np.full((4, 5), 255, dtype=np.uint8)
        refined_mask = np.full((4, 5), 128, dtype=np.uint8)
        output_frame = np.full((4, 5, 3), 200, dtype=np.uint8)

        class FakeCamera:
            def __init__(self):
                self.frames = iter([frame, frame])
                self.released = False

            def read(self):
                return next(self.frames)

            def release(self):
                self.released = True

        class FakeSegmenter:
            def __init__(self, *args, **kwargs):
                pass

            def process(self, current_frame):
                self.asserted_frame = current_frame
                return raw_mask, refined_mask

        class FakeCompositor:
            def composite(self, current_frame, selected_background, mask):
                self.args = (current_frame, selected_background, mask)
                return output_frame

        camera = FakeCamera()
        compositor = FakeCompositor()
        with patch("main.Camera", return_value=camera) as camera_factory, patch(
            "main.BackgroundStorage"
        ), patch("main.select_background", return_value=background), patch(
            "main.CloakSegmenter", FakeSegmenter
        ), patch(
            "main.InvisibilityCompositor", return_value=compositor
        ), patch("main.cv2.imshow") as imshow, patch(
            "main.cv2.waitKey", return_value=ord("q")
        ), patch("main.cv2.destroyAllWindows"):
            application.main()

        camera_factory.assert_called_once()
        self.assertTrue(camera.released)
        self.assertEqual(
            [call.args[0] for call in imshow.call_args_list],
            [
                "Invisibility Cloak",
                "Raw Cloak Mask",
                "Refined Cloak Mask",
                "Invisibility Output",
            ],
        )
        self.assertIs(imshow.call_args_list[1].args[1], raw_mask)
        self.assertIs(imshow.call_args_list[2].args[1], refined_mask)
        self.assertIs(imshow.call_args_list[3].args[1], output_frame)
        self.assertEqual(
            compositor.args, (frame, background, refined_mask)
        )


if __name__ == "__main__":
    unittest.main()
