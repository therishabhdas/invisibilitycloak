"""Tests for background calibration and persistent profile storage."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np

from src.background import BackgroundCalibrator
from src.background_storage import BackgroundStorage
import main as application
from main import recalibrate_selected_profile, select_background


class SequenceCamera:
    def __init__(self, frames):
        self.frames = iter(frames)

    def read(self):
        frame = next(self.frames)
        if isinstance(frame, Exception):
            raise frame
        return frame


class BackgroundCalibratorTests(unittest.TestCase):
    def test_calibrates_temporal_median(self):
        frames = [
            np.full((2, 3, 3), 10, dtype=np.uint8),
            np.full((2, 3, 3), 20, dtype=np.uint8),
            np.full((2, 3, 3), 250, dtype=np.uint8),
        ]
        calibrator = BackgroundCalibrator(
            SequenceCamera(frames), frame_count=3, delay=0
        )

        background = calibrator.calibrate()

        self.assertEqual(background.dtype, np.uint8)
        np.testing.assert_array_equal(background, frames[1])

    def test_capture_failure_is_reported(self):
        camera = SequenceCamera(
            [np.zeros((2, 2, 3), dtype=np.uint8), RuntimeError("camera lost")]
        )
        calibrator = BackgroundCalibrator(camera, frame_count=2, delay=0)

        with self.assertRaisesRegex(RuntimeError, "frame 2 of 2"):
            calibrator.calibrate()

    def test_insufficient_frames_are_reported(self):
        calibrator = BackgroundCalibrator(
            SequenceCamera([np.zeros((2, 2, 3), dtype=np.uint8)]),
            frame_count=2,
            delay=0,
        )

        with self.assertRaisesRegex(RuntimeError, "Insufficient frames"):
            calibrator.calibrate()

    def test_invalid_frame_is_rejected(self):
        calibrator = BackgroundCalibrator(
            SequenceCamera([np.zeros((2, 2), dtype=np.uint8)]),
            frame_count=1,
            delay=0,
        )

        with self.assertRaisesRegex(RuntimeError, "invalid colour frame"):
            calibrator.calibrate()

    def test_frame_count_must_be_positive(self):
        with self.assertRaises(ValueError):
            BackgroundCalibrator(SequenceCamera([]), frame_count=0)


class BackgroundStorageTests(unittest.TestCase):
    def setUp(self):
        self.temp_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_directory.cleanup)
        self.storage = BackgroundStorage(self.temp_directory.name)
        self.background = np.full((3, 4, 3), 42, dtype=np.uint8)

    def test_save_list_and_load_multiple_profiles(self):
        self.storage.save("Bedroom", self.background)
        self.storage.save("Study Room", self.background + 1)

        self.assertEqual(self.storage.list_profiles(), ["Bedroom", "Study Room"])
        self.assertTrue(self.storage.profile_exists("Bedroom"))
        np.testing.assert_array_equal(
            self.storage.load("Study Room", expected_shape=(3, 4, 3)),
            self.background + 1,
        )

    def test_existing_profile_requires_explicit_replacement(self):
        self.storage.save("Office", self.background)

        with self.assertRaises(FileExistsError):
            self.storage.save("Office", self.background + 1)

        self.storage.save("Office", self.background + 1, replace=True)
        np.testing.assert_array_equal(
            self.storage.load("Office"), self.background + 1
        )

    def test_invalid_profile_names_are_rejected(self):
        for name in ("", "  ", "../escape", "room/name", ".hidden", "a" * 65):
            with self.subTest(name=name):
                with self.assertRaises(ValueError):
                    self.storage.save(name, self.background)
                with self.assertRaises(ValueError):
                    self.storage.profile_exists(name)

    def test_missing_and_corrupted_profiles_are_reported(self):
        with self.assertRaises(FileNotFoundError):
            self.storage.load("Missing")

        corrupted_path = Path(self.temp_directory.name) / "Corrupted.png"
        corrupted_path.write_bytes(b"not a PNG")
        with self.assertRaisesRegex(ValueError, "unreadable or corrupted"):
            self.storage.load("Corrupted")

    def test_dimension_mismatch_is_rejected(self):
        self.storage.save("Small", self.background)

        with self.assertRaisesRegex(ValueError, "Recalibrate"):
            self.storage.load("Small", expected_shape=(5, 6, 3))

    def test_empty_directory_lists_no_profiles(self):
        self.assertEqual(self.storage.list_profiles(), [])

    def test_unreadable_png_result_is_rejected(self):
        self.storage.save("Unreadable", self.background)
        with patch("src.background_storage.cv2.imread", return_value=None):
            with self.assertRaisesRegex(ValueError, "unreadable or corrupted"):
                self.storage.load("Unreadable")

    def test_load_rejects_grayscale_and_non_uint8_pngs(self):
        grayscale_path = Path(self.temp_directory.name) / "Grayscale.png"
        alpha_path = Path(self.temp_directory.name) / "Alpha.png"
        sixteen_bit_path = Path(self.temp_directory.name) / "Sixteen Bit.png"
        self.assertTrue(cv2.imwrite(str(grayscale_path), np.zeros((3, 4), dtype=np.uint8)))
        self.assertTrue(
            cv2.imwrite(str(alpha_path), np.zeros((3, 4, 4), dtype=np.uint8))
        )
        self.assertTrue(
            cv2.imwrite(
                str(sixteen_bit_path),
                np.zeros((3, 4, 3), dtype=np.uint16),
            )
        )

        with self.assertRaisesRegex(ValueError, "uint8 colour image"):
            self.storage.load("Grayscale")
        with self.assertRaisesRegex(ValueError, "uint8 colour image"):
            self.storage.load("Alpha")
        with self.assertRaisesRegex(ValueError, "uint8 colour image"):
            self.storage.load("Sixteen Bit")


class BackgroundMenuTests(unittest.TestCase):
    def setUp(self):
        self.temp_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_directory.cleanup)
        self.storage = BackgroundStorage(self.temp_directory.name)
        self.camera_frame = np.zeros((3, 4, 3), dtype=np.uint8)
        self.background = np.full((3, 4, 3), 42, dtype=np.uint8)

    def test_selects_saved_profile_without_asking_for_a_name(self):
        self.storage.save("Bedroom", self.background)
        prompts = Mock(side_effect=["1", "1"])

        selected, profile_name = select_background(
            self.storage,
            SequenceCamera([]),
            self.camera_frame,
            input_fn=prompts,
            print_fn=Mock(),
        )

        np.testing.assert_array_equal(selected, self.background)
        self.assertEqual(profile_name, "Bedroom")

    def test_creates_and_saves_new_profile(self):
        prompts = Mock(side_effect=["2", "Office", ""])

        with patch("main.config.CALIBRATION_FRAMES", 1), patch(
            "main.config.CALIBRATION_DELAY", 0
        ):
            selected, profile_name = select_background(
                self.storage,
                SequenceCamera([self.background]),
                self.camera_frame,
                input_fn=prompts,
                print_fn=Mock(),
            )

        np.testing.assert_array_equal(selected, self.background)
        self.assertEqual(profile_name, "Office")
        np.testing.assert_array_equal(
            self.storage.load("Office"), self.background
        )

    def test_recalibration_requires_confirmation_before_replacement(self):
        self.storage.save("Bedroom", self.background)
        prompts = Mock(side_effect=["3", "1", "no", "4"])

        selected = select_background(
            self.storage,
            SequenceCamera([self.background + 1]),
            self.camera_frame,
            input_fn=prompts,
            print_fn=Mock(),
        )

        self.assertIsNone(selected)
        np.testing.assert_array_equal(
            self.storage.load("Bedroom"), self.background
        )

    def test_confirmed_recalibration_replaces_profile(self):
        self.storage.save("Bedroom", self.background)
        prompts = Mock(side_effect=["3", "1", "YES", ""])

        with patch("main.config.CALIBRATION_FRAMES", 1), patch(
            "main.config.CALIBRATION_DELAY", 0
        ):
            selected, profile_name = select_background(
                self.storage,
                SequenceCamera([self.background + 1]),
                self.camera_frame,
                input_fn=prompts,
                print_fn=Mock(),
            )

        np.testing.assert_array_equal(selected, self.background + 1)
        self.assertEqual(profile_name, "Bedroom")
        np.testing.assert_array_equal(
            self.storage.load("Bedroom"), self.background + 1
        )

    def test_runtime_recalibration_updates_only_the_active_profile(self):
        self.storage.save("Bedroom", self.background)
        camera = SequenceCamera([self.background + 1])
        prompts = Mock(side_effect=["YES", ""])

        with patch("main.config.CALIBRATION_FRAMES", 1), patch(
            "main.config.CALIBRATION_DELAY", 0
        ):
            updated = recalibrate_selected_profile(
                self.storage,
                camera,
                "Bedroom",
                input_fn=prompts,
                print_fn=Mock(),
            )

        np.testing.assert_array_equal(updated, self.background + 1)
        np.testing.assert_array_equal(
            self.storage.load("Bedroom"), self.background + 1
        )

    def test_exit_releases_the_single_camera_instance(self):
        class FakeCamera:
            def __init__(self):
                self.released = False

            def read(self):
                return np.zeros((3, 4, 3), dtype=np.uint8)

            def release(self):
                self.released = True

        camera = FakeCamera()
        storage = BackgroundStorage(self.temp_directory.name)
        with patch("main.Camera", return_value=camera) as camera_factory, patch(
            "main.BackgroundStorage", return_value=storage
        ), patch("builtins.input", return_value="4"), patch(
            "builtins.print"
        ), patch(
            "main.cv2.destroyAllWindows"
        ):
            application.main()

        camera_factory.assert_called_once()
        self.assertTrue(camera.released)


if __name__ == "__main__":
    unittest.main()
