"""Run the live webcam preview."""

import cv2

import config
from src.background import BackgroundCalibrator
from src.background_storage import BackgroundStorage
from src.camera import Camera
from src.compositor import InvisibilityCompositor
from src.segmentation import CloakSegmenter


def _choose_profile(storage, input_fn, print_fn):
    profiles = storage.list_profiles()
    if not profiles:
        print_fn("No saved backgrounds. Create your first background first.")
        return None

    print_fn("Saved backgrounds:")
    for number, profile in enumerate(profiles, start=1):
        print_fn("  {}. {}".format(number, profile))

    while True:
        choice = input_fn("Select a profile number, or press Enter to cancel: ").strip()
        if not choice:
            return None
        try:
            selected_number = int(choice)
        except ValueError:
            print_fn("Enter a number from the list.")
            continue
        if 1 <= selected_number <= len(profiles):
            return profiles[selected_number - 1]
        print_fn("Enter a number from the list.")


def select_background(storage, camera, camera_frame, input_fn=None, print_fn=None):
    """Run the startup menu and return the selected or calibrated image."""
    input_fn = input if input_fn is None else input_fn
    print_fn = print if print_fn is None else print_fn
    calibrator = BackgroundCalibrator(
        camera,
        frame_count=config.CALIBRATION_FRAMES,
        delay=config.CALIBRATION_DELAY,
    )

    while True:
        print_fn("\nBackground profiles")
        print_fn("1. Select an existing background")
        print_fn("2. Create a new background")
        print_fn("3. Recalibrate an existing background")
        print_fn("4. Exit")
        option = input_fn("Choose an option: ").strip()

        if option == "1":
            profile = _choose_profile(storage, input_fn, print_fn)
            if profile is None:
                continue
            try:
                background = storage.load(profile, expected_shape=camera_frame.shape)
            except (OSError, ValueError) as exc:
                print_fn("Could not use that background: {}".format(exc))
                print_fn("Select option 3 to recalibrate it.")
                continue
            print_fn("Using background profile '{}'.".format(profile))
            return background

        if option == "2":
            profile_name = input_fn("New profile name: ").strip()
            try:
                if storage.profile_exists(profile_name):
                    print_fn(
                        "That profile already exists. Choose another name or "
                        "use option 3 to recalibrate it."
                    )
                    continue
                input_fn(
                    "Leave the camera frame, then press Enter to calibrate: "
                )
                background = calibrator.calibrate()
                storage.save(profile_name, background)
            except (OSError, ValueError, RuntimeError) as exc:
                print_fn("Could not create background: {}".format(exc))
                continue
            print_fn("Saved background profile '{}'.".format(profile_name))
            return background

        if option == "3":
            profile = _choose_profile(storage, input_fn, print_fn)
            if profile is None:
                continue
            confirmation = input_fn(
                "Replace '{}' with a new calibration? Type YES to confirm: "
                .format(profile)
            ).strip()
            if confirmation != "YES":
                print_fn("Recalibration cancelled.")
                continue
            try:
                input_fn(
                    "Leave the camera frame, then press Enter to calibrate: "
                )
                background = calibrator.calibrate()
                storage.save(profile, background, replace=True)
            except (OSError, ValueError, RuntimeError) as exc:
                print_fn("Could not recalibrate background: {}".format(exc))
                continue
            print_fn("Recalibrated background profile '{}'.".format(profile))
            return background

        if option == "4":
            return None

        print_fn("Choose 1, 2, 3, or 4.")


def main():
    camera = None
    try:
        camera = Camera(
            config.CAMERA_INDEX,
            config.FRAME_WIDTH,
            config.FRAME_HEIGHT,
        )
        camera_frame = camera.read()
        storage = BackgroundStorage(config.BACKGROUND_DIRECTORY)
        background = select_background(storage, camera, camera_frame)
        if background is None:
            return
        print(
            "Background loaded at {}x{}; starting live preview.".format(
                background.shape[1], background.shape[0]
            )
        )
        segmenter = CloakSegmenter(
            config.CLOAK_HSV_RANGES,
            opening_kernel_size=config.MASK_OPENING_KERNEL_SIZE,
            closing_kernel_size=config.MASK_CLOSING_KERNEL_SIZE,
            blur_kernel_size=config.MASK_BLUR_KERNEL_SIZE,
        )
        compositor = InvisibilityCompositor(
            mask_expansion_pixels=config.MASK_EXPANSION_PIXELS,
            feather_kernel_size=config.MASK_FEATHER_KERNEL_SIZE,
        )

        while True:
            frame = camera.read()
            raw_mask, refined_mask = segmenter.process(frame)
            output = compositor.composite(frame, background, refined_mask)
            cv2.imshow(config.WINDOW_NAME, frame)
            cv2.imshow("Raw Cloak Mask", raw_mask)
            cv2.imshow("Refined Cloak Mask", refined_mask)
            cv2.imshow("Invisibility Output", output)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
    except (OSError, RuntimeError, ValueError, EOFError) as exc:
        print("Application error: {}".format(exc))
    finally:
        if camera is not None:
            camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
