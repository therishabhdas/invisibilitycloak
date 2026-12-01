"""Run the live webcam preview."""

import time

import cv2

import config
from src.background import BackgroundCalibrator
from src.background_storage import BackgroundStorage
from src.camera import Camera
from src.compositor import InvisibilityCompositor
from src.segmentation import CloakSegmenter


def _draw_hud(
    image,
    fps,
    profile_name,
    calibration_status,
    debug_enabled,
    raw_mask,
    refined_mask,
):
    lines = [
        "FPS: {:.1f}".format(fps),
        "BG: {} ({})".format(profile_name, calibration_status),
        "Q / Esc: Quit   R: Recalibrate   D: Debug",
    ]
    if debug_enabled:
        raw_coverage = 100.0 * cv2.countNonZero(raw_mask) / raw_mask.size
        refined_coverage = 100.0 * cv2.countNonZero(refined_mask) / refined_mask.size
        lines.append(
            "Debug mask coverage: raw {:.1f}% | refined {:.1f}%".format(
                raw_coverage, refined_coverage
            )
        )

    for line_number, text in enumerate(lines):
        position = (12, 22 + line_number * 20)
        (text_width, text_height), baseline = cv2.getTextSize(
            text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1
        )
        left = max(0, position[0] - 4)
        top = max(0, position[1] - text_height - 3)
        right = min(image.shape[1], position[0] + text_width + 4)
        bottom = min(image.shape[0], position[1] + baseline + 3)
        roi = image[top:bottom, left:right]
        overlay = roi.copy()
        cv2.rectangle(
            overlay,
            (0, 0),
            (overlay.shape[1] - 1, overlay.shape[0] - 1),
            (0, 0, 0),
            -1,
        )
        cv2.addWeighted(overlay, 0.55, roi, 0.45, 0, roi)
        cv2.putText(
            image,
            text,
            position,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    return image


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
            return background, profile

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
            return background, profile_name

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
            return background, profile

        if option == "4":
            return None

        print_fn("Choose 1, 2, 3, or 4.")


def recalibrate_selected_profile(storage, camera, profile_name, input_fn=None, print_fn=None):
    """Recalibrate only the active profile after explicit confirmation."""
    input_fn = input if input_fn is None else input_fn
    print_fn = print if print_fn is None else print_fn

    confirmation = input_fn(
        "Replace '{}' with a new calibration? Type YES to confirm: "
        .format(profile_name)
    ).strip()
    if confirmation != "YES":
        print_fn("Recalibration cancelled.")
        return None

    input_fn("Leave the camera frame, then press Enter to calibrate: ")
    calibrator = BackgroundCalibrator(
        camera,
        frame_count=config.CALIBRATION_FRAMES,
        delay=config.CALIBRATION_DELAY,
    )
    background = calibrator.calibrate()
    storage.save(profile_name, background, replace=True)
    print_fn("Recalibrated background profile '{}'.".format(profile_name))
    return background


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
        selection = select_background(storage, camera, camera_frame)
        if selection is None:
            return
        background, profile_name = selection
        calibration_status = "calibrated"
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
        debug_enabled = False
        fps = 0.0
        previous_frame_time = None

        while True:
            frame = camera.read()
            raw_mask, refined_mask = segmenter.process(frame)
            output = compositor.composite(frame, background, refined_mask)
            frame_time = time.perf_counter()
            if previous_frame_time is not None:
                elapsed = frame_time - previous_frame_time
                if elapsed > 0:
                    instantaneous_fps = 1.0 / elapsed
                    fps = (
                        instantaneous_fps
                        if fps == 0.0
                        else 0.9 * fps + 0.1 * instantaneous_fps
                    )
            previous_frame_time = frame_time

            _draw_hud(
                output,
                fps,
                profile_name,
                calibration_status,
                debug_enabled,
                raw_mask,
                refined_mask,
            )
            cv2.imshow(config.WINDOW_NAME, output)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            if key in (ord("d"), ord("D")):
                debug_enabled = not debug_enabled
            elif key in (ord("r"), ord("R")):
                try:
                    recalibrated_background = recalibrate_selected_profile(
                        storage, camera, profile_name
                    )
                    if recalibrated_background is not None:
                        background = recalibrated_background
                        calibration_status = "recalibrated"
                except (OSError, RuntimeError, ValueError) as exc:
                    print("Recalibration error: {}".format(exc))
    except (OSError, RuntimeError, ValueError, EOFError) as exc:
        print("Application error: {}".format(exc))
    finally:
        if camera is not None:
            camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
