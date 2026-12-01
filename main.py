"""Run the live webcam preview."""

import cv2

import config
from src.camera import Camera


def main():
    camera = None
    try:
        camera = Camera(
            config.CAMERA_INDEX,
            config.FRAME_WIDTH,
            config.FRAME_HEIGHT,
        )
        while True:
            frame = camera.read()
            cv2.imshow(config.WINDOW_NAME, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
    except RuntimeError as exc:
        print("Camera error: {}".format(exc))
    finally:
        if camera is not None:
            camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
