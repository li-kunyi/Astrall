import os
from random import randint


def load_camera_image(camera):
    try:
        camera.load_image()
    except FileNotFoundError as error:
        if (
            camera.image_path is None
            or error.filename is None
            or os.path.normcase(os.path.abspath(error.filename))
            != os.path.normcase(os.path.abspath(camera.image_path))
        ):
            raise
        return False
    return True


class ViewpointSampler:
    def __init__(self, cameras):
        self.cameras = cameras.copy()
        self.stack = []

    def next(self):
        while self.cameras:
            if not self.stack:
                self.stack = self.cameras.copy()

            camera = self.stack.pop(randint(0, len(self.stack) - 1))
            if not load_camera_image(camera):
                # print(f"[Warning] Camera image not found, skipping: {camera.image_path}")
                self.cameras.remove(camera)
                continue
            return camera

        raise RuntimeError("No training cameras with available images remain.")
