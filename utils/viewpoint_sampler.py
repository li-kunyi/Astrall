import os
import warnings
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

    def next_window(self, count, unload_unused=False):
        if count <= 0:
            raise ValueError("num_render_views must be positive")
        center = self.next()
        if count == 1:
            return center, [center]

        loaded = {id(center): center}
        while True:
            ordered = sorted(self.cameras, key=lambda camera: camera.image_name)
            center_index = next(i for i, camera in enumerate(ordered) if camera is center)
            size = min(count, len(ordered))
            start = max(0, min(center_index - (size - 1) // 2, len(ordered) - size))
            window = ordered[start:start + size]
            missing = None
            for camera in window:
                if id(camera) not in loaded:
                    if not load_camera_image(camera):
                        missing = camera
                        break
                    loaded[id(camera)] = camera
            if missing is None:
                if unload_unused:
                    selected = {id(camera) for camera in window}
                    for camera_id, camera in loaded.items():
                        if camera_id not in selected:
                            camera.unload_image()
                return center, window
            warnings.warn(f"Camera image not found, skipping: {missing.image_path}")
            self.cameras = [camera for camera in self.cameras if camera is not missing]
            self.stack = [camera for camera in self.stack if camera is not missing]
