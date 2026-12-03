import json
import math
import os
import warnings


def save_sky_bounds(path, bounds):
    with open(os.path.join(path, "sky_bounds.json"), "w") as file:
        json.dump({"version": 1, "bounds": bounds}, file)


def load_sky_bounds(path, sky_enabled, fallback_bounds=None):
    filename = os.path.join(path, "sky_bounds.json")
    if not os.path.isfile(filename):
        if sky_enabled:
            if fallback_bounds is None:
                raise FileNotFoundError(f"Sky boundary is missing from checkpoint: {filename}")
            warnings.warn(f"Checkpoint has no sky boundary metadata; using the current input scene: {filename}")
            return fallback_bounds
        warnings.warn(f"Checkpoint has no sky boundary metadata: {filename}")
        return None
    with open(filename) as file:
        data = json.load(file)
    if not isinstance(data, dict) or data.get("version") != 1 or "bounds" not in data:
        raise ValueError(f"Invalid sky boundary metadata: {filename}")
    bounds = data["bounds"]
    if bounds is not None:
        if (not isinstance(bounds, dict) or not isinstance(bounds.get("center"), list)
                or len(bounds["center"]) != 3
                or not all(isinstance(value, (int, float)) and math.isfinite(value)
                           for value in bounds["center"])
                or not isinstance(bounds.get("radius"), (int, float))
                or not math.isfinite(bounds["radius"]) or bounds["radius"] <= 0):
            raise ValueError(f"Invalid sky boundary metadata: {filename}")
    return bounds
