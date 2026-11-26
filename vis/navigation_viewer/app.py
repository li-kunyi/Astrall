from __future__ import annotations

import math
import threading

import cv2
import numpy as np
import torch
import tkinter as tk
from tkinter import messagebox, ttk
from types import SimpleNamespace

from vis.interactive_feature_viewer.app import (
    InteractiveFeatureViewer,
    load_models,
    parse_args,
)
from vis.navigation_viewer.planner import RRTStar3D, find_approach_candidates


class NavigationViewer(InteractiveFeatureViewer):
    def __init__(self, args, models, device: str):
        self.path_xyz: np.ndarray | None = None
        self.navigation_samples: np.ndarray | None = None
        self.navigation_index = 0
        self.navigation_active = False
        self.navigation_job = None
        self.saved_camera_pose = None
        self.planning_thread: threading.Thread | None = None
        self.path_configuration = None
        self.target_center: np.ndarray | None = None
        self.approach_goal: np.ndarray | None = None
        super().__init__(args, models, device)
        self.root.title("OpenGaFF 3DGS Navigation Viewer")
        self.root.geometry(f"{args.width + 440}x{args.height + 300}")
        self.root.minsize(1000, 900)

    def _build_extension_controls(self, side):
        self.start_coordinate_vars = []
        ttk.Separator(side).grid(
            row=24, column=0, columnspan=2, sticky="ew", pady=(8, 10)
        )
        ttk.Label(side, text="NAVIGATION", style="Section.TLabel").grid(
            row=25, column=0, columnspan=2, sticky="w", pady=(0, 6)
        )
        ttk.Label(side, text="Start position (world X, Y, Z)", style="Muted.TLabel").grid(
            row=26, column=0, columnspan=2, sticky="w"
        )
        start_frame = ttk.Frame(side, style="Panel.TFrame")
        start_frame.grid(row=27, column=0, columnspan=2, sticky="ew", pady=(3, 7))
        for column, coordinate in enumerate(self.camera.position()):
            start_frame.columnconfigure(column, weight=1)
            value = tk.StringVar(value=f"{coordinate:.3f}")
            self.start_coordinate_vars.append(value)
            value.trace_add("write", self._navigation_inputs_changed)
            ttk.Entry(start_frame, textvariable=value, width=9).grid(
                row=0, column=column, sticky="ew", padx=(0 if column == 0 else 4, 0)
            )

        self.navigation_goal_label = ttk.Label(
            side,
            text="Object center: run a query to set the target.",
            wraplength=350,
            justify="left",
            style="Muted.TLabel",
        )
        self.navigation_goal_label.grid(
            row=28, column=0, columnspan=2, sticky="w", pady=(0, 6)
        )
        ttk.Label(side, text="Stand-off from object", style="Muted.TLabel").grid(
            row=29, column=0, sticky="w"
        )
        self.stand_off_var = tk.StringVar(value="0.35")
        self.stand_off_var.trace_add("write", self._navigation_inputs_changed)
        ttk.Entry(side, textvariable=self.stand_off_var, width=10).grid(
            row=29, column=1, sticky="e"
        )
        ttk.Label(side, text="Obstacle clearance", style="Muted.TLabel").grid(
            row=30, column=0, sticky="w"
        )
        self.clearance_var = tk.StringVar(value="0.10")
        self.clearance_var.trace_add("write", self._navigation_inputs_changed)
        ttk.Entry(side, textvariable=self.clearance_var, width=10).grid(
            row=30, column=1, sticky="e"
        )
        ttk.Label(side, text="RRT* iterations", style="Muted.TLabel").grid(
            row=31, column=0, sticky="w"
        )
        self.iterations_var = tk.StringVar(value="3000")
        self.iterations_var.trace_add("write", self._navigation_inputs_changed)
        ttk.Entry(side, textvariable=self.iterations_var, width=10).grid(
            row=31, column=1, sticky="e"
        )
        ttk.Label(side, text="Step size (world units)", style="Muted.TLabel").grid(
            row=32, column=0, sticky="w"
        )
        self.step_size_var = tk.StringVar(value="0.25")
        self.step_size_var.trace_add("write", self._navigation_inputs_changed)
        ttk.Entry(side, textvariable=self.step_size_var, width=10).grid(
            row=32, column=1, sticky="e"
        )
        self.plan_button = ttk.Button(
            side,
            text="Plan 3D RRT* route",
            command=self.plan_navigation,
            style="Accent.TButton",
        )
        self.plan_button.grid(
            row=33, column=0, columnspan=2, sticky="ew", pady=(8, 4)
        )
        self.navigation_button = ttk.Button(
            side,
            text="Navigation Start",
            command=self._toggle_navigation,
            style="Accent.TButton",
        )
        self.navigation_button.grid(
            row=34, column=0, columnspan=2, sticky="ew", pady=(4, 0)
        )
        self.navigation_status = ttk.Label(
            side,
            text="Enter a start position and run a text query to define the goal.",
            wraplength=350,
            justify="left",
            style="Muted.TLabel",
        )
        self.navigation_status.grid(
            row=35, column=0, columnspan=2, sticky="nw", pady=(3, 0)
        )

    def _draw_extension_overlay(
        self, image: np.ndarray, camera: SimpleNamespace
    ) -> np.ndarray:
        if self.path_xyz is None or len(self.path_xyz) < 2:
            return image

        height, width = image.shape[:2]
        focal_x = width / (2 * math.tan(camera.FoVx / 2))
        focal_y = height / (2 * math.tan(camera.FoVy / 2))
        view_transform = camera.world_view_transform
        points = np.column_stack(
            (self.path_xyz, np.ones(len(self.path_xyz), dtype=np.float64))
        )
        camera_points = (
            points @ view_transform.detach().cpu().numpy()
        )
        projected = []
        for point in camera_points:
            if point[2] <= float(camera.znear):
                projected.append(None)
                continue
            projected.append(
                (
                    int(round(focal_x * point[0] / point[2] + width / 2)),
                    int(round(focal_y * point[1] / point[2] + height / 2)),
                )
            )

        for first, second in zip(projected[:-1], projected[1:]):
            if first is not None and second is not None:
                cv2.line(image, first, second, (38, 215, 245), 3, cv2.LINE_AA)
        for point, color in (
            (projected[0], (74, 220, 100)),
            (projected[-1], (255, 115, 50)),
        ):
            if point is not None:
                cv2.circle(image, point, 7, color, -1, cv2.LINE_AA)
                cv2.circle(image, point, 9, (255, 255, 255), 2, cv2.LINE_AA)
        return image

    def _update_selection(self):
        self._stop_navigation(restore_camera=True, render=False)
        self.path_xyz = None
        self.path_configuration = None
        self.approach_goal = None
        self.target_center = None
        super()._update_selection()
        if self.bounding_box is None:
            self.navigation_goal_label.configure(
                text="Object center: run a query to set the target."
            )
            self.navigation_status.configure(
                text="The current query selected no Gaussians; adjust the threshold or query."
            )
            return
        center = (self.bounding_box[0] + self.bounding_box[1]) * 0.5
        self.target_center = center.detach().cpu().numpy()
        coordinates = ", ".join(f"{value:.3f}" for value in self.target_center)
        self.navigation_goal_label.configure(
            text=f"Object center to face (X, Y, Z): {coordinates}\n"
            "Route goal will be selected in nearby free space."
        )
        self.navigation_status.configure(
            text="Query target updated. Plan a route to a free-space approach point."
        )

    def _read_navigation_inputs(self):
        try:
            start = np.asarray(
                [float(value.get()) for value in self.start_coordinate_vars],
                dtype=np.float64,
            )
            clearance = float(self.clearance_var.get())
            stand_off = float(self.stand_off_var.get())
            iterations = int(self.iterations_var.get())
            step_size = float(self.step_size_var.get())
        except ValueError as exc:
            raise ValueError(
                "Start coordinates, stand-off, obstacle clearance, iterations, and step size must be numeric."
            ) from exc
        if not np.isfinite(start).all():
            raise ValueError("Start coordinates must be finite.")
        if self.bounding_box is None:
            raise ValueError("Run a text query and select at least one Gaussian before planning.")
        if not math.isfinite(stand_off) or stand_off <= 0:
            raise ValueError("Stand-off distance must be a finite positive value.")
        if not math.isfinite(clearance) or clearance < 0:
            raise ValueError("Obstacle clearance must be a finite non-negative value.")
        if iterations < 1:
            raise ValueError("RRT* iterations must be at least one.")
        if not math.isfinite(step_size) or step_size <= 0:
            raise ValueError("Step size must be a finite positive value.")
        minimum, maximum = self.bounding_box
        bounds = (
            minimum.detach().cpu().numpy(),
            maximum.detach().cpu().numpy(),
        )
        return start, bounds, stand_off, clearance, iterations, step_size

    def _navigation_inputs_changed(self, *_args):
        if self.path_xyz is None:
            return
        self._stop_navigation(restore_camera=True, render=False)
        self.path_xyz = None
        self.path_configuration = None
        self.navigation_status.configure(
            text="Navigation settings changed. Plan a new route before following it."
        )
        self._schedule_render()

    def plan_navigation(self):
        if self.planning_thread is not None and self.planning_thread.is_alive():
            return
        self._stop_navigation(restore_camera=True, render=False)
        try:
            (
                start,
                bounds,
                stand_off,
                clearance,
                iterations,
                step_size,
            ) = self._read_navigation_inputs()
        except ValueError as exc:
            messagebox.showwarning("Cannot plan route", str(exc))
            self.navigation_status.configure(text=str(exc))
            return

        obstacle_points = (
            self.gaussians.get_xyz.detach()[self.valid_mask].float().cpu().numpy()
        )
        self.path_xyz = None
        self.path_configuration = None
        configuration = (
            start.copy(),
            stand_off,
            clearance,
            iterations,
            step_size,
        )
        self.plan_button.configure(state="disabled")
        self.navigation_status.configure(
            text="Finding nearby free space and planning a collision-free 3D RRT* route..."
        )
        self.root.update_idletasks()

        def plan():
            try:
                candidate_goals, target_center, candidate_visibility = find_approach_candidates(
                    obstacle_points,
                    bounds[0],
                    bounds[1],
                    clearance,
                    stand_off,
                )
                candidate_order = np.lexsort(
                    (
                        np.linalg.norm(candidate_goals - start, axis=1),
                        ~candidate_visibility,
                    )
                )
                attempts = min(8, len(candidate_order))
                iterations_per_candidate = max(1, math.ceil(iterations / attempts))
                path = None
                goal = None
                last_error = None
                for candidate_index in candidate_order[:attempts]:
                    goal_candidate = candidate_goals[candidate_index]
                    try:
                        planner = RRTStar3D(
                            obstacle_points=obstacle_points,
                            start=start,
                            goal=goal_candidate,
                            clearance=clearance,
                            max_iterations=iterations_per_candidate,
                            step_size=step_size,
                        )
                        path = planner.plan()
                        goal = goal_candidate
                        break
                    except (ValueError, RuntimeError) as exc:
                        last_error = exc
                if path is None:
                    raise RuntimeError(
                        f"No collision-free route found to {attempts} nearby "
                        f"free-space approach points. Last planner error: {last_error}"
                    )
                error = None
            except Exception as exc:
                path = None
                goal = None
                target_center = None
                error = f"{type(exc).__name__}: {exc}"
            self.root.after(
                0,
                self._finish_navigation_plan,
                path,
                error,
                goal,
                target_center,
                configuration,
            )

        self.planning_thread = threading.Thread(target=plan, daemon=True)
        self.planning_thread.start()

    def _finish_navigation_plan(
        self, path, error, planned_goal, planned_target, configuration
    ):
        self.plan_button.configure(state="normal")
        if error is not None:
            self.navigation_status.configure(text=f"Route planning failed: {error}")
            messagebox.showerror("Route planning failed", error)
            return
        if self.bounding_box is None:
            self.navigation_status.configure(
                text="The query was cleared before planning finished; the route was discarded."
            )
            return
        current_target = (
            (self.bounding_box[0] + self.bounding_box[1]) * 0.5
        ).detach().cpu().numpy()
        if not np.allclose(current_target, planned_target):
            self.navigation_status.configure(
                text="The query target changed while planning; plan a new route."
            )
            return
        try:
            (
                current_start,
                _,
                current_stand_off,
                current_clearance,
                current_iterations,
                current_step,
            ) = self._read_navigation_inputs()
        except ValueError:
            self.navigation_status.configure(
                text="Navigation settings changed while planning; plan a new route."
            )
            return
        if (
            not np.allclose(current_start, configuration[0])
            or (
                current_stand_off,
                current_clearance,
                current_iterations,
                current_step,
            )
            != configuration[1:]
        ):
            self.navigation_status.configure(
                text="Navigation settings changed while planning; plan a new route."
            )
            return

        self.path_xyz = path
        self.approach_goal = planned_goal
        self.target_center = planned_target
        self.path_configuration = configuration
        path_length = float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())
        goal_coordinates = ", ".join(f"{value:.3f}" for value in planned_goal)
        self.navigation_goal_label.configure(
            text=f"Approach point (free space): {goal_coordinates}\n"
            f"Face object center: {', '.join(f'{value:.3f}' for value in planned_target)}"
        )
        self.navigation_status.configure(
            text=f"Route to free space ready: {len(path)} waypoints, "
            f"{path_length:.2f} world units. Click Navigation Start to follow it."
        )
        self._schedule_render()

    def _toggle_navigation(self):
        if self.navigation_active:
            self._stop_navigation(restore_camera=True)
            return

        if self.path_xyz is None or len(self.path_xyz) < 2:
            messagebox.showwarning(
                "No route available", "Plan a route before starting navigation."
            )
            return
        self.navigation_samples = self._densify_path(self.path_xyz, spacing=0.08)
        self.navigation_index = 0
        self.saved_camera_pose = (
            self.camera.center.copy(),
            self.camera.yaw,
            self.camera.pitch,
            self.camera.distance,
        )
        self.navigation_active = True
        self.navigation_button.configure(text="Navigation Stop")
        self._set_navigation_camera_pose(0)
        self.navigation_status.configure(
            text=f"Navigating: 1 / {len(self.navigation_samples)}."
        )
        self._schedule_render()
        self.navigation_job = self.root.after(60, self._advance_navigation)

    def _advance_navigation(self):
        self.navigation_job = None
        if not self.navigation_active or self.navigation_samples is None:
            return
        self.navigation_index += 1
        if self.navigation_index >= len(self.navigation_samples):
            self.navigation_active = False
            self.navigation_button.configure(text="Navigation Start")
            self.navigation_status.configure(
                text="Navigation complete: reached free space facing the query object."
            )
            self.saved_camera_pose = None
            self._schedule_render()
            return
        self._set_navigation_camera_pose(self.navigation_index)
        self.navigation_status.configure(
            text=f"Navigating: {self.navigation_index + 1} / {len(self.navigation_samples)}."
        )
        self._schedule_render()
        self.navigation_job = self.root.after(60, self._advance_navigation)

    def _set_navigation_camera_pose(self, index: int):
        route = self.navigation_samples
        position = route[index]
        direction = self.target_center - position
        direction_length = np.linalg.norm(direction)
        if direction_length <= 1e-8:
            cos_pitch = math.cos(self.camera.pitch)
            direction = np.array(
                [
                    cos_pitch * math.cos(self.camera.yaw),
                    cos_pitch * math.sin(self.camera.yaw),
                    math.sin(self.camera.pitch),
                ]
            )
        else:
            direction /= direction_length
        self.camera.distance = max(0.1, min(self.camera.radius * 0.08, 1.0))
        self.camera.center = position + direction * self.camera.distance
        self.camera.yaw = math.atan2(direction[1], direction[0])
        self.camera.pitch = math.asin(float(np.clip(direction[2], -1, 1)))

    @staticmethod
    def _densify_path(path: np.ndarray, spacing: float) -> np.ndarray:
        dense_path = [path[0]]
        for start, end in zip(path[:-1], path[1:]):
            distance = np.linalg.norm(end - start)
            steps = max(1, int(math.ceil(distance / spacing)))
            dense_path.extend(
                start + (end - start) * (step / steps)
                for step in range(1, steps + 1)
            )
        return np.asarray(dense_path)

    def _stop_navigation(self, restore_camera: bool, render: bool = True):
        if self.navigation_job is not None and hasattr(self, "root"):
            self.root.after_cancel(self.navigation_job)
            self.navigation_job = None
        was_active = self.navigation_active
        self.navigation_active = False
        if hasattr(self, "navigation_button"):
            self.navigation_button.configure(text="Navigation Start")
        if restore_camera and was_active and self.saved_camera_pose is not None:
            (
                self.camera.center,
                self.camera.yaw,
                self.camera.pitch,
                self.camera.distance,
            ) = self.saved_camera_pose
            if render and hasattr(self, "canvas"):
                self._schedule_render()
        self.saved_camera_pose = None

    def clear_query(self):
        self._stop_navigation(restore_camera=True, render=False)
        self.path_xyz = None
        self.path_configuration = None
        self.approach_goal = None
        self.target_center = None
        self.navigation_goal_label.configure(
            text="Object center: run a query to set the target."
        )
        self.navigation_status.configure(
            text="Enter a start position and run a text query to define the target."
        )
        super().clear_query()

    def reset_camera(self):
        self._stop_navigation(restore_camera=False, render=False)
        super().reset_camera()


def main():
    args = parse_args(description="Interactive OpenGaFF 3DGS navigation viewer.")
    if not torch.cuda.is_available():
        raise RuntimeError(
            "The OpenGaFF gsplat renderer currently requires CUDA. "
            "Run this application on a machine with a supported NVIDIA GPU."
        )
    device = "cuda:0"
    args.background_color = (1, 1, 1) if args.background == "white" else (0, 0, 0)
    models = load_models(args, device)
    NavigationViewer(args, models, device).run()


if __name__ == "__main__":
    main()
