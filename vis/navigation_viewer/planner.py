from __future__ import annotations

import math

import numpy as np
from scipy.spatial import cKDTree


def find_approach_candidates(
    obstacle_points: np.ndarray,
    minimum: np.ndarray,
    maximum: np.ndarray,
    clearance: float,
    stand_off: float,
    direction_count: int = 96,
    max_candidates: int = 24,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    obstacle_points = np.asarray(obstacle_points, dtype=np.float64)
    obstacle_points = obstacle_points[
        np.isfinite(obstacle_points).all(axis=1)
    ]
    minimum = np.asarray(minimum, dtype=np.float64)
    maximum = np.asarray(maximum, dtype=np.float64)
    if obstacle_points.ndim != 2 or obstacle_points.shape[1] != 3:
        raise ValueError("Obstacle points must have shape [N, 3].")
    if obstacle_points.shape[0] == 0:
        raise ValueError("No finite 3DGS points are available for navigation.")
    if (
        minimum.shape != (3,)
        or maximum.shape != (3,)
        or not np.isfinite(minimum).all()
        or not np.isfinite(maximum).all()
        or np.any(maximum < minimum)
    ):
        raise ValueError("The target bounding box must contain finite ordered XYZ bounds.")
    if not math.isfinite(clearance) or clearance < 0:
        raise ValueError("Clearance must be a finite non-negative value.")
    if not math.isfinite(stand_off) or stand_off <= 0:
        raise ValueError("Stand-off distance must be a finite positive value.")
    if direction_count < 1 or max_candidates < 1:
        raise ValueError("Direction and candidate counts must be positive.")

    center = (minimum + maximum) * 0.5
    half_extent = (maximum - minimum) * 0.5
    direction_indices = np.arange(direction_count, dtype=np.float64)
    z = 1.0 - 2.0 * (direction_indices + 0.5) / direction_count
    angle = direction_indices * (math.pi * (3.0 - math.sqrt(5.0)))
    radial = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    directions = np.column_stack(
        (radial * np.cos(angle), radial * np.sin(angle), z)
    )
    target_surface_distance = np.abs(directions) @ half_extent
    base_distance = target_surface_distance + clearance + stand_off
    shell_step = max(clearance, stand_off, 0.1)
    radii = np.concatenate(
        [base_distance + shell_index * shell_step for shell_index in range(4)]
    )
    directions = np.tile(directions, (4, 1))
    candidates = center + directions * radii[:, None]

    obstacle_tree = cKDTree(obstacle_points)
    nearest_distances, _ = obstacle_tree.query(candidates)
    free = nearest_distances >= clearance
    candidates = candidates[free]
    if candidates.size == 0:
        raise ValueError(
            "Could not find free space around the query bounding box. "
            "Reduce obstacle clearance or change the query selection."
        )

    outside_target = np.any(
        (obstacle_points < minimum - 1e-6)
        | (obstacle_points > maximum + 1e-6),
        axis=1,
    )
    external_tree = cKDTree(obstacle_points[outside_target]) if outside_target.any() else None
    visible = np.ones(candidates.shape[0], dtype=bool)
    if external_tree is not None:
        visibility_clearance = max(min(clearance, stand_off * 0.5), 0.02)
        for index, candidate in enumerate(candidates):
            ray_end = center
            ray = ray_end - candidate
            entry = 0.0
            exit = 1.0
            intersects_box = True
            for axis in range(3):
                if abs(ray[axis]) <= 1e-12:
                    if candidate[axis] < minimum[axis] or candidate[axis] > maximum[axis]:
                        intersects_box = False
                        break
                    continue
                first = (minimum[axis] - candidate[axis]) / ray[axis]
                second = (maximum[axis] - candidate[axis]) / ray[axis]
                entry = max(entry, min(first, second))
                exit = min(exit, max(first, second))
            if not intersects_box or entry > exit or entry >= 1.0:
                continue
            sample_end = candidate + ray * max(0.0, entry - 1e-4)
            ray_length = np.linalg.norm(sample_end - candidate)
            sample_count = max(2, int(math.ceil(ray_length / visibility_clearance)) + 1)
            ray_samples = np.linspace(candidate, sample_end, sample_count)
            occluder_distance, _ = external_tree.query(ray_samples)
            visible[index] = bool(np.all(occluder_distance >= visibility_clearance))

    distances_to_object = np.linalg.norm(candidates - center, axis=1)
    order = np.lexsort((distances_to_object, ~visible))[:max_candidates]
    return candidates[order], center, visible[order]


class RRTStar3D:
    def __init__(
        self,
        obstacle_points: np.ndarray,
        start: np.ndarray,
        goal: np.ndarray,
        clearance: float = 0.1,
        max_iterations: int = 3000,
        step_size: float = 0.25,
        rewire_radius: float = 0.75,
        goal_sample_rate: float = 0.12,
        rng_seed: int = 0,
    ):
        self.obstacle_points = np.asarray(obstacle_points, dtype=np.float64)
        if self.obstacle_points.ndim != 2 or self.obstacle_points.shape[1] != 3:
            raise ValueError("Obstacle points must have shape [N, 3].")
        self.obstacle_points = self.obstacle_points[
            np.isfinite(self.obstacle_points).all(axis=1)
        ]
        if self.obstacle_points.shape[0] == 0:
            raise ValueError("No finite 3DGS points are available for navigation.")
        if not math.isfinite(clearance) or clearance < 0:
            raise ValueError("Clearance must be a finite non-negative value.")
        if (
            max_iterations < 1
            or not math.isfinite(step_size)
            or step_size <= 0
            or not math.isfinite(rewire_radius)
            or rewire_radius <= 0
            or not 0 <= goal_sample_rate <= 1
        ):
            raise ValueError("RRT* iteration, step, radius, or sampling values are invalid.")

        self.start = self._point(start, "start")
        self.goal = self._point(goal, "goal")
        self.clearance = float(clearance)
        self.max_iterations = int(max_iterations)
        self.step_size = float(step_size)
        self.rewire_radius = float(rewire_radius)
        self.goal_sample_rate = float(goal_sample_rate)
        self.rng = np.random.default_rng(rng_seed)
        self.obstacle_tree = cKDTree(self.obstacle_points)

        margin = max(self.step_size * 2, self.clearance * 2, 0.1)
        bounds = np.vstack((self.obstacle_points, self.start, self.goal))
        self.lower_bound = bounds.min(axis=0) - margin
        self.upper_bound = bounds.max(axis=0) + margin

    @staticmethod
    def _point(point: np.ndarray, name: str) -> np.ndarray:
        point = np.asarray(point, dtype=np.float64)
        if point.shape != (3,) or not np.isfinite(point).all():
            raise ValueError(f"The {name} position must contain three finite coordinates.")
        return point

    def _is_free(self, point: np.ndarray) -> bool:
        if self.clearance == 0:
            return True
        distance, _ = self.obstacle_tree.query(point)
        return distance >= self.clearance

    def _line_is_free(self, start: np.ndarray, end: np.ndarray) -> bool:
        distance = float(np.linalg.norm(end - start))
        if self.clearance == 0:
            return True
        sample_spacing = min(self.step_size * 0.25, self.clearance * 0.5)
        sample_count = max(2, int(math.ceil(distance / sample_spacing)) + 1)
        samples = np.linspace(start, end, sample_count)
        distances, _ = self.obstacle_tree.query(samples)
        return bool(np.all(distances >= self.clearance))

    def _sample(self) -> np.ndarray:
        if self.rng.random() < self.goal_sample_rate:
            return self.goal.copy()
        return self.rng.uniform(self.lower_bound, self.upper_bound)

    def _steer(self, source: np.ndarray, target: np.ndarray) -> np.ndarray:
        delta = target - source
        distance = float(np.linalg.norm(delta))
        if distance <= self.step_size:
            return target.copy()
        return source + delta * (self.step_size / distance)

    def _update_descendant_costs(
        self,
        node_index: int,
        nodes: list[np.ndarray],
        costs: list[float],
        children: list[set[int]],
    ) -> None:
        stack = [node_index]
        while stack:
            parent_index = stack.pop()
            for child_index in children[parent_index]:
                costs[child_index] = costs[parent_index] + np.linalg.norm(
                    nodes[child_index] - nodes[parent_index]
                )
                stack.append(child_index)

    def _shortcut(self, path: list[np.ndarray]) -> np.ndarray:
        shortened = [path[0]]
        current = 0
        while current < len(path) - 1:
            next_index = len(path) - 1
            while (
                next_index > current + 1
                and not self._line_is_free(path[current], path[next_index])
            ):
                next_index -= 1
            shortened.append(path[next_index])
            current = next_index
        return np.asarray(shortened)

    def plan(self) -> np.ndarray:
        if not self._is_free(self.start):
            raise ValueError("The start position is inside the configured obstacle clearance.")
        if not self._is_free(self.goal):
            raise ValueError("The navigation goal is inside the configured obstacle clearance.")
        if np.linalg.norm(self.goal - self.start) < 1e-8:
            return np.vstack((self.start, self.goal))
        if self._line_is_free(self.start, self.goal):
            return np.vstack((self.start, self.goal))

        nodes = [self.start]
        parents = [-1]
        costs = [0.0]
        children: list[set[int]] = [set()]

        for _ in range(self.max_iterations):
            sample = self._sample()
            node_array = np.asarray(nodes)
            distances = np.linalg.norm(node_array - sample, axis=1)
            nearest_index = int(np.argmin(distances))
            candidate = self._steer(nodes[nearest_index], sample)
            if not self._line_is_free(nodes[nearest_index], candidate):
                continue
            if np.min(np.linalg.norm(node_array - candidate, axis=1)) < self.step_size * 0.05:
                continue

            neighbor_indices = np.flatnonzero(
                np.linalg.norm(node_array - candidate, axis=1) <= self.rewire_radius
            )
            if nearest_index not in neighbor_indices:
                neighbor_indices = np.append(neighbor_indices, nearest_index)
            viable_parents = [
                index
                for index in neighbor_indices
                if self._line_is_free(nodes[index], candidate)
            ]
            if not viable_parents:
                continue

            new_index = len(nodes)
            parent_index = min(
                viable_parents,
                key=lambda index: costs[index]
                + np.linalg.norm(nodes[index] - candidate),
            )
            nodes.append(candidate)
            parents.append(parent_index)
            costs.append(costs[parent_index] + np.linalg.norm(nodes[parent_index] - candidate))
            children.append(set())
            children[parent_index].add(new_index)

            ancestor_indices = set()
            ancestor = new_index
            while ancestor >= 0:
                ancestor_indices.add(ancestor)
                ancestor = parents[ancestor]

            for neighbor_index in neighbor_indices:
                neighbor_index = int(neighbor_index)
                if neighbor_index == parent_index or neighbor_index in ancestor_indices:
                    continue
                edge_cost = np.linalg.norm(nodes[neighbor_index] - candidate)
                if (
                    costs[new_index] + edge_cost < costs[neighbor_index]
                    and self._line_is_free(candidate, nodes[neighbor_index])
                ):
                    old_parent = parents[neighbor_index]
                    children[old_parent].remove(neighbor_index)
                    children[new_index].add(neighbor_index)
                    parents[neighbor_index] = new_index
                    costs[neighbor_index] = costs[new_index] + edge_cost
                    self._update_descendant_costs(
                        neighbor_index, nodes, costs, children
                    )

        connection_radius = max(self.step_size, self.clearance * 2)
        goal_candidates = []
        for node_index, node in enumerate(nodes):
            goal_distance = np.linalg.norm(node - self.goal)
            if (
                goal_distance <= connection_radius
                and self._line_is_free(node, self.goal)
            ):
                goal_candidates.append(
                    (costs[node_index] + goal_distance, node_index)
                )
        if not goal_candidates:
            raise RuntimeError(
                f"RRT* did not find a collision-free route after {self.max_iterations} iterations."
            )

        _, node_index = min(goal_candidates)
        reverse_path = [self.goal]
        while node_index >= 0:
            reverse_path.append(nodes[node_index])
            node_index = parents[node_index]
        return self._shortcut(reverse_path[::-1])
