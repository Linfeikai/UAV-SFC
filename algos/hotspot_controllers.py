"""Observation-only, untrained motion controls for hotspot screening."""
from itertools import permutations
import numpy as np
from algos.placement_candidates import placement_candidates


def predicted_observation(obs, mobility, geometry):
    """Public kinematic prediction, without environment/simulator access."""
    g = geometry
    predicted = {key: np.array(value, copy=True) for key, value in obs.items()}
    uavs = predicted['state'][:g.n_uavs * 10].reshape(g.n_uavs, 10)
    scale = np.array([g.ground_width, g.ground_height])
    velocity = uavs[:, 2:4].astype(float) * g.max_speed
    next_velocity = velocity + np.asarray(mobility).reshape(g.n_uavs, 2) * g.max_acceleration * g.dt_fly
    speed = np.linalg.norm(next_velocity, axis=1, keepdims=True)
    next_velocity *= np.minimum(1, g.max_speed / np.maximum(speed, 1e-12))
    positions = uavs[:, :2] * scale + .5 * (velocity + next_velocity) * g.dt_fly
    uavs[:, :2] = np.clip(positions, 0, scale) / scale
    return predicted


class HotspotFollower:
    """Track observed demand, with smoothed clusters, type-aware pairing and PD control.

    This controller receives observations only. Its memory contains observed
    cluster estimates; hidden route identities, UE states and future arrivals
    are never inputs. Same controller is used in static and moving scenarios.
    """
    def __init__(self, geometry, speed_limit=6., smoothing=.35):
        self.g = geometry
        self.speed_limit = float(speed_limit)
        self.smoothing = float(smoothing)
        self.centers = None
        self.assignment = None

    def _estimate_centers(self, locations, weights):
        if len(locations) < 2:
            return self.centers
        if self.centers is None:
            distances = np.linalg.norm(locations[:, None] - locations[None, :], axis=-1)
            a, b = np.unravel_index(np.argmax(distances), distances.shape)
            centers = locations[[a, b]].copy()
        else:
            centers = self.centers.copy()
        for _ in range(8):
            labels = np.argmin(np.linalg.norm(locations[:, None] - centers[None, :], axis=-1), axis=1)
            for group in range(2):
                selected = labels == group
                if selected.any():
                    centers[group] = np.average(locations[selected], axis=0, weights=weights[selected])
        if self.centers is not None:
            direct = np.linalg.norm(centers - self.centers, axis=1).sum()
            swapped = np.linalg.norm(centers[::-1] - self.centers, axis=1).sum()
            if swapped < direct:
                centers = centers[::-1]
            centers = (1 - self.smoothing) * self.centers + self.smoothing * centers
        return centers

    def __call__(self, obs):
        g = self.g
        state = np.asarray(obs['state'])
        uavs = state[:g.n_uavs * 10].reshape(g.n_uavs, 10)
        scale = np.array([g.ground_width, g.ground_height])
        positions = uavs[:, :2].astype(float) * scale
        velocity = uavs[:, 2:4].astype(float) * g.max_speed
        offset = g.n_uavs * 10 + g.grid_res ** 2 * 3
        tasks = state[offset:offset + g.m_candidates * 5].reshape(g.m_candidates, 5)
        valid = tasks[:, 2] > 0
        centers = self._estimate_centers(tasks[valid, :2] * scale, np.maximum(tasks[valid, 2], .01))
        if centers is None:
            return np.clip(-velocity / (g.max_acceleration * g.dt_fly), -1, 1).ravel().astype(np.float32)
        self.centers = centers
        tangent = centers[1] - centers[0]
        tangent /= max(np.linalg.norm(tangent), 1e-9)
        normal = np.array([-tangent[1], tangent[0]])
        if np.linalg.norm(normal) < .5:
            normal = np.array([1., 0.])
        gpu = uavs[:, 9] > .5
        targets = np.zeros_like(positions)
        if self.assignment is None:
            self.assignment = np.zeros(g.n_uavs, dtype=int)
            for hardware in [False, True]:
                ids = np.flatnonzero(gpu == hardware)
                if len(ids) == 2:
                    options = list(permutations(range(2)))
                    choice = min(options, key=lambda order: sum(np.linalg.norm(positions[u] - centers[c])
                                                               for u, c in zip(ids, order)))
                    self.assignment[ids] = choice
                else:
                    self.assignment[ids] = np.argmin(np.linalg.norm(positions[ids, None] - centers[None], axis=-1), axis=1)
        for i in range(g.n_uavs):
            targets[i] = centers[self.assignment[i]] + (20 if gpu[i] else -20) * normal
        charger = state[-2:] * scale
        low_battery = uavs[:, 4] < .25
        angles = 2 * np.pi * np.arange(g.n_uavs) / g.n_uavs
        charging_targets = charger + 65 * np.column_stack([np.cos(angles), np.sin(angles)])
        targets[low_battery] = charging_targets[low_battery]
        targets = np.clip(targets, 20, scale - 20)
        desired = (targets - positions) / 2.
        for i in range(g.n_uavs):
            for j in range(g.n_uavs):
                if i == j:
                    continue
                delta = positions[i] - positions[j]
                distance = np.linalg.norm(delta)
                if distance < 35:
                    desired[i] += .8 * (35 - distance) * delta / max(distance, 1e-6)
        speed = np.linalg.norm(desired, axis=1, keepdims=True)
        desired *= np.minimum(1, self.speed_limit / np.maximum(speed, 1e-9))
        desired[uavs[:, 5] > .5] = 0
        action = np.clip((desired - velocity) / (g.max_acceleration * g.dt_fly), -1, 1)
        return action.ravel().astype(np.float32)


def controlled_placement_candidates(obs, geometry, follower=None):
    if follower is None:
        return placement_candidates(obs, geometry)
    mobility = follower(obs)
    predicted = predicted_observation(obs, mobility, geometry)
    proposals = placement_candidates(predicted, geometry)
    proposals[:, :2 * geometry.n_uavs] = mobility
    return proposals
