"""Versioned hotspot scenario, preserving original SFCEnv semantics.

User movement happens at slot boundaries before new tasks are generated.
Task origins are held fixed while the slot's radio/compute events execute.
"""
from dataclasses import asdict, dataclass
import copy
import numpy as np
from core.sfc_env import SFCEnv


@dataclass(frozen=True)
class HotspotDynamics:
    speed_m_s: float = 1.0
    clustered_fraction: float = .8
    cluster_std_m: float = 60.0
    ue_margin_m: float = 20.0
    center_margin_m: float = 100.0

    def __post_init__(self):
        if not all(np.isfinite(x) for x in asdict(self).values()):
            raise ValueError('Hotspot parameters must be finite')
        if self.speed_m_s < 0 or not 0 <= self.clustered_fraction <= 1:
            raise ValueError('Invalid speed or clustered fraction')
        if min(self.cluster_std_m, self.ue_margin_m, self.center_margin_m) < 0:
            raise ValueError('Distances must be nonnegative')


class MobileHotspotSFCEnv(SFCEnv):
    """Two moving clusters plus fixed background users with independent RNG.

    Static and moving counterparts share initial locations, type assignment,
    arrivals and task sizes for each seed. Future routes and cluster IDs are
    absent from policy observations. Speed zero is the paired static control.
    """
    SCENARIO_VERSION = 'heterogeneous_hotspot_v1'

    def __init__(self, render_mode=None, config=None, dynamics=None):
        self.hotspot_dynamics = dynamics or HotspotDynamics()
        self._hotspot_ready = False
        cfg = copy.deepcopy(config) if config is not None else {}
        cfg['SCENARIO_VERSION'] = self.SCENARIO_VERSION
        cfg['HOTSPOT_DYNAMICS'] = asdict(self.hotspot_dynamics)
        super().__init__(render_mode=render_mode, config=cfg)
        self._map_upper = np.array([self.config['GROUND_WIDTH'], self.config['GROUND_HEIGHT']], dtype=float)
        if np.any(self._map_upper <= 2 * max(self.hotspot_dynamics.center_margin_m,
                                           self.hotspot_dynamics.ue_margin_m)):
            raise ValueError('Map is too small for hotspot margins')

    def reset(self, seed=None, options=None):
        self._hotspot_ready = False
        _, info = super().reset(seed=seed, options=options)
        scenario_seed = int(seed) if seed is not None else int(self.np_random.integers(0, 2**32))
        rng = np.random.default_rng(np.random.SeedSequence([scenario_seed, 0x484F5453]))
        d = self.hotspot_dynamics
        low = d.center_margin_m
        self._center_initial = rng.uniform(low, self._map_upper - low, size=(2, 2))
        headings = rng.uniform(0, 2 * np.pi, size=2)
        self._center_velocity = d.speed_m_s * np.column_stack([np.cos(headings), np.sin(headings)])
        order = rng.permutation(self.ue_num)
        clustered = int(round(self.ue_num * d.clustered_fraction))
        self._cluster_assignment = np.full(self.ue_num, -1, dtype=int)
        for i, ue_id in enumerate(order[:clustered]):
            self._cluster_assignment[ue_id] = i % 2
        self._ue_offsets = rng.normal(0, d.cluster_std_m, size=(self.ue_num, 2))
        self._background_positions = rng.uniform(d.ue_margin_m, self._map_upper - d.ue_margin_m,
                                                size=(self.ue_num, 2))
        self.hotspot_centers = self._center_initial.copy()
        self._hotspot_ready = True
        self._position_users(0.)
        return self._get_obs(), {**info, 'scenario_version': self.SCENARIO_VERSION}

    def _position_users(self, time_seconds):
        d = self.hotspot_dynamics
        low = d.center_margin_m
        length = self._map_upper - 2 * low
        raw = self._center_initial + self._center_velocity * time_seconds - low
        folded = np.mod(raw, 2 * length)
        self.hotspot_centers = low + np.where(folded <= length, folded, 2 * length - folded)
        positions = self._background_positions.copy()
        clustered = self._cluster_assignment >= 0
        positions[clustered] = (self.hotspot_centers[self._cluster_assignment[clustered]]
                                + self._ue_offsets[clustered])
        positions = np.clip(positions, d.ue_margin_m, self._map_upper - d.ue_margin_m)
        for ue, position in zip(self.ues, positions):
            ue.move_to(position.astype(np.float32))

    def _update_state(self):
        if self._hotspot_ready:
            self._position_users(self.current_time)
        return super()._update_state()

    def step(self, action):
        before = np.array([u.loc for u in self.ues], dtype=float)
        obs, reward, terminated, truncated, info = super().step(action)
        after = np.array([u.loc for u in self.ues], dtype=float)
        info = dict(info, scenario_version=self.SCENARIO_VERSION,
                    mean_ue_slot_displacement_m=float(np.linalg.norm(after - before, axis=1).mean()))
        return obs, reward, terminated, truncated, info
