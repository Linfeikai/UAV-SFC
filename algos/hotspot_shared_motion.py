"""Placement-only DiffusionSAC ablation with an observation-only shared pilot."""
import numpy as np
import torch
import gymnasium as gym
from algos.hotspot_controllers import HotspotFollower
from algos.placement_candidates import CandidateGeometry
from algos.diffusion_policy_actor import DiffusionPolicyActor
from algos.diffusion_policy_critic import ContinuousCritic
from algos.diffusion_sac_policy import DiffusionSACPolicy


def geometry_from_config(cfg):
    return CandidateGeometry(n_uavs=cfg['NUM_UAVS'], m_candidates=cfg['M'],
        decision_tasks=cfg['K'], max_vnf_len=cfg['MAX_VNF_LEN'], grid_res=cfg['GRID_RES'],
        cpu_hz=cfg['UAV_CPU_FREQ'], slot_duration=cfg['TIME_SLOT_DURATION'],
        dt_fly=cfg['DT_FLY'], max_speed=cfg['UAV_MAX_SPEED'],
        ground_width=cfg['GROUND_WIDTH'], ground_height=cfg['GROUND_HEIGHT'])


class SharedFollowerEnv(gym.Wrapper):
    def __init__(self, env, geometry):
        super().__init__(env)
        self.geometry = geometry
        self.observation_space = gym.spaces.Dict(dict(env.observation_space.spaces,
            shared_mobility=gym.spaces.Box(-1., 1., (2 * geometry.n_uavs,), dtype=np.float32)))

    def _observe(self, obs):
        self.shared = self.follower(obs)
        return dict(obs, shared_mobility=self.shared.copy())

    def reset(self, **kwargs):
        self.follower = HotspotFollower(self.geometry, speed_limit=6.)
        obs, info = self.env.reset(**kwargs)
        return self._observe(obs), info

    def step(self, action):
        actual = np.asarray(action, dtype=np.float32).copy()
        actual[:len(self.shared)] = self.shared
        obs, reward, terminated, truncated, info = self.env.step(actual)
        return self._observe(obs), reward, terminated, truncated, info


class SharedMotionActor(DiffusionPolicyActor):
    def sample_placement(self, obs, features=None, mobility_action=None,
                         deterministic=False, straight_through=True):
        return super().sample_placement(obs, features=features,
            mobility_action=obs['shared_mobility'], deterministic=deterministic,
            straight_through=straight_through)

    def placement_bc_loss(self, obs, expert_actions, mobility_action=None):
        return super().placement_bc_loss(obs, expert_actions,
            mobility_action=obs['shared_mobility'])

    def forward(self, obs, deterministic=False):
        placement, _, _ = self.sample_placement(obs, deterministic=deterministic)
        return torch.cat([obs['shared_mobility'], placement], dim=1)

    def action_log_prob(self, obs, use_entropy_proxy=True):
        placement, log_prob, _ = self.sample_placement(obs, deterministic=False)
        return torch.cat([obs['shared_mobility'], placement], dim=1), log_prob


class SharedMotionCritic(ContinuousCritic):
    def _canonical_action(self, obs, action):
        n = obs['shared_mobility'].shape[-1]
        actual = torch.cat([obs['shared_mobility'], action[:, n:]], dim=1)
        return super()._canonical_action(obs, actual)


class SharedMotionPolicy(DiffusionSACPolicy):
    def make_actor(self, features_extractor=None):
        kwargs = self._update_features_extractor(self.actor_kwargs, features_extractor)
        return SharedMotionActor(**kwargs).to(self.device)

    def make_critic(self, features_extractor=None):
        kwargs = self._update_features_extractor(self.critic_kwargs, features_extractor)
        return SharedMotionCritic(**kwargs).to(self.device)
