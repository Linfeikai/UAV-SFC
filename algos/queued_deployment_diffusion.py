"""Conditional diffusion of an entire eight-VNF assignment; fixed track6 flight.

This is an offline deployment actor pilot, not joint DiffusionSAC. The teacher
and original reward labels are training-only. Inference accepts observations
and public geometry, never an environment, teacher, or execution simulator.
"""
from dataclasses import asdict
import numpy as np
import torch
from algos.diffusion_policy_actor import _EpsilonNet, _precompute_diffusion_schedule
from algos.hotspot_controllers import HotspotFollower, predicted_observation
from algos.placement_candidates import CandidateGeometry
from algos.queued_whole_deployment import whole_proposals, whole_features
from algos.queued_whole_tree import physical_features


def state_condition(rows, geometry):
    rows = np.asarray(rows, dtype=np.float32)
    if rows.shape[-1] != 234:
        raise ValueError('Frozen small-scene feature schema required')
    # Candidate zero is the public R0 capacity-decoded action. Its observable
    # load interactions supplement raw context; no reward/teacher score enters.
    return np.concatenate([rows[..., :138], physical_features(rows, geometry)], axis=-1)


def assignment_bits(rows):
    one = np.asarray(rows)[..., 138:154].reshape(-1, 8, 2)
    valid = one.sum(-1) > .5
    return ((one.argmax(-1)*2-1)*valid).astype(np.float32), valid.astype(np.float32)


class DeploymentDiffusionPolicy:
    def __init__(self, net, mean, scale, geometry, steps=8, hidden=128):
        self.net = net.cpu().eval()
        self.mean = np.asarray(mean, dtype=np.float32)
        self.scale = np.asarray(scale, dtype=np.float32)
        self.geometry, self.steps, self.hidden = geometry, steps, hidden
        self.schedule = _precompute_diffusion_schedule(steps, beta_schedule='cosine')
        # Fixed noise makes repeated decisions reproducible without consuming
        # training/evaluation global RNG or choosing noise using test rewards.
        self.initial_noise = torch.randn(1, 8, generator=torch.Generator().manual_seed(1907))
        self.reset()

    def reset(self):
        self.follower = HotspotFollower(self.geometry, speed_limit=6.)

    @torch.no_grad()
    def generate(self, conditions):
        condition = torch.as_tensor(np.clip((conditions-self.mean)/self.scale, -10., 10.), dtype=torch.float32)
        z = self.initial_noise.expand(len(condition), -1).clone()
        abar = self.schedule['alphas_cumprod']
        for t in range(self.steps-1, -1, -1):
            times = torch.full((len(z),), t, dtype=torch.long)
            clean = self.net(condition, z, times).clamp(-1., 1.)
            if t == 0:
                z = clean
            else:
                noise = (z-abar[t].sqrt()*clean)/(1-abar[t]).sqrt()
                z = abar[t-1].sqrt()*clean+(1-abar[t-1]).sqrt()*noise
        return z.numpy()

    def predict(self, obs, deterministic=True):
        motion = self.follower(obs)
        observed = predicted_observation(obs, motion, self.geometry)
        actions = whole_proposals(observed, self.geometry, motion)
        full = whole_features(observed, actions, self.geometry)
        generated = self.generate(state_condition(full[:1], self.geometry))[0]
        bits, valid = assignment_bits(full)
        # Project the generated joint mapping onto legal capacity-decoded
        # assignments, using distance alone. No reward scorer is consulted.
        distance = (((bits-generated)*valid)**2).sum(-1)
        return actions[int(np.argmin(distance))], None

    def save(self, path, **metadata):
        torch.save(dict(state_dict=self.net.state_dict(), mean=self.mean, scale=self.scale,
                        geometry=asdict(self.geometry), steps=self.steps, hidden=self.hidden,
                        metadata=metadata), path)

    @classmethod
    def load(cls, path):
        data = torch.load(path, map_location='cpu', weights_only=False)
        net = _EpsilonNet(len(data['mean']), 8, hidden_dim=data['hidden'])
        net.load_state_dict(data['state_dict'])
        return cls(net, data['mean'], data['scale'], CandidateGeometry(**data['geometry']),
                   data['steps'], data['hidden'])
