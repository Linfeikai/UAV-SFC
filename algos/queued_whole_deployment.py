"""Whole-deployment value learning for the frozen two-UAV queue scene.

Inference enumerates discrete *actions*, not environment transitions. The only
inputs are observations and public geometry. No simulator/execution API is used.
Flight is the shared observation-only track6 controller, not learned mobility.
"""
from dataclasses import asdict
import itertools
import numpy as np
import torch
from torch import nn
from algos.placement_candidates import CandidateGeometry, placement_candidates
from algos.hotspot_controllers import HotspotFollower, predicted_observation


def whole_proposals(obs, geometry, motion):
    """All capacity-decoded mappings, deduplicated in a stable order.

    Capacity fallback is the public action decoder (not service execution).
    Ratios come directly from placement_context. This version requires zero
    environment placement biases and exactly two UAVs / at most eight VNFs.
    """
    g = geometry
    if g.n_uavs != 2 or g.decision_tasks * g.max_vnf_len > 8:
        raise ValueError('This bounded action head supports two UAVs / eight VNFs')
    c = np.asarray(obs['placement_context']).reshape(g.decision_tasks, g.max_vnf_len, 3)
    valid = np.argwhere(c[..., -1] > .5)
    proposals, seen = [], set()
    base = placement_candidates(obs, g)[0][2*g.n_uavs:].reshape(g.decision_tasks, g.max_vnf_len, 2).argmax(-1)
    base_mapping = tuple(int(base[k, l]) for k, l in valid)
    for mapping in itertools.chain([base_mapping], itertools.product(range(2), repeat=len(valid))):
        remaining = np.ones(2, dtype=np.float64)
        decoded = []
        for (k, l), preferred in zip(valid, mapping):
            demand = c[k, l, :2]
            chosen = preferred
            if remaining[chosen] < demand[chosen] and remaining[1-chosen] >= demand[1-chosen]:
                chosen = 1-chosen
            remaining[chosen] -= demand[chosen]
            decoded.append(chosen)
        key = tuple(decoded)
        if key in seen:
            continue
        seen.add(key)
        logits = np.full((g.decision_tasks, g.max_vnf_len, 2), -.8, dtype=np.float32)
        for (k, l), u in zip(valid, decoded):
            logits[k, l, u] = .8
        proposals.append(np.r_[motion, logits.ravel()].astype(np.float32))
    return np.stack(proposals)


def whole_features(obs, proposals, geometry):
    """Vectorized observed chain work, competition, ordering and geometry.

    Distances and work sums describe proposals; no link/execution simulator,
    reward, hidden task attributes or future arrivals enter these features.
    """
    g = geometry
    s = np.asarray(obs['state'], dtype=np.float32)
    u = s[:g.n_uavs*10].reshape(g.n_uavs, 10)
    off = g.n_uavs*10 + g.grid_res**2*3
    tasks = s[off:off+g.m_candidates*5].reshape(g.m_candidates, 5)[:g.decision_tasks]
    c = np.asarray(obs['placement_context'], dtype=np.float32).reshape(g.decision_tasks, g.max_vnf_len, 3)
    valid = c[..., -1]
    a = proposals[:, 2*g.n_uavs:].reshape(-1, g.decision_tasks, g.max_vnf_len, 2).argmax(-1)
    one = np.eye(2, dtype=np.float32)[a] * valid[None, ..., None]
    work = one * c[None, ..., :2]
    demand = work.sum(-1)
    chain_load = work.sum(2)
    total_load = chain_load.sum(1)
    prefix = np.cumsum(work.reshape(len(a), -1, 2), axis=1).reshape(work.shape)
    cpu_prefix = np.cumsum(demand, axis=2)
    other_chain_load = total_load[:, None, :] - chain_load
    competition = (one * other_chain_load[:, :, None, :]).sum(-1)
    locations = u[a, :2]
    uplink = np.linalg.norm(locations[:, :, 0] - tasks[None, :, :2], axis=-1)
    hops = np.zeros_like(demand)
    hops[:, :, 1:] = np.linalg.norm(locations[:, :, 1:] - locations[:, :, :-1], axis=-1) * valid[None, :, 1:]
    switches = np.zeros_like(demand)
    switches[:, :, 1:] = (a[:, :, 1:] != a[:, :, :-1]) * valid[None, :, 1:]
    # Explicit same-CPU pair interactions at every pair of chain positions.
    cross = ((a[:, 0, :, None] == a[:, 1, None, :]) * valid[None, 0, :, None] * valid[None, 1, None, :])
    shared = np.r_[s, np.asarray(obs['placement_context']), np.asarray(obs['queue_context'])]
    columns = [np.broadcast_to(shared, (len(a), len(shared))), one.reshape(len(a), -1),
        demand.reshape(len(a), -1), chain_load.reshape(len(a), -1), total_load,
        prefix.reshape(len(a), -1), cpu_prefix.reshape(len(a), -1),
        competition.reshape(len(a), -1), uplink, hops.reshape(len(a), -1),
        switches.reshape(len(a), -1), cross.reshape(len(a), -1)]
    return np.concatenate(columns, axis=1).astype(np.float32)


class WholeValueNet(nn.Module):
    def __init__(self, dimensions, hidden=128):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(dimensions, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 1))
    def forward(self, x):
        return self.layers(x).squeeze(-1)


class WholeDeploymentPolicy:
    """Learned deployment ranker + fixed track6 movement; CPU-only inference."""
    def __init__(self, net, mean, scale, geometry, margin=0.):
        self.net = net.cpu().eval()
        self.mean = torch.as_tensor(mean, dtype=torch.float32)
        self.scale = torch.as_tensor(scale, dtype=torch.float32)
        self.geometry, self.margin = geometry, float(margin)
        self.reset()
    def reset(self):
        self.follower = HotspotFollower(self.geometry, speed_limit=6.)
    def predict(self, obs, deterministic=True):
        motion = self.follower(obs)
        predicted = predicted_observation(obs, motion, self.geometry)
        # Candidate zero is the capacity-decoded R0 action with this motion.
        proposals = whole_proposals(predicted, self.geometry, motion)
        x = whole_features(predicted, proposals, self.geometry)
        with torch.no_grad():
            values = self.net((torch.from_numpy(x)-self.mean)/self.scale).numpy()*3.
        i = int(values.argmax())
        if values[i] - values[0] < self.margin:
            i = 0
        return proposals[i], None
    def save(self, path, **metadata):
        torch.save(dict(state_dict=self.net.state_dict(), dimensions=self.mean.numel(),
            hidden=self.net.layers[0].out_features, mean=self.mean, scale=self.scale,
            geometry=asdict(self.geometry), margin=self.margin, metadata=metadata), path)
    @classmethod
    def load(cls, path):
        d = torch.load(path, map_location='cpu', weights_only=True)
        net = WholeValueNet(d['dimensions'], d['hidden'])
        net.load_state_dict(d['state_dict'])
        return cls(net, d['mean'], d['scale'], CandidateGeometry(**d['geometry']), d['margin'])
