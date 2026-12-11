"""Expose observed admission backlog while preserving actor mask convention."""
import torch
from torch import nn
from algos.diffusion_extractor import SFCFeaturesExtractor


class QueuedFeaturesExtractor(SFCFeaturesExtractor):
    def __init__(self, observation_space, features_dim=128, **kwargs):
        super().__init__(observation_space, features_dim=features_dim, **kwargs)
        self.queue_core_dim = features_dim
        queue_dim = int(observation_space['queue_context'].shape[0])
        self.queue_fusion = nn.Sequential(nn.Linear(features_dim + queue_dim, features_dim), nn.Mish())

    def forward(self, observations):
        original = super().forward(observations)
        core = self.queue_fusion(torch.cat([original[:, :self.queue_core_dim],
                                            observations['queue_context']], dim=1))
        return torch.cat([core, original[:, self.queue_core_dim:]], dim=1)
