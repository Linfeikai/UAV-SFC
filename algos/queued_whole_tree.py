"""CPU tabular value learning over whole observed deployments; no simulator."""
from dataclasses import asdict
import numpy as np
import joblib
from algos.placement_candidates import CandidateGeometry
from algos.hotspot_controllers import HotspotFollower, predicted_observation
from algos.queued_whole_deployment import whole_proposals, whole_features


def physical_features(full, geometry):
    """Keep action interactions and task demand, remove unrelated global state.

    Input is the versioned whole_features schema, whose prefix is the raw
    observation. No execution model or environment fields are consulted.
    """
    g = geometry
    state_size = g.n_uavs*10+g.grid_res**2*3+g.m_candidates*5+3
    context_size = g.decision_tasks*g.max_vnf_len*(g.n_uavs+1)
    queue_size = 24  # frozen eight-UE observation schema
    task_offset = g.n_uavs*10+g.grid_res**2*3
    tasks = full[:,task_offset:task_offset+g.m_candidates*5].reshape(-1,g.m_candidates,5)
    prefix = state_size+context_size+queue_size
    if g.n_uavs != 2 or g.decision_tasks != 2 or g.max_vnf_len != 4 or prefix != 138 or full.shape[-1] != 234:
        raise ValueError('Tree feature schema is frozen to small_queued_sfc_v1')
    return np.concatenate([full[:,prefix:],full[:,state_size:state_size+context_size],
                           tasks[:,:g.decision_tasks,2:].reshape(len(full),-1)],axis=1)


class WholeTreePolicy:
    def __init__(self, estimator, geometry, margin=0.):
        self.estimator,self.geometry,self.margin = estimator,geometry,float(margin)
        self.reset()
    def reset(self):
        self.follower=HotspotFollower(self.geometry,speed_limit=6.)
    def predict(self,obs,deterministic=True):
        motion=self.follower(obs)
        predicted=predicted_observation(obs,motion,self.geometry)
        actions=whole_proposals(predicted,self.geometry,motion)
        x=physical_features(whole_features(predicted,actions,self.geometry),self.geometry)
        values=self.estimator.predict(x)
        index=int(np.argmax(values))
        if values[index]-values[0]<self.margin: index=0
        return actions[index],None
    def save(self,path,**metadata):
        joblib.dump(dict(estimator=self.estimator,geometry=asdict(self.geometry),
                        margin=self.margin,metadata=metadata),path,compress=3)
    @classmethod
    def load(cls,path):
        data=joblib.load(path)
        return cls(data['estimator'],CandidateGeometry(**data['geometry']),data['margin'])
