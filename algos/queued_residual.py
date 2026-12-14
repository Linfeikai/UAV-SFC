"""Shortlist edits relative to capacity-decoded R0 on the two-UAV scene."""
import hashlib
import torch
import numpy as np
from algos.queued_deployment_diffusion import assignment_bits,state_condition
from algos.diffusion_policy_actor import _EpsilonNet,_precompute_diffusion_schedule
from algos.queued_whole_tree import physical_features
from algos.queued_whole_deployment import whole_proposals,whole_features
from algos.hotspot_controllers import HotspotFollower,predicted_observation


def edits(x):
    bits,_=assignment_bits(x)
    return (bits!=bits[:1]).astype(np.float32)


def schedule(p):
    return _precompute_diffusion_schedule(p['steps'],beta_schedule='cosine')['alphas_cumprod']


def network(p):
    return _EpsilonNet(264,8,hidden_dim=p['hidden'])


@torch.no_grad()
def shortlist(mode,e,c,p,net=None):
    count=e.sum(1); local=np.flatnonzero((count>0)&(count<=2))
    k=p['budget']
    if mode=='full_tree': return np.arange(len(e))
    if mode=='all_local' or len(local)<=k: return np.r_[0,local]
    seed=int.from_bytes(hashlib.sha256(c.tobytes()).digest()[:4],'little')
    rng=np.random.default_rng(seed)
    if mode=='random': order=rng.permutation(len(local))
    elif mode=='nearest': order=np.argsort(count[local]+rng.random(len(local)))
    else:
        cond=torch.from_numpy(c)
        if mode=='diffusion':
            z=torch.randn(k,8,generator=torch.Generator().manual_seed(seed)); a=schedule(p)
            for i in reversed(range(len(a))):
                clean=net(cond.expand(k,-1),z,torch.full((k,),i)).clamp(-1,1)
                if i:
                    noise=(z-a[i].sqrt()*clean)/(1-a[i]).sqrt()
                    z=a[i-1].sqrt()*clean+(1-a[i-1]).sqrt()*noise
        elif mode=='mlp':
            clean=net(cond,torch.zeros(1,8),torch.zeros(1,dtype=torch.long)).clamp(-1,1)
        else: raise ValueError(mode)
        # Rank legal modifications by distance to the closest generated edit.
        dist=((2*e[local,None,:]-1-clean.numpy()[None,:,:])**2).sum(-1)
        order=np.argsort(dist.min(1),kind='stable')
    return np.r_[0,np.sort(local[order[:k]])]


class ResidualPolicy:
    def __init__(self,mode,tree,p,fit):
        self.mode,self.tree,self.p=mode,tree,p
        self.mean,self.scale=fit['mean'],fit['scale']
        self.net=None
        if mode in ('mlp','diffusion'):
            self.net=network(p);self.net.load_state_dict(fit[mode]);self.net.eval()
        self.scored=[];self.changes=[];self.reset()

    def reset(self):
        self.follower=HotspotFollower(self.tree.geometry,speed_limit=6.)

    def predict(self,obs):
        g=self.tree.geometry; motion=self.follower(obs)
        po=predicted_observation(obs,motion,g)
        actions=whole_proposals(po,g,motion); x=whole_features(po,actions,g)
        e=edits(x); c=np.clip((state_condition(x[:1],g)-self.mean)/self.scale,-10,10)
        ids=shortlist(self.mode,e,c,self.p,self.net)
        scores=self.tree.estimator.predict(physical_features(x[ids],g))
        j=int(scores.argmax()); i=int(ids[j]) if scores[j]-scores[0]>=self.tree.margin else 0
        self.scored.append(len(ids));self.changes.append(int(e[i].sum()))
        return actions[i],None
