"""Neural one-step reward difference estimator and tri-UAV edit proposals."""
import hashlib
import numpy as np
import torch
from torch import nn
from algos.tri_edits import candidates
from algos.hotspot_controllers import HotspotFollower
from algos.diffusion_policy_actor import _EpsilonNet,_precompute_diffusion_schedule


def nets(nc,nx):
    return dict(critic=nn.Sequential(nn.Linear(nx,128),nn.SiLU(),nn.Linear(128,64),nn.SiLU(),nn.Linear(64,1)),
                mlp=_EpsilonNet(nc,36,hidden_dim=96),diffusion=_EpsilonNet(nc,36,hidden_dim=96))


def schedule():return _precompute_diffusion_schedule(5,beta_schedule='cosine')['alphas_cumprod']


def inputs(x,base):
    return np.concatenate((x,x-base),axis=1)


def normalize(x,stats):return torch.from_numpy(np.clip((x-stats[0])/stats[1],-8,8))


def diverse_order(cost,edits,k):
    cost=cost.copy()
    used=np.zeros(edits.shape[1],dtype=bool)
    selected=[]
    for _ in range(k):
        i=int(np.argmin(cost+2.0*edits[:,used].sum(1)))
        selected.append(i)
        used |= edits[i]>0
        cost[i]=np.inf
    return np.asarray(selected)


@torch.no_grad()
def choose(mode,e,c,models,k):
    if mode=='all_local' or len(e)<=k+1:return np.arange(len(e))
    seed=int.from_bytes(hashlib.sha256(c.numpy().tobytes()).digest()[:4],'little')
    rng=np.random.default_rng(seed)
    if mode=='random':order=rng.permutation(len(e)-1)
    elif mode=='nearest':order=np.argsort(e[1:].sum(1)+rng.random(len(e)-1))
    else:
        if mode=='mlp':
            pred=models[mode](c,torch.zeros(1,36),torch.zeros(1,dtype=torch.long))
        elif mode in ('diffusion','diverse'):
            z=torch.randn(k,36,generator=torch.Generator().manual_seed(seed));a=schedule()
            for i in reversed(range(len(a))):
                pred=models['diffusion'](c.expand(k,-1),z,torch.full((k,),i)).clamp(-1,1)
                if i:
                    noise=(z-a[i].sqrt()*pred)/(1-a[i]).sqrt()
                    z=a[i-1].sqrt()*pred+(1-a[i-1]).sqrt()*noise
        else:raise ValueError(mode)
        dist=((2*e[1:,None,:]-1-pred.clamp(-1,1).numpy()[None,:,:])**2).sum(2)
        cost=dist.min(1)
        if mode=='diverse':
            # Penalize reused function-to-aircraft edits. Never expand the scored budget.
            order=diverse_order(cost,e[1:],k)
        else:
            order=np.argsort(cost,kind='stable')
    return np.r_[0,np.sort(1+order[:k])]


class TriPolicy:
    def __init__(self,g,p,mode,models,stats):
        self.g,self.p,self.mode,self.models,self.stats=g,p,mode,models,stats
        self.scored=[];self.changed=[];self.reset()

    def reset(self):self.follower=HotspotFollower(self.g,speed_limit=6.)

    @torch.no_grad()
    def predict(self,obs):
        actions,e,x,c=candidates(obs,self.g,self.follower(obs))
        ids=choose(self.mode,e,normalize(c[None],self.stats['c']),self.models,self.p['budget'])
        scores=self.models['critic'](normalize(inputs(x[ids],x[:1]),self.stats['x'])).flatten()
        j=int(scores.argmax());i=ids[j] if scores[j]-scores[0]>=self.p['margin'] else 0
        self.scored.append(len(ids));self.changed.append(int(e[i].sum()))
        return actions[i],None
