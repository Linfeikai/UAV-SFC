"""V2: project conditional denoised joint routes to supported plans and score pairs."""
import hashlib
import numpy as np
import torch
from torch import nn
from algos.tri_policy import schedule, normalize
from algos.diffusion_policy_actor import _EpsilonNet


def networks(seed):
    torch.manual_seed(seed)
    nets={}
    for mode in ('mlp','diffusion'):
        nets[mode]=_EpsilonNet(240,125,hidden_dim=96)
    for mode in ('now','six'):
        nets[mode]=nn.Sequential(nn.Linear(44,64),nn.SiLU(),nn.Linear(64,32),nn.SiLU(),nn.Linear(32,1))
    nets['six'].load_state_dict(nets['now'].state_dict())
    nets['diffusion'].load_state_dict(nets['mlp'].state_dict())
    return nets


def fit(data,p,seed,only=None,six_target=1):
    models=networks(seed);a=schedule()
    x,ctx,y,routes=[data[k] for k in ('x','ctx','y','routes')]
    stats={k:(v.mean(axis=0),v.std(axis=0).clip(.01)) for k,v in [('x',x.reshape(-1,44)),('ctx',ctx)]}
    x=normalize(x,stats['x']);ctx=normalize(ctx,stats['ctx'])
    target=torch.from_numpy(2*routes-1);values=torch.from_numpy(y)
    left,right=torch.triu_indices(routes.shape[1],routes.shape[1],offset=1)
    losses={}
    for name,net in models.items():
        if only is not None and name not in only:continue
        rng=np.random.default_rng(seed);opt=torch.optim.AdamW(net.parameters(),lr=.001)
        torch.manual_seed(seed);losses[name]=[]
        for step in range(p['updates']):
            ids=rng.integers(len(y),size=32)
            if name in ('now','six'):
                rewards=values[ids,:,six_target if name=='six' else 0]
                delta=rewards[:,left]-rewards[:,right]
                score=net(x[ids]).squeeze(-1);diff=score[:,left]-score[:,right]
                loss=(diff-delta).square().mean()+((delta.abs()>.2)*nn.functional.softplus(-delta.sign()*diff)).mean()
            else:
                # Uniform tie breaking among the best six-slot routes, same draws for both nets.
                gains=y[ids,:,1];ties=gains>=gains.max(1,keepdims=True)-.01
                best=(rng.random(ties.shape)*ties).argmax(1)
                clean=target[ids,best];t=torch.zeros(len(ids),dtype=torch.long);z=torch.zeros_like(clean)
                if name=='diffusion':
                    t=torch.randint(len(a),(len(ids),));z=a[t,None].sqrt()*clean+(1-a[t,None]).sqrt()*torch.randn_like(clean)
                loss=(net(ctx[ids],z,t)-clean).square().mean()
            opt.zero_grad();loss.backward();opt.step()
            if (step+1)%100==0:losses[name].append(loss.item())
        net.eval()
    return models,stats,losses


class Selector:
    def __init__(self,models,stats,mode,scorer,budget,anchor=0,margin=.05):
        self.anchor=anchor
        self.margin=margin;self.switches=0
        self.models,self.stats,self.mode,self.scorer,self.k=models,stats,mode,scorer,budget
        self.a=schedule();self.sizes=[]

    @torch.no_grad()
    def __call__(self,routes,x,ctx):
        # Score each physical route once; keep the selected default as candidate 0.
        ids=np.sort(np.unique(routes,axis=0,return_index=True)[1])
        if self.anchor:
            keep=(routes[ids]!=routes[self.anchor]).any(1)
            ids=np.r_[self.anchor,ids[keep]]
        if self.mode!='all' and len(ids)>1+self.k:
            c=normalize(ctx[None],self.stats['ctx']);net=self.models[self.mode]
            if self.mode=='mlp':
                pred=net(c,torch.zeros(1,125),torch.zeros(1,dtype=torch.long)).clamp(-1,1)
            else:
                seed=int.from_bytes(hashlib.sha256(ctx.tobytes()).digest()[:4],'little')
                z=torch.randn(self.k,125,generator=torch.Generator().manual_seed(seed))
                for i in reversed(range(len(self.a))):
                    pred=net(c.expand(self.k,-1),z,torch.full((self.k,),i)).clamp(-1,1)
                    if i:
                        noise=(z-self.a[i].sqrt()*pred)/(1-self.a[i]).sqrt()
                        z=self.a[i-1].sqrt()*pred+(1-self.a[i-1]).sqrt()*noise
            dist=((2*routes[ids[1:],None,:]-1-pred.numpy()[None,:,:])**2).sum(2).min(1)
            ids=np.r_[self.anchor,np.sort(ids[1:][np.argsort(dist,kind='stable')[:self.k]])]
        self.sizes.append(len(ids))
        scores=self.models[self.scorer](normalize(x[ids],self.stats['x'])).flatten()
        j=int(scores.argmax())
        self.advantage=float(scores[j]-scores[0])
        if scores[j]-scores[0]>self.margin:
            self.switches+=1
            return int(ids[j])
        return self.anchor
