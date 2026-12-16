"""Propose supported single-VNF edits by conditional denoising or direct prediction."""
import hashlib
import numpy as np
import torch
from torch import nn
from algos.tri_policy import schedule
from algos.hotspot_controllers import predicted_observation


def options(obs,g,m,base):
    # Vectorized equivalent of the original gate features, over every legal edit.
    ids=np.flatnonzero(obs['support'].ravel().astype(bool)&(base==0))
    if not len(ids):return ids,None
    state=predicted_observation(obs,m,g)['state'];pos=state[:50].reshape(5,10)[:,:2]
    off=50+3*g.grid_res**2;tasks=state[off:off+25].reshape(5,5)
    cpu=obs['placement_context'].reshape(5,5,6)[:,:,:5]*(g.slot_duration-g.dt_fly)
    a=base.reshape(5,5,5);work=obs['backlog_s']+(cpu*a).sum((0,1))
    i,j,u=np.unravel_index(ids,a.shape);where=a.argmax(2);o=where[i,j];n=a[i].sum((1,2))
    prev=np.where((j==0)[:,None],tasks[i,:2],pos[where[i,j-1]])
    nxt=pos[where[i,(j+1)%5]]
    co,cu=cpu[i,j,o],cpu[i,j,u];w=np.tile(work,(len(ids),1));k=np.arange(len(ids))
    w[k,o]-=co;w[k,u]+=cu
    def links(v):
        return np.linalg.norm(prev-pos[v],axis=1),np.where(j+1<n,np.linalg.norm(nxt-pos[v],axis=1),0)
    x=np.column_stack([i,j,n,j==0,j==n-1,tasks[i,2:],co,cu,cu-co,*links(o),*links(u),
                       obs['backlog_s'][o],obs['backlog_s'][u],work[o],work[u],np.full(len(ids),work.max()),
                       w.max(1)-work.max(),w.std(1)-work.std(),(cpu*a).sum((1,2))[i]])
    return ids,x.astype(np.float32)


def edit(base,idx):
    r=base.copy();r.reshape(-1,5)[idx//5]=0;r[idx]=1
    return r


def network(dim):
    return nn.Sequential(nn.Linear(dim+2,48),nn.SiLU(),nn.Linear(48,32),nn.SiLU(),nn.Linear(32,1))


def logits(net,x,z,t):
    return net(torch.cat((x,z.unsqueeze(-1),t.expand_as(z).unsqueeze(-1)),dim=-1)).squeeze(-1)


def fit(data,seed,steps):
    x,y,rows=[data[k] for k in ('x','y','rows')]
    mu=x.mean(0);std=x.std(0).clip(.01)
    # Only train on actual improvements. Unobserved edits are never treated as failures.
    groups=[]
    for _,_,i,n in rows:
        if n and y[i:i+2*n].max()>0:groups.append((i,2*n))
    ids=np.array([i for i,_ in groups])[:,None]+np.arange(6)
    mask=np.arange(6)<np.array([n for _,n in groups])[:,None];ids[~mask]=0
    inputs=torch.from_numpy(((x-mu)/std)[ids]);valid=torch.from_numpy(mask)
    gains=torch.from_numpy(y[ids]).masked_fill(~valid,-torch.inf)
    best=gains==gains.max(1,keepdim=True).values
    alpha=schedule();weights={};losses={}
    for mode in ('diffusion','mlp'):
        torch.manual_seed(seed);net=network(x.shape[1]);opt=torch.optim.AdamW(net.parameters(),lr=.002)
        for step in range(steps):
            b=torch.randint(len(groups),(64,))
            target=torch.multinomial(best[b].float(),1).flatten()
            clean=2*nn.functional.one_hot(target,6).float()-1
            t=torch.randint(len(alpha),(64,1));a=alpha[t]
            z=a.sqrt()*clean+(1-a).sqrt()*torch.randn_like(clean)
            if mode=='mlp':z=torch.zeros_like(z);t=torch.zeros_like(t)
            scores=logits(net,inputs[b],z,t.float()/4).masked_fill(~valid[b],-torch.inf)
            loss=nn.functional.cross_entropy(scores,target)
            opt.zero_grad();loss.backward();opt.step()
        weights[mode]=net.state_dict();losses[mode]=float(loss.detach())
    return dict(mu=mu,std=std,weights=weights),dict(groups=len(groups),losses=losses)


class Proposer:
    def __init__(self,data,mode):
        self.mode=mode;self.mu,self.std=data['mu'],data['std'];self.alpha=schedule()
        self.net=network(len(self.mu));self.net.load_state_dict(data['weights'][mode]);self.net.eval()

    @torch.no_grad()
    def __call__(self,x):
        inputs=torch.from_numpy((x-self.mu)/self.std)
        if self.mode=='mlp':
            z=torch.zeros(len(x));scores=logits(self.net,inputs,z,z)
        else:
            seed=int.from_bytes(hashlib.sha256(x.tobytes()).digest()[:4],'little')
            z=torch.randn(3,len(x),generator=torch.Generator().manual_seed(seed))
            for i in reversed(range(len(self.alpha))):
                scores=logits(self.net,inputs.expand(3,-1,-1),z,z.new_tensor(i/4))
                if i:
                    clean=2*scores.softmax(-1)-1
                    a=self.alpha[i];prev=self.alpha[i-1]
                    noise=(z-a.sqrt()*clean)/(1-a).sqrt()
                    z=prev.sqrt()*clean+(1-prev).sqrt()*noise
            scores=scores.softmax(-1).max(0).values
        return np.argsort(-scores.numpy(),kind='stable')[:3]
