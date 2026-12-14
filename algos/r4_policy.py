"""R4-based local proposals with an optional learned veto; observations only."""
import numpy as np
import torch
from torch import nn
from algos.tri_policy import TriPolicy,normalize,inputs,choose
from algos.tri_edits import candidates


def veto_net(width):
    return nn.Sequential(nn.Linear(width,48),nn.SiLU(),nn.Linear(48,1))


@torch.no_grad()
def propose(mode,bundle,models,stats,p):
    a,e,x,c=bundle
    ids=choose(mode,e,normalize(c[None],stats['c']),models,p['budget'])
    feat=normalize(inputs(x[ids],x[:1]),stats['x'])
    scores=models['critic'](feat).flatten()
    j=int(scores.argmax());gain=float(scores[j]-scores[0])
    i=int(ids[j]) if gain>=p['margin'] else 0
    context=torch.cat([feat[j],torch.tensor([gain,scores[0].item(),e[i].sum()])])
    return i,len(ids),context


class R4Policy(TriPolicy):
    def __init__(self,g,p,name,models,stats,gates):
        mode,_,self.horizon=name.partition('_') if name!='all_local' else ('all_local','','')
        super().__init__(g,p,mode,models,stats)
        self.gates=gates;self.vetoes=0

    @torch.no_grad()
    def predict(self,obs):
        bundle=candidates(obs,self.g,self.follower(obs),self.p['anchor'])
        i,n,ctx=propose(self.mode,bundle,self.models,self.stats,self.p)
        if i and self.horizon and self.gates[self.horizon](ctx).item()<=0:
            self.vetoes+=1;i=0
        self.scored.append(n);self.changed.append(int(bundle[1][i].sum()))
        return bundle[0][i],None
