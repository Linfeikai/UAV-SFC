"""Replay previously audited W1 decisions. Only look up outcomes after selection."""
from run_v2_w1_rank import DEST,OUT,read,setup,sha,atomic_json,np
from v2_value import DynamicSFC,HotspotFollower,bundle
from algos.v2_value_policy import networks,Selector
import torch


def main():
    torch.set_num_threads(1);_,c,g=setup();p=read(DEST/'protocol.json')
    audit=read(OUT/'shortlist.json');policies={}
    for s in p['training']:
        assert sha(OUT/s/'models.pt')==p['models'][s]
        assert sha(DEST/s/'rank.pt')==read(DEST/s/'fit.json')['sha256']
        data=torch.load(OUT/s/'models.pt',map_location='cpu',weights_only=False)
        new=torch.load(DEST/s/'rank.pt',map_location='cpu',weights_only=False)
        for phase,margin in p['margins'].items():
            nets=networks(int(s));stats=data['stats'].copy()
            for k,m in nets.items():m.load_state_dict(data['weights'][k]);m.eval()
            if phase!='old':
                nets['six'].load_state_dict(new['weights']);stats['x']=new['x']
            for mode in p['modes']:
                policies[s+mode+'_'+phase]=Selector(nets,stats,mode,'six',3,1,margin)
    env=DynamicSFC(c);decisions=[]
    try:
        for seed in range(847000,847010):
            obs,_=env.reset(seed=seed);f=HotspotFollower(g,speed_limit=6.)
            for t in range(75):
                m=f(obs);routes,x,ctx=bundle(obs,g,m)
                if t%8==seed%8:
                    decisions.append((seed,t,{k:v(routes,x,ctx) for k,v in policies.items()}))
                obs,*_=env.step(np.r_[m,routes[1]])
    finally:env.close()
    assert len(decisions)==audit['states']
    stats={}
    for k in policies:
        model,phase=k.split('_');gains=[];changes=0
        for (seed,t,chosen),r in zip(decisions,audit['records']):
            assert (seed,t)==(r['seed'],r['t']) and chosen[k] in r['choices'][model]
            if phase=='old':assert chosen[k]==r['selected'][model]
            if phase=='guard':assert chosen[k] in (1,chosen[model+'_new'])
            changes+=int(chosen[k]!=1);gains.append(r['y'][chosen[k]]-r['y'][1])
        a=np.array(gains);stats[k]=[changes,int((a>.2).sum()),int((a<-.2).sum()),float(a.mean())]
    for mode in p['modes']:
        for phase in p['scorers']:
            print(mode,phase,np.sum([stats[s+mode+'_'+phase] for s in p['training']],axis=0)/[1,1,1,3])
    atomic_json(DEST/'diagnostic.json',dict(fields=['changes','better','worse','mean_gain'],stats=stats,decisions=decisions))

if __name__=='__main__':main()
