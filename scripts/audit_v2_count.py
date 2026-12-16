"""On fresh W1 states, commit every decision, then branch with common W1 follow-up."""
from run_v2_count import OUT,REF,DEST,setup,sha,read,np,atomic_json,time
from v2_value import DynamicSFC,HotspotFollower,bundle,copy
from algos.v2_value_policy import networks,Selector
import torch


def selectors(p):
    result={}
    for s in p['training']:
        assert sha(OUT/s/'models.pt')==p['models'][s]
        data=torch.load(OUT/s/'models.pt',weights_only=False,map_location='cpu')
        for phase in p['scorers']:
            d=(REF if phase=='reward' else DEST)/s
            meta=read(d/'fit.json');assert sha(d/'rank.pt')==meta['sha256']
            rank=torch.load(d/'rank.pt',weights_only=False,map_location='cpu')
            nets=networks(int(s));stats=dict(x=rank['x'],ctx=data['stats']['ctx'])
            for k in ('diffusion','mlp','six'):
                nets[k].load_state_dict(rank['weights'] if k=='six' else data['weights'][k]);nets[k].eval()
            for mode in p['modes']:
                margin=meta['thresholds'][mode] if phase=='matched' else p['margins'][phase]
                result[s+'_'+mode+'_'+phase]=Selector(nets,stats,mode,'six',3,1,margin)
    return result


def follow(env,f,g,a):
    b=copy.deepcopy(env,{id(env.episode_arrivals):[]});controller=copy.deepcopy(f);counts=[]
    try:
        for h in range(12):
            obs,_,term,trunc,info=b.step(a);counts.append(info['completed'])
            assert not term and (not trunc or h==11)
            if h<11:
                m=controller(obs);a=np.r_[m,bundle(obs,g,m)[0][1]]
    finally:b.close()
    return [int(sum(counts[:6])),int(sum(counts))]


def main():
    start=time.perf_counter();torch.set_num_threads(1);_,c,g=setup();p=read(DEST/'protocol.json')
    policies=selectors(p);records=[];env=DynamicSFC(c)
    try:
        for seed in range(851000,851012):
            obs,_=env.reset(seed=seed);f=HotspotFollower(g,speed_limit=6.)
            for t in range(69):
                motion=f(obs);routes,x,ctx=bundle(obs,g,motion)
                if t%6==seed%6:
                    choices={k:pol(routes,x,ctx) for k,pol in policies.items()}
                    values={i:follow(env,f,g,np.r_[motion,routes[i]]) for i in sorted({1,*choices.values()})}
                    records.append(dict(seed=seed,t=t,choices=choices,values=values))
                obs,_,term,trunc,_=env.step(np.r_[motion,routes[1]]);assert not term and not trunc
    finally:env.close()
    stats={}
    for mode in p['modes']:
        for phase in p['scorers']:
            name=mode+'_'+phase
            gains=[np.subtract(r['values'][i],r['values'][1]) for r in records for k,i in r['choices'].items() if k.endswith('_'+name) and i!=1]
            arr=np.array(gains).reshape(-1,2)
            stats[name]=dict(changed=len(arr),wins=(arr>0).sum(0).tolist(),losses=(arr<0).sum(0).tolist(),net=arr.sum(0).tolist())
            print(name,stats[name])
    atomic_json(DEST/'audit.json',dict(seconds=time.perf_counter()-start,states=len(records),stats=stats,records=records))

if __name__=='__main__':main()
