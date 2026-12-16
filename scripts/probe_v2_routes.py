"""Offline only: compare achievable completion counts with expanded supported routes."""
import torch,hashlib
from run_v2_spacing import DEST,OUT,setup,sha,read,np,time,atomic_json
from v2_value import DynamicSFC,HotspotFollower,bundle,copy
from algos.v2_value_policy import networks,normalize,schedule


@torch.no_grad()
def propose(ctx,support,base,net,stats):
    c=normalize(ctx[None],stats);a=schedule()
    seed=int.from_bytes(hashlib.sha256(ctx.tobytes()).digest()[:4],'little')
    z=torch.randn(3,125,generator=torch.Generator().manual_seed(seed))
    for i in reversed(range(len(a))):
        pred=net(c.expand(3,-1),z,torch.full((3,),i)).clamp(-1,1)
        if i:
            noise=(z-a[i].sqrt()*pred)/(1-a[i]).sqrt()
            z=a[i-1].sqrt()*pred+(1-a[i-1]).sqrt()*noise
    mask=support.reshape(25,5).astype(bool);base=base.reshape(25,5)
    vals=np.where(mask,pred.numpy().reshape(3,25,5),-np.inf)
    direct=np.eye(5,dtype=np.float32)[vals.argmax(-1)]*mask
    diff=vals-(pred.numpy().reshape(3,25,5)*base).sum(-1,keepdims=True)
    diff[:,base.astype(bool)]=-np.inf
    edits=[]
    for idx in np.argsort(-diff.max(0).ravel(),kind='stable')[:3]:
        j,u=divmod(idx,5)
        if not mask[j,u] or base[j,u]:continue
        r=base.copy();r[j]=0;r[j,u]=1;edits.append(r.ravel())
    return list(direct.reshape(3,-1)),edits


def rollout(env,f,g,m,r):
    b=copy.deepcopy(env,{id(env.episode_arrivals):[]});ff=copy.deepcopy(f);count=0
    try:
        for h in range(6):
            obs,_,term,trunc,info=b.step(np.r_[m,r]);count+=info['completed']
            if h==0:
                for i,v in enumerate(info['mappings'].values()):
                    assert np.array_equal(r.reshape(5,5,5)[i,:len(v)].argmax(1),v)
            if term or trunc:break
            if h<5:m=ff(obs);r=bundle(obs,g,m)[0][1]
    finally:b.close()
    return int(count)


def main():
    start=time.perf_counter();torch.set_num_threads(1);_,c,g=setup();p=read(DEST/'protocol.json')
    models=[]
    for s,h in p['models'].items():
        file=OUT/s/'models.pt';assert sha(file)==h
        data=torch.load(file,weights_only=False,map_location='cpu');net=networks(int(s))['diffusion']
        net.load_state_dict(data['weights']['diffusion']);models.append((net.eval(),data['stats']['ctx']))
    rows=[];env=DynamicSFC(c)
    try:
        for seed in range(853000,853012):
            obs,_=env.reset(seed=seed);f=HotspotFollower(g,speed_limit=6.)
            for t in range(75):
                m=f(obs);routes,x,ctx=bundle(obs,g,m)
                if t%15==seed%15:
                    sets={'original':list(routes)}
                    for s,model in zip(p['training'],models):
                        sets['direct'+s],sets['edit'+s]=propose(ctx,obs['support'],routes[1],*model)
                    vals={};groups={};keys=[]
                    for name,plans in sets.items():
                        groups[name]=[]
                        for r in plans:
                            assert (r.reshape(5,5,5)<=obs['support']).all()
                            k=r.tobytes()
                            if k not in keys:
                                vals[len(keys)]=rollout(env,f,g,m,r);keys.append(k)
                            groups[name].append(keys.index(k))
                    rows.append(dict(seed=seed,t=t,groups=groups,counts=list(vals.values())))
                obs,*_=env.step(np.r_[m,routes[1]])
    finally:env.close()
    stats={}
    for mode in ['direct','edit']:
        gaps=[];novel=[];avg=[]
        for row in rows:
            v=np.array(row['counts']);orig=row['groups']['original']
            for s in p['training']:
                ids=row['groups'][mode+s];novel.append(len(set(ids)-set(orig)))
                if ids:
                    gaps.append(int(v[ids].max()-v[orig].max()));avg.append(float(v[ids].mean()-v[orig[1]]))
        stats[mode]=dict(n=len(gaps),novel=float(np.mean(novel)),better=sum(x>0 for x in gaps),extra=sum(max(0,x) for x in gaps),mean_vs_w1=float(np.mean(avg)))
    print(len(rows),stats);atomic_json(DEST/'probe.json',dict(rows=rows,stats=stats,seconds=time.perf_counter()-start))

if __name__=='__main__':main()
