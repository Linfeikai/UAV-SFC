"""Train-only counterfactual collection and independent baseline rollouts."""
from pathlib import Path
import sys,subprocess,concurrent.futures,time,json,hashlib,copy
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.screen_dynamic_sfc import (ROOT,PROTO,action,episode,load_protocol,DynamicSFC,
    HotspotFollower,geometry_from_config,ledger_hash,atomic_json)
from algos.v2_bundle import bundle, WEIGHTS

OUT=ROOT/'experiments/research_20261214/v2_value_v1'


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def setup():
    p,c=load_protocol(OUT/'protocol.json')
    assert p['config_hash']==sha(PROTO) and p['weights']==WEIGHTS.tolist()
    return p,c,geometry_from_config(c)


def collect(seed, root=OUT, anchor=0):
    start=time.perf_counter();p,c,g=setup();env=DynamicSFC(c);dest=root/seed;dest.mkdir()
    rows=[];branches=0
    try:
        for s in range(*p['training'][seed]):
            obs,_=env.reset(seed=s);f=HotspotFollower(g,speed_limit=6.)
            for t in range(c['MAX_STEPS']):
                motion=f(obs);routes,x,ctx=bundle(obs,g,motion)
                base=np.r_[motion,routes[anchor]]
                if t%4==s%4 and t+p['horizon']<=c['MAX_STEPS']:
                    assert np.array_equal(routes[0],action(obs,g,'track_sticky',lambda _:motion)[10:])
                    unique,inv=np.unique(routes,axis=0,return_inverse=True)
                    values=[]
                    for route in unique:
                        b=copy.deepcopy(env,{id(env.config):env.config,id(env.observation_space):env.observation_space,
                            id(env.action_space):env.action_space,id(env.episode_arrivals):[]})
                        follower=copy.deepcopy(f);a=np.r_[motion,route];y=[];completed=0
                        try:
                            for h in range(p['horizon']):
                                nxt,r,term,trunc,info=b.step(a);branches+=1;y.append(r);completed+=info['completed']
                                if not h:
                                    for i,m in enumerate(info['mappings'].values()):
                                        assert np.array_equal(route.reshape(5,5,5)[i,:len(m)].argmax(1),m)
                                if term or trunc:break
                                if h+1<p['horizon']:
                                    m=follower(nxt);a=np.r_[m,bundle(nxt,g,m)[0][anchor]]
                        finally:b.close()
                        values.append([y[0],np.dot(y,p['gamma']**np.arange(len(y))),completed])
                    rows.append((routes,x,ctx,np.asarray(values)[inv.ravel()],s,t))
                obs,_,term,trunc,_=env.step(base)
                if term or trunc:break
            print(s,len(rows),branches,flush=True)
    finally:env.close()
    data=dest/'labels.npz'
    np.savez_compressed(data,**{k:np.array(v,dtype=np.float32) for k,v in zip(('routes','x','ctx','y','seed','step'),zip(*rows))})
    atomic_json(dest/'collect.json',dict(seconds=time.perf_counter()-start,states=len(rows),branches=branches,sha256=sha(data)))


def evaluate(name,p,c,g,policy=None):
    start=time.perf_counter();env=DynamicSFC(c);rows=[]
    try:
        for s in range(*p['test']):
            if policy is None and name in p['rules']:
                rows.append(episode(env,g,name,s));continue
            obs,_=env.reset(seed=s);f=HotspotFollower(g,speed_limit=6.)
            if hasattr(policy,'reset'):policy.reset(s)
            row=dict(seed=s,steps=0,reward=0.,energy=0.,latency=0.,completed=0,timeout=0,dropped=0,crash_failed=0,changed=0)
            while True:
                motion=f(obs);routes,x,ctx=bundle(obs,g,motion)
                if hasattr(policy,'route'):
                    chosen=policy.route(obs,g,motion,routes[1],ctx)
                else:
                    i=policy(routes,x,ctx) if policy else int(name[1:])
                    chosen=routes[i]
                row['changed']+=int(not np.array_equal(chosen,routes[0]))
                obs,r,term,trunc,m=env.step(np.r_[motion,chosen])
                row['steps']+=1;row['reward']+=r
                for k in ('energy','latency','completed','timeout','dropped','crash_failed'):row[k]+=m[k]
                if term or trunc:break
            if hasattr(policy,'changes'):row['changes_vs_w1']=policy.changes
            row.update(crash=bool(term),arrivals=len(env.episode_arrivals),sha=ledger_hash(env.episode_arrivals));rows.append(row)
    finally:env.close()
    def total(k):return sum(r[k] for r in rows)
    assert all(sum(r[k] for k in ('completed','timeout','dropped','crash_failed'))==r['arrivals'] for r in rows)
    return dict(rows=rows,seconds=time.perf_counter()-start,completed=total('completed'),arrivals=total('arrivals'),
        rate=100*total('completed')/total('arrivals'),reward=total('reward')/len(rows),energy=total('energy')/total('steps'),
        latency=total('latency')/max(1,total('completed')),steps=total('steps')/len(rows),crash=total('crash')/len(rows))


def worker(job):
    if job.isdigit():return collect(job)
    p,c,g=setup()
    for name in p['baselines'][int(job[-1])::4]:
        atomic_json(OUT/(name+'.json'),evaluate(name,p,c,g))


def launch():
    OUT.mkdir();start=time.perf_counter();p=json.loads(PROTO.read_text());del p['variants'],p['seeds']
    p.update(version=OUT.name,config_hash=sha(PROTO),weights=WEIGHTS.tolist(),training={str(i):[844000+(i-42)*100,844012+(i-42)*100] for i in (42,43,44)},
        test=[845000,845050],intervals='half-open',horizon=6,gamma=.95,budget=3,updates=700,
        baselines=p['rules']+['w'+str(i) for i in range(1,len(WEIGHTS))],
        modes=['mlp','diffusion','all'],scorers=['now','six'],
        decision='Each fit >=0.5pp above strongest completion rule, no lower reward, crash <=5%. Pair six vs now and diffusion vs MLP. Both generators trained on six-step best actions; only scoring horizon varies. No online rollouts.',
        source=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip())
    atomic_json(OUT/'protocol.json',p)
    def run(job):
        with (OUT/(job+'.log')).open('xb') as out,(OUT/(job+'.stderr')).open('xb') as err:
            subprocess.run([sys.executable,'-u',__file__,job],check=True,stdout=out,stderr=err)
    with concurrent.futures.ThreadPoolExecutor(7) as pool:list(pool.map(run,[*p['training'],'r0','r1','r2','r3']))
    atomic_json(OUT/'prepare.json',dict(seconds=time.perf_counter()-start))

if __name__=='__main__':
    if len(sys.argv)==1:launch()
    else:worker(sys.argv[1])
