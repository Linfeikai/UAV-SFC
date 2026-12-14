"""V2 one-factor CPU screen. All policies consume observations only."""
from pathlib import Path
import sys,time,subprocess,concurrent.futures,json,copy
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from core.dynamic_sfc import DynamicSFC
from core.queued_sfc_env import ledger_hash
from scripts.screen_queued_scenario import load_protocol
from scripts.experiment_monitor import atomic_json
from algos.hotspot_shared_motion import geometry_from_config
from algos.hotspot_controllers import HotspotFollower,predicted_observation

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'experiments/research_20261214/dynamic_sfc_v2'
PROTO=ROOT/'conf/scenarios/dynamic_sfc_v2.json'


def action(obs,g,rule,follower=None):
    n,k,l=g.n_uavs,g.decision_tasks,g.max_vnf_len
    motion=follower(obs) if rule.startswith('track_') else np.zeros(n*2,np.float32)
    state=predicted_observation(obs,motion,g)['state']
    pos=state[:n*10].reshape(n,10)[:,:2]
    off=n*10+g.grid_res**2*3
    ue=state[off:off+5*k].reshape(k,5)[:,:2]
    cpu=obs['placement_context'].reshape(k,l,n+1)[:,:,:n]*(g.slot_duration-g.dt_fly)
    work=obs['backlog_s'].copy();mask=obs['support'].astype(bool)
    scores=np.zeros((k,l,n),np.float32)
    for i in range(k):
        origin=ue[i]
        for j in range(l):
            if not mask[i,j].any():break
            distance=np.linalg.norm(pos-origin,axis=1)
            cost=cpu[i,j]
            if rule=='nearest':cost=distance
            elif rule.endswith('balance'):cost=cost+work
            elif rule.endswith('sticky'):cost=cost+.35*work+distance*(4 if j==0 else 1)
            u=int(np.where(mask[i,j],cost,np.inf).argmin())
            work[u]+=cpu[i,j,u];origin=pos[u];scores[i,j,u]=1
    return np.r_[motion,scores.ravel()]


def episode(env,g,rule,seed):
    obs,_=env.reset(seed=seed);f=HotspotFollower(g,speed_limit=6.)
    row=dict(seed=seed,reward=0.,steps=0,carrying_slots=0,peak=0)
    keys=('completed','timeout','dropped','crash_failed','energy','latency','carry','waiting','busy')
    row.update(dict.fromkeys(keys,0))
    while True:
        obs,r,term,trunc,m=env.step(action(obs,g,rule,f))
        row['reward']+=r;row['steps']+=1
        for key in keys:row[key]+=m[key]
        row['carrying_slots']+=int(m['carry']>0);row['peak']=max(row['peak'],m['carry'])
        assert sum(row[key] for key in keys[:4])+m['carry']+m['waiting']==len(env.episode_arrivals)
        if term or trunc:break
    row.update(crash=bool(term),arrivals=len(env.episode_arrivals),sha=ledger_hash(env.episode_arrivals))
    return row


def worker(name):
    start=time.perf_counter();p,c=load_protocol(OUT/'protocol.json');c.update(p['variants'][name]);g=geometry_from_config(c)
    env=DynamicSFC(c);results={}
    try:
        for rule in p['rules']:
            rows=[episode(env,g,rule,s) for s in range(p['seeds'][0],p['seeds'][1]+1)]
            if results:assert [r['sha'] for r in rows]==[r['sha'] for r in results[p['rules'][0]]['rows']]
            def total(k):return sum(r[k] for r in rows)
            steps=total('steps');count=len(rows)
            results[rule]=dict(rows=rows,rate=100*total('completed')/total('arrivals'),reward=total('reward')/count,
                energy=total('energy')/steps,latency=total('latency')/max(1,total('completed')),steps=steps/count,
                crash=total('crash')/count,carry=total('carry')/steps,waiting=total('waiting')/steps,
                utilization=total('busy')/(steps*env.N*(env.time_slot-env.dt_fly)),arrivals=total('arrivals'))
    finally:env.close()
    atomic_json(OUT/(name+'.json'),dict(seconds=time.perf_counter()-start,results=results))


def launch():
    start=time.perf_counter();OUT.mkdir();(OUT/'protocol.json').write_bytes(PROTO.read_bytes())
    p=json.loads(PROTO.read_text());source=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    def run(name):
        with (OUT/(name+'.stderr')).open('xb') as err:
            subprocess.run([sys.executable,__file__,name],stderr=err,check=True)
    with concurrent.futures.ThreadPoolExecutor(5) as pool:list(pool.map(run,p['variants']))
    summary={};ref=None
    for name in p['variants']:
        data=json.loads((OUT/(name+'.json')).read_text())['results']
        hashes=[r['sha'] for r in data['fast']['rows']]
        if name=='reference':ref=hashes
        elif 'ARRIVAL_PROB' not in p['variants'][name]:assert hashes==ref
        summary[name]={k:{a:b for a,b in v.items() if a!='rows'} for k,v in data.items()}
        print(name,[round(x['rate'],2) for x in data.values()],flush=True)
    atomic_json(OUT/'summary.json',dict(source=source,seconds=time.perf_counter()-start,results=summary))

if __name__=='__main__':
    if len(sys.argv)==1:launch()
    else:worker(sys.argv[1])
