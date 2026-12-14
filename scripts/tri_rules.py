"""Collect matched rule episodes for the three-UAV pilot."""
from pathlib import Path
import sys,time,json
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.screen_queued_scenario import load_protocol,arrival_reference,run_policy
from scripts.experiment_monitor import atomic_json

PROTO=ROOT/'conf/scenarios/tri_queue_v1.json'
OUT=ROOT/'experiments/research_20261214/tri_queue_v1'

def setup():
    p,c=load_protocol(PROTO)
    if p['status']!='open': raise ValueError('closed')
    seeds=list(range(p['test'][0],p['test'][1]+1))
    return p,c,seeds,{s:arrival_reference(c,s) for s in seeds}

if __name__=='__main__':
    start=time.perf_counter();p,c,ss,refs=setup(); OUT.mkdir(exist_ok=False,parents=True)
    (OUT/'protocol.json').write_bytes(PROTO.read_bytes()); rules=[]
    for name in p['baselines']:
        m=run_policy(c,0.,name,ss,refs); rules.append(m)
        atomic_json(OUT/'rules.json',dict(rules=rules,seconds=time.perf_counter()-start))
        print(name,m['success_rate_pct'],m['crash_episode_rate_pct'],flush=True)
