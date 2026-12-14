"""Paired CPU benchmark for fixed-flight residual placement policies."""
import hashlib, json, sys, time, subprocess
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.screen_queued_scenario import load_protocol, arrival_reference, run_policy, comparison
from scripts.experiment_monitor import atomic_json


def setup():
    p=json.loads((ROOT/'conf/scenarios/residual_cpu_v1.json').read_text())
    if p['status']!='open': raise ValueError('closed protocol')
    cfg=load_protocol(p['scenario_protocol'])[1]; cfg.update(p['env_overrides'])
    assert json.loads(json.dumps(cfg))==json.loads((ROOT/p['teacher_model']).with_name('environment.json').read_text())
    ss=list(range(p['episodes'][0],p['episodes'][1]+1))
    return p,cfg,ss,{s:arrival_reference(cfg,s) for s in ss}


def run_rules(out):
    out.mkdir(parents=True,exist_ok=False)
    start=time.perf_counter(); p,cfg,ss,refs=setup()
    atomic_json(out/'environment.json',cfg);atomic_json(out/'protocol.json',p)
    rules=[]
    for name in p['baselines']:
        rules.append(run_policy(cfg,0.,name,ss,refs))
        atomic_json(out/'rules.json',dict(rules=rules,seconds=time.perf_counter()-start,
            source=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
            script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
        print(name,rules[-1]['success_rate_pct'],flush=True)


if __name__=='__main__': run_rules(Path(sys.argv[1]))

