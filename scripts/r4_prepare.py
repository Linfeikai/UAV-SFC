from pathlib import Path
import sys,subprocess,concurrent.futures,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.tri_rules import ROOT,load_protocol,atomic_json,arrival_reference,run_policy,time

PROTO=ROOT/'conf/scenarios/tri_r4_v1.json'
OUT=ROOT/'experiments/research_20261214/tri_r4_v1'


def setup(phase):
    p,c=load_protocol(PROTO)
    if p['status']!='open' or PROTO.read_bytes()!=(OUT/'protocol.json').read_bytes():raise ValueError('protocol closed or changed')
    if phase=='confirmation' and not json.loads((OUT/'test/summary.json').read_text())['advance']:raise ValueError('pilot failed')
    lo,hi=p[phase];ss=list(range(lo,hi+1))
    return p,c,ss,{s:arrival_reference(c,s) for s in ss}


def launch(phase):
    if phase=='test':
        assert json.loads(PROTO.read_text())['status']=='open'
        OUT.mkdir(exist_ok=False);(OUT/'protocol.json').write_bytes(PROTO.read_bytes())
    directory=OUT/phase;directory.mkdir(exist_ok=False)
    def worker(k):
        with (directory/(k+'.stderr.log')).open('xb') as err:
            subprocess.run([sys.executable,'-u',__file__,phase,k],stderr=err,check=True)
    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        list(pool.map(worker,['a','b']+(['train'] if phase=='test' else [])))


if __name__=='__main__':
    phase=sys.argv[1]
    if len(sys.argv)==2:launch(phase)
    elif sys.argv[2]=='train':
        import torch
        from scripts.tri_collect import collect
        from scripts.tri_pilot import train
        torch.set_num_threads(2);collect(PROTO,OUT);dest=OUT/'fit';dest.mkdir()
        train(json.loads(PROTO.read_text()),dest,OUT)
    else:
        start=time.perf_counter();p,c,ss,refs=setup(phase);part=sys.argv[2];rules=[]
        for name in p['baselines'][int(part=='b')::2]:
            rules.append(run_policy(c,0.,name,ss,refs))
            atomic_json(OUT/phase/(part+'.json'),dict(rules=rules,seconds=time.perf_counter()-start))
            print(name,flush=True)
