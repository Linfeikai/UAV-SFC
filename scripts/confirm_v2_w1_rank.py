"""Fresh confirmation of both frozen conservative selectors against all 15 rules."""
import run_v2_w1_rank as pilot
from run_v2_w1_rank import OUT,read,sha,atomic_json,report,time,subprocess,sys,concurrent

SRC=pilot.DEST
DEST=OUT.parent/'v2_w1_guard_confirm_v1'


def launch():
    start=time.perf_counter();p=read(SRC/'protocol.json');assert read(SRC/'summary.json')['checks']
    p.update(version=DEST.name,test=[849000,849100],scorers=['guard'],margins={'guard':2.},
             frozen_source=p['source'],source=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
             decision='Frozen W1 six-step ranker and generators, margin 2. Each fit >= strongest rule +0.5pp, reward >= rule and crash <=5%.')
    DEST.mkdir();atomic_json(DEST/'protocol.json',p)
    for s in p['training']:
        (DEST/s).mkdir();assert sha(SRC/s/'rank.pt')==read(SRC/s/'fit.json')['sha256']
        for f in ['rank.pt','fit.json']:(DEST/s/f).write_bytes((SRC/s/f).read_bytes())
    def run(job):
        with (DEST/(job+'.stderr')).open('xb') as err:
            subprocess.run([sys.executable,__file__,job],stderr=err,check=True)
        print(job,round(time.perf_counter()-start,1),flush=True)
    with concurrent.futures.ThreadPoolExecutor(7) as pool:
        list(pool.map(run,[s+'_guard' for s in p['training']]+['r0','r1','r2','r3']))
    atomic_json(DEST/'elapsed.json',dict(seconds=time.perf_counter()-start))
    report(DEST,[('diffusion_guard','mlp_guard')])

if __name__=='__main__':
    if len(sys.argv)==1:launch()
    else:
        pilot.DEST=DEST
        pilot.worker(sys.argv[1])
