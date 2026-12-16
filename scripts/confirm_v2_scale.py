"""Repeat all arms on new episodes without selecting a winner or refitting."""
import run_v2_scale as pilot
from run_v2_scale import DEST as SRC,read,sha,atomic_json,report,time,concurrent,sys,subprocess

DEST=SRC.parent/'v2_scale_confirm_v1'


def launch():
    start=time.perf_counter();p=read(SRC/'protocol.json');assert read(SRC/'summary.json')['checks']
    p.update(version=DEST.name,test=[859000,859100],frozen_source=p['source'],
             source=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip())
    DEST.mkdir();atomic_json(DEST/'protocol.json',p)
    for s in p['training']:
        (DEST/s).mkdir();assert sha(SRC/s/'gate.pt')==read(SRC/s/'fit.json')['gate']
        for f in ['gate.pt','fit.json']:(DEST/s/f).write_bytes((SRC/s/f).read_bytes())
    def run(job):
        with (DEST/(job+'.stderr')).open('xb') as err:subprocess.run([sys.executable,__file__,job],stderr=err,check=True)
        print(job,round(time.perf_counter()-start,1),flush=True)
    jobs=['r'+str(i) for i in range(4)]+[s+'_'+k for k in p['scorers'] for s in p['training']]
    with concurrent.futures.ThreadPoolExecutor(8) as pool:list(pool.map(run,jobs))
    atomic_json(DEST/'elapsed.json',dict(seconds=time.perf_counter()-start))
    pairs=[(m+'_'+a,m+'_'+b) for m in p['modes'] for a,b in [('large','old'),('two','large'),('two','old')]]
    report(DEST,pairs+[('diffusion_'+k,'random_'+k) for k in p['scorers']])

if __name__=='__main__':
    if len(sys.argv)==1:launch()
    else:
        pilot.DEST=DEST
        pilot.worker(sys.argv[1])
