"""Independent frozen replication of all proposal sources."""
import run_v2_edits as pilot
from run_v2_edits import DEST as SRC,read,sha,atomic_json,report,time,concurrent,sys,subprocess

DEST=SRC.parent/'v2_edit_confirm_v1'


def launch():
    start=time.perf_counter();p=read(SRC/'protocol.json');assert read(SRC/'summary.json')['checks']
    p.update(version=DEST.name,test=[866000,866100],frozen_source=p['source'],
             source=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip())
    DEST.mkdir();atomic_json(DEST/'protocol.json',p)
    for s in p['training']:
        (DEST/s).mkdir();assert sha(SRC/s/'edits.pt')==read(SRC/s/'edit_fit.json')['sha256']
        for f in ['edits.pt','edit_fit.json']:(DEST/s/f).write_bytes((SRC/s/f).read_bytes())
    def run(job):
        with (DEST/(job+'.stderr')).open('xb') as err:subprocess.run([sys.executable,__file__,job],stderr=err,check=True)
        print(job,round(time.perf_counter()-start,1),flush=True)
    jobs=['r'+str(i) for i in range(4)]+[s+'_'+k for k in p['modes'] for s in p['training']]
    with concurrent.futures.ThreadPoolExecutor(8) as pool:list(pool.map(run,jobs))
    atomic_json(DEST/'elapsed.json',dict(seconds=time.perf_counter()-start))
    report(DEST,[(a+'_fixed',b+'_fixed') for a,b in [('diffusion','mlp'),('diffusion','random'),('diffusion','legacy'),('mlp','random'),('legacy','random')]])

if __name__=='__main__':
    if len(sys.argv)==1:launch()
    else:
        pilot.DEST=DEST
        pilot.worker(sys.argv[1])
