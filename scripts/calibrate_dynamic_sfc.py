"""Fresh 50-episode calibration of rules only, never a learned model test."""
from screen_dynamic_sfc import (OUT,DynamicSFC,episode,geometry_from_config,load_protocol,
    atomic_json,json,time,subprocess,sys,concurrent,Path)

DEST=OUT/'calibration'


def run(rule):
    start=time.perf_counter();p,c=load_protocol(DEST/'protocol.json');g=geometry_from_config(c)
    env=DynamicSFC(c)
    try:rows=[episode(env,g,rule,s) for s in range(p['seeds'][0],p['seeds'][1]+1)]
    finally:env.close()
    def total(k):return sum(r[k] for r in rows)
    steps=total('steps');count=len(rows)
    atomic_json(DEST/(rule+'.json'),dict(rows=rows,seconds=time.perf_counter()-start,
        completed=total('completed'),arrivals=total('arrivals'),rate=100*total('completed')/total('arrivals'),
        reward=total('reward')/count,energy=total('energy')/steps,latency=total('latency')/max(1,total('completed')),
        steps=steps/count,crash=total('crash')/count,carry=total('carry')/steps,waiting=total('waiting')/steps))


def main():
    start=time.perf_counter();DEST.mkdir();p=json.loads((OUT/'protocol.json').read_text());p.pop('variants')
    p.update(seeds=[843000,843049],source=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip())
    atomic_json(DEST/'protocol.json',p)
    def launch(rule):
        with (DEST/(rule+'.stderr')).open('xb') as err:subprocess.run([sys.executable,__file__,rule],stderr=err,check=True)
    with concurrent.futures.ThreadPoolExecutor(6) as pool:list(pool.map(launch,p['rules']))
    results={};hashes=[]
    for rule in p['rules']:
        data=json.loads((DEST/(rule+'.json')).read_text());rows=data.pop('rows')
        assert [r['seed'] for r in rows]==list(range(843000,843050))
        hashes.append([r['sha'] for r in rows]);assert hashes[-1]==hashes[0]
        results[rule]=data;print(rule,{k:round(v,4) for k,v in data.items()})
    atomic_json(DEST/'summary.json',dict(seconds=time.perf_counter()-start,results=results))

if __name__=='__main__':
    if len(sys.argv)==1:main()
    else:run(sys.argv[1])
