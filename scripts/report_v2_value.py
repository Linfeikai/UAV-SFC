from v2_value import OUT,setup,sha,atomic_json,json,np


def read(f):return json.loads(f.read_text())


def report(root=OUT,comparisons=None):
    p=read(root/'protocol.json');assert not any(f.stat().st_size for f in root.glob('*.stderr'))
    rules={k:read(root/(k+'.json')) for k in p['baselines']}
    best=max(rules,key=lambda k:(rules[k]['rate'],rules[k]['reward']))
    ref=rules[best]['rows'];den=np.array([r['arrivals'] for r in ref]);n=len(den)
    idx=np.random.default_rng(771024).integers(n,size=(4000,n))
    def validate(m):
        rows=m['rows'];assert [r['seed'] for r in rows]==list(range(*p['test']))
        for r,b in zip(rows,ref):
            assert r['sha']==b['sha'] and r['arrivals']==b['arrivals']
            assert sum(r[k] for k in ('completed','timeout','dropped','crash_failed'))==r['arrivals']
        assert np.isclose(m['rate'],100*sum(r['completed'] for r in rows)/den.sum())
        return {k:v for k,v in m.items() if k!='rows'}
    baseline={k:validate(v) for k,v in rules.items()}
    results={};counts={best:np.array([[r['completed'] for r in ref]])}
    for s in p['training']:
        d=OUT/s;results[s]={};h=sha(d/'models.pt');assert h==read(d/'fit.json')['sha256']
        for mode in p['modes']:
            for phase in p['scorers']:
                k=mode+'_'+phase;m=read(root/s/(k+'.json'));assert m['model_sha256']==h
                if mode!='all':assert m['mean_candidates']<=p['budget']+1
                passed=m['rate']>=rules[best]['rate']+.5 and m['reward']>=rules[best]['reward'] and m['crash']<=.05
                results[s][k]=dict(validate(m),passed=passed)
                counts.setdefault(k,[]).append([r['completed'] for r in m['rows']])
    fields=['rate','reward','energy','latency','steps','crash','mean_candidates']
    means={k:{f:float(np.mean([m[k][f] for m in results.values()])) for f in fields} for k in results['42']}
    pairs={}
    for a,b in [(k,best) for k in means]+(comparisons if comparisons is not None else [(m+'_six',m+'_now') for m in p['modes']]+[('diffusion_'+s,'mlp_'+s) for s in p['scorers']]+([('diffusion_six','all_six')] if 'all' in p['modes'] else [(m+'1_'+s,m+'_'+s) for m in ['mlp','diffusion'] for s in p['scorers']]+[('diffusion1_six','mlp1_six')])):
        delta=np.asarray(counts[a])-np.asarray(counts[b]);z=delta.mean(0)
        pairs[a+' vs '+b]=dict(tasks=delta.sum(1).tolist(),pp=float(100*z.sum()/den.sum()),ci=np.quantile(100*z[idx].sum(1)/den[idx].sum(1),[.025,.975]).tolist())
    atomic_json(root/'summary.json',dict(best=best,baseline=baseline,results=results,means=means,pairs=pairs,checks=True))
    print(sorted([(k,round(v['rate'],3)) for k,v in rules.items()],key=lambda x:-x[1]));print(baseline[best]);
    for k,v in means.items():print(k,[round(m[k]['rate'],3) for m in results.values()],[round(x,4) for x in v.values()]);
    for k,v in pairs.items():print(k,v['tasks'],round(v['pp'],3),np.round(v['ci'],3))

if __name__=='__main__':report()
