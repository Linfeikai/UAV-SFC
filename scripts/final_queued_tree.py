"""One frozen final cohort, only after all independent tree fits pass confirmation."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
import os
import subprocess
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import torch
from threadpoolctl import threadpool_limits
from algos.queued_whole_tree import WholeTreePolicy
from scripts.train_queued_whole import evaluate
from scripts.screen_queued_scenario import load_protocol,arrival_reference,run_policy,comparison
from scripts.experiment_monitor import atomic_json


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output',default='experiments/research_20261212/whole_tree_v2_final100')
    args=ap.parse_args()
    reference=None;models=[]
    for seed in [42,43,44]:
        directory=ROOT/f'experiments/research_20261212/whole_tree_v2_seed{seed}'
        status=json.loads((directory/'status.json').read_text())
        c=json.loads((directory/'confirmation.json').read_text())
        cfg=json.loads((directory/'environment.json').read_text())
        selection=json.loads((directory/'selection.json').read_text())
        if status['status']!='complete' or not c.get('passes_this_cohort') or len(c['policies'])!=19:
            raise RuntimeError(f'Seed {seed} full confirmation not passed')
        actual_hash=hashlib.sha256((directory/'selected_model.joblib').read_bytes()).hexdigest()
        if actual_hash!=selection['model_sha256']:raise RuntimeError('Model changed after selection')
        if reference is not None and cfg!=reference:raise RuntimeError('Environment mismatch')
        reference=cfg
        models.append(dict(training_seed=seed,path=directory/'selected_model.joblib',sha256=actual_hash))
    p=json.loads((ROOT/'conf/scenarios/queued_whole_tree_v2.json').read_text())
    _,cfg=load_protocol(p['scenario_protocol']);cfg.update(p['env_overrides'])
    if json.loads(json.dumps(cfg))!=reference:raise RuntimeError('Final setting changed')
    out=ROOT/args.output;out.mkdir(parents=True,exist_ok=False)
    cohort=list(range(735000,735100))
    # This is the ONLY runner permitted to consume the reserved final seeds.
    atomic_json(out/'frozen_models.json',dict(timestamp=datetime.now(timezone.utc).isoformat(),
        models=[dict(training_seed=m['training_seed'],sha256=m['sha256']) for m in models],
        seeds=cohort,setting=cfg,no_further_selection=True))
    started=time.perf_counter();policies=[]
    status=dict(status='evaluating',pid=os.getpid(),started=datetime.now(timezone.utc).isoformat(),
        source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        source_sha256={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in
            ['scripts/final_queued_tree.py','scripts/train_queued_whole.py','scripts/screen_queued_scenario.py',
             'algos/queued_whole_tree.py','algos/queued_whole_deployment.py']})
    atomic_json(out/'status.json',status)
    try:
        refs={s:arrival_reference(cfg,s) for s in cohort}
        result=dict(seeds=cohort,policies=policies,phase='frozen_final_no_selection')
        for m in models:
            learned=evaluate(WholeTreePolicy.load(m['path']),cfg,cohort,refs)
            learned['name']='whole_tree_seed'+str(m['training_seed'])
            policies.append(learned);atomic_json(out/'results.json',result)
            print(learned['name'],learned['success_rate_pct'],flush=True)
        for name in p['baselines']:
            policies.append(run_policy(cfg,0.,name,cohort,refs));atomic_json(out/'results.json',result)
            print(name,policies[-1]['success_rate_pct'],flush=True)
        strongest=max(policies[3:],key=lambda x:(x['success_rate_pct'],x['mean_episode_reward']))
        checks=[]
        for m in policies[:3]:
            check=dict(training_seed=m['name'],comparison=comparison(m,strongest),
                checks=dict(completion=m['success_rate_pct']-strongest['success_rate_pct']>=.5,
                    crash=m['crash_episode_rate_pct']<=5.,reward=m['mean_episode_reward']>=strongest['mean_episode_reward']))
            check['passes']=all(check['checks'].values());checks.append(check)
        result.update(strongest_rule=strongest['name'],comparisons=checks,
                      all_independent_models_pass=all(c['passes'] for c in checks))
        atomic_json(out/'results.json',result)
        status.update(status='complete',elapsed_seconds=time.perf_counter()-started,
            finished=datetime.now(timezone.utc).isoformat(),all_independent_models_pass=result['all_independent_models_pass'])
        atomic_json(out/'status.json',status)
    except BaseException as e:
        status.update(status='failed',elapsed_seconds=time.perf_counter()-started,error=type(e).__name__+': '+str(e))
        atomic_json(out/'status.json',status);raise


if __name__=='__main__':
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):main()
