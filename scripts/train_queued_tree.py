"""Train a whole-deployment tree value ranker from frozen training-only labels."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
from algos.queued_whole_tree import WholeTreePolicy,physical_features
from algos.hotspot_shared_motion import geometry_from_config
from scripts.train_queued_whole import evaluate,seeds
from scripts.screen_queued_scenario import load_protocol,arrival_reference,run_policy,comparison
from scripts.experiment_monitor import atomic_json


def regret(pred,y,offsets):
    return float(np.mean([y[a:b].max()-y[a+np.argmax(pred[a:b])]
                          for a,b in zip(offsets[:-1],offsets[1:])]))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--protocol',default='conf/scenarios/queued_whole_tree_v2.json')
    ap.add_argument('--output',required=True)
    args=ap.parse_args()
    p=json.loads((ROOT/args.protocol).read_text(encoding='utf8'))
    if p['status']!='approved_for_local_test': ap.error('Closed experiment protocol')
    _,cfg=load_protocol(p['scenario_protocol']);cfg.update(p['env_overrides'])
    g=geometry_from_config(cfg)
    out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
    atomic_json(out/'protocol.json',p);atomic_json(out/'environment.json',cfg)
    files=['algos/queued_whole_tree.py','scripts/train_queued_tree.py','algos/queued_whole_deployment.py',
           'scripts/train_queued_whole.py','algos/hotspot_controllers.py','algos/placement_candidates.py',
           'core/queued_sfc_env.py','core/mobile_hotspot_env.py','core/sfc_env.py','core/execution.py',
           p['scenario_protocol'],args.protocol]
    status=dict(status='training',run_id=out.name,pid=os.getpid(),
                source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
                source_sha256={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in files},
                training_from_scratch=True,reused_weights=False,training_seed=p['training_seed'],
                started=datetime.now(timezone.utc).isoformat())
    atomic_json(out/'source_manifest.json',status.copy())
    started=time.perf_counter()
    def save_status(**kw):
        status.update(kw,elapsed_seconds=time.perf_counter()-started);atomic_json(out/'status.json',status)
    save_status()
    try:
        td=np.load(ROOT/p['training_data']);hd=np.load(ROOT/p['holdout_data'])
        x=physical_features(td['x'],g);hx=physical_features(hd['x'],g)
        y=td['y'].copy();hy=hd['y'];offsets=td['offsets'];ho=hd['offsets']
        for a,b in zip(offsets[:-1],offsets[1:]):y[a:b]-=y[a:b].mean()
        provenance=dict(training_data_sha256=hashlib.sha256((ROOT/p['training_data']).read_bytes()).hexdigest(),
                        holdout_data_sha256=hashlib.sha256((ROOT/p['holdout_data']).read_bytes()).hexdigest(),
                        new_counterfactual_env_steps=0,source_training_states=len(offsets)-1,
                        source_holdout_states=len(ho)-1,source_training_candidate_rows=len(x),
                        source_holdout_candidate_rows=len(hx),reused_labels_not_weights=True)
        atomic_json(out/'data_provenance.json',provenance)
        baseline_regret=float(np.mean([hy[a:b].max()-hy[a] for a,b in zip(ho[:-1],ho[1:])]))
        history=[];best=None
        for leaves in p['leaves']:
            model=HistGradientBoostingRegressor(max_iter=p['checkpoints'][0],max_leaf_nodes=leaves,
                learning_rate=p['learning_rate'],min_samples_leaf=p['min_samples_leaf'],
                l2_regularization=1.,early_stopping=False,warm_start=True,random_state=p['training_seed'])
            for steps in p['checkpoints']:
                model.set_params(max_iter=steps);model.fit(x,y)
                error=regret(model.predict(hx),hy,ho)
                record=dict(leaves=leaves,iterations=steps,holdout_reward_regret=error,
                            elapsed_seconds=time.perf_counter()-started)
                history.append(record)
                key=(error,leaves,steps)
                if best is None or key<best:
                    best=key
                    WholeTreePolicy(model,g).save(out/'best_holdout.joblib',training_seed=p['training_seed'],
                                                 leaves=leaves,iterations=steps,trained_from_scratch=True)
                atomic_json(out/'training_history.json',dict(history=history,r0_holdout_reward_regret=baseline_regret,
                                                           selected=dict(regret=best[0],leaves=best[1],iterations=best[2])))
                print('trained',record,flush=True)
        policy=WholeTreePolicy.load(out/'best_holdout.joblib')
        save_status(status='validating',selected_hyperparameters=dict(leaves=best[1],iterations=best[2]),
                    holdout_reward_regret=best[0],r0_holdout_reward_regret=baseline_regret)
        vs=seeds(p['validation_seeds']);refs={s:arrival_reference(cfg,s) for s in vs}
        trials=[]
        for margin in p['validation_margins']:
            policy.margin=margin
            metrics=evaluate(policy,cfg,vs,refs);metrics['name']='learned_whole_tree_track6'
            trials.append(dict(margin=margin,metrics=metrics))
            atomic_json(out/'validation.json',dict(seeds=vs,trials=trials))
            print('validation',margin,metrics['success_rate_pct'],metrics['mean_episode_reward'],flush=True)
        chosen=max(trials,key=lambda t:(t['metrics']['crash_episode_rate_pct']<=5.,
                                       t['metrics']['success_rate_pct'],t['metrics']['mean_episode_reward']))
        policy.margin=chosen['margin']
        policy.save(out/'selected_model.joblib',training_seed=p['training_seed'],trained_from_scratch=True,
                    source_commit=status['source_commit'],run_id=out.name,**provenance)
        policy=WholeTreePolicy.load(out/'selected_model.joblib')
        selection=dict(leaves=best[1],iterations=best[2],margin=policy.margin,frozen_before_confirmation=True,
            model_sha256=hashlib.sha256((out/'selected_model.joblib').read_bytes()).hexdigest(),
            timestamp=datetime.now(timezone.utc).isoformat())
        atomic_json(out/'selection.json',selection);save_status(status='confirming',selection=selection)
        cs=seeds(p['confirmation_seeds']);refs={s:arrival_reference(cfg,s) for s in cs}
        learned=evaluate(policy,cfg,cs,refs);learned['name']='learned_whole_tree_track6'
        policies=[learned];result=dict(seeds=cs,selection=selection,policies=policies)
        atomic_json(out/'confirmation.json',result)
        for name in p['baselines']:
            policies.append(run_policy(cfg,0.,name,cs,refs));atomic_json(out/'confirmation.json',result)
            print('confirmation',name,policies[-1]['success_rate_pct'],flush=True)
        strongest=max(policies[1:],key=lambda m:(m['success_rate_pct'],m['mean_episode_reward']))
        checks=dict(confirmation_size=len(cs)>=50,completion=learned['success_rate_pct']-strongest['success_rate_pct']>=.5,
                    crash=learned['crash_episode_rate_pct']<=5.,reward=learned['mean_episode_reward']>=strongest['mean_episode_reward'])
        result.update(strongest_rule=strongest['name'],checks=checks,comparison=comparison(learned,strongest),
                      passes_this_cohort=all(checks.values()),final_fresh_seeds_and_scratch_43_44_still_required=True)
        atomic_json(out/'confirmation.json',result)
        save_status(status='complete',passes_this_cohort=result['passes_this_cohort'],finished=datetime.now(timezone.utc).isoformat())
        print('complete',json.dumps(dict(checks=checks,comparison=result['comparison'])),flush=True)
    except BaseException as e:
        save_status(status='failed',error=type(e).__name__+': '+str(e));raise


if __name__=='__main__':
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):main()
