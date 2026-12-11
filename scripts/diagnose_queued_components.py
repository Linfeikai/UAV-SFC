"""Validation-only ablations, separately labelled from the joint model."""
import argparse
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from algos.diffusion_sac_agent import DiffusionSACAgent
from algos.hotspot_controllers import HotspotFollower, controlled_placement_candidates
from algos.hotspot_shared_motion import geometry_from_config
from scripts.train_queued_short import evaluate
from scripts.screen_queued_scenario import load_protocol, arrival_reference, run_policy, comparison
from scripts.train_hotspot_short import save


class ComponentModel:
    def __init__(self, model, cfg, mode):
        self.base=model;self.policy=model.policy;self.geometry=geometry_from_config(cfg)
        self.mode=mode;self.follower=None

    def predict(self,obs,deterministic=True):
        if obs['state'][-3]>.99999 or self.follower is None:
            self.follower=HotspotFollower(self.geometry,speed_limit=6.)
        n=self.geometry.n_uavs
        if self.mode=='learned_placement_rule_motion':
            mobility=self.follower(obs)
            tensors,_=self.policy.obs_to_tensor(obs)
            with torch.no_grad():
                placement=self.base.actor.sample_placement(tensors,
                    mobility_action=torch.as_tensor(mobility[None],device=self.base.device),
                    deterministic=True,straight_through=False)[0][0].cpu().numpy()
            return np.concatenate([mobility,placement]),None
        learned,_=self.base.predict(obs,deterministic=deterministic)
        mobility=learned[:2*n]
        action=controlled_placement_candidates(obs,self.geometry,lambda _:mobility)[0]
        return action,None


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run',required=True);ap.add_argument('--output',required=True)
    args=ap.parse_args();directory=Path(args.run)
    p=json.loads((directory/'protocol.json').read_text())
    selection=json.loads((directory/'selection.json').read_text())
    _,cfg=load_protocol(p['scenario_protocol']);cfg.update(p['env_overrides'])
    seeds=list(range(p['validation_seeds'][0],p['validation_seeds'][1]+1))
    refs={s:arrival_reference(cfg,s) for s in seeds}
    torch.set_num_threads(2)
    model=DiffusionSACAgent.load(directory/selection['checkpoint'],device='cpu')
    result=dict(scope='validation_only_component_diagnosis_not_joint_algorithm_success',
                selected_checkpoint=selection,seed_range=p['validation_seeds'],policies=[])
    learned=evaluate(model,cfg,p['speed_m_s'],seeds,refs)
    result['policies'].append(learned)
    for mode in ['learned_placement_rule_motion','rule_placement_learned_motion']:
        proxy=ComponentModel(model,cfg,mode)
        row=evaluate(proxy,cfg,p['speed_m_s'],seeds,refs)
        row.update(name=mode,component_diagnostic=True,
            learned_mobility=mode=='rule_placement_learned_motion',
            learned_placement=mode=='learned_placement_rule_motion',
            diffusion_mobility_used=mode=='rule_placement_learned_motion')
        result['policies'].append(row);save(args.output,result)
    for name in p['baselines']:
        result['policies'].append(run_policy(cfg,p['speed_m_s'],name,seeds,refs))
        save(args.output,result)
    strongest=max([r for r in result['policies'] if not r['learned']],key=lambda r:r['success_rate_pct'])
    result['strongest_registered_rule']=strongest['name']
    result['comparisons']=[dict(policy=r['name'],**comparison(r,strongest)) for r in result['policies'][:3]]
    save(args.output,result)
    for row in result['policies'][:3]+[strongest]:
        print(row['name'],row['success_rate_pct'],row['mean_episode_reward'],flush=True)


if __name__=='__main__':main()
