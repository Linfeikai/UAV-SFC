"""Summarize frozen local hotspot screens, retaining the simulator distinction."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import zipfile
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.screen_hotspot_scenario import comparison


def load(path):
    data=json.loads(path.read_text(encoding='utf-8'))
    if data.get('status')!='complete':
        raise ValueError('Incomplete screen: '+str(path))
    return data


def paired_did(mobile,static,policy):
    a=mobile['policies'][policy]['episodes']
    b=mobile['policies']['stationary_r0']['episodes']
    c=static['policies'][policy]['episodes']
    d=static['policies']['stationary_r0']['episodes']
    arrivals=np.array([x['full_horizon_available'] for x in a])
    difference=np.array([x['completed']-y['completed']-z['completed']+w['completed']
                         for x,y,z,w in zip(a,b,c,d)])
    indices=np.random.default_rng(778111).integers(0,len(a),size=(4000,len(a)))
    bootstrap=100*difference[indices].sum(axis=1)/arrivals[indices].sum(axis=1)
    return dict(additional_mobility_gain_from_moving_users_pp=100*difference.sum()/arrivals.sum(),
                descriptive_paired_bootstrap95_pp=np.quantile(bootstrap,[.025,.975]).tolist())


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory',default=str(ROOT/'experiments/research_20261211'))
    args=parser.parse_args()
    folder=Path(args.directory)
    names=['hotspot_pilot.json','hotspot_holdout_static_k6.json','hotspot_holdout_static_k12.json','hotspot_holdout_mobile_k12.json','hotspot_holdout_slow_selector.json']
    files={name:load(folder/name) for name in names}
    k6=files[names[1]]['scenarios'][0]
    fixed=files[names[2]]['scenarios'][0]
    original_mobile=files[names[3]]['scenarios'][0]
    mobile=dict(original_mobile,policies=dict(original_mobile['policies']))
    slow=files[names[4]]['scenarios'][0]
    if mobile['policies']['track6_r0']['episodes'] != slow['policies']['track6_r0']['episodes']:
        raise AssertionError('Repeated slow baseline is not reproducible')
    mobile['policies']['selector_track6']=slow['policies']['selector_track6']
    practical=[p for p in mobile['policies'].values() if not p['online_simulator_diagnostic']]
    strongest=max(practical,key=lambda p:p['success_rate_pct'])
    static_best=max([p for p in practical if p['name'].startswith('stationary_')],key=lambda p:p['success_rate_pct'])
    oracle=mobile['policies']['selector_track12']
    totals=dict(evaluation_episodes=0,real_environment_steps=0,counterfactual_environment_steps=0,observed_crash_episodes=0)
    for file in files.values():
        for scenario in file['scenarios']:
            for policy in scenario['policies'].values():
                totals['evaluation_episodes']+=len(policy['episodes'])
                totals['real_environment_steps']+=policy['totals']['steps']
                totals['counterfactual_environment_steps']+=policy['counterfactual_env_steps']
                totals['observed_crash_episodes']+=sum(e['crashed'] for e in policy['episodes'])
    summary=dict(date='2026-12-11',stage='local_scenario_screening_complete_no_training',
        scientific_source_commit=files[names[0]]['source_commit'],learned_model_evaluated=False,
        strongest_practical_mobile_baseline=strongest['name'],strongest_static_baseline=static_best['name'],
        strongest_practical_mobile_completion_pct=strongest['success_rate_pct'],
        movement_vs_strongest_static= comparison(strongest,static_best),
        simulator_headroom_vs_strongest_practical=comparison(oracle,strongest),
        simulator_deployment_gain_at_same_fast_motion=comparison(oracle,mobile['policies']['track12_r0']),
        low_energy_simulator_headroom=comparison(slow['policies']['selector_track6'],mobile['policies']['track6_r0']),
        low_energy_simulator_completion_pct=slow['policies']['selector_track6']['success_rate_pct'],
        low_energy_simulator_energy_j_per_step=slow['policies']['selector_track6']['energy_j_per_executed_step'],
        user_mobility_interaction={name:paired_did(mobile,fixed,name) for name in ['track6_r0','track12_r0']},
        accounting=totals,
        caveats=['Not evidence that DiffusionSAC can learn this policy.',
                 'Simulation labels are diagnostic, not feasible online baselines or global upper bounds.',
                 '20 held-out episodes per policy do not establish general safety <=5%.',
                 'K6/K12 and static/mobile absolute scores are different environments, not algorithm improvements.'])
    summary['worth_short_training']=bool(summary['movement_vs_strongest_static']['completion_gain_pp']>.5
        and summary['simulator_headroom_vs_strongest_practical']['completion_gain_pp']>.5
        and strongest['crash_episode_rate_pct']<=5)
    out=folder/'hotspot_final_summary.json'
    out.write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
    figure(folder,mobile,fixed)
    print(json.dumps(summary,indent=2),flush=True)


def figure(folder,mobile,fixed):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    selected=['stationary_r0','stationary_r4','track6_r0','track12_r0','track6_r4','track12_r4','selector_track12','selector_track6']
    labels=['Static R0','Static R4','Follow6 R0','Follow12 R0','Follow6 R4','Follow12 R4','Fast simulator\n(diagnostic)','Slow simulator\n(diagnostic)']
    colors=['#758692','#758692','#277c72','#277c72','#277c72','#277c72','#bd8432','#bd8432']
    fig,axes=plt.subplots(1,2,figsize=(14,5.4),layout='constrained')
    values=[mobile['policies'][p]['success_rate_pct'] for p in selected]
    bars=axes[0].bar(np.arange(len(selected)),values,color=colors)
    bars[-1].set_hatch('//')
    bars[-2].set_hatch('//')
    axes[0].set_xticks(np.arange(len(selected)),labels,rotation=30,ha='right')
    axes[0].set_ylabel('Completed SFCs / full-horizon arrivals (%)')
    axes[0].set_ylim(0,80)
    axes[0].set_title('Moving hotspots: 20 matched held-out episodes')
    axes[0].bar_label(bars,fmt='%.2f',padding=3,fontsize=9)
    for name,label,color in zip(selected,labels,colors):
        p=mobile['policies'][name]
        axes[1].scatter(p['energy_j_per_executed_step'],p['success_rate_pct'],color=color,s=65,marker='D' if p['online_simulator_diagnostic'] else 'o')
        axes[1].annotate(label.replace('\n',' '),(p['energy_j_per_executed_step'],p['success_rate_pct']),xytext=(4,5),textcoords='offset points',fontsize=8)
    axes[1].set_xlabel('Fleet energy (J / executed step)')
    axes[1].set_ylabel('Completed SFCs (%)')
    axes[1].set_title('Completion and energy tradeoff; no learned model')
    for ax in axes:
        ax.grid(axis='y',alpha=.2)
        ax.spines[['top','right']].set_visible(False)
    fig.savefig(folder/'hotspot_holdout_comparison.png',dpi=180)
    plt.close(fig)


if __name__=='__main__':
    main()
