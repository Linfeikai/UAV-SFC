"""Independent from-scratch data and tree fits, gated on the seed42 cohort."""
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
from scripts.train_queued_whole import collect,seeds
from scripts.screen_queued_scenario import load_protocol
from scripts.experiment_monitor import atomic_json


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--seed',type=int,choices=[43,44],required=True)
    args=ap.parse_args();seed=args.seed
    reference=ROOT/'experiments/research_20261212/whole_tree_v2_seed42'
    gate=json.loads((reference/'confirmation.json').read_text())
    if not gate.get('passes_this_cohort') or len(gate['policies'])!=19:
        raise RuntimeError('Seed42 full 18-rule confirmation gate not passed')
    reference_selection=json.loads((reference/'selection.json').read_text())
    protocol=f'conf/scenarios/queued_whole_tree_v2_seed{seed}.json'
    p=json.loads((ROOT/protocol).read_text())
    if (p['leaves'],p['checkpoints'],p['validation_margins'])!=([reference_selection['leaves']],
        [reference_selection['iterations']],[reference_selection['margin']]):
        raise RuntimeError('Replicate hyperparameters must be frozen to seed42 selection')
    _,cfg=load_protocol(p['scenario_protocol']);cfg.update(p['env_overrides'])
    if json.loads(json.dumps(cfg))!=json.loads((reference/'environment.json').read_text()):
        raise RuntimeError('Replicate environment changed')
    data_out=(ROOT/p['training_data']).parent
    data_out.mkdir(parents=True,exist_ok=False)
    train_out=ROOT/f'experiments/research_20261212/whole_tree_v2_seed{seed}'
    if train_out.exists():raise FileExistsError(train_out)
    torch.set_num_threads(2);torch.manual_seed(seed);np.random.seed(seed)
    started=time.perf_counter()
    source_files=['scripts/replicate_queued_tree.py','scripts/train_queued_whole.py',protocol]
    status=dict(status='collecting_independent_training',training_seed=seed,pid=os.getpid(),
        started=datetime.now(timezone.utc).isoformat(),training_from_scratch=True,reused_weights=False,
        reused_training_data=False,reference_gate=reference_selection,
        source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        source_sha256={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in source_files})
    atomic_json(data_out/'source_manifest.json',status.copy())
    def save(**kw):
        status.update(kw,elapsed_seconds=time.perf_counter()-started);atomic_json(data_out/'controller_status.json',status)
    save()
    try:
        data=collect(cfg,p,data_out,'training',seeds(p['teacher_seeds']));del data
        save(status='collecting_independent_holdout')
        data=collect(cfg,p,data_out,'holdout',seeds(p['holdout_seeds']));del data
        # Different independently generated data, never a seed42 replay/model.
        source_provenance=json.loads((reference/'data_provenance.json').read_text())
        for field in ['training_data','holdout_data']:
            h=hashlib.sha256((ROOT/p[field]).read_bytes()).hexdigest()
            if h==source_provenance[field+'_sha256']:raise RuntimeError('Replicate reused seed42 data')
        save(status='fresh_fit_and_evaluation')
        subprocess.run([sys.executable,'scripts/train_queued_tree.py','--protocol',protocol,
                        '--output',str(train_out.relative_to(ROOT))],cwd=ROOT,check=True)
        result=json.loads((train_out/'confirmation.json').read_text())
        save(status='complete',passes_this_cohort=result['passes_this_cohort'],
             finished=datetime.now(timezone.utc).isoformat())
    except BaseException as e:
        save(status='failed',error=type(e).__name__+': '+str(e));raise


if __name__=='__main__':main()
