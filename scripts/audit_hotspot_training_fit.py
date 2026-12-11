"""Training-set fidelity diagnostic, never a generalization measurement."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from algos.diffusion_sac_agent import DiffusionSACAgent


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory',required=True)
    args=parser.parse_args()
    directory=Path(args.directory)
    selection=json.loads((directory/'selection.json').read_text())
    path=directory/selection['checkpoint']
    assert hashlib.sha256(path.read_bytes()).hexdigest()==selection['sha256']
    dataset=np.load(directory/'teacher_dataset.npz')
    observations={k:dataset[k] for k in dataset.files if k!='actions'}
    targets=dataset['actions']
    torch.set_num_threads(2)
    model=DiffusionSACAgent.load(path,device='cpu')
    predictions,_=model.predict(observations,deterministic=True)
    n=model.actor.n_uavs
    actual=predictions[:,n*2:].reshape(len(targets),-1,n).argmax(-1)
    expected=targets[:,n*2:].reshape(len(targets),-1,n).argmax(-1)
    active=observations['placement_context'].reshape(len(targets),-1,n+1)[...,-1]>.5
    matches=(actual==expected)
    exact=np.all(matches | ~active,axis=1)
    loss_sum=0.
    with torch.no_grad():
        for start in range(0,len(targets),32):
            obs={k:torch.tensor(v[start:start+32],dtype=torch.float32) for k,v in observations.items()}
            loss=model.actor.placement_bc_loss(obs,torch.tensor(targets[start:start+32]))
            loss_sum+=float(loss)*len(targets[start:start+32])
    result=dict(diagnostic_only=True,split='training states only',checkpoint=path.name,
        checkpoint_sha256=selection['sha256'],states=len(targets),active_vnf_decisions=int(active.sum()),
        active_vnf_top1_accuracy_pct=100*float(matches[active].mean()),
        exact_whole_deployment_match_pct=100*float(exact.mean()),
        teacher_forced_cross_entropy=loss_sum/len(targets),
        interpretation='Token accuracy and whole-deployment agreement differ; neither proves reward generalization.')
    (directory/'training_fit_audit.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,indent=2))

if __name__=='__main__':
    main()
