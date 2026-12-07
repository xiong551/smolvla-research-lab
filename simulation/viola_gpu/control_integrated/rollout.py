"""Use the selected simulation controller; never connect a physical robot."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=os.environ.get('SMOLVLA_CUDA_ORDER','1')
os.environ['HF_HUB_OFFLINE']='1'
import argparse
import fcntl
import json
from pathlib import Path
import sys
import numpy as np
import torch
from run import (ROOT,HERE,SCENE,SOURCE,MODEL,DATA,BASELINE,known_results,
                 specification,source_hashes,trial,build_control)
from executor import IntegratedSim
from execution import SmoothViolaSim
from controllers import PositionController


def selected_plan(seed,which='default'):
    if which=='candidate':
        choice=json.loads((HERE/'selection.json').read_text())
        config={'label':choice['selected_label'],'method':choice['method'],
                'input_weight':choice['input_weight'],'model_id':choice['model_id']}
    else:
        config=json.loads((HERE/'current_controller.json').read_text())
    mid,spec=specification(config['label'],config['method'],config['input_weight'])
    if mid!=config['model_id']:
        raise RuntimeError('Selected controller code/configuration changed; verify before running')
    if spec['visible_physical_gpu_order']!=os.environ['CUDA_VISIBLE_DEVICES']:
        raise RuntimeError('Selected comparison configuration is pinned to a different physical GPU')
    return {'label':config['label'],'method':config['method'],'input_weight':config['input_weight'],
            'model_id':mid,'seed':seed,'combination_key':mid+'|'+str(seed),'specification':spec}


def main(args):
    plan=selected_plan(args.seed,args.controller)
    previous=known_results()
    if plan['combination_key'] in previous:
        print(json.dumps({'reused':True,'combination_key':plan['combination_key'],
                          'previous_result':previous[plan['combination_key']]}),flush=True)
        return
    if args.describe:
        print(json.dumps(plan),flush=True)
        return
    if args.output is None:
        raise ValueError('--output required for a new trial')
    if args.output.exists():
        raise FileExistsError(args.output)
    if torch.cuda.mem_get_info(0)[0]<4*2**30:
        raise RuntimeError('Less than 4GiB free; other users protected')
    sys.path.insert(0,str(SOURCE.parent/'src/lerobot-official/src'))
    from exp1_policy import ExperimentOnePolicy
    torch.set_num_threads(4)
    if plan['label']=='legacy':
        control=PositionController(ROOT/'results/system_identification_v1/model.json','lqr')
        sim=SmoothViolaSim(SCENE,{'velocity':1.,'acceleration':8.,'jerk':120.})
    else:
        control=build_control(plan['method'],plan['input_weight'])
        sim=IntegratedSim(SCENE,control)
    policy=ExperimentOnePolicy(SOURCE/'models/pretrained_model',SOURCE/'calibration.official_nominal.json',
                              SOURCE.parent/'models/smolvlm_config',device='cuda',allow_official_nominal=True)
    trial(plan,sim,control,policy,args.output,'selected_simulation_controller')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--controller',choices=['default','candidate'],default='default')
    p.add_argument('--output',type=Path)
    p.add_argument('--describe',action='store_true')
    args=p.parse_args()
    with (ROOT/'results/gpu_evaluation.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main(args)
