"""Wait for this fixed batch, then export/validate once. No model training."""
from pathlib import Path
import argparse
import json
import os
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT.parent/'tools'))
from gpu_idle_guard import progress, atomic_json


def main(args):
    absent = 0
    while True:
        path = args.trials/'summary.json'
        summary = json.loads(path.read_text()) if path.exists() else {}
        if summary.get('completed') and len(summary.get('runs', [])) == 18:
            break
        if not args.wait_parent:
            raise RuntimeError('the registered batch is not complete')
        if not Path('/proc', str(args.wait_parent)).exists():
            absent += 1
            if absent >= 3:
                raise RuntimeError('collector exited before the fixed batch completed')
        else:
            absent = 0
        p = args.trials/'progress.json'
        state = json.loads(p.read_text()) if p.exists() else {}
        progress('waiting for registered demonstrations '+str(state.get('completed_cases', 0))+'/18')
        time.sleep(10)
    env = dict(os.environ, SMOLVLA_CUDA_ORDER='1', CUDA_VISIBLE_DEVICES='1')
    if not args.dataset.exists():
        subprocess.run([sys.executable, '-u', str(HERE/'export_dataset.py'), '--trials', str(args.trials),
                        '--output', str(args.dataset)], env=env, check=True)
    subprocess.run([sys.executable, '-u', str(HERE/'verify.py'), '--trials', str(args.trials),
                    '--dataset', str(args.dataset)], env=env, check=True)
    atomic_json(args.trials/'data_pipeline_complete.json', {'completed': True,
        'dataset': str(args.dataset), 'model_training_started': False,
        'completed_at': time.time(), 'pipeline_pid': os.getpid()})
    print(json.dumps({'data_pipeline_complete': True, 'model_training_started': False}), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--trials', type=Path, default=ROOT/'results/control_dataset_expansion_20261207_v1')
    p.add_argument('--dataset', type=Path, default=ROOT/'results/control_dataset_expanded_20261207_v1')
    p.add_argument('--wait-parent', type=int)
    main(p.parse_args())
