"""One entry: collect/reuse -> export causal examples -> validate. No training."""
from pathlib import Path
import argparse
import hashlib
import json
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def main(args):
    commands = [
        [sys.executable, '-u', str(HERE/'batch.py'), '--plan', str(args.plan), '--output', str(args.live_root)],
    ]
    for cmd in commands:
        subprocess.run(cmd, check=True)
    if args.dataset.exists():
        meta = json.loads((args.dataset/'metadata.json').read_text())
        expected = hashlib.sha256(args.plan.read_bytes()).hexdigest()
        if meta['source_plan_sha256'] != expected:
            raise RuntimeError('existing dataset has another plan; use a fresh dataset directory')
    else:
        subprocess.run([sys.executable, '-u', str(HERE/'export.py'), '--plan', str(args.plan),
            '--live-root', str(args.live_root), '--output', str(args.dataset)], check=True)
    subprocess.run([sys.executable, '-u', str(HERE/'validate.py'), '--dataset', str(args.dataset)], check=True)
    print(json.dumps({'platform_preparation': 'complete', 'dataset': str(args.dataset),
                      'model_training_started': False}), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan', type=Path, default=HERE/'preregistration.json')
    p.add_argument('--live-root', type=Path, default=ROOT/'results/control_dataset_20261207_live_v1')
    p.add_argument('--dataset', type=Path, default=ROOT/'results/control_dataset_20261207_pilot_v1')
    main(p.parse_args())
