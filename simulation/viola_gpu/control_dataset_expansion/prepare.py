"""Collect/reuse both registered batches, consolidate, export and verify. No training."""
from pathlib import Path
import argparse
import hashlib
import json
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def main(describe=False):
    combined = ROOT/'results/control_dataset_expansion_combined_20261207_v1'
    dataset = ROOT/'results/control_dataset_expanded_20261207_v2'
    checks = ROOT/'results/control_dataset_expansion_20261207_combined_checks.json'
    commands = [
        [sys.executable, '-u', str(HERE/'schedule.py')],
        [sys.executable, '-u', str(HERE/'schedule.py'), '--plan', str(HERE/'supplement_plan.json'),
         '--output', str(ROOT/'results/control_dataset_expansion_counterbalance_20261207_v1')],
        [sys.executable, '-u', str(HERE/'combine.py')],
    ]
    if describe:
        print(json.dumps({'commands': commands, 'dataset': str(dataset), 'model_training': False,
                          'completed_successes_and_failures_reused': True}))
        return
    for cmd in commands:
        subprocess.run(cmd, check=True)
    if dataset.exists():
        meta = json.loads((dataset/'metadata.json').read_text())
        assert meta['new_scenario_plan_sha256'] == hashlib.sha256((HERE/'combined_preregistration.json').read_bytes()).hexdigest()
    else:
        subprocess.run([sys.executable, '-u', str(HERE/'export_dataset.py'), '--plan', str(HERE/'combined_preregistration.json'),
            '--trials', str(combined), '--output', str(dataset)], check=True)
    subprocess.run([sys.executable, '-u', str(HERE/'verify.py'), '--plan', str(HERE/'combined_preregistration.json'),
        '--trials', str(combined), '--dataset', str(dataset), '--output', str(checks)], check=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--describe', action='store_true')
    main(p.parse_args().describe)
