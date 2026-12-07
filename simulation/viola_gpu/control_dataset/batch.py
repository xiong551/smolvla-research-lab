"""Sequential registered demonstration collection; reuse existing complete keys."""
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
from gpu_idle_guard import atomic_json, progress


def main(args):
    plan = json.loads(args.plan.read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    results = []
    for case in plan['new_live_cases']:
        seed = case['seed']
        out = args.output/('seed_'+str(seed))
        if (out/'episode.json').exists():
            old = json.loads((out/'episode.json').read_text())
            if not old.get('completed'):
                raise RuntimeError('incomplete existing directory; preserve and investigate: '+str(out))
            results.append({'reused': True, 'source': str(out), 'episode': old})
            continue
        cmd = [sys.executable, '-u', str(HERE/'collect.py'), '--seed', str(seed), '--jitter', str(plan['jitter_xy_half_range_m']), '--output', str(out)]
        start = time.perf_counter()
        with (args.output/('seed_'+str(seed)+'.log')).open('w') as log:
            child = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
            atomic_json(args.output/('seed_'+str(seed)+'_launch.json'), {'pid': child.pid, 'command': cmd})
            progress('collect control demonstration '+str(seed))
            code = child.wait()
        row = {'source': str(out), 'pid': child.pid, 'returncode': code, 'pipeline_wall_seconds': time.perf_counter()-start}
        if (out/'episode.json').exists():
            row['episode'] = json.loads((out/'episode.json').read_text())
        else:
            log_text = (args.output/('seed_'+str(seed)+'.log')).read_text()
            for line in reversed(log_text.splitlines()):
                try: reuse = json.loads(line)
                except ValueError: continue
                if reuse.get('reused') and reuse.get('source'):
                    prior = Path(reuse['source'])
                    row.update(reused=True, source=str(prior), episode=json.loads((prior/'episode.json').read_text()))
                    break
            else:
                row['log_tail'] = log_text[-3000:]
        results.append(row)
        atomic_json(args.output/'summary.json', {'completed': False, 'runs': results})
        if code:
            raise RuntimeError('infrastructure failure, preserved logs: '+str(seed))
    atomic_json(args.output/'summary.json', {'completed': True, 'runs': results,
        'new_model_training': False, 'no_parameter_tuning': True})
    atomic_json(args.output/'collection_sources.json', {
        str(r['episode']['seed']): str(Path(r['source']).resolve().relative_to(ROOT))
        for r in results if r.get('episode', {}).get('completed')})
    print(json.dumps({'completed': True, 'cases': len(results),
                      'successes': sum(bool(r.get('episode', {}).get('success')) for r in results)}), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan', type=Path, default=HERE/'preregistration.json')
    p.add_argument('--output', type=Path, default=ROOT/'results/control_dataset_20261207_live_v1')
    main(p.parse_args())
