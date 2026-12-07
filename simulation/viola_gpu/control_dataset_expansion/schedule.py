"""One independent simulation worker per physical 4090; no model training."""
from pathlib import Path
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
import subprocess
import sys
import threading
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT.parent/'tools'))
from gpu_idle_guard import atomic_json, progress
from variants import identify


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(args):
    plan = json.loads(args.plan.read_text())
    cases = plan['cases'][:args.limit] if args.limit else plan['cases']
    args.output.mkdir(parents=True, exist_ok=True)
    frozen_paths = [HERE/'collect.py', HERE/'variants.py', ROOT/'control_dataset/backend.py', ROOT/'control_dataset/contract.py']
    frozen = {str(p): sha(p) for p in frozen_paths}
    atomic_json(args.output/'preregistered.json', {'plan': plan, 'frozen_collection_sources': frozen,
        'gpus': args.gpus, 'controller_gains_unchanged': True, 'model_training': False})
    status = {'completed': False, 'requested_cases': len(cases), 'gpus': args.gpus,
              'started_at': time.time(), 'runs': [], 'running': {}}
    mutex = threading.Lock()
    stop = threading.Event()
    def save():
        atomic_json(args.output/'progress.json', status)
    def work(gpu, assigned):
        for case in assigned:
            if stop.is_set():
                return
            for name, expected in frozen.items():
                if sha(Path(name)) != expected:
                    stop.set()
                    raise RuntimeError('collection implementation changed during batch: '+name)
            seed = case['seed']
            mid, spec = identify(case)
            key = mid+'|'+str(seed)
            out = args.output/('seed_'+str(seed))
            if (out/'episode.json').exists():
                ep = json.loads((out/'episode.json').read_text())
                if not ep.get('completed') or ep.get('combination_key') != key:
                    stop.set()
                    raise RuntimeError('existing trial not complete/matching; preserve it: '+str(out))
                row = {'seed': seed, 'case': case, 'source': str(out), 'reused': True, 'episode': ep}
            else:
                cmd = [sys.executable, '-u', str(HERE/'collect.py'), '--seed', str(seed), '--plan', str(args.plan), '--output', str(out)]
                env = dict(os.environ, SMOLVLA_CUDA_ORDER=str(gpu), CUDA_VISIBLE_DEVICES=str(gpu))
                begin = time.perf_counter()
                with (args.output/('seed_'+str(seed)+'.log')).open('w') as log:
                    child = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
                    launch = {'pid': child.pid, 'gpu': gpu, 'case': case, 'command': cmd, 'started_at': time.time()}
                    atomic_json(args.output/('seed_'+str(seed)+'_launch.json'), launch)
                    with mutex:
                        status['running'][str(gpu)] = launch
                        save()
                    progress('GPU'+str(gpu)+' demonstration '+str(seed))
                    code = child.wait()
                row = {'seed': seed, 'case': case, 'source': str(out), 'pid': child.pid, 'physical_gpu': gpu,
                       'returncode': code, 'pipeline_wall_seconds': time.perf_counter()-begin}
                if (out/'episode.json').exists():
                    row['episode'] = json.loads((out/'episode.json').read_text())
                else:
                    text = (args.output/('seed_'+str(seed)+'.log')).read_text()
                    for line in reversed(text.splitlines()):
                        try: previous = json.loads(line)
                        except ValueError: continue
                        if previous.get('reused') and previous.get('source'):
                            row.update(reused=True, source=previous['source'],
                                episode=json.loads((Path(previous['source'])/'episode.json').read_text()))
                            break
                    else:
                        row['log_tail'] = text[-4000:]
                row['finished_at'] = time.time()
                if code or not row.get('episode', {}).get('completed'):
                    row['infrastructure_failure'] = True
                    stop.set()
            with mutex:
                status['running'].pop(str(gpu), None)
                status['runs'].append(row)
                status['completed_cases'] = len(status['runs'])
                status['successes'] = sum(bool(r.get('episode', {}).get('success')) for r in status['runs'])
                save()
            print(json.dumps({k: row.get(k) for k in ('seed', 'physical_gpu', 'reused', 'returncode', 'pipeline_wall_seconds')} |
                {'completed': row.get('episode', {}).get('completed'), 'success': row.get('episode', {}).get('success'),
                 'termination': row.get('episode', {}).get('termination')}), flush=True)
            if row.get('infrastructure_failure'):
                raise RuntimeError('infrastructure failure retained: '+str(seed))
    with ThreadPoolExecutor(max_workers=len(args.gpus)) as pool:
        futures = [pool.submit(work, gpu, cases[i::len(args.gpus)]) for i, gpu in enumerate(args.gpus)]
        for future in futures:
            future.result()
    status['completed'] = True
    status['finished_at'] = time.time()
    save()
    atomic_json(args.output/'summary.json', status)
    atomic_json(args.output/'collection_sources.json', {
        str(r['seed']): str(Path(r['source']).resolve().relative_to(ROOT)) for r in status['runs']})
    print(json.dumps({'completed': True, 'cases': len(status['runs']), 'successes': status['successes'], 'gpus': args.gpus}), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan', type=Path, default=HERE/'preregistration.json')
    p.add_argument('--output', type=Path, default=ROOT/'results/control_dataset_expansion_20261207_v1')
    p.add_argument('--gpus', type=int, nargs='+', default=[0, 1])
    p.add_argument('--limit', type=int)
    main(p.parse_args())
