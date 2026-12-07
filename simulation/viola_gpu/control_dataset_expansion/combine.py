"""Consolidate complete frozen batches; no scene changes or physics work."""
from pathlib import Path
import argparse
import json
import shutil

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def main(args):
    plan = json.loads((HERE/'combined_preregistration.json').read_text())
    runs = []
    for batch in args.batches:
        summary = json.loads((batch/'summary.json').read_text())
        assert summary['completed']
        runs.extend(summary['runs'])
    by_seed = {r['seed']: r for r in runs}
    assert len(by_seed) == len(runs) == len(plan['cases'])
    assert set(by_seed) == {c['seed'] for c in plan['cases']}
    for case in plan['cases']:
        assert by_seed[case['seed']]['case'] == case
    args.output.mkdir(parents=True, exist_ok=True)
    result = {'completed': True, 'requested_cases': len(runs), 'runs': sorted(runs, key=lambda r: r['seed']),
              'successes': sum(r['episode']['success'] for r in runs),
              'model_training': False, 'source_batches': [str(b) for b in args.batches]}
    (args.output/'summary.json').write_text(json.dumps(result, indent=2)+'\n')
    (args.output/'collection_sources.json').write_text(json.dumps({str(r['seed']): str(Path(r['source']).resolve().relative_to(ROOT)) for r in runs}, indent=2)+'\n')
    shutil.copyfile(args.batches[0]/'parallel_gpu_check_v2.json', args.output/'parallel_gpu_check_v2.json')
    print(json.dumps({'complete_new_scenarios': len(runs), 'successes': result['successes']}))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--batches', type=Path, nargs='+', default=[ROOT/'results/control_dataset_expansion_20261207_v1', ROOT/'results/control_dataset_expansion_counterbalance_20261207_v1'])
    p.add_argument('--output', type=Path, default=ROOT/'results/control_dataset_expansion_combined_20261207_v1')
    main(p.parse_args())
