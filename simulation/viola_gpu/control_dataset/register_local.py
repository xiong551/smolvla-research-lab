"""Append new complete command-API trials to the existing shared registry."""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import hashlib
import json


def main(args):
    original = args.registry.read_bytes()
    registry = json.loads(original.decode('utf-8-sig'))
    added = []
    for path in sorted(args.trials.glob('seed_*/episode.json')):
        row = json.loads(path.read_text())
        if not row.get('completed'):
            continue
        stream = path.parent/'episodes.jsonl'
        line = stream.read_text().splitlines()[0]
        assert json.loads(line) == row
        digest = hashlib.sha256(line.encode()).hexdigest()
        key = row['combination_key']
        if key in registry['combinations']:
            old = registry['combinations'][key]
            if any(r.get('source_row_sha256') == digest for r in old['observations']):
                continue
            raise RuntimeError('already completed key has another observation; do not overwrite: '+key)
        relative = stream.resolve().relative_to(args.project.resolve()).as_posix()
        remote = 'simulation/viola_gpu/'+stream.relative_to(args.gpu_root).as_posix()
        reference = {'model_id': row['model_id'], 'seed': row['seed'], 'success': row['success'],
            'task_id': 0, 'initial_state_id': 0, 'episode_seconds': row.get('episode_wall_seconds', row['pipeline_wall_seconds']),
            'source_run': path.parent.name, 'source_line': 0, 'source_file': remote, 'local_file': relative,
            'source_row_sha256': digest, 'source_row_encoding': 'UTF-8 JSONL line without line ending',
            'environment_id': row['specification']['environment_id'], 'evaluation_scope': row['scope'],
            'uses_VLA': False, 'ground_truth_task_state': True, 'control_execution_started': row['control_steps'] > 0,
            'new_model_due_only_to_runner': False}
        registry['combinations'][key] = {'model_id': row['model_id'], 'seed': row['seed'],
            'configuration': row['specification'], 'observations': [reference], 'canonical_reference': reference,
            'observations_recorded': 1, 'condition_conflict': False}
        added.append(key)
    registry['unique_completed_combinations'] = len(registry['combinations'])
    registry['physical_trials_recorded'] = sum(len(v['observations']) for v in registry['combinations'].values())
    registry['updated_utc'] = datetime.now(timezone.utc).isoformat()
    if args.registry.read_bytes() != original:
        raise RuntimeError('registry changed concurrently; reload')
    temp = args.registry.with_suffix('.json.tmp')
    temp.write_text(json.dumps(registry, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    temp.replace(args.registry)
    result = {'added': added, 'unique_keys': registry['unique_completed_combinations'],
              'historical_observations': registry['physical_trials_recorded']}
    print(json.dumps(result))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--registry', type=Path, required=True)
    p.add_argument('--trials', type=Path, required=True)
    p.add_argument('--project', type=Path, required=True)
    p.add_argument('--gpu-root', type=Path, required=True)
    main(p.parse_args())
