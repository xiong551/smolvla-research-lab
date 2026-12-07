"""Validate all saved cases and the expanded dataset without rerunning physics."""
from pathlib import Path
import argparse
from collections import Counter
import hashlib
import json
import math
import sys

import numpy as np
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT/'staged_control'))
sys.path.insert(0, str(ROOT/'control_dataset'))
from check_delivery import check as check_trace
from check_variants import main as check_variants
from contract import validate_command
from variants import identify


def main(args):
    plan = json.loads(args.plan.read_text())
    summary = json.loads((args.trials/'summary.json').read_text())
    assert summary['completed'] and len(summary['runs']) == len(plan['cases'])
    plan_by_seed = {c['seed']: c for c in plan['cases']}
    results = []
    success_by_split = Counter()
    failure_reasons = Counter()
    successful_training_conditions = {}
    for row in sorted(summary['runs'], key=lambda x: x['seed']):
        case = plan_by_seed[row['seed']]
        trial = Path(row['source'])
        episode = json.loads((trial/'episode.json').read_text())
        identifier, spec = identify(case)
        assert episode['completed'] and episode['combination_key'] == identifier+'|'+str(case['seed'])
        assert episode['case'] == case and episode['specification'] == spec
        assert json.loads((trial/'episodes.jsonl').read_text().splitlines()[0]) == episode
        for name, expected in episode['command_sources'].items():
            assert hashlib.sha256((trial/'source_snapshot'/name).read_bytes()).hexdigest() == expected
        initial = episode.get('initial_observation')
        assert initial, 'no actual initial observation'
        xy_error = float(max(abs(np.asarray(initial['block']['xyz'][:2])-case['cube_xyz'][:2])))
        yaw = float(Rotation.from_quat(initial['block']['quat_xyzw']).as_euler('xyz')[2])
        yaw_error = abs(math.atan2(math.sin(yaw-math.radians(case['cube_yaw_deg'])), math.cos(yaw-math.radians(case['cube_yaw_deg']))))
        home_error = float(max(abs(np.asarray(initial['q_rad'])-case['home_q_rad'])))
        assert xy_error < .001 and yaw_error < .02 and home_error < .03, 'initial variation not applied'
        item = {'seed': case['seed'], 'combination_key': episode['combination_key'], 'split': case['split'],
                'success': episode['success'], 'physical_gpu': episode['physical_gpu'],
                'initial_xy_error_m': xy_error, 'initial_yaw_error_rad': yaw_error,
                'initial_joint_error_rad': home_error, 'snapshot_hashes_match': True}
        if episode['control_steps']:
            trace = check_trace(trial)
            item['trace_check'] = trace
            assert trace['passed'], (case['seed'], trace)
        else:
            item['planning_failure_before_control'] = True
        if (trial/'commands.jsonl').exists():
            commands = [json.loads(s) for s in (trial/'commands.jsonl').read_text().splitlines()]
            end = 0
            for command in commands:
                validate_command(command['command'])
                assert command['observation_step_before'] == end
                end = command['observation_step_after']
                assert end >= command['observation_step_before']
            assert end == episode['control_steps']
        if episode['success']:
            success_by_split[case['split']] += 1
            if case['split'] == 'train':
                condition = (tuple(case['cube_xyz']), tuple(case['home_q_rad']))
                successful_training_conditions.setdefault(condition, set()).add(case['cube_yaw_deg'])
        else:
            failure_reasons[episode.get('termination', 'unspecified')] += 1
        results.append(item)
    parallel = json.loads((args.trials/'parallel_gpu_check_v2.json').read_text())
    assert parallel['both_cards_verified']
    assert {r['physical_gpu'] for r in results} == {0, 1}
    data = json.loads((args.dataset/'validation.json').read_text())
    assert data['passed']
    source_success = {r['episode_key']: r['success'] for r in json.loads((args.dataset/'sources.json').read_text())}
    for split in ('train', 'validation', 'test'):
        for line in (args.dataset/'splits'/(split+'.jsonl')).read_text().splitlines():
            sample = json.loads(line)
            assert sample['labels']['token'] == '<STOP>' or source_success[sample['episode_key']], 'failed whole task used as an action expert'
    matched = [{'cube_xyz': list(xyz), 'home_q_rad': list(home), 'successful_yaws_deg': sorted(yaws)}
               for (xyz, home), yaws in successful_training_conditions.items() if len(yaws) > 1]
    if plan.get('counterbalance_reason'):
        assert matched, 'successful data still has no different yaws at the same object position/arm start'
    report = {'passed': True, 'scenario_checks': results, 'parallel_gpu_proof': parallel,
        'variant_math_and_ids': check_variants(args.plan), 'dataset_validation': data,
        'complete_new_cases': len(results), 'new_successes': sum(r['success'] for r in results),
        'new_successes_by_split': dict(success_by_split), 'failure_reasons': dict(failure_reasons),
        'positive_action_labels_require_full_task_success': True,
        'successful_training_same_start_different_object_yaws': matched,
        'no_physics_rerun_for_verification': True, 'model_training_started': False}
    args.output.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({'passed': True, 'cases': len(results), 'successes': report['new_successes'],
                      'by_split': report['new_successes_by_split']}))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan', type=Path, default=HERE/'preregistration.json')
    p.add_argument('--trials', type=Path, default=ROOT/'results/control_dataset_expansion_20261207_v1')
    p.add_argument('--dataset', type=Path, default=ROOT/'results/control_dataset_expanded_20261207_v1')
    p.add_argument('--output', type=Path, default=ROOT/'results/control_dataset_expansion_20261207_checks.json')
    main(p.parse_args())
