"""Reuse saved traces and interface checks; never start a new physics episode."""
from pathlib import Path
import argparse
import json
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT/'staged_control'))
from check_contract import main as contract_check
from check_backend import main as backend_check
from check_delivery import check as trace_check
from collect import find_completed, verify_frozen


def main(args):
    verify_frozen()
    interface = contract_check()
    goal = backend_check()
    traces = []
    lookups = []
    for seed in (2026120741, 2026120742):
        trial = args.trials/('seed_'+str(seed))
        trace = trace_check(trial)
        traces.append(trace)
        commands = [json.loads(s) for s in (trial/'commands.jsonl').read_text().splitlines()]
        episode = json.loads((trial/'episode.json').read_text())
        assert [r['command']['token'] for r in commands] == ['<GRASP>', '<TRANSFER>', '<PLACE>']
        last = 0
        for row in commands:
            assert row['observation_step_before'] == last
            last = row['observation_step_after']
        assert last == episode['control_steps']
        assert commands[-1]['result']['status'] == ('completed' if episode['success'] else 'failed')
        mid, spec, old = find_completed(seed, .003)
        assert old and old['no_new_episode'] and old['combination_key'] == episode['combination_key']
        lookups.append({'seed': seed, 'reused_key': old['combination_key'], 'no_new_episode': True})
    api = json.loads((args.trials/'seed_2026120742/api_checks.json').read_text())
    data = json.loads((args.dataset/'validation.json').read_text())
    report = {'passed': all(t['passed'] for t in traces) and interface['passed'] and goal['passed'] and api['passed'] and data['passed'],
        'frozen_controller_unchanged': True, 'interface_checks': interface, 'goal_conversion': goal,
        'raw_traces': traces, 'live_api_checks': api, 'dataset_validation': data,
        'lookup_reuses_complete_results': lookups, 'new_physics_episodes_during_checks': 0,
        'new_physics_episodes_this_task': 2, 'new_complete_task_successes': 1,
        'new_complete_task_failures': 1, 'training_started': False, 'real_robot': False}
    args.output.write_text(json.dumps(report, indent=2)+'\n')
    assert report['passed'], report
    print(json.dumps({'passed': report['passed'], 'new_physics': 0, 'checked_traces': len(traces), 'data_samples': sum(data['counts'].values())}))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--trials', type=Path, default=ROOT/'results/control_dataset_20261207_live_v1')
    p.add_argument('--dataset', type=Path, default=ROOT/'results/control_dataset_20261207_pilot_v1')
    p.add_argument('--output', type=Path, default=ROOT/'results/control_dataset_20261207_platform_checks.json')
    main(p.parse_args())
