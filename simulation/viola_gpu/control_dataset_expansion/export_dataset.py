"""Merge causal command samples; retain action experts only from full successes."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = os.environ.get('SMOLVLA_CUDA_ORDER', '1')
from pathlib import Path
import argparse
from collections import Counter
import hashlib
import json
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT/'control_dataset'))
from export import main as export_original, jsonl
from validate import main as validate_original


def write(path, value):
    path.write_text(json.dumps(value, indent=2)+'\n')


def main(args):
    plan = json.loads(args.plan.read_text())
    summary = json.loads((args.trials/'summary.json').read_text())
    assert summary['completed'] and len(summary['runs']) == len(plan['cases'])
    old = json.loads((ROOT/'control_dataset/preregistration.json').read_text())
    replay = list(old['replay_only'])
    replay += [{'source': 'results/control_dataset_20261207_live_v1/seed_'+str(c['seed']), 'split': c['split']}
               for c in old['new_live_cases']]
    combined = {'replay_only': replay, 'new_live_cases': plan['cases'],
        'negative_audit_only': old['negative_audit_only'],
        'boundaries': ['known-state teacher, not VLA inference', 'fixed tray/camera/blue cube task',
            str(len(plan['cases']))+' explicitly assigned new scenarios, not a broad generalization benchmark',
            'only successful whole tasks supply positive action supervision',
            'failed tasks supply audit data and valid terminal halt samples where available',
            'no automatic recovery expert or new target-task instruction',
            'sequential task structure still permits shortcuts; no model trained']}
    combined_file = args.trials/'export_plan.json'
    write(combined_file, combined)
    export_original(argparse.Namespace(plan=combined_file, output=args.output, live_root=args.trials))
    sources = json.loads((args.output/'sources.json').read_text())
    successful = {r['episode_key']: r['success'] for r in sources}
    negatives = [json.loads(s) for s in (args.output/'audit/negative_commands.jsonl').read_text().splitlines()]
    demoted = []
    kept = []
    for split in ('train', 'validation', 'test'):
        path = args.output/'splits'/(split+'.jsonl')
        rows = [json.loads(s) for s in path.read_text().splitlines()]
        good = []
        for row in rows:
            if row['labels']['token'] != '<STOP>' and not successful[row['episode_key']]:
                row['curation_reason'] = 'full task failed; isolated stage success is insufficient for positive expert action'
                demoted.append(row)
            else:
                good.append(row)
        jsonl(path, good)
        kept.extend(good)
    jsonl(args.output/'audit/negative_commands.jsonl', negatives+demoted)
    demoted_ids = {r['sample_id'] for r in demoted}
    audit = [json.loads(s) for s in (args.output/'audit/command_outcomes.jsonl').read_text().splitlines()]
    for row in audit:
        if row.get('sample_id') in demoted_ids:
            row.update(positive_supervision=False, curation_reason='whole episode failed')
    # Planning can fail before there is any command/sample. Keep such episode
    # audit records, but do not give them a fictional command sample_id.
    jsonl(args.output/'audit/planning_failures.jsonl', [r for r in audit if not r.get('sample_id')])
    jsonl(args.output/'audit/command_outcomes.jsonl', [r for r in audit if r.get('sample_id')])
    new_sources = {str(Path(r['source']).resolve().relative_to(ROOT)) for r in summary['runs']}
    new_samples = [r for r in kept if r['provenance']['source'] in new_sources]
    metadata = json.loads((args.output/'metadata.json').read_text())
    metadata.update(status='expanded_demonstrations_complete', version='viola-control-dataset-expanded-v1',
        new_scenario_plan_sha256=hashlib.sha256(args.plan.read_bytes()).hexdigest(),
        positive_samples=len(kept), negative_or_audit_samples=len(negatives)+len(demoted),
        samples_by_split=dict(Counter(r['split'] for r in kept)),
        labels_by_token=dict(Counter(r['labels']['token'] for r in kept)),
        whole_task_failed_action_samples_demoted=len(demoted),
        curation='non-STOP action labels come only from successful complete tasks; failed action attempts remain audit-only',
        new_scenarios=len(plan['cases']), new_scenario_successes=summary['successes'],
        new_scenario_failures=len(plan['cases'])-summary['successes'],
        new_scenario_samples=len(new_samples),
        new_scenario_samples_by_split=dict(Counter(r['split'] for r in new_samples)),
        new_successful_tasks_by_split=dict(Counter(r['case']['split'] for r in summary['runs'] if r['episode']['success'])),
        cube_requested_xy_range_m=[[.2175, .2625], [.030, .0675]], cube_requested_yaw_range_deg=[-22., 22.],
        initial_arm_posture_varied=True, cameras_and_tray_unchanged=True,
        physical_gpus_used_for_collection=[0, 1], physical_gpu_for_rendering=1,
        historical_cases_replayed_without_physics=7,
        previous_pilot_preserved='results/control_dataset_20261207_pilot_v1')
    effective = {}
    for split in ('train', 'validation', 'test'):
        completed = [r['case'] for r in summary['runs'] if r['episode']['success'] and r['case']['split'] == split]
        effective[split] = {'successful_tasks': len(completed),
            'xy_range_m': [[min(c['cube_xyz'][axis] for c in completed), max(c['cube_xyz'][axis] for c in completed)] for axis in (0, 1)] if completed else None,
            'cube_yaw_range_deg': [min(c['cube_yaw_deg'] for c in completed), max(c['cube_yaw_deg'] for c in completed)] if completed else None}
    metadata['new_successful_scenario_coverage_by_split'] = effective
    write(args.output/'metadata.json', metadata)
    result = validate_original(args.output)
    assert result['passed']
    print(json.dumps({'expanded_dataset_complete': True, 'positive_samples': len(kept),
        'new_scenario_samples': len(new_samples), 'new_successful_tasks': summary['successes'],
        'by_split': metadata['samples_by_split']}), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan', type=Path, default=HERE/'preregistration.json')
    p.add_argument('--trials', type=Path, default=ROOT/'results/control_dataset_expansion_20261207_v1')
    p.add_argument('--output', type=Path, default=ROOT/'results/control_dataset_expanded_20261207_v1')
    main(p.parse_args())
