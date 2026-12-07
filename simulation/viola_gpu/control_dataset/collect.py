"""Collect command-boundary demonstrations; original seed/control dedup applies."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = os.environ.get('SMOLVLA_CUDA_ORDER', '1')
from pathlib import Path
import argparse
from collections import Counter
import fcntl
import hashlib
import json
import sys
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT/'staged_control'))
sys.path.insert(0, str(ROOT.parent/'tools'))
from run import (identity, known, sha, SCENE, PlannedSim, AutomaticPlanner,
                 PathCollider, LocalLinearizer, ScheduledLQR, Task, TaskFailure, select_route, metrics)
from gpu_idle_guard import atomic_json, progress
from contract import command, Dispatcher, CommandError, schema
from backend import SkillBackend


def verify_frozen():
    config = json.loads((ROOT/'staged_control/current_controller.json').read_text())
    for relative, expected in config['verified_core_source_sha256'].items():
        if sha(ROOT/relative) != expected:
            raise RuntimeError('frozen controller changed: '+relative)
    return config


def find_completed(seed, jitter):
    config = verify_frozen()
    mid, spec = identity('lqr', 1., jitter)
    mids = [mid]
    if jitter == 0:
        mids += config.get('equivalent_completed_model_ids_for_zero_jitter', [])
    keys = [m+'|'+str(seed) for m in mids]
    old = known()
    for key in keys:
        if key in old:
            files = []
            for p in (ROOT/'results').glob('**/episode.json'):
                row = json.loads(p.read_text())
                if row.get('completed') and row.get('combination_key') == key:
                    files.append(p)
            return mid, spec, {'combination_key': key, 'source': str(sorted(files)[0].parent) if files else None,
                               'canonical_registry_reference': old[key], 'no_new_episode': True}
    return mid, spec, None


def run(args):
    started = time.perf_counter()
    mid, spec, old = find_completed(args.seed, args.jitter)
    if old:
        print(json.dumps({'reused': True, **old}), flush=True)
        return old
    if args.describe:
        print(json.dumps({'model_id': mid, 'would_run': False, 'new_key': mid+'|'+str(args.seed)}))
        return
    if args.output is None or args.output.exists():
        raise ValueError('new episode requires a fresh --output directory')
    args.output.mkdir(parents=True)
    key = mid+'|'+str(args.seed)
    preregistered = {'model_id': mid, 'combination_key': key, 'seed': args.seed, 'specification': spec,
                    'scope': 'known-state teacher through discrete command interface',
                    'control_parameters_unchanged': True, 'not_a_new_model_because_of_runner': True,
                    'command_sources': {p.name: sha(p) for p in HERE.glob('*.py')}}
    atomic_json(args.output/'preregistered.json', preregistered)
    atomic_json(args.output/'command_schema.json', schema())
    report = {**preregistered, 'completed': False, 'success': False, 'control_steps': 0,
              'uses_VLA': False, 'weights_modified': False, 'real_robot_connected': False,
              'object_ground_truth_used_for_control': True, 'object_attached': False,
              'physical_gpu': int(os.environ['CUDA_VISIBLE_DEVICES']), 'entry': 'control_dataset/collect.py'}
    task = None
    command_rows = []
    events = []
    checks = {}
    try:
        torch.set_num_threads(4)
        if torch.cuda.mem_get_info(0)[0] < 5*2**30:
            raise RuntimeError('insufficient free GPU memory; other users preserved')
        sim = PlannedSim(SCENE)
        xyz = np.array(sim.cfg['cube_start_xyz'])
        xyz[:2] += np.random.default_rng(args.seed).uniform(-args.jitter, args.jitter, 2)
        obs = sim.reset(seed=args.seed, xyz=xyz)
        sim.prepare()
        report['initial_observation'] = sim.without_image(obs)
        planner = AutomaticPlanner(sim.cfg)
        collider = PathCollider(sim, planner.kin)
        linearizer = LocalLinearizer(sim)
        planning_start = time.perf_counter()
        plan = planner.plan(obs['q_rad'], obs['block']['xyz'])
        atomic_json(args.output/'automatic_plan.json', plan)
        def notify(message):
            progress(message)
            print(message, flush=True)
        route, checks = select_route(sim, planner, plan, collider, notify)
        atomic_json(args.output/'route_selection.json', {'selected': route, 'candidates': checks})
        report.update(planning_and_route_check_wall_seconds=time.perf_counter()-planning_start,
                      selected_cell=route['cell'])
        task = Task(sim, planner, collider, linearizer, ScheduledLQR('lqr', 1.), args.output, report)
        backend = SkillBackend(task, route)
        def on_event(row):
            events.append(row)
            atomic_json(args.output/'command_status.json', {'latest': row, 'history': events})
        api = Dispatcher(backend, on_event)
        checks = {'out_of_order_rejected_without_physics': False, 'duplicate_returns_without_physics': False}
        try:
            api.submit(command('invalid-order', '<PLACE>', backend.goal(route['grasp_q'], 'tray_cell_0')))
        except CommandError:
            checks['out_of_order_rejected_without_physics'] = task.counter == 0
        task_started = time.perf_counter()
        for ordinal, token in enumerate(('<GRASP>', '<TRANSFER>', '<PLACE>')):
            goal = backend.teacher_goal(token)
            value = command(str(args.seed)+'-'+str(ordinal), token, goal)
            before = sim.without_image(task.obs)
            first = task.counter
            result = api.submit(value)
            row = {'command': value, 'observation_before': before, 'observation_step_before': first,
                   'result': result, 'observation_after': sim.without_image(task.obs),
                   'observation_step_after': task.counter, 'label_source': 'teacher goal computed BEFORE execution'}
            command_rows.append(row)
            (args.output/'commands.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in command_rows))
            counter = task.counter
            again = api.submit(value)
            checks['duplicate_returns_without_physics'] = bool(again.get('reused') and task.counter == counter)
            if result['status'] != 'completed':
                raise TaskFailure(result.get('error', {}).get('message', 'command failed'))
        report['episode_wall_seconds'] = time.perf_counter()-task_started
        atomic_json(args.output/'api_checks.json', {'passed': all(checks.values()), **checks})
        if not all(checks.values()):
            raise RuntimeError('command interface checks failed')
        api.submit(command(str(args.seed)+'-stop', '<STOP>'))
        report['completed'] = True
    except (TaskFailure, ValueError) as exc:
        report.update(completed=True, success=False, termination=str(exc))
    except RuntimeError as exc:
        if any(s in str(exc) for s in ('No reachable grasp', 'No continuous orientation candidate', 'No collision-free automatic route')):
            report.update(completed=True, success=False, termination=str(exc), failed_before_control_started=True)
        else:
            report['infrastructure_error'] = {'type': type(exc).__name__, 'message': str(exc)}
            raise
    finally:
        if checks:
            atomic_json(args.output/'api_checks.json', {'passed': all(checks.values()), **checks,
                'task_success_separate': report.get('success', False)})
        if task is not None:
            task.close()
            report.update(control_steps=task.counter, simulated_episode_seconds=task.counter*.067,
                final_observation=task.sim.without_image(task.obs),
                phase_steps=dict(Counter(r['stage'] for r in task.rows)), component_total_seconds=dict(task.timings),
                local_model_count=len(task.controller.history), successful_phase_transitions=task.events)
            atomic_json(args.output/'local_models.json', task.controller.history)
            if task.rows:
                report['actual_15hz_motion'] = metrics([r['observation']['q_rad'] for r in task.rows], .067)
                dense = {k: np.concatenate([d[k] for d in task.dense]) for k in task.dense[0]}
                np.savez_compressed(args.output/'dense_trace.npz', **dense)
                blocks = [b for r in task.rows for b in r['controller']['controller_blocks']]
                report.update(identified_feedback_blocks=sum(b['identified_feedback_active'] for b in blocks),
                    feedback_blocks_total=len(blocks), constraint_infeasible_blocks=sum(b['first_block_infeasible'] for b in blocks))
                report['command_peaks'] = {'velocity_rad_s': float(np.abs(dense['planned_velocity_rad_s']).max()),
                    'acceleration_rad_s2': float(np.abs(dense['planned_acceleration_rad_s2']).max()),
                    'jerk_rad_s3': float(np.abs(np.diff(dense['planned_acceleration_rad_s2'], axis=0)/.001).max())}
        report['pipeline_wall_seconds'] = time.perf_counter()-started
        atomic_json(args.output/'episode.json', report)
        if report['completed']:
            (args.output/'episodes.jsonl').write_text(json.dumps(report, sort_keys=True)+'\n')
        print(json.dumps({k: report.get(k) for k in ('combination_key', 'completed', 'success', 'termination', 'control_steps', 'pipeline_wall_seconds')}), flush=True)
    progress('control command teacher collection finished')
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--jitter', type=float, default=.003)
    p.add_argument('--output', type=Path)
    p.add_argument('--describe', action='store_true')
    args = p.parse_args()
    with (ROOT/'results/gpu_evaluation.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)
