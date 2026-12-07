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
sys.path.insert(0, str(ROOT/'control_dataset'))
from contract import command, Dispatcher, CommandError, schema
from backend import SkillBackend
from variants import identify, VariedSim, CubeYawPlanner


def verify_frozen():
    config = json.loads((ROOT/'staged_control/current_controller.json').read_text())
    for relative, expected in config['verified_core_source_sha256'].items():
        if sha(ROOT/relative) != expected:
            raise RuntimeError('frozen controller changed: '+relative)
    return config


def find_completed(case):
    verify_frozen()
    mid, spec = identify(case)
    key = mid+'|'+str(case['seed'])
    if key in known():
        for p in sorted((ROOT/'results').glob('**/episode.json')):
            row = json.loads(p.read_text())
            if row.get('completed') and row.get('combination_key') == key:
                return mid, spec, {'combination_key': key, 'source': str(p.parent), 'no_new_episode': True}
        raise RuntimeError('registered complete key has no accessible source: '+key)
    return mid, spec, None


def run(args):
    started = time.perf_counter()
    case = args.case
    mid, spec, old = find_completed(case)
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
                    'command_sources': {p.name: sha(p) for p in HERE.glob('*.py')}, 'case': case}
    atomic_json(args.output/'preregistered.json', preregistered)
    atomic_json(args.output/'command_schema.json', schema())
    snapshot = args.output/'source_snapshot'
    snapshot.mkdir()
    for file in HERE.glob('*.py'):
        (snapshot/file.name).write_bytes(file.read_bytes())
    report = {**preregistered, 'completed': False, 'success': False, 'control_steps': 0, 'simulated_episode_seconds': 0.,
              'uses_VLA': False, 'weights_modified': False, 'real_robot_connected': False,
              'object_ground_truth_used_for_control': True, 'object_attached': False,
              'physical_gpu': int(os.environ['CUDA_VISIBLE_DEVICES']), 'entry': 'control_dataset_expansion/collect.py', 'case': case}
    task = None
    command_rows = []
    events = []
    api_checks = {}
    try:
        torch.set_num_threads(4)
        if torch.cuda.mem_get_info(0)[0] < 5*2**30:
            raise RuntimeError('insufficient free GPU memory; other users preserved')
        sim = VariedSim(SCENE, case)
        obs = sim.reset(seed=args.seed)
        sim.prepare()
        report['initial_observation'] = sim.without_image(obs)
        planner = CubeYawPlanner(sim.cfg, obs['block']['quat_xyzw'])
        collider = PathCollider(sim, planner.kin)
        linearizer = LocalLinearizer(sim)
        planning_start = time.perf_counter()
        plan = planner.plan(obs['q_rad'], obs['block']['xyz'])
        atomic_json(args.output/'automatic_plan.json', plan)
        def notify(message):
            progress(message)
            print(message, flush=True)
        route, route_checks = select_route(sim, planner, plan, collider, notify)
        atomic_json(args.output/'route_selection.json', {'selected': route, 'candidates': route_checks})
        report.update(planning_and_route_check_wall_seconds=time.perf_counter()-planning_start,
                      selected_cell=route['cell'])
        task = Task(sim, planner, collider, linearizer, ScheduledLQR('lqr', 1.), args.output, report)
        backend = SkillBackend(task, route)
        def on_event(row):
            events.append(row)
            atomic_json(args.output/'command_status.json', {'latest': row, 'history': events})
        api = Dispatcher(backend, on_event)
        api_checks = {'out_of_order_rejected_without_physics': False, 'duplicate_returns_without_physics': False}
        try:
            api.submit(command('invalid-order', '<PLACE>', backend.goal(route['grasp_q'], 'tray_cell_0')))
        except CommandError:
            api_checks['out_of_order_rejected_without_physics'] = task.counter == 0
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
            api_checks['duplicate_returns_without_physics'] = bool(again.get('reused') and task.counter == counter)
            if result['status'] != 'completed':
                raise TaskFailure(result.get('error', {}).get('message', 'command failed'))
        report['episode_wall_seconds'] = time.perf_counter()-task_started
        atomic_json(args.output/'api_checks.json', {'passed': all(api_checks.values()), **api_checks})
        if not all(api_checks.values()):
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
        report.setdefault('episode_wall_seconds', time.perf_counter()-started)
        if api_checks:
            atomic_json(args.output/'api_checks.json', {'passed': all(api_checks.values()), **api_checks,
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
        if task is None and 'initial_observation' in report:
            report['final_observation'] = report['initial_observation']
        atomic_json(args.output/'episode.json', report)
        if report['completed']:
            (args.output/'episodes.jsonl').write_text(json.dumps(report, sort_keys=True)+'\n')
        print(json.dumps({k: report.get(k) for k in ('combination_key', 'completed', 'success', 'termination', 'control_steps', 'pipeline_wall_seconds')}), flush=True)
    progress('control command teacher collection finished')
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--plan', type=Path, default=HERE/'preregistration.json')
    p.add_argument('--output', type=Path)
    p.add_argument('--describe', action='store_true')
    args = p.parse_args()
    cases = json.loads(args.plan.read_text())['cases']
    args.case = next(c for c in cases if c['seed'] == args.seed)
    gpu_index = int(os.environ['CUDA_VISIBLE_DEVICES'])
    lockdir = ROOT/'results/control_dataset_locks'
    lockdir.mkdir(exist_ok=True)
    # Old runners take the global lock exclusively. Expansion jobs share it,
    # but still own one exclusive physical GPU slot and one seed/config claim.
    with (ROOT/'results/gpu_evaluation.lock').open('a') as global_lock, (lockdir/('gpu'+str(gpu_index)+'.lock')).open('a') as slot:
        fcntl.flock(global_lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        fcntl.flock(slot, fcntl.LOCK_EX | fcntl.LOCK_NB)
        mid, _ = identify(args.case)
        with (lockdir/(mid+'-'+str(args.seed)+'.lock')).open('a') as claim:
            fcntl.flock(claim, fcntl.LOCK_EX | fcntl.LOCK_NB)
            run(args)
