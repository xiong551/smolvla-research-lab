"""Closed-loop VLA + identified LQR + jerk-constrained Ruckig execution.

The original action schedule remains 15Hz with ten actions per inference.
Two GPUs keep the unchanged FP32 model and simulator in separate memory pools.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = os.environ.get('SMOLVLA_CUDA_ORDER', '1,0')
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
os.environ.setdefault('OMP_NUM_THREADS', '4')
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time
import numpy as np
import torch
import warp as wp
import ruckig

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'classical_control'))
sys.path.insert(0, str(ROOT.parent / 'tools'))
from controllers import PositionController
from execution import SmoothViolaSim
from diagnose import CONFIGS, metrics
from gpu_sim import SOURCE
sys.path.insert(0, str(SOURCE.parent / 'src/lerobot-official/src'))
from exp1_policy import ExperimentOnePolicy
from gpu_idle_guard import progress, atomic_json

SEED = 2026120506


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    checks = json.loads(args.checks.read_text())
    if not checks.get('passed'):
        raise RuntimeError('Fixed input trajectory and limit checks must pass first')
    baseline_file = ROOT / 'results/size_diagnostic_v3/30mm/episode.json'
    baseline = json.loads(baseline_file.read_text())
    scene_dir = ROOT / 'results/size_diagnostic_v3/scene_30mm'
    for field, p in [('environment_dynamics_sha256', ROOT / 'gpu_sim.py'),
                     ('scene_xml_sha256', scene_dir / 'scene.xml'),
                     ('scene_task_sha256', scene_dir / 'task.json'),
                     ('mapping_sha256', SOURCE / 'calibration.official_nominal.json')]:
        if sha(p) != baseline['specification'][field]:
            raise RuntimeError('Changed frozen prerequisite: ' + str(p))
    registry = json.loads((HERE / 'seed-model-registry.snapshot.json').read_text(encoding='utf-8-sig'))
    previous = {}
    for p in (ROOT / 'results').glob('**/episode.json'):
        row = json.loads(p.read_text())
        if row.get('completed') and row.get('combination_key'):
            previous.setdefault(row['combination_key'], str(p))
    torch.set_num_threads(4)
    args.output.mkdir(parents=True)
    source_manifest = {p.name: sha(p) for p in HERE.glob('*.py')}
    atomic_json(args.output / 'source_sha256.json', source_manifest)
    for p in HERE.glob('*.py'):
        shutil.copyfile(p, args.output / p.name)
    controller = PositionController(ROOT / 'results/system_identification_v1/model.json', 'lqr')
    plans = []
    for name in args.configs:
        limits = CONFIGS[name]
        spec = {**baseline['specification'], 'model_device': 'cuda:1',
                'visible_physical_gpu_order': os.environ['CUDA_VISIBLE_DEVICES'],
                'motion_generator': {'library': 'ruckig', 'version': ruckig.__version__,
                                     'limits': limits, 'servo_dt_seconds': .001,
                                     'target_velocities': 'zero', 'synchronization': 'Time',
                                     'input': 'identified_LQR_position_reference'},
                'identified_model_sha256': sha(ROOT / 'results/system_identification_v1/model.json'),
                'outer_controller': {k: controller.design[k] for k in ('method', 'system_id', 'Q', 'R', 'correction_limit_rad', 'rate_limit_rad_s')},
                'inner_pd_and_contacts': 'unchanged', 'gripper': 'same 0.04m/s command ramp and force limits, now continuous at 1kHz',
                'floating_point_precision': 'unchanged_from_experiment_one_checkpoint'}
        mid = 'EXP1-LQR-RUCKIG-' + hashlib.sha256(json.dumps(spec, sort_keys=True, separators=(',', ':')).encode()).hexdigest()[:12]
        key = '%s|%s' % (mid, SEED)
        plans.append({'configuration': name, 'model_id': mid, 'combination_key': key,
                      'specification': spec, 'already_complete': key in registry['combinations'] or key in previous,
                      'previous_result': previous.get(key)})
    atomic_json(args.output / 'preregistered.json', {'seed': SEED, 'plans': plans,
                'scope': 'two fixed jerk-limited execution settings, one development seed',
                'termination': 'success, below-table cube, or 225 VLA decisions',
                'source_manifest': source_manifest, 'no_historical_combinations_rerun': True})
    if all(p['already_complete'] for p in plans):
        atomic_json(args.output / 'summary.json', {'all_reused': True, 'plans': plans})
        return
    memory = {str(i): {'free_bytes': torch.cuda.mem_get_info(i)[0], 'total_bytes': torch.cuda.mem_get_info(i)[1]} for i in (0, 1)}
    atomic_json(args.output / 'memory_before.json', memory)
    if memory['0']['free_bytes'] < 1300 * 2**20 or memory['1']['free_bytes'] < 2000 * 2**20:
        raise RuntimeError('Not enough currently free GPU memory; other users are never stopped')
    load_start = time.perf_counter()
    try:
        policy = ExperimentOnePolicy(SOURCE / 'models/pretrained_model', SOURCE / 'calibration.official_nominal.json',
                                     SOURCE.parent / 'models/smolvlm_config', device='cuda:1', allow_official_nominal=True)
        policy_load = time.perf_counter() - load_start
    except BaseException as exc:
        atomic_json(args.output / 'load_error.json', {'completed': False, 'type': type(exc).__name__, 'message': str(exc)})
        raise
    results = []
    for plan in plans:
        if plan['already_complete']:
            results.append({**plan, 'reused': True})
            continue
        name = plan['configuration']
        out = args.output / name
        (out / 'frames').mkdir(parents=True)
        report = {'model_id': plan['model_id'], 'combination_key': plan['combination_key'], 'seed': SEED,
                  'configuration': name, 'specification': plan['specification'],
                  'scope': 'single_seed_development_motion_smoothing_not_stable_success_rate',
                  'success': False, 'completed': False, 'control_steps': 0,
                  'weights_modified': False, 'object_ground_truth_used_for_control': False,
                  'model_load_seconds_shared': policy_load, 'model_device': 'cuda:1',
                  'physics_device': 'cuda:0', 'render_device': 'cuda:0', 'control_device': 'cuda:0',
                  'ruckig_device': 'CPU, six-axis C++ trajectory generation only'}
        rows, dense = [], []
        times = {'model_pipeline': 0., 'controller': 0., 'environment': 0., 'physics': 0., 'render': 0., 'ruckig_planning': 0.}
        predictions = 0
        try:
            sim = SmoothViolaSim(scene_dir, CONFIGS[name])
            policy.reset()
            np.random.seed(SEED)
            torch.manual_seed(SEED)
            obs = sim.reset(seed=SEED)
            sim.prepare_graph()
            initial = sim.without_image(obs)
            sim.save_image(obs, out / 'initial.png')
            started = time.perf_counter()
            with (out / 'steps.jsonl').open('w') as f:
                for k in range(225):
                    action = policy.select(obs)
                    velocity = sim.d.qvel.numpy()[0, :6]
                    command, correction = controller.command(obs['q_rad'], velocity, action['q_rad'])
                    obs = sim.step(command, action['gripper_open'])
                    predictions += int(action['generates_chunk'])
                    for field, value in [('model_pipeline', action['policy_pipeline_wall_seconds']),
                                         ('controller', correction['controller_wall_seconds']),
                                         ('environment', obs['environment_wall_seconds']),
                                         ('physics', obs['physics_wall_seconds']),
                                         ('render', obs['render_wall_seconds']),
                                         ('ruckig_planning', obs['trajectory_planning_wall_seconds'])]:
                        times[field] += value
                    row = {'step': k + 1, 'action': action, 'lqr': correction,
                           'lqr_command_q_rad': command.tolist(), 'observation': sim.without_image(obs)}
                    rows.append(row)
                    dense.append(sim.last_dense)
                    f.write(json.dumps(row) + '\n')
                    f.flush()
                    sim.save_image(obs, out / 'frames' / ('%04d.png' % (k + 1)))
                    report['control_steps'] = k + 1
                    if k % 20 == 0:
                        progress('%s smooth closed-loop action %s' % (name, k + 1))
                        atomic_json(args.output / 'progress.json', {'configuration': name, 'steps': k + 1,
                                    'ever_lifted': obs['ever_lifted'], 'cube_xyz': obs['block']['xyz'],
                                    'wall_seconds': time.perf_counter() - started})
                    if obs['success']:
                        report.update(success=True, termination='success')
                        break
                    if obs['block']['xyz'][2] < .65:
                        report['termination'] = 'block_left_table'
                        break
                else:
                    report['termination'] = 'fixed_step_limit'
            wp.synchronize()
            torch.cuda.synchronize(0)
            torch.cuda.synchronize(1)
            combined = {k: np.concatenate([d[k] for d in dense]) for k in dense[0]}
            limits = CONFIGS[name]
            measured_limits = {'speed': float(abs(combined['planned_velocity_rad_s']).max()),
                               'acceleration': float(abs(combined['planned_acceleration_rad_s2']).max()),
                               'jerk': float(abs(np.diff(combined['planned_acceleration_rad_s2'], axis=0) / .001).max())}
            report.update(completed=True, episode_wall_seconds=time.perf_counter() - started,
                          simulated_episode_seconds=obs['sim_time'] - initial['sim_time'],
                          model_predictions=predictions, component_total_seconds=times,
                          actual_15hz_motion=metrics([r['observation']['q_rad'] for r in rows], .067),
                          planned_limits_observed=measured_limits,
                          commanded_limits_satisfied=bool(measured_limits['speed'] <= limits['velocity'] + 1e-6 and measured_limits['acceleration'] <= limits['acceleration'] + 1e-6 and measured_limits['jerk'] <= limits['jerk'] + 1e-4),
                          maximum_block_lift_m=max(r['observation']['block']['xyz'][2] for r in rows) - initial['block']['xyz'][2],
                          initial_observation=initial, final_observation=sim.without_image(obs),
                          timing_note='Historical single-card baseline; this run uses GPU0 physics/GPU1 model because other users occupy most memory. Not a dedicated latency comparison.')
            np.savez_compressed(out / 'dense_trace.npz', **combined)
            sim.save_image(obs, out / 'final.png')
        except BaseException as exc:
            report['exception'] = {'type': type(exc).__name__, 'message': str(exc)}
            raise
        finally:
            atomic_json(out / 'episode.json', report)
            if report['completed']:
                (out / 'episodes.jsonl').write_text(json.dumps(report, sort_keys=True) + '\n')
        results.append(report)
        print(json.dumps({k: report[k] for k in ('model_id', 'configuration', 'success', 'control_steps', 'episode_wall_seconds', 'model_predictions', 'actual_15hz_motion')}), flush=True)
        del sim
    summary = {'completed': True, 'seed': SEED, 'results': results, 'historical_baseline': str(baseline_file),
               'scope': 'development settings; no stable success rate or same-load speed claim', 'source_manifest': source_manifest}
    atomic_json(args.output / 'summary.json', summary)
    progress('motion smoothing closed-loop check complete')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--checks', type=Path, required=True)
    parser.add_argument('--configs', nargs='+', choices=list(CONFIGS), default=list(CONFIGS))
    args = parser.parse_args()
    with (ROOT / 'results/gpu_evaluation.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main(args)
