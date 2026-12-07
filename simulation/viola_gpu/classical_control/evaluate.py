"""Frozen one-seed LQR/MPC VLA execution comparison; baseline is reused."""
import os
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '0')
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

from controllers import PositionController
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / 'tools'))
from gpu_sim import GpuViolaSim, SOURCE
sys.path.insert(0, str(SOURCE.parent / 'src/lerobot-official/src'))
from exp1_policy import ExperimentOnePolicy
from gpu_idle_guard import progress, atomic_json

SEED = 2026120506


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main(args):
    if args.output.exists():
        raise FileExistsError('Preserve prior complete and incomplete results: %s' % args.output)
    checks = json.loads(args.checks.read_text())
    if not checks.get('passed'):
        raise RuntimeError('Control reference and tracking checks must have completed')
    baseline_file = ROOT / 'results/size_diagnostic_v3/30mm/episode.json'
    baseline = json.loads(baseline_file.read_text())
    base_spec = baseline['specification']
    scene_dir = ROOT / 'results/size_diagnostic_v3/scene_30mm'
    fixed = [('environment_dynamics_sha256', ROOT / 'gpu_sim.py'),
             ('scene_xml_sha256', scene_dir / 'scene.xml'),
             ('scene_task_sha256', scene_dir / 'task.json'),
             ('mapping_sha256', SOURCE / 'calibration.official_nominal.json')]
    for field, path in fixed:
        if sha(path) != base_spec[field]:
            raise RuntimeError('Frozen baseline changed: ' + str(path))
    registry = json.loads((HERE / 'seed-model-registry.snapshot.json').read_text(encoding='utf-8-sig'))
    previous = {}
    for p in (ROOT / 'results').glob('**/episode.json'):
        row = json.loads(p.read_text())
        if row.get('completed') and row.get('combination_key'):
            previous.setdefault(row['combination_key'], str(p))
    args.output.mkdir(parents=True)
    sources = {name: sha(HERE / name) for name in ('controllers.py', 'evaluate.py', 'identify.py')}
    atomic_json(args.output / 'source_sha256.json', sources)
    for name in ('controllers.py', 'evaluate.py', 'identify.py'):
        shutil.copyfile(HERE / name, args.output / name)
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(.32)
    plans = []
    controls = {}
    for method in ('lqr', 'mpc'):
        controller = PositionController(args.identified, method)
        controls[method] = controller
        settings = {k: controller.design[k] for k in ('method', 'system_id', 'Q', 'R', 'horizon', 'solver_iterations', 'correction_limit_rad', 'rate_limit_rad_s', 'constraints', 'outer_position_controller')}
        spec = {**base_spec, 'controller': settings, 'identified_model_sha256': sha(args.identified),
                'gripper_controller': 'unchanged_frozen_command_rate_and_force_limits'}
        mid = 'EXP1-ID-' + method.upper() + '-' + hashlib.sha256(json.dumps(spec, sort_keys=True, separators=(',', ':')).encode()).hexdigest()[:12]
        key = '%s|%s' % (mid, SEED)
        plans.append({'method': method, 'model_id': mid, 'combination_key': key, 'specification': spec,
                      'already_complete': key in previous or key in registry['combinations'],
                      'previous_result': previous.get(key), 'design': controller.design})
    atomic_json(args.output / 'preregistered.json', {'seed': SEED, 'plans': plans, 'baseline_reused': str(baseline_file),
                'scope': 'two new execution controllers, same single development seed; no parameter search',
                'termination': 'success, block falls below table, or 225 VLA decisions', 'source_sha256': sources})
    sim = GpuViolaSim(scene_dir=scene_dir)
    start = time.perf_counter()
    policy = ExperimentOnePolicy(SOURCE / 'models/pretrained_model', SOURCE / 'calibration.official_nominal.json',
                                 SOURCE.parent / 'models/smolvlm_config', device='cuda', allow_official_nominal=True)
    model_load_seconds = time.perf_counter() - start
    results = []
    for plan in plans:
        if plan['already_complete']:
            results.append({**plan, 'status': 'reused'})
            continue
        method = plan['method']
        out = args.output / method
        (out / 'frames').mkdir(parents=True)
        control = controls[method]
        report = {'model_id': plan['model_id'], 'combination_key': plan['combination_key'], 'seed': SEED,
                  'controller': method, 'specification': plan['specification'], 'completed': False,
                  'success': False, 'control_steps': 0, 'weights_modified': False, 'uses_object_ground_truth': False,
                  'model_load_seconds_shared': model_load_seconds, 'baseline_reused': str(baseline_file),
                  'scope': 'one_seed_development_comparison_of_execution_control_not_stable_success_rate'}
        policy.reset()
        np.random.seed(SEED)
        torch.manual_seed(SEED)
        obs = sim.reset(seed=SEED)
        sim._physics_graph(67)
        initial = sim.without_image(obs)
        sim.save_image(obs, out / 'initial.png')
        rows = []
        times = {'model_pipeline': 0., 'environment': 0., 'physics': 0., 'render': 0., 'controller': 0.}
        predictions = 0
        begun = time.perf_counter()
        try:
            with (out / 'steps.jsonl').open('w') as f:
                for k in range(225):
                    action = policy.select(obs)
                    velocity = sim.d.qvel.numpy()[0, :6]
                    command, diagnostic = control.command(obs['q_rad'], velocity, action['q_rad'])
                    before = obs['q_rad']
                    obs = sim.step(command, action['gripper_open'])
                    predictions += int(action['generates_chunk'])
                    times['model_pipeline'] += action['policy_pipeline_wall_seconds']
                    times['environment'] += obs['environment_wall_seconds']
                    times['physics'] += obs['physics_wall_seconds']
                    times['render'] += obs['render_wall_seconds']
                    times['controller'] += diagnostic['controller_wall_seconds']
                    row = {'step': k + 1, 'action': action, 'controller': diagnostic,
                           'controller_command_q_rad': command.tolist(), 'before_q_rad': before,
                           'observation': sim.without_image(obs)}
                    rows.append(row)
                    f.write(json.dumps(row) + '\n')
                    f.flush()
                    sim.save_image(obs, out / 'frames' / ('%04d.png' % (k + 1)))
                    report['control_steps'] = k + 1
                    if k % 20 == 0:
                        progress('%s VLA decision %s' % (method, k + 1))
                        atomic_json(args.output / 'progress.json', {'method': method, 'steps': k + 1,
                                    'block_xyz': obs['block']['xyz'], 'success': obs['success'], 'previous': results})
                    if obs['success']:
                        report.update(success=True, termination='success')
                        break
                    if obs['block']['xyz'][2] < .65:
                        report['termination'] = 'block_left_table'
                        break
                else:
                    report['termination'] = 'fixed_step_limit'
            torch.cuda.synchronize()
            wp.synchronize()
            report.update(completed=True, episode_wall_seconds=time.perf_counter() - begun,
                          simulated_episode_seconds=obs['sim_time'] - initial['sim_time'],
                          model_predictions=predictions, component_total_seconds=times,
                          maximum_block_lift_m=max(r['observation']['block']['xyz'][2] for r in rows) - initial['block']['xyz'][2],
                          final_observation=sim.without_image(obs), initial_observation=initial,
                          timing_note='Scene/model loading, reset and graph capture excluded; historical baseline and other active GPU users limit timing attribution')
            sim.save_image(obs, out / 'final.png')
        except BaseException as exc:
            report['exception'] = {'type': type(exc).__name__, 'message': str(exc)}
            raise
        finally:
            atomic_json(out / 'episode.json', report)
            if report['completed']:
                (out / 'episodes.jsonl').write_text(json.dumps(report, sort_keys=True) + '\n')
        results.append(report)
        print(json.dumps({k: report[k] for k in ('model_id', 'controller', 'success', 'completed', 'control_steps', 'episode_wall_seconds', 'model_predictions')}), flush=True)
    summary = {'completed': True, 'seed': SEED, 'results': results,
               'historical_baseline': {k: baseline[k] for k in ('model_id', 'success', 'control_steps', 'episode_wall_seconds', 'model_predictions')},
               'baseline_rerun': False, 'source_sha256': sources, 'weights_modified': False,
               'real_robot_connected': False, 'system_id_scope': 'simulated local position servos only'}
    atomic_json(args.output / 'summary.json', summary)
    progress('classical controller comparison finished')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--identified', type=Path, required=True)
    parser.add_argument('--checks', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    with (ROOT / 'results/gpu_evaluation.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main(args)
