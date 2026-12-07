"""One new measured-scene VLA development episode with frozen smooth control."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = os.environ.get('SMOLVLA_CUDA_ORDER', '0')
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

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'classical_control'))
sys.path.insert(0, str(ROOT / 'smooth_control'))
sys.path.insert(0, str(ROOT.parent / 'tools'))
from controllers import PositionController
from execution import SmoothViolaSim
from diagnose import metrics
from gpu_sim import SOURCE
sys.path.insert(0, str(SOURCE.parent / 'src/lerobot-official/src'))
from exp1_policy import ExperimentOnePolicy
from gpu_idle_guard import atomic_json, progress

SEED = 2026120506


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    checks = json.loads(args.checks.read_text())
    if not checks.get('passed'):
        raise RuntimeError('Measured-scene physical checks must pass first')
    previous = json.loads((ROOT / 'results/smooth_closed_loop_20261206_v2/gentle/episode.json').read_text())
    old_spec = previous['specification']
    spec = {**old_spec, 'scene_xml_sha256': sha(args.scene / 'scene.xml'),
            'scene_task_sha256': sha(args.scene / 'task.json'), 'model_device': 'cuda:0',
            'visible_physical_gpu_order': os.environ['CUDA_VISIBLE_DEVICES'], 'user_measurements_sha256': sha(HERE / 'measurements.json'),
            'environment_id': json.loads((args.scene / 'task.json').read_text())['id'],
            'cube_size_m': .04, 'box_outer_size_m': [.12, .215, .068],
            'camera_height_above_table_m': .64, 'camera_angle_from_vertical_degrees': 36.86989764584402,
            'controller_device': 'cuda:0', 'real_robot': False}
    mid = 'EXP1-MEASURED-LQR-RG-' + hashlib.sha256(json.dumps(spec, sort_keys=True, separators=(',', ':')).encode()).hexdigest()[:12]
    key = '%s|%s' % (mid, SEED)
    registry = json.loads((HERE / 'seed-model-registry.snapshot.json').read_text(encoding='utf-8-sig'))
    complete = []
    for p in (ROOT / 'results').glob('**/episode.json'):
        r = json.loads(p.read_text())
        if r.get('completed') and r.get('combination_key') == key:
            complete.append(str(p))
    args.output.mkdir(parents=True)
    preregistered = {'model_id': mid, 'combination_key': key, 'seed': SEED, 'specification': spec,
                    'already_complete': key in registry['combinations'] or bool(complete), 'previous_result': complete,
                    'scope': 'one measured-scene development trial; scene changes together; not single-factor attribution',
                    'termination': 'success, cube below table, or 225 model actions',
                    'controller_unchanged_from': previous['combination_key']}
    atomic_json(args.output / 'preregistered.json', preregistered)
    if preregistered['already_complete']:
        return
    memory = {'free_bytes': torch.cuda.mem_get_info(0)[0], 'total_bytes': torch.cuda.mem_get_info(0)[1],
              'physical_gpu_order': os.environ['CUDA_VISIBLE_DEVICES']}
    atomic_json(args.output / 'memory_before.json', memory)
    if memory['free_bytes'] < 4 * 2**30:
        atomic_json(args.output / 'startup_failure.json', {'completed': False, 'control_steps': 0,
                    'stage': 'memory_preflight', 'memory': memory})
        raise RuntimeError('Not enough free GPU memory; other users are never interrupted')
    source_manifest = {str(p.relative_to(ROOT)): sha(p) for p in [
        ROOT / 'gpu_sim.py', ROOT / 'classical_control/controllers.py',
        ROOT / 'smooth_control/execution.py', HERE / 'evaluate.py', HERE / 'build.py']}
    atomic_json(args.output / 'source_sha256.json', source_manifest)
    shutil.copyfile(HERE / 'evaluate.py', args.output / 'runner_source.py')
    (args.output / 'frames').mkdir()
    torch.set_num_threads(4)
    controller = PositionController(ROOT / 'results/system_identification_v1/model.json', 'lqr')
    sim = SmoothViolaSim(args.scene, old_spec['motion_generator']['limits'])
    load_start = time.perf_counter()
    try:
        policy = ExperimentOnePolicy(SOURCE / 'models/pretrained_model', SOURCE / 'calibration.official_nominal.json',
                                     SOURCE.parent / 'models/smolvlm_config', device='cuda', allow_official_nominal=True)
    except BaseException as exc:
        atomic_json(args.output / 'startup_failure.json', {'completed': False, 'control_steps': 0,
                    'stage': 'model_load', 'type': type(exc).__name__, 'message': str(exc)})
        raise
    model_load = time.perf_counter() - load_start
    policy.reset()
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    obs = sim.reset(seed=SEED)
    sim.prepare_graph()
    initial = sim.without_image(obs)
    sim.save_image(obs, args.output / 'initial.png')
    report = {'model_id': mid, 'combination_key': key, 'seed': SEED,
              'specification': spec, 'completed': False, 'success': False, 'control_steps': 0,
              'model_load_seconds': model_load, 'weights_modified': False,
              'real_robot_connected': False, 'object_ground_truth_used_for_control': False,
              'scope': preregistered['scope'], 'initial_observation': initial}
    times = {'model_pipeline': 0., 'controller': 0., 'environment': 0., 'physics': 0., 'render': 0.}
    predictions, rows, dense = 0, [], []
    started = time.perf_counter()
    try:
        with (args.output / 'steps.jsonl').open('w') as f:
            for k in range(225):
                action = policy.select(obs)
                velocity = sim.d.qvel.numpy()[0, :6]
                command, correction = controller.command(obs['q_rad'], velocity, action['q_rad'])
                obs = sim.step(command, action['gripper_open'])
                predictions += int(action['generates_chunk'])
                for name, value in [('model_pipeline', action['policy_pipeline_wall_seconds']),
                                    ('controller', correction['controller_wall_seconds']),
                                    ('environment', obs['environment_wall_seconds']),
                                    ('physics', obs['physics_wall_seconds']),
                                    ('render', obs['render_wall_seconds'])]:
                    times[name] += value
                row = {'step': k + 1, 'action': action, 'lqr': correction,
                       'observation': sim.without_image(obs)}
                f.write(json.dumps(row) + '\n')
                f.flush()
                rows.append(row)
                dense.append(sim.last_dense)
                report['control_steps'] = k + 1
                sim.save_image(obs, args.output / 'frames' / ('%04d.png' % (k + 1)))
                if k % 20 == 0:
                    progress('measured scene action %s' % (k + 1))
                    atomic_json(args.output / 'progress.json', {'steps': k + 1,
                                'ever_lifted': obs['ever_lifted'], 'block_xyz': obs['block']['xyz']})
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
        report.update(completed=True, episode_wall_seconds=time.perf_counter() - started,
                      simulated_episode_seconds=obs['sim_time'] - initial['sim_time'],
                      model_predictions=predictions, component_total_seconds=times,
                      actual_15hz_motion=metrics([r['observation']['q_rad'] for r in rows], .067),
                      maximum_block_lift_m=max(r['observation']['block']['xyz'][2] for r in rows) - initial['block']['xyz'][2],
                      final_observation=sim.without_image(obs),
                      timing_note='New geometry and camera together; prior GPU allocation and load differ; no single-factor speed claim.')
        sim.save_image(obs, args.output / 'final.png')
        combined = {k: np.concatenate([d[k] for d in dense]) for k in dense[0]}
        np.savez_compressed(args.output / 'dense_trace.npz', **combined)
    except BaseException as exc:
        report['exception'] = {'type': type(exc).__name__, 'message': str(exc)}
        raise
    finally:
        atomic_json(args.output / 'episode.json', report)
        if report['completed']:
            (args.output / 'episodes.jsonl').write_text(json.dumps(report, sort_keys=True) + '\n')
    progress('measured scene model trial finished')
    print(json.dumps({k: report[k] for k in ('model_id', 'combination_key', 'success', 'control_steps', 'episode_wall_seconds', 'simulated_episode_seconds', 'model_predictions', 'maximum_block_lift_m')}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--scene', type=Path, required=True)
    parser.add_argument('--checks', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    with (ROOT / 'results/gpu_evaluation.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main(args)
