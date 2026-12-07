"""Re-use old traces; compare a fixed action stream under new execution limits."""
import os
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '0,1')
import argparse
import json
from pathlib import Path
import sys
import time
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT.parent / 'tools'))
from gpu_idle_guard import progress, atomic_json
from execution import SmoothViolaSim

CONFIGS = {'gentle': {'velocity': 1., 'acceleration': 8., 'jerk': 120.},
           'firm': {'velocity': 1., 'acceleration': 4., 'jerk': 40.}}


def metrics(q, dt):
    q = np.asarray(q)
    v = np.diff(q, axis=0) / dt
    a = np.diff(v, axis=0) / dt
    j = np.diff(a, axis=0) / dt
    flips = ((np.diff(q, axis=0)[1:] * np.diff(q, axis=0)[:-1] < 0)
             & (np.minimum(abs(np.diff(q, axis=0)[1:]), abs(np.diff(q, axis=0)[:-1])) > .002)).sum(0)
    return {'joint_velocity_rms_rad_s': float(np.sqrt((v * v).mean())),
            'joint_acceleration_rms_rad_s2': float(np.sqrt((a * a).mean())),
            'joint_jerk_rms_rad_s3': float(np.sqrt((j * j).mean())),
            'peak_joint_velocity_rad_s': float(abs(v).max()),
            'peak_joint_acceleration_rad_s2': float(abs(a).max()),
            'total_joint_travel_rad': float(abs(np.diff(q, axis=0)).sum()),
            'reversals_over_2mrad_per_joint': flips.tolist(), 'sample_dt_seconds': dt,
            'note': 'Finite differences at stated rate; not an actuator vibration spectrum'}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    trace_paths = {'baseline': ROOT / 'results/size_diagnostic_v3/30mm/steps.jsonl',
                   'lqr': ROOT / 'results/classical_controller_v1/lqr/steps.jsonl',
                   'mpc': ROOT / 'results/classical_controller_v1/mpc/steps.jsonl'}
    traces = {k: [json.loads(s) for s in p.read_text().splitlines()] for k, p in trace_paths.items()}
    history = {k: {'actual': metrics([r['observation']['q_rad'] for r in rows], .067),
                    'raw_model_target': metrics([r['action']['q_rad'] for r in rows], .067),
                    'source': str(trace_paths[k]), 'reused_no_rerun': True} for k, rows in traces.items()}
    first_actions_identical = all(np.array_equal(
        np.array([r['action']['q_rad'] for r in traces[k][:10]]),
        np.array([r['action']['q_rad'] for r in traces['baseline'][:10]])) for k in ('lqr', 'mpc'))
    atomic_json(args.output / 'historical_diagnosis.json', {'history': history, 'first_ten_model_actions_identical': first_actions_identical,
                'finding': 'Both new controllers track sharp targets; no acceleration/jerk or input-increment constraint was present. Source targets already contain frequent reversals.',
                'limits': 'Cannot isolate sub-15Hz dynamics from these saved samples; does not prove a unique source of jitter.'})
    runs = []
    for name, limits in CONFIGS.items():
        out = args.output / name
        out.mkdir()
        sim = SmoothViolaSim(ROOT / 'results/size_diagnostic_v3/scene_30mm', limits)
        obs = sim.reset(seed=2026120506)
        sim.prepare_graph()
        rows, dense = [], []
        started = time.perf_counter()
        # A fixed old input is only an actuator diagnostic. No VLA is loaded;
        # observations cannot alter its already-recorded future actions.
        for i, old in enumerate(traces['baseline']):
            action = old['action']
            obs = sim.step(action['q_rad'], action['gripper_open'])
            rows.append({'step': i + 1, 'action': action, 'observation': sim.without_image(obs)})
            dense.append(sim.last_dense)
            if i % 20 == 0:
                progress('fixed action replay %s %s/90' % (name, i))
        actual = np.array([r['observation']['q_rad'] for r in rows])
        combined = {k: np.concatenate([d[k] for d in dense]) for k in dense[0]}
        amax = float(abs(combined['planned_acceleration_rad_s2']).max())
        jmax = float(abs(np.diff(combined['planned_acceleration_rad_s2'], axis=0) / .001).max())
        vmax = float(abs(combined['planned_velocity_rad_s']).max())
        checks = {'command_speed_within_limit': vmax <= limits['velocity'] + 1e-6,
                  'command_acceleration_within_limit': amax <= limits['acceleration'] + 1e-6,
                  'command_jerk_within_limit': jmax <= limits['jerk'] + 1e-4,
                  'finite_actual_positions': bool(np.isfinite(combined['q_rad']).all())}
        report = {'configuration': name, 'limits': limits, 'checks': checks, 'passed': all(checks.values()),
                  'wall_seconds': time.perf_counter() - started, 'actual_15hz': metrics(actual, .067),
                  'actual_1khz': metrics(combined['q_rad'], .001),
                  'planned_maximum_velocity': vmax, 'planned_maximum_acceleration': amax,
                  'planned_maximum_jerk': jmax, 'final_cube_xyz': obs['block']['xyz'],
                  'final_placement_diagnostic_only': obs['success'], 'scope': 'fixed historical actions with new execution; not a new closed-loop VLA success-rate trial'}
        atomic_json(out / 'report.json', report)
        (out / 'steps.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
        np.savez_compressed(out / 'dense_trace.npz', **combined)
        sim.save_image(obs, out / 'final.png')
        runs.append(report)
        del sim
    atomic_json(args.output / 'summary.json', {'history': history, 'configs': CONFIGS, 'runs': runs,
                'passed': all(r['passed'] for r in runs), 'model_not_loaded': True})
    print(json.dumps({'passed': all(r['passed'] for r in runs), 'runs': runs}), flush=True)


if __name__ == '__main__':
    main()
