"""Training-only MIMO servo fit + Ruckig/delay composition, held-out tests.

Model prediction at 67/335/670ms uses only the initial measured state and known
future test commands. No measured future joint state resets those rollouts.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = os.environ.get('SMOLVLA_CUDA_ORDER', '1')
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch
import ruckig

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT.parent / 'tools'))
from gpu_idle_guard import atomic_json, progress

DELAY_CANDIDATES = [0, 10, 20, 40, 67, 100]
HORIZONS = [67, 335, 670]
DT = .001


def gpu(x):
    return torch.as_tensor(x, device='cuda', dtype=torch.float64)


def feature(q, v, u, center):
    return torch.cat([(u - q) / .01, v, (q - center) / .1,
                      torch.ones((len(q), 1), device='cuda', dtype=torch.float64)], dim=1)


def fit(data, center):
    arrays = {k: np.concatenate([s[k] for s in data]) for k in ['q_before', 'v_before', 'applied_q_rad', 'velocity_rad_s']}
    x = feature(gpu(arrays['q_before']), gpu(arrays['v_before']), gpu(arrays['applied_q_rad']), gpu(center))
    y = gpu(arrays['velocity_rad_s'])
    mean = x[:, :-1].mean(0)
    std = x[:, :-1].std(0).clamp_min(1e-8)
    xn = torch.cat([(x[:, :-1] - mean) / std, x[:, -1:]], dim=1)
    gram = xn.T @ xn
    ridge = torch.eye(xn.shape[1], device='cuda', dtype=torch.float64) * .001
    ridge[-1, -1] = 1e-10
    wn = torch.linalg.solve(gram + ridge, xn.T @ y)
    w = torch.cat([wn[:-1] / std[:, None],
                   (wn[-1] - ((mean / std)[:, None] * wn[:-1]).sum(0))[None, :]], dim=0)
    # v_next = We*(reference-q)/.01 + Wv*v + Wq*(q-center)/.1 + c
    we, wv, wq = w[:6].T / .01, w[6:12].T, w[12:18].T / .1
    avq, avv = -we + wq, wv
    A = torch.zeros((12, 12), device='cuda', dtype=torch.float64)
    A[:6, :6] = torch.eye(6, device='cuda', dtype=torch.float64) + DT * avq
    A[:6, 6:] = DT * avv
    A[6:, :6], A[6:, 6:] = avq, avv
    B = torch.cat([DT * we, we], dim=0)
    c = torch.cat([DT * w[-1], w[-1]], dim=0)
    M = torch.zeros((13, 13), device='cuda', dtype=torch.float64)
    M[:12, :12], M[:12, 12], M[12, 12] = A, c, 1
    U = torch.cat([B, torch.zeros((1, 6), device='cuda', dtype=torch.float64)], dim=0)
    powers = [torch.eye(13, device='cuda', dtype=torch.float64)]
    for _ in range(max(HORIZONS)):
        powers.append(powers[-1] @ M)
    return {'center_q': center, 'W': w, 'A': A, 'B': B, 'c': c, 'M': M, 'U': U,
            'powers': torch.stack(powers), 'condition_number': float(torch.linalg.cond(gram).cpu()),
            'spectral_radius': float(torch.linalg.eigvals(A).abs().max().cpu()),
            'train_dense_samples': len(x), 'training_velocity_rmse': torch.sqrt(((x @ w - y) ** 2).mean(0)).cpu().tolist()}


def shifted(sent, initial, delay):
    return np.concatenate([np.repeat(np.asarray(initial)[None, :6], delay, axis=0), sent])[:len(sent)]


def estimate_delay(model, data, report):
    q, v, y = [gpu(data[k]) for k in ['q_before', 'v_before', 'velocity_rad_s']]
    scores = []
    for lag in DELAY_CANDIDATES:
        # Inference deliberately uses issued references plus observed joint
        # response, not the diagnostic's recorded actual delivered references.
        command = shifted(data['sent_q_rad'], report['initial_governor']['last_sent'], lag)
        pred = feature(q, v, gpu(command), gpu(model['center_q'])) @ model['W']
        scores.append({'candidate_ms': lag, 'velocity_rmse_rad_s': float(torch.sqrt(((pred - y) ** 2).mean()).cpu())})
    return min(scores, key=lambda s: s['velocity_rmse_rad_s'])['candidate_ms'], scores


def regenerate_commands(report, requests, limits):
    p, out = ruckig.InputParameter(6), ruckig.OutputParameter(6)
    generator = ruckig.Ruckig(6, .001)
    initial = report['initial_governor']
    p.current_position, p.current_velocity, p.current_acceleration = initial['position'], initial['velocity'], initial['acceleration']
    p.target_velocity, p.target_acceleration = [0.] * 6, [0.] * 6
    p.max_velocity = [limits['velocity']] * 6
    p.max_acceleration = [limits['acceleration']] * 6
    p.max_jerk = [limits['jerk']] * 6
    p.synchronization = ruckig.Synchronization.Time
    commands = []
    for request in requests:
        p.target_position = np.asarray(request).tolist()
        for _ in range(67):
            result = generator.update(p, out)
            if result < 0:
                raise RuntimeError('Prediction Ruckig failed: %s' % result)
            commands.append(out.new_position)
            out.pass_to_input(p)
    return np.asarray(commands)


def rollout_errors(model, data, inputs, horizon):
    starts = np.arange(0, len(data['q_before']) - horizon + 1, 67)
    initial = np.c_[data['q_before'][starts] - model['center_q'], data['v_before'][starts], np.ones(len(starts))]
    commands = np.stack([inputs[s:s + horizon] - model['center_q'] for s in starts])
    weights = model['powers'][:horizon].flip(0) @ model['U']
    prediction = gpu(initial) @ model['powers'][horizon].T + torch.einsum('bhi,hji->bj', gpu(commands), weights)
    actual_q = gpu(data['q_rad'][starts + horizon - 1])
    actual_v = gpu(data['velocity_rad_s'][starts + horizon - 1])
    error_q = prediction[:, :6] + gpu(model['center_q']) - actual_q
    error_v = prediction[:, 6:12] - actual_v
    return error_q.cpu().numpy(), error_v.cpu().numpy()


def old_errors(old, data, frames):
    starts = np.arange(0, len(data['requests']) - frames + 1)
    sample = starts * 67
    q0, scale = gpu(old['q0'])[:6], gpu(old['scales'])[:6]
    A, B, c = [gpu(old[k])[:6] for k in ['A', 'B', 'c']]
    state = torch.stack([(gpu(data['q_before'][sample]) - q0) / scale,
                          gpu(data['v_before'][sample]) * .067 / scale], -1)
    requests = gpu(data['requests'])
    for k in range(frames):
        u = (requests[starts + k] - q0) / scale
        state = torch.einsum('aij,baj->bai', A, state) + B[None, :, :] * u[:, :, None] + c[None, :, :]
    predicted = state[:, :, 0] * scale + q0
    return (predicted - gpu(data['q_rad'][(starts + frames) * 67 - 1])).cpu().numpy()


def rmse(x):
    return float(np.sqrt(np.mean(np.asarray(x) ** 2)))


def main(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    source_summary = json.loads((args.data / 'summary.json').read_text())
    if not source_summary['completed'] or not source_summary['all_loaded_conditions_physical']:
        raise RuntimeError('All data conditions and actual contact payload checks must complete')
    plans = json.loads((args.data / 'preregistered.json').read_text())
    segments = []
    for p in sorted(args.data.glob('*/report.json')):
        r = json.loads(p.read_text())
        if r.get('valid_loaded_condition'):
            segments.append((p.parent, r))
    modes = sorted(set(r['mode'] for _, r in segments))
    models = {}
    model_json = {}
    torch.set_num_threads(4)
    start = time.perf_counter()
    # All fitting and delay selection below use only training streams.
    delay_estimates = {}
    for mode in modes:
        train = [(p, r) for p, r in segments if r['mode'] == mode and r['split'] == 'train']
        arrays = [dict(np.load(p / 'samples.npz')) for p, _ in train]
        center = np.asarray(train[0][1]['nominal_center_q'])
        model = fit(arrays, center)
        models[mode] = model
        delays = []
        for (folder, report), data in zip(train, arrays):
            estimate, scores = estimate_delay(model, data, report)
            delay_estimates[(mode, report['delay_ms_simulated'])] = estimate
            delays.append({'training_segment': report['identifier'], 'injected_ms_simulated': report['delay_ms_simulated'],
                           'estimated_ms': estimate, 'scores': scores})
        model_json[mode] = {'center_q': center.tolist(), 'dt_seconds': DT,
                            'A': model['A'].cpu().tolist(), 'B': model['B'].cpu().tolist(), 'c': model['c'].cpu().tolist(),
                            'W_feature_to_next_velocity': model['W'].cpu().tolist(),
                            'feature_order': '[(delivered_position-q)/.01, velocity, (q-center)/.1, 1]',
                            'train_dense_samples': model['train_dense_samples'],
                            'condition_number': model['condition_number'], 'spectral_radius': model['spectral_radius'],
                            'training_velocity_rmse_rad_s': model['training_velocity_rmse'], 'training_delay_estimates': delays}
        progress('fitted multi-input servo mode ' + mode)
    encoded = json.dumps(model_json, sort_keys=True, separators=(',', ':')).encode()
    model_id = 'VIOLA-FULL-CHAIN-' + hashlib.sha256(encoded).hexdigest()[:12]
    atomic_json(args.output / 'model.json', {'id': model_id, 'modes': model_json, 'fit_device': 'cuda:0',
                'state': '[q-center (6), velocity (6)]', 'plant_step': 'x_next=A*x+B*(delivered_reference-center)+c',
                'chain': 'known Ruckig state and requests -> sent reference -> training-estimated transport delay -> fitted MIMO position servo',
                'mode_selection': 'known experimental posture/load mode; no automatic grasp state detection is claimed',
                'physical_hardware_identified': False})
    old = json.loads((ROOT / 'results/system_identification_v1/model.json').read_text())
    validation = []
    pooled = {h: {'new': [], 'old': [], 'no_delay': [], 'no_smoother': []} for h in HORIZONS}
    for folder, report in segments:
        if report['split'] != 'validation':
            continue
        mode = report['mode']
        data = dict(np.load(folder / 'samples.npz'))
        model = models[mode]
        lag = delay_estimates[(mode, report['delay_ms_simulated'])]
        generated = regenerate_commands(report, data['requests'], plans['limits'])
        reproduction_error = float(np.max(np.abs(generated - data['sent_q_rad'])))
        predicted_input = shifted(generated, report['initial_governor']['last_sent'], lag)
        omitted_smoother = shifted(np.repeat(data['requests'], 67, axis=0), report['initial_governor']['last_sent'], lag)
        horizons = []
        for horizon in HORIZONS:
            eq, ev = rollout_errors(model, data, predicted_input, horizon)
            old_eq = old_errors(old, data, horizon // 67)
            no_delay_q, _ = rollout_errors(model, data, generated, horizon)
            no_smooth_q, _ = rollout_errors(model, data, omitted_smoother, horizon)
            horizons.append({'horizon_seconds': horizon / 1000, 'joint_position_rmse_rad': rmse(eq),
                             'joint_position_rmse_deg': rmse(eq) * 180 / np.pi,
                             'joint_velocity_rmse_rad_s': rmse(ev),
                             'per_joint_position_rmse_rad': np.sqrt((eq ** 2).mean(0)).tolist(),
                             'old_incomplete_chain_position_rmse_rad': rmse(old_eq),
                             'ablation_ignore_delay_position_rmse_rad': rmse(no_delay_q),
                             'ablation_ignore_smoother_position_rmse_rad': rmse(no_smooth_q),
                             'predictions': len(eq)})
            for name, value in [('new', eq), ('old', old_eq), ('no_delay', no_delay_q), ('no_smoother', no_smooth_q)]:
                pooled[horizon][name].append(value)
        record = {'identifier': report['identifier'], 'mode': mode, 'loaded': report['loaded'],
                  'mass_grams': report['mass_grams'], 'injected_delay_ms_simulated': report['delay_ms_simulated'],
                  'delay_used_from_training_ms': lag, 'delay_estimate_correct': lag == report['delay_ms_simulated'],
                  'regenerated_governor_max_position_error_rad': reproduction_error,
                  'governor_reproduction_within_float32_roundoff': reproduction_error < 2e-7,
                  'horizons': horizons}
        validation.append(record)
        progress('validated full execution chain ' + report['identifier'])
    aggregates = []
    for horizon, rows in pooled.items():
        values = {name: rmse(np.concatenate(xs)) for name, xs in rows.items()}
        aggregates.append({'horizon_seconds': horizon / 1000, **{k + '_position_rmse_rad': v for k, v in values.items()},
                           'new_position_rmse_deg': values['new'] * 180 / np.pi,
                           'reduction_vs_old_percent': 100 * (1 - values['new'] / values['old'])})
    timing = {}
    for name in ['planning_wall_seconds', 'physics_wall_seconds', 'call_wall_seconds']:
        values = np.concatenate([json.loads((p / 'report.json').read_text())[name] for p, _ in segments])
        timing[name] = {'median_ms': float(np.median(values) * 1000), 'p95_ms': float(np.quantile(values, .95) * 1000),
                        'measurement': 'actual remote program wall time; not physical UART transport latency'}
    coverage = {'modes': len(modes), 'training_segments': sum(r['split'] == 'train' for _, r in segments),
                'validation_segments': len(validation), 'train_dense_samples': sum(m['train_dense_samples'] for m in models.values()),
                'validation_dense_samples': sum(r['dense_samples'] for _, r in segments if r['split'] == 'validation'),
                'all_loaded_streams_held': source_summary['all_loaded_conditions_physical'],
                'delays_injected_ms_simulated': plans['delays_ms_simulated'],
                'postures_and_loads': [m for m in plans['modes'] if m[0] in modes],
                'original_planned_modes': plans['modes'],
                'coverage_exclusions': source_summary.get('coverage_exclusions', []),
                'invalid_segments_count': source_summary.get('invalid_segments_count', 0),
                'not_run_segments': source_summary.get('not_run_segments', 0),
                'all_joints_min_rad': np.min([r['actual_q_min'] for _, r in segments], axis=0).tolist(),
                'all_joints_max_rad': np.max([r['actual_q_max'] for _, r in segments], axis=0).tolist()}
    report = {'completed': True, 'model_id': model_id, 'coverage': coverage, 'validation': validation,
              'aggregates': aggregates, 'all_delay_recoveries_correct': all(r['delay_estimate_correct'] for r in validation),
              'governor_reconstruction_checks_passed': all(r['governor_reproduction_within_float32_roundoff'] for r in validation),
              'actual_remote_wall_timings': timing, 'fit_and_validation_wall_seconds': time.perf_counter() - start,
              'validation_is_independent_excitation': True, 'real_robot_connected': False,
              'all_fitted_local_servo_A_stable': all(m['spectral_radius'] < 1 for m in models.values()),
              'all_reported_prediction_errors_finite': all(np.isfinite(x['new_position_rmse_deg']) for x in aggregates),
              'scope': 'simulation posture/load-local MIMO bank plus known governor and synthetic transport; not globally identified real hardware',
              'limitation': 'No hardware UART data, no unseen-load guarantee, no automatic mode selector. Do not deploy these matrices as production feedback without separate control checks.'}
    atomic_json(args.output / 'report.json', report)
    print(json.dumps({'model_id': model_id, 'coverage': coverage, 'aggregates': aggregates,
                      'all_delay_recoveries_correct': report['all_delay_recoveries_correct'],
                      'governor_reconstruction_checks_passed': report['governor_reconstruction_checks_passed']}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    main(args)
