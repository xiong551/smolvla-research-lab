"""Identify local position-servo response from simulated encoder feedback.

The plant still contains the frozen position actuators. These are input/output
models of that closed servo, not identification of a physical robot's inertia.
"""
import os
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '0')
os.environ.setdefault('OMP_NUM_THREADS', '4')
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / 'tools'))
from gpu_sim import GpuViolaSim
from gpu_idle_guard import progress

DT = .067
SCALES = np.array([.1] * 6 + [.01, .01])
LIMITS = np.array([2.27, 1.57, 1.57, 2.27, 1.57, 2.27])


def sensors(sim):
    return sim.d.qpos.numpy()[0, :8].astype(float), sim.d.qvel.numpy()[0, :8].astype(float)


def direct_step(sim, u):
    sim.d.ctrl.assign(np.asarray(u, dtype=np.float32)[None, :])
    sim._advance(67)


def collect(sim, steps, seed, offset):
    sim.reset(seed=seed)
    rng = np.random.default_rng(seed)
    q0 = np.r_[sim.cfg['home_q_rad'], -.014, -.014]
    target = q0.copy()
    applied = np.r_[sim.cfg['home_q_rad'], 0., 0.]
    rows = []
    for i in range(steps + 35):
        if i % 4 == 0:
            target = q0 + offset + rng.uniform(-1, 1, 8) * np.r_[[.15] * 6, .012, .012]
            target[:6] = np.clip(target[:6], -LIMITS, LIMITS)
            target[6:] = np.clip(target[6:], -.029, -.001)
        q, v = sensors(sim)
        applied[:6] = q[:6] + np.clip(target[:6] - q[:6], -DT, DT)
        applied[6:] += np.clip(target[6:] - applied[6:], -.04 * DT, .04 * DT)
        direct_step(sim, applied)
        nxt, vnxt = sensors(sim)
        if i >= 35:
            rows.append({'q': q.tolist(), 'v': v.tolist(), 'u': applied.tolist(),
                         'next_q': nxt.tolist(), 'next_v': vnxt.tolist()})
        if i % 25 == 0:
            progress('identification sample %s/%s' % (i, steps + 35))
    return q0, rows


def tensors(rows, q0):
    q = np.array([r['q'] for r in rows])
    v = np.array([r['v'] for r in rows])
    u = np.array([r['u'] for r in rows])
    nq = np.array([r['next_q'] for r in rows])
    nv = np.array([r['next_v'] for r in rows])
    x = np.stack([(q - q0) / SCALES, v * DT / SCALES], -1)
    y = np.stack([(nq - q0) / SCALES, nv * DT / SCALES], -1)
    features = np.concatenate([x, ((u - q0) / SCALES)[..., None], np.ones((*x.shape[:2], 1))], -1)
    return tuple(torch.as_tensor(a, device='cuda', dtype=torch.float64) for a in (features, y, x, (u - q0) / SCALES))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    torch.set_num_threads(4)
    sim = GpuViolaSim()
    started = time.perf_counter()
    q0, train = collect(sim, 360, 2026120501, np.zeros(8))
    _, test = collect(sim, 160, 2026120502, np.r_[[.025, -.02, .02, -.025, .02, -.02], 0, 0])
    X, Y, _, _ = tensors(train, q0)
    X = X.transpose(0, 1)
    Y = Y.transpose(0, 1)
    gram = X.transpose(1, 2) @ X
    regularizer = torch.diag(torch.tensor([1e-6, 1e-6, 1e-6, 1e-8], device='cuda', dtype=torch.float64))
    theta = torch.linalg.solve(gram + regularizer, X.transpose(1, 2) @ Y)
    A = theta[:, :2, :].transpose(1, 2)
    B = theta[:, 2, :]
    c = theta[:, 3, :]
    tx, ty, states, inputs = tensors(test, q0)
    pred = torch.einsum('naf,afk->nak', tx, theta)
    scale = torch.tensor(SCALES, device='cuda', dtype=torch.float64)
    position_rmse = torch.sqrt(((pred[..., 0] - ty[..., 0]) ** 2).mean(0)) * scale
    hold_rmse = torch.sqrt(((states[..., 0] - ty[..., 0]) ** 2).mean(0)) * scale
    velocity_rmse = torch.sqrt(((states[..., 0] + states[..., 1] - ty[..., 0]) ** 2).mean(0)) * scale
    multi, mtruth = [], []
    for start in range(0, len(test) - 5, 5):
        state = states[start].clone()
        for j in range(5):
            state = torch.einsum('aij,aj->ai', A, state) + B * inputs[start + j, :, None] + c
        multi.append(state[:, 0])
        mtruth.append(ty[start + 4, :, 0])
    multi_rmse = torch.sqrt(((torch.stack(multi) - torch.stack(mtruth)) ** 2).mean(0)) * scale
    torch.cuda.synchronize()
    model = {'method': 'per_axis_affine_discrete_state_space_ridge_regression',
             'state': '[(q-q0)/scale, velocity*dt/scale]', 'input': '(position_servo_reference-q0)/scale',
             'transition': 'x_next = A*x + B*u + c', 'dt_seconds': DT,
             'q0': q0.tolist(), 'scales': SCALES.tolist(),
             'A': A.cpu().tolist(), 'B': B.cpu().tolist(), 'c': c.cpu().tolist(),
             'training_samples': len(train), 'validation_samples': len(test),
             'training_seed': 2026120501, 'validation_seed': 2026120502,
             'fit_device': 'cuda:0', 'physics_device': str(sim.d.qpos.device),
             'limits': 'local free-space model; no contact or real-hardware identification; joint coupling omitted'}
    encoded = json.dumps(model, sort_keys=True, separators=(',', ':')).encode()
    model['id'] = 'VIOLA-SIM-SYSID-' + hashlib.sha256(encoded).hexdigest()[:12]
    report = {'completed': True, 'model_id': model['id'], 'wall_seconds': time.perf_counter() - started,
              'heldout_one_step_q_rmse_rad_or_m': position_rmse.cpu().tolist(),
              'heldout_hold_position_rmse_rad_or_m': hold_rmse.cpu().tolist(),
              'heldout_constant_velocity_rmse_rad_or_m': velocity_rmse.cpu().tolist(),
              'heldout_five_step_q_rmse_rad_or_m': multi_rmse.cpu().tolist(),
              'condition_numbers': torch.linalg.cond(gram).cpu().tolist(),
              'spectral_radii': torch.linalg.eigvals(A).abs().amax(-1).cpu().tolist(),
              'input_position_gains': B[:, 0].cpu().tolist(),
              'gpu_used': True, 'real_hardware_identified': False,
              'scope': 'local free-space simulated position servos; validation offset and excitation seed held out'}
    for name, value in [('model.json', model), ('report.json', report), ('samples.json', {'train': train, 'validation': test})]:
        (args.output / name).write_text(json.dumps(value, indent=2))
    np.savez_compressed(args.output / 'model_arrays.npz', A=A.cpu().numpy(), B=B.cpu().numpy(), c=c.cpu().numpy(), q0=q0, scales=SCALES, dt=DT)
    progress('system identification complete')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
