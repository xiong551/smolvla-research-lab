"""Verify CUDA control math against reference solvers, then test tracking."""
import os
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '0')
import argparse
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch
from scipy.linalg import solve_discrete_are
from scipy.optimize import lsq_linear

from controllers import PositionController, HORIZON
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent.parent / 'tools'))
from gpu_sim import GpuViolaSim
from gpu_idle_guard import progress


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--identified', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    methods = {k: PositionController(args.identified, k) for k in ('baseline', 'lqr', 'mpc')}
    lqr, mpc = methods['lqr'], methods['mpc']
    design_errors = []
    for i in range(6):
        A, B, Q = [x[i].cpu().numpy() for x in (lqr.A, lqr.B, lqr.Q)]
        P = solve_discrete_are(A, B[:, None], Q, np.array([[lqr.R]]))
        design_errors.append(float(np.max(np.abs(P - lqr.P[i].cpu().numpy()))))
    rng = np.random.default_rng(2026120503)
    solver_errors, feasibility, residuals = [], [], []
    q0 = np.array(lqr.model['q0'])[:6]
    for sample in range(6):
        q = q0 + rng.uniform(-.15, .15, 6)
        v = rng.uniform(-.4, .4, 6)
        target = q + rng.uniform(-.1, .1, 6)
        _, diag = mpc.command(q, v, target)
        H, h, lo, hi, sol = [x.cpu().numpy() for x in (mpc.H, mpc.linear, mpc.lower, mpc.upper, mpc.solution)]
        for i in range(6):
            L = np.linalg.cholesky(H[i])
            ref = lsq_linear(L.T, np.linalg.solve(L, -h[i]), bounds=(lo[i], hi[i]), tol=1e-12, max_iter=500)
            if not ref.success:
                raise RuntimeError('Reference bounded QP did not converge')
            solver_errors.append(float(np.max(np.abs(ref.x - sol[i]))))
            feasibility.append(bool(np.all(sol[i] >= lo[i] - 1e-10) and np.all(sol[i] <= hi[i] + 1e-10)))
        residuals.append(diag['mpc_projected_gradient_residual'])
    checks = {'lqr_riccati_matches_scipy': max(design_errors) < 1e-7,
              'mpc_matches_bounded_reference': max(solver_errors) < 1e-5,
              'mpc_all_bounds_satisfied': all(feasibility),
              'mpc_projected_gradient_residual_small': max(residuals) < 1e-5}
    math_report = {'checks': checks, 'passed': all(checks.values()),
                   'lqr_max_riccati_error': max(design_errors), 'mpc_max_reference_error_normalized': max(solver_errors),
                   'mpc_max_projected_gradient_residual': max(residuals), 'mpc_qps_checked': len(solver_errors),
                   'production_solve_device': 'cuda:0', 'reference_solver_only': 'SciPy CPU, verification only'}
    (args.output / 'math_checks.json').write_text(json.dumps(math_report, indent=2))
    if not math_report['passed']:
        print(json.dumps(math_report), flush=True)
        raise SystemExit(1)
    sim = GpuViolaSim()
    track = []
    phases = np.array([0., .3, .7, 1.2, 1.6, 2.])
    for method, control in methods.items():
        sim.reset(seed=2026120504)
        home = np.array(sim.cfg['home_q_rad'])
        rows = []
        start = time.perf_counter()
        for k in range(150):
            reference = home + .1 * (np.sin(.9 * k * .067 + phases) - np.sin(phases))
            q = sim.d.qpos.numpy()[0, :6]
            vel = sim.d.qvel.numpy()[0, :6]
            u, diag = control.command(q, vel, reference)
            obs = sim.step(u, 1.)
            rows.append({'step': k, 'reference_q_rad': reference.tolist(), 'actual_q_rad': obs['q_rad'],
                         'command_q_rad': u.tolist(), 'controller': diag})
            if k % 25 == 0:
                progress('tracking %s %s/150' % (method, k))
        errors = np.array([np.array(r['actual_q_rad']) - r['reference_q_rad'] for r in rows])
        record = {'method': method, 'steps': len(rows), 'rmse_rad_per_joint': np.sqrt((errors ** 2).mean(0)).tolist(),
                  'overall_joint_rmse_rad': float(np.sqrt((errors ** 2).mean())),
                  'maximum_joint_error_rad': float(np.abs(errors).max()),
                  'controller_total_seconds': sum(r['controller']['controller_wall_seconds'] for r in rows),
                  'wall_seconds': time.perf_counter() - start, 'scope': 'held-out sinusoidal free-space tracking, not task success'}
        (args.output / (method + '_tracking.json')).write_text(json.dumps({'summary': record, 'steps': rows}, indent=2))
        track.append(record)
    report = {'passed': True, 'math': math_report, 'tracking': track,
              'identified_model': str(args.identified), 'designs': {k: c.design for k, c in methods.items()}}
    (args.output / 'report.json').write_text(json.dumps(report, indent=2))
    progress('controller reference and tracking checks complete')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
