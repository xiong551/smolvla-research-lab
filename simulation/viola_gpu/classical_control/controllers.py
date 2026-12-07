"""CUDA LQR and box-constrained linear MPC around identified position servos.

These output position setpoints to the unchanged inner PD actuators. No block
position, task success bit, or camera-derived oracle enters either controller.
"""
import json
from pathlib import Path
import time
import numpy as np
import torch

Q_DIAGONAL = [1., .015]
R_WEIGHT = .04
HORIZON = 10
SOLVER_ITERATIONS = 128
CORRECTION_LIMIT_RAD = .02
JOINT_LIMITS = np.array([2.27, 1.57, 1.57, 2.27, 1.57, 2.27])


def cuda(a):
    return torch.as_tensor(a, device='cuda', dtype=torch.float64)


class PositionController:
    def __init__(self, identified, method):
        if method not in ('baseline', 'lqr', 'mpc'):
            raise ValueError(method)
        self.method = method
        self.model = json.loads(Path(identified).read_text())
        self.A, self.B, self.c = [cuda(self.model[k])[:6] for k in ('A', 'B', 'c')]
        self.q0, self.scales = [cuda(self.model[k])[:6] for k in ('q0', 'scales')]
        self.dt = self.model['dt_seconds']
        self.Q = torch.diag(cuda(Q_DIAGONAL)).expand(6, -1, -1).clone()
        self.R = R_WEIGHT
        P = self.Q.clone()
        for i in range(1000):
            PB = torch.einsum('aij,aj->ai', P, self.B)
            AtPB = torch.einsum('aji,aj->ai', self.A, PB)
            den = self.R + (self.B * PB).sum(-1)
            nxt = self.Q + self.A.transpose(1, 2) @ P @ self.A - AtPB[:, :, None] * AtPB[:, None, :] / den[:, None, None]
            diff = (nxt - P).abs().max().item()
            P = nxt
            if diff < 1e-11:
                break
        self.P = P
        self.K = torch.einsum('ai,aij->aj', self.B, self.P @ self.A) / (
            self.R + torch.einsum('ai,aij,aj->a', self.B, self.P, self.B))[:, None]
        closed = self.A - self.B[:, :, None] * self.K[:, None, :]
        self.design = {'method': method, 'system_id': self.model['id'], 'Q': Q_DIAGONAL,
                       'R': self.R, 'horizon': HORIZON, 'solver_iterations': SOLVER_ITERATIONS,
                       'correction_limit_rad': CORRECTION_LIMIT_RAD, 'rate_limit_rad_s': 1.,
                       'riccati_iterations': i + 1, 'riccati_iteration_difference': diff,
                       'linear_closed_loop_spectral_radii': torch.linalg.eigvals(closed).abs().amax(-1).cpu().tolist(),
                       'device': 'cuda:0', 'outer_position_controller': True,
                       'constraints': 'all commands within joint limits, +/-0.02rad of rate-limited target; first command also <=1rad/s from measured position',
                       'feedback': ['joint_position', 'joint_velocity'], 'uses_object_ground_truth': False}
        if max(self.design['linear_closed_loop_spectral_radii']) >= 1 or not np.isfinite(diff):
            raise RuntimeError('Identified local LQR is not stable')
        if method == 'mpc':
            self._prepare_mpc()

    def _prepare_mpc(self):
        n = HORIZON
        F = torch.empty((6, 2 * n, 2), device='cuda', dtype=torch.float64)
        G = torch.zeros((6, 2 * n, n), device='cuda', dtype=torch.float64)
        C = torch.zeros((6, 2 * n), device='cuda', dtype=torch.float64)
        power = torch.eye(2, device='cuda', dtype=torch.float64).expand(6, -1, -1).clone()
        powers = [power]
        for _ in range(n):
            power = self.A @ power
            powers.append(power)
        offset = torch.zeros((6, 2), device='cuda', dtype=torch.float64)
        W = torch.zeros((6, 2 * n, 2 * n), device='cuda', dtype=torch.float64)
        for k in range(n):
            F[:, 2 * k:2 * k + 2] = powers[k + 1]
            offset = torch.einsum('aij,aj->ai', self.A, offset) + self.c
            C[:, 2 * k:2 * k + 2] = offset
            for j in range(k + 1):
                G[:, 2 * k:2 * k + 2, j] = torch.einsum('aij,aj->ai', powers[k - j], self.B)
            W[:, 2 * k:2 * k + 2, 2 * k:2 * k + 2] = self.P if k == n - 1 else self.Q
        self.F, self.G, self.C = F, G, C
        self.GW = G.transpose(1, 2) @ W
        self.H = self.GW @ G + self.R * torch.eye(n, device='cuda', dtype=torch.float64)
        self.Hinv = torch.linalg.inv(self.H)
        self.alpha = 1 / torch.linalg.eigvalsh(self.H)[:, -1, None]
        self.linear = torch.zeros((6, n), device='cuda', dtype=torch.float64)
        self.lower = torch.full_like(self.linear, -1.)
        self.upper = torch.full_like(self.linear, 1.)
        def solve():
            u = torch.einsum('aij,aj->ai', self.Hinv, -self.linear)
            u = torch.maximum(self.lower, torch.minimum(self.upper, u))
            for _ in range(SOLVER_ITERATIONS):
                grad = torch.einsum('aij,aj->ai', self.H, u) + self.linear
                u = torch.maximum(self.lower, torch.minimum(self.upper, u - self.alpha * grad))
            return u
        for _ in range(3):
            solve()
        torch.cuda.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.solution = solve()

    def problem(self, q, velocity, requested):
        actual = np.asarray(q, dtype=float)[:6]
        desired = np.clip(np.asarray(requested, dtype=float), -JOINT_LIMITS, JOINT_LIMITS)
        target = actual + np.clip(desired - actual, -self.dt, self.dt)
        lower = np.maximum.reduce([-JOINT_LIMITS, target - CORRECTION_LIMIT_RAD, actual - self.dt])
        upper = np.minimum.reduce([JOINT_LIMITS, target + CORRECTION_LIMIT_RAD, actual + self.dt])
        x = torch.stack([(cuda(actual) - self.q0) / self.scales,
                         cuda(np.asarray(velocity)[:6]) * self.dt / self.scales], -1)
        ref = torch.stack([(cuda(target) - self.q0) / self.scales, torch.zeros(6, device='cuda', dtype=torch.float64)], -1)
        needed = ref - torch.einsum('aij,aj->ai', self.A, ref) - self.c
        uff = (self.B * needed).sum(-1) / (self.B * self.B).sum(-1).clamp_min(1e-10)
        return target, lower, upper, x, ref, uff

    def command(self, q, velocity, requested):
        started = time.perf_counter()
        target, lower, upper, x, ref, uff = self.problem(q, velocity, requested)
        if self.method == 'baseline':
            return target, {'controller_wall_seconds': time.perf_counter() - started, 'method': 'baseline'}
        if self.method == 'lqr':
            u = uff - (self.K * (x - ref)).sum(-1)
            command = (self.q0 + self.scales * u).cpu().numpy()
            residual = 0.
        else:
            free = torch.einsum('aij,aj->ai', self.F, x) + self.C
            repeated_ref = ref[:, None, :].expand(-1, HORIZON, -1).reshape(6, 2 * HORIZON)
            linear = torch.einsum('aij,aj->ai', self.GW, free - repeated_ref) - self.R * uff[:, None]
            self.linear.copy_(linear)
            self.lower.copy_(((cuda(lower) - self.q0) / self.scales)[:, None].expand(-1, HORIZON))
            self.upper.copy_(((cuda(upper) - self.q0) / self.scales)[:, None].expand(-1, HORIZON))
            self.graph.replay()
            gradient = torch.einsum('aij,aj->ai', self.H, self.solution) + self.linear
            projected = torch.maximum(self.lower, torch.minimum(self.upper, self.solution - gradient))
            residual = float((self.solution - projected).abs().max().cpu())
            command = (self.q0 + self.scales * self.solution[:, 0]).cpu().numpy()
        command = np.clip(command, lower, upper)
        if not np.isfinite(command).all():
            raise RuntimeError('Controller emitted a nonfinite position')
        return command, {'method': self.method, 'controller_wall_seconds': time.perf_counter() - started,
                         'target_q_rad': target.tolist(), 'correction_rad': (command - target).tolist(),
                         'mpc_projected_gradient_residual': residual}
