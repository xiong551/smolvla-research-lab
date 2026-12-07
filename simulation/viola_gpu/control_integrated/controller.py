"""CUDA preview LQR / constrained MPC for the identified 1 ms servo.

The reference generator is known Ruckig. A continuous triple-integrator
correction is added after it. The fitted servo is lifted exactly, rather than
mistakenly using its 1 ms matrices at the camera's 67 ms period.
"""
import json
from pathlib import Path
import numpy as np
import torch

DT = .001
LIMITS = np.array([2.27, 1.57, 1.57, 2.27, 1.57, 2.27])
REFERENCE_LIMITS = {'velocity': .8, 'acceleration': 6., 'jerk': 90.}
CORRECTION_LIMITS = {'position': .015, 'velocity': .2, 'acceleration': 2., 'jerk': 30.}
TOTAL_LIMITS = {'velocity': 1., 'acceleration': 8., 'jerk': 120.}
HORIZON = 16
SCALE = np.array([.1] * 6 + [1.] * 6 + [.015] * 6 + [.2] * 6 + [2.] * 6)
U_SCALE = 30.
Q_DIAG = np.array([1.] * 6 + [.03] * 6 + [.08] * 6 + [.02] * 6 + [.004] * 6)


def tensor(x):
    return torch.as_tensor(x, dtype=torch.float64, device='cuda:0')


def augmented(mode):
    """One physical millisecond. Reference sample means next sent position."""
    ap, bp, cp = tensor(mode['A']), tensor(mode['B']), tensor(mode['c'])
    a, b = torch.zeros((30, 30), device='cuda:0', dtype=torch.float64), torch.zeros((30, 6), device='cuda:0', dtype=torch.float64)
    eye = torch.eye(6, device='cuda:0', dtype=torch.float64)
    t = DT
    z = torch.cat([eye, t * eye, .5 * t*t * eye], dim=1)
    a[:12, :12] = ap
    a[:12, 12:] = bp @ z
    b[:12] = bp * (t**3 / 6.)
    a[12:18, 12:18], a[12:18, 18:24], a[12:18, 24:30] = eye, t*eye, .5*t*t*eye
    a[18:24, 18:24], a[18:24, 24:30], a[24:30, 24:30] = eye, t*eye, eye
    b[12:18], b[18:24], b[24:30] = (t**3/6)*eye, .5*t*t*eye, t*eye
    scale = tensor(SCALE)
    a = a * scale[None, :] / scale[:, None]
    b = b * U_SCALE / scale[:, None]
    forcing = torch.zeros((30, 7), device='cuda:0', dtype=torch.float64)
    forcing[:12, :6], forcing[:12, 6] = bp, cp
    forcing /= scale[:, None]
    return a, b, forcing


def lift(a, b, forcing, n):
    an = torch.linalg.matrix_power(a, n)
    powers = [torch.linalg.matrix_power(a, i) for i in range(n)]
    bn = sum(powers) @ b
    dn = torch.cat([powers[n - 1 - i] @ forcing for i in range(n)], dim=1)
    return an, bn, dn


def riccati(a, b, q, r):
    p = q.clone()
    converged = False
    for k in range(5000):
        gain = torch.linalg.solve(r + b.T @ p @ b, b.T @ p @ a)
        new = q + a.T @ p @ a - a.T @ p @ b @ gain
        new = (new + new.T) * .5
        if k % 50 == 49 and torch.max(torch.abs(new-p)).item() < 1e-9:
            p, converged = new, True
            break
        p = new
    gain = torch.linalg.solve(r + b.T @ p @ b, b.T @ p @ a)
    residual = torch.max(torch.abs(q+a.T@p@a-a.T@p@b@gain-p)).item()
    rho = torch.linalg.eigvals(a-b@gain).abs().max().item()
    if residual > 1e-6 or rho >= 1.:
        raise RuntimeError('Unstable/non-converged design: residual=%g rho=%g' % (residual, rho))
    return p, gain, {'iterations': k+1, 'residual': residual, 'spectral_radius': rho, 'converged': converged}


class PreviewDesign:
    def __init__(self, mode, n, input_weight, capture=True):
        self.n = n
        self.center = tensor(mode['center_q'])
        self.a1, self.b1, self.d1 = augmented(mode)
        self.a, self.b, self.d = lift(self.a1, self.b1, self.d1, n)
        q, r = torch.diag(tensor(Q_DIAG)), input_weight * torch.eye(6, device='cuda:0', dtype=torch.float64)
        self.p, self.k, self.check = riccati(self.a, self.b, q, r)
        h = HORIZON
        # X = F*x0 + G*U + L*block_forcing, block states at 1..H.
        self.f = torch.cat([torch.linalg.matrix_power(self.a, i+1) for i in range(h)])
        self.g = torch.zeros((h*30, h*6), device='cuda:0', dtype=torch.float64)
        self.l = torch.zeros((h*30, h*30), device='cuda:0', dtype=torch.float64)
        for i in range(h):
            for j in range(i+1):
                power = torch.linalg.matrix_power(self.a, i-j)
                self.g[i*30:(i+1)*30, j*6:(j+1)*6] = power @ self.b
                self.l[i*30:(i+1)*30, j*30:(j+1)*30] = power
        qb = torch.block_diag(*([q]*(h-1)+[self.p]))
        self.hess = self.g.T @ qb @ self.g + torch.block_diag(*([r]*h))
        self.linear = self.g.T @ qb
        self.chol = torch.linalg.cholesky(self.hess)
        # Node constraints: correction q/v/a. Input constraints: correction jerk.
        selected = torch.zeros((18, 30), device='cuda:0', dtype=torch.float64)
        selected[:, 12:] = torch.eye(18, device='cuda:0', dtype=torch.float64)
        self.select = torch.block_diag(*([selected]*h))
        self.cmat = torch.cat([self.select @ self.g, torch.eye(h*6, device='cuda:0', dtype=torch.float64)])
        self.rho = .1
        self.admm_chol = torch.linalg.cholesky(self.hess+self.rho*self.cmat.T@self.cmat)
        self.inv = torch.cholesky_inverse(self.admm_chol)
        self.admm_t = self.inv @ (self.rho*self.cmat.T)
        self.grad = torch.zeros(h*6, device='cuda:0', dtype=torch.float64)
        self.lower = torch.zeros(self.cmat.shape[0], device='cuda:0', dtype=torch.float64)
        self.upper = self.lower.clone()
        self.solution = self.grad.clone()
        self.graph = None
        if capture:
            # Independent iterates per solve: deterministic, no stale warm start.
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(2):
                    self._admm()
            torch.cuda.current_stream().wait_stream(stream)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self._admm()

    def _admm(self):
        y = torch.zeros_like(self.lower)
        dual = torch.zeros_like(y)
        base = -self.inv @ self.grad
        for _ in range(160):
            u = base + self.admm_t @ (y-dual)
            cu = self.cmat @ u
            y = torch.maximum(self.lower, torch.minimum(self.upper, cu+dual))
            dual = dual + cu-y
        self.solution.copy_(u)

    def problem(self, x, refs):
        # refs has next-step q/v/a for n*H milliseconds.
        rq = refs[:self.n*HORIZON, :6].reshape(HORIZON, self.n, 6)
        features = torch.cat([rq-self.center, torch.ones((HORIZON,self.n,1),device='cuda:0',dtype=torch.float64)],dim=2)
        forces = features.reshape(HORIZON, self.n*7) @ self.d.T
        free = self.f @ x + self.l @ forces.flatten()
        targets = torch.zeros((HORIZON,30),device='cuda:0',dtype=torch.float64)
        targets[:,:6] = (refs[self.n-1:self.n*HORIZON:self.n,:6]-self.center)/.1
        targets[:,6:12] = refs[self.n-1:self.n*HORIZON:self.n,6:12]
        grad = self.linear @ (free-targets.flatten())
        # q correction tightened by physical joint limits at preview nodes.
        lo = -torch.ones((HORIZON,18),device='cuda:0',dtype=torch.float64)
        hi = torch.ones_like(lo)
        nodeq = refs[self.n-1:self.n*HORIZON:self.n,:6]
        lo[:,:6] = torch.maximum(lo[:,:6], (-tensor(LIMITS)-nodeq)/.015)
        hi[:,:6] = torch.minimum(hi[:,:6], (tensor(LIMITS)-nodeq)/.015)
        offset = self.select @ free
        lower = torch.cat([lo.flatten()-offset, -torch.ones(HORIZON*6,device='cuda:0',dtype=torch.float64)])
        upper = torch.cat([hi.flatten()-offset, torch.ones(HORIZON*6,device='cuda:0',dtype=torch.float64)])
        return grad, lower, upper

    def solve(self, x, refs, method):
        grad, lo, hi = self.problem(x, refs)
        if method == 'lqr':
            full = torch.cholesky_solve(-grad[:,None], self.chol).flatten()
        else:
            self.grad.copy_(grad)
            self.lower.copy_(lo)
            self.upper.copy_(hi)
            if self.graph is None:
                self._admm()
            else:
                self.graph.replay()
            full = self.solution
        cval = self.cmat @ full
        residual = torch.maximum(torch.maximum(lo-cval,cval-hi),torch.zeros_like(cval)).max()
        return full[:6]*U_SCALE, float(residual.item())


class FullChainController:
    def __init__(self, model_path, data_path, method, input_weight):
        self.model = json.loads(Path(model_path).read_text())
        self.method, self.input_weight = method, input_weight
        self.designs, self.bounds = {}, {}
        for name, mode in self.model['modes'].items():
            reports = [json.loads(p.read_text()) for p in Path(data_path).glob(name+'_d*_train/report.json')]
            if len(reports) != 3:
                raise RuntimeError('Training domain metadata missing for '+name)
            # Small declared interpolation tolerance; NOT derived from validation.
            self.bounds[name] = (np.min([r['actual_q_min'] for r in reports],axis=0)-.02,
                                 np.max([r['actual_q_max'] for r in reports],axis=0)+.02)
            if method != 'nominal':
                for n in (10,7):
                    self.designs[name,n] = PreviewDesign(mode,n,input_weight)
        self.reset()

    def reset(self):
        self.correction = tensor(np.zeros(18))

    def select_mode(self, q, gripper_open):
        candidates = []
        for name,(lo,hi) in self.bounds.items():
            # Closed fingers do not prove a grasp. Use loaded model only at its
            # measured posture with non-open request; otherwise conservative fallback.
            if name.startswith('empty') and gripper_open < .8:
                continue
            if name.startswith('held') and gripper_open >= .5:
                continue
            if np.all(q >= lo) and np.all(q <= hi):
                center = np.array(self.model['modes'][name]['center_q'])
                candidates.append((np.linalg.norm((q-center)/(hi-lo)),name))
        return min(candidates)[1] if candidates else None

    def command(self, q, v, references, gripper_open, n, queued_commands=None):
        q, v = np.asarray(q,dtype=float), np.asarray(v,dtype=float)
        mode = self.select_mode(q,gripper_open)
        refs = tensor(references)
        correction = self.correction
        residual, delayed_prediction = 0., 0
        if self.method != 'nominal' and mode is not None:
            design = self.designs[mode,n]
            center = design.center
            plant = torch.cat([tensor(q)-center,tensor(v)])
            if queued_commands is not None and len(queued_commands):
                m = self.model['modes'][mode]
                a,b,c = tensor(m['A']),tensor(m['B']),tensor(m['c'])
                for command in tensor(queued_commands):
                    plant = a@plant+b@(command-center)+c
                delayed_prediction = len(queued_commands)
            x = torch.cat([plant,correction])/tensor(SCALE)
            jerk, residual = design.solve(x,refs,self.method)
        else:
            # Stable critically damped return-to-zero for continuous handover.
            omega = 18.
            jerk = -omega**3*correction[:6]-3*omega**2*correction[6:12]-3*omega*correction[12:]
        # Intersect constraints at EVERY sent millisecond of the first block.
        t = tensor(np.arange(1,n+1,dtype=float)[:,None]*DT)
        p0,v0,a0 = correction[:6],correction[6:12],correction[12:]
        low, high = tensor(np.full(6,-30.)),tensor(np.full(6,30.))
        for base, coeff, bound in [(p0+t*v0+.5*t*t*a0,t**3/6,.015),
                                   (v0+t*a0,.5*t*t,.2),(a0.expand(n,6),t,2.)]:
            low = torch.maximum(low,((-bound-base)/coeff).max(dim=0).values)
            high = torch.minimum(high,((bound-base)/coeff).min(dim=0).values)
        qbase = refs[:n,:6]+p0+t*v0+.5*t*t*a0
        low = torch.maximum(low,((-tensor(LIMITS)-qbase)/(t**3/6)).max(dim=0).values)
        high = torch.minimum(high,((tensor(LIMITS)-qbase)/(t**3/6)).min(dim=0).values)
        infeasible = bool((low>high+1e-7).any().item())
        if infeasible:
            # Preserve continuity and record infeasibility. Such a configuration
            # is rejected at selection; never silently call this a hard guarantee.
            jerk = torch.clamp(jerk,-30.,30.)
        else:
            jerk = torch.maximum(low,torch.minimum(high,jerk))
        dp = p0+t*v0+.5*t*t*a0+(t**3/6)*jerk
        dv = v0+t*a0+.5*t*t*jerk
        da = a0+t*jerk
        self.correction = torch.cat([dp[-1],dv[-1],da[-1]])
        commands = refs[:n,:6]+dp
        diag = {'mode': mode, 'identified_feedback_active': mode is not None and self.method!='nominal',
                'fallback_reason': 'nominal_ablation' if self.method=='nominal' else ('outside_posture_or_load_domain' if mode is None else None),
                'mpc_normalized_constraint_residual': residual if self.method=='mpc' else None,
                'first_block_infeasible': infeasible, 'predicted_pending_delay_ms': delayed_prediction,
                'correction_end_q_rad': dp[-1].cpu().tolist(), 'correction_jerk_rad_s3': jerk.cpu().tolist()}
        return commands.cpu().numpy(), dv.cpu().numpy(), da.cpu().numpy(), diag
