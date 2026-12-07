"""Independent reference checks for the new lifted CUDA controller."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=os.environ.get('SMOLVLA_CUDA_ORDER','1')
import argparse
import json
import sys
from pathlib import Path
import numpy as np
import torch
from scipy.linalg import solve_discrete_are
from scipy.optimize import minimize, LinearConstraint
from controller import PreviewDesign, tensor, SCALE, HORIZON, augmented, lift

ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT.parent/'tools'))
from gpu_idle_guard import atomic_json, progress


def main(out):
    torch.set_num_threads(4)
    model=json.loads((ROOT/'results/full_chain_identification_20261207_fit_v2/model.json').read_text())
    results=[]
    rng=np.random.default_rng(2026120701)
    for name in ('empty_home','held25_lift'):
        for n in (10,7):
            d=PreviewDesign(model['modes'][name],n,.02)
            a,b=d.a.cpu().numpy(),d.b.cpu().numpy()
            from controller import Q_DIAG
            p=solve_discrete_are(a,b,np.diag(Q_DIAG),.02*np.eye(6))
            p_error=float(np.max(abs(p-d.p.cpu().numpy())))
            # Exact 1 ms recurrence against lifted, with changing references.
            state=tensor(rng.normal(size=30)*.01)
            u=tensor(rng.normal(size=6)*.1)
            features=tensor(rng.normal(size=(n,7))*.01)
            current=state.clone()
            for f in features:
                current=d.a1@current+d.b1@u+d.d1@f
            lifted=d.a@state+d.b@u+d.d@features.flatten()
            lift_error=float((current-lifted).abs().max().item())
            zero=tensor(np.zeros(30))
            ref=np.zeros((n*HORIZON,18))
            ref[:,:6]=model['modes'][name]['center_q']
            # Design identity: no affine force/reference -> first preview LQR
            # must equal infinite-horizon feedback K when terminal P is DARE.
            lqr_map=torch.cholesky_solve(-(d.linear@d.f),d.chol)[:6]
            gain_error=float((lqr_map+d.k).abs().max().item())
            # Bounded QP independent CPU optimizer; synthetic gradient ensures
            # nonzero and active input limits, while zero state is feasible.
            h=d.hess.cpu().numpy()
            c=d.cmat.cpu().numpy()
            gradient=rng.normal(size=HORIZON*6)*.025
            lower=-np.ones(c.shape[0]); upper=np.ones(c.shape[0])
            cpu=minimize(lambda z:.5*z@h@z+gradient@z,np.zeros(HORIZON*6),
                         jac=lambda z:h@z+gradient,method='SLSQP',
                         constraints=[LinearConstraint(c,lower,upper)],
                         options={'ftol':1e-11,'maxiter':1000})
            d.grad.copy_(tensor(gradient));d.lower.copy_(tensor(lower));d.upper.copy_(tensor(upper))
            d.graph.replay();torch.cuda.synchronize()
            gpu=d.solution.cpu().numpy()
            feasible=float(np.maximum(np.maximum(lower-c@gpu,c@gpu-upper),0).max())
            relative_gap=float(abs((.5*gpu@h@gpu+gradient@gpu)-cpu.fun)/max(1.,abs(cpu.fun)))
            row={'mode':name,'feedback_ms':n,'riccati_max_difference':p_error,
                 'lifted_recurrence_max_difference':lift_error,'preview_vs_infinite_lqr_gain_max_difference':gain_error,
                 'riccati_cuda':d.check,'cpu_qp_success':bool(cpu.success),'cpu_qp_message':str(cpu.message),
                 'mpc_constraint_residual':feasible,'mpc_objective_gap_absolute_normalized':relative_gap,
                 'mpc_solution_max_difference':float(abs(gpu-cpu.x).max())}
            row['passed']=p_error<1e-5 and lift_error<1e-12 and gain_error<1e-7 and bool(cpu.success) and feasible<2e-4 and relative_gap<2e-4
            results.append(row)
            atomic_json(out,{'completed':False,'results':results})
            print(json.dumps(row),flush=True)
            progress('independent design verification '+name+' '+str(n))
    atomic_json(out,{'completed':True,'passed':all(r['passed'] for r in results),'results':results,
                     'scope':'numerical controller design; no VLA trial or hardware performance claim'})
    if not all(r['passed'] for r in results):
        raise RuntimeError('Independent controller checks failed; do not run VLA evaluation')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    main(p.parse_args().output)
