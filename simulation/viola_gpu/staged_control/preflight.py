import os
os.environ['CUDA_VISIBLE_DEVICES']=os.environ.get('SMOLVLA_CUDA_ORDER','1')
from pathlib import Path
import json,sys,time,argparse
import numpy as np
import torch
from planner import AutomaticPlanner,generate_segment,STAGE_LIMITS,gpu
from executor import PlannedSim
from physics import PathCollider,LocalLinearizer,ScheduledLQR
from routes import select_route
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT.parent/'tools'))
from gpu_idle_guard import atomic_json,progress


def main(out,plan_path=None,path_only=False):
    if out.exists():raise FileExistsError(out)
    out.mkdir(parents=True);torch.set_num_threads(4)
    scene=ROOT/'results/measured_scene_20261207_v1/scene'
    sim=PlannedSim(scene);obs=sim.reset(seed=2026120717);sim.prepare()
    planner=AutomaticPlanner(sim.cfg);collider=PathCollider(sim,planner.kin)
    cached=plan_path or (ROOT/'results/staged_control_20261207_plan_v2.json')
    plan=json.loads(cached.read_text())
    def notify(text):progress(text);print(text,flush=True)
    selected,candidate_checks=select_route(sim,planner,plan,collider,notify)
    atomic_json(out/'collision_checks.json',{'candidates':candidate_checks,'selected_route':selected,'scope':'planning diagnostics only; no complete model task trial'})
    if path_only:
        atomic_json(out/'report.json',{'completed':True,'passed':True,'selected_route':selected,'scope':'automatic route collision check only; reuse earlier LQR numeric checks'})
        print(json.dumps(selected),flush=True)
        return
    linearizer=LocalLinearizer(sim);model=linearizer.linearize(np.array(obs['q_rad']))
    controller=ScheduledLQR();controller.update(model,'grasp')
    atomic_json(out/'initial_local_model.json',{'model':model,'design_checks':controller.history[0]['design_checks']})
    goal=np.array(obs['q_rad']);goal[0]+=.03
    refs,_=generate_segment(obs['q_rad'],np.zeros(6),np.zeros(6),goal,STAGE_LIMITS['grasp'])
    refs=np.r_[refs,np.tile(np.r_[goal,np.zeros(12)],(1200,1))]
    trace=[]
    for k in range(12):
        obs,diag=sim.execute(refs[k*67:],1.,'grasp',controller,linearizer)
        trace.append({'step':k,'diagnostic':diag,'observation':sim.without_image(obs)})
    from scipy.linalg import solve_discrete_are
    checks={}
    for n in (10,7):
        design=controller.designs['current',n]
        q_diagonal=controller.history[-1]['Q_normalized']
        p=solve_discrete_are(design.a.cpu().numpy(),design.b.cpu().numpy(),np.diag(q_diagonal),.02*np.eye(6))
        checks[str(n)]={'scipy_riccati_max_difference':float(np.max(abs(p-design.p.cpu().numpy()))),
                        'closed_loop_spectral_radius':design.check['spectral_radius']}
    passed=all(r['scipy_riccati_max_difference']<1e-5 and r['closed_loop_spectral_radius']<1 for r in checks.values())
    atomic_json(out/'report.json',{'completed':True,'passed':passed,'local_gpu_lqr_ready':True,'initial_model':model,
        'independent_reference_checks':checks,
        'design_checks':controller.history[0]['design_checks'],'selected_route':selected,
        'closed_loop_diagnostic_rows':trace,'no_complete_VLA_episode':True})
    print(json.dumps({'local_lqr_ready':True,'selected_route':selected,
        'final_q':obs['q_rad']}),flush=True)
    if not passed:raise RuntimeError('Local LQR reference verification failed')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--plan',type=Path);p.add_argument('--path-only',action='store_true')
    a=p.parse_args();main(a.output,a.plan,a.path_only)
