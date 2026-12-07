"""Re-evaluate one saved planning query, without executing a task again."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=os.environ.get('SMOLVLA_CUDA_ORDER','1')
from pathlib import Path
import json,sys,time
from types import SimpleNamespace
import numpy as np
from scipy.spatial.transform import Rotation
from planner import AutomaticPlanner,gpu
from executor import PlannedSim
from physics import PathCollider
from online_plan import release
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT.parent/'tools'))
from gpu_idle_guard import atomic_json


def main():
    p=ROOT/'results/staged_control_20261207_development_v9'
    rows=[json.loads(s) for s in (p/'steps.jsonl').read_text().splitlines()]
    finaltransfer=max(i for i,r in enumerate(rows) if r['stage']=='transfer')
    finalgrasp=max(i for i,r in enumerate(rows) if r['stage']=='grasp')
    with np.load(p/'dense_trace.npz') as data:
        q=data['qpos'][(finaltransfer+1)*67-1].copy();v=data['qvel'][(finaltransfer+1)*67-1].copy()
        nominal=data['reference'][(finaltransfer+1)*67-1].copy()
    sim=PlannedSim(ROOT/'results/measured_scene_20261207_v1/scene');sim.reset(seed=2026120718)
    sim.d.qpos.assign(q[None,:]);sim.d.qvel.assign(v[None,:])
    planner=AutomaticPlanner(sim.cfg);collider=PathCollider(sim,planner.kin)
    g=rows[finalgrasp]['observation'];pose=planner.kin.fk(gpu(g['q_rad']))[0].detach().cpu().numpy()
    held=(pose[:3,:3].T@(np.array(g['block']['xyz'])-pose[:3,3]),
          pose[:3,:3].T@Rotation.from_quat(g['block']['quat_xyzw']).as_matrix())
    obs=rows[finaltransfer]['observation']
    task=SimpleNamespace(sim=sim,planner=planner,collider=collider,obs=obs,nominal=nominal,held=held,
        pose=lambda:planner.kin.fk(gpu(obs['q_rad']))[0].detach().cpu().numpy())
    route=json.loads((p/'loaded_automatic_plan.json').read_text())['selected']
    expected=json.loads((p/'release_automatic_plan.json').read_text())
    begin=time.perf_counter();goal,actual=release(task,route)
    elapsed=time.perf_counter()-begin
    reference_goal=next(e['goal_q'] for e in json.loads((p/'transitions.json').read_text()) if e['substage']=='descend_to_release')
    delta=float(np.max(abs(goal-np.array(reference_goal))))
    xyz_delta=float(np.max(abs(np.array(expected['selected_tcp_xyz'])-actual['selected_tcp_xyz'])))
    report={'passed':delta<1e-7 and xyz_delta<1e-8,'goal_joint_difference_rad':delta,'goal_position_difference_m':xyz_delta,
        'planning_query_wall_seconds':elapsed,'scope':'same saved state query; no new control episode or retest',
        'source_task':str(p),'optimized_plan':actual}
    atomic_json(ROOT/'results/staged_control_20261207_release_reordering_check.json',report)
    print(json.dumps({k:v for k,v in report.items() if k!='optimized_plan'}),flush=True)
    if not report['passed']:raise RuntimeError('Release reordering changed selected endpoint')


if __name__=='__main__':main()
