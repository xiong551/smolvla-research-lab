"""Independent finite-difference checks of saved automatically timed paths."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=os.environ.get('SMOLVLA_CUDA_ORDER','1')
from pathlib import Path
import json,sys
import numpy as np
from planner import Kinematics,gpu
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT.parent/'viola_sim'));sys.path.insert(0,str(ROOT.parent/'tools'))
from kinematics import ViolaKinematics
from gpu_idle_guard import atomic_json


def main():
    p=ROOT/'results/staged_control_20261207_development_v9'
    info={r['substage']:r for r in json.loads((p/'transitions.json').read_text())}
    kin=Kinematics(.72);original=ViolaKinematics(.72)
    rng=np.random.default_rng(2026120740);q=rng.uniform(-.6,.6,(8,6))
    pose=kin.fk(gpu(q)).detach().cpu().numpy()
    fkerr=float(max(np.max(abs(pose[i]-original.fk(q[i]))) for i in range(len(q))))
    reports=[]
    for f in sorted(p.glob('reference_*.npz')):
        label=f.stem[len('reference_'):]
        r=np.load(f)['reference'];v_est=(r[2:,:6]-r[:-2,:6])/.002
        a_est=(r[2:,6:12]-r[:-2,6:12])/.002
        verr=float(abs(v_est-r[1:-1,6:12]).max());aerr=float(abs(a_est-r[1:-1,12:]).max())
        endv=float(abs(r[-1,6:12]).max());enda=float(abs(r[-1,12:]).max())
        limits=info[label]['limits']
        peaks={'v':float(abs(r[:,6:12]).max()),'a':float(abs(r[:,12:]).max()),
               'j':float(abs(np.diff(r[:,12:],axis=0)/.001).max())}
        straight=None
        if 'C2 quintic' in info[label].get('generator',''):
            ids=np.unique(np.r_[0,np.arange(9,len(r),10),len(r)-1]).astype(int)
            xyz=kin.fk(gpu(r[ids,:6])).detach().cpu().numpy()[:,:3,3]
            a,b=xyz[0],xyz[-1];direction=b-a
            fraction=np.clip((xyz-a)@direction/max(1e-12,direction@direction),0,1)
            straight=float(np.linalg.norm(xyz-a-fraction[:,None]*direction,axis=1).max())
        passed=verr<.0005 and aerr<.1 and endv<1e-7 and enda<1e-6 and peaks['v']<=limits['velocity']+1e-5 and peaks['a']<=limits['acceleration']+1e-4 and peaks['j']<=limits['jerk']+.01 and (straight is None or straight<.004)
        reports.append({'substage':label,'finite_difference_velocity_error':verr,'finite_difference_acceleration_error':aerr,
            'endpoint_velocity':endv,'endpoint_acceleration':enda,'reference_peaks':peaks,
            'maximum_cartesian_line_distance_m':straight,'passed':bool(passed)})
    result={'passed':fkerr<1e-10 and all(r['passed'] for r in reports),'GPU_vs_original_URDF_fk_max_error':fkerr,
            'trajectory_checks':reports,'scope':'recomputed saved reference trajectories; no additional task episode'}
    atomic_json(ROOT/'results/staged_control_20261207_trajectory_math_checks.json',result)
    print(json.dumps(result),flush=True)
    if not result['passed']:raise RuntimeError('Saved trajectory math check failed')


if __name__=='__main__':main()
