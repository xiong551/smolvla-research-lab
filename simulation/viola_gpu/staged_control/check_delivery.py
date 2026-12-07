"""Recompute results from saved numeric traces; no new episodes or charts."""
from pathlib import Path
import argparse,json,hashlib,sys
import numpy as np
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT.parent/'tools'))
from gpu_idle_guard import atomic_json


def check(directory):
    episode=json.loads((directory/'episode.json').read_text())
    rows=[json.loads(line) for line in (directory/'steps.jsonl').read_text().splitlines()]
    with np.load(directory/'dense_trace.npz') as dense:
        finite=all(np.isfinite(dense[k]).all() for k in dense.files)
        lengths=all(len(dense[k])==len(rows)*67 for k in dense.files)
        q=dense['qpos'][66::67,:6].astype(float)
        actual=np.array([r['observation']['q_rad'] for r in rows])
        qerror=float(np.max(abs(q-actual)))
        j=np.diff(q,n=3,axis=0)/.067**3
        jerk=float(np.sqrt(np.mean(j*j)))
        jerkerror=abs(jerk-episode['actual_15hz_motion']['joint_jerk_rms_rad_s3'])
        command_peak_velocity=float(np.abs(dense['planned_velocity_rad_s']).max())
        command_peak_acceleration=float(np.abs(dense['planned_acceleration_rad_s2']).max())
        command_peak_jerk=float(np.abs(np.diff(dense['planned_acceleration_rad_s2'],axis=0)/.001).max())
    blocks=[b for r in rows for b in r['controller']['controller_blocks']]
    phases=set(r['stage'] for r in rows)
    checks={'dense_finite':bool(finite),'dense_lengths':bool(lengths),'observations_match_dense':qerror<1e-7,
            'roughness_recalculation':jerkerror<1e-8,'original_success_matches':bool(rows[-1]['observation']['success'])==bool(episode['success']),
            'three_phases_present_if_success':not episode['success'] or phases=={'grasp','transfer','place'},
            'physical_grasp_verified_if_success':not episode['success'] or episode.get('grasp_verification',{}).get('passed',False),
            'no_correction_infeasibility':not any(b['first_block_infeasible'] for b in blocks),
            'command_velocity_within_total_limit':command_peak_velocity<=1.+1e-6,
            'command_acceleration_within_total_limit':command_peak_acceleration<=8.+1e-6,
            'command_jerk_within_total_limit':command_peak_jerk<=120.+1e-3,
            'all_blocks_LQR_if_requested':episode['specification']['method']!='lqr' or all(b['identified_feedback_active'] for b in blocks),
            'scope_explicit':episode['uses_VLA']==False and episode['object_ground_truth_used_for_control']==True and episode['real_robot_connected']==False}
    return {'combination_key':episode['combination_key'],'success':episode['success'],'checks':checks,'passed':all(checks.values()),
            'dense_pose_error':qerror,'roughness_recalculation_error':jerkerror,'phase_steps':episode['phase_steps'],
            'measured_command_peaks':{'velocity':command_peak_velocity,'acceleration':command_peak_acceleration,'jerk':command_peak_jerk},
            'LQR_active_fraction':sum(b['identified_feedback_active'] for b in blocks)/len(blocks),
            'source':str(directory),'steps_sha256':hashlib.sha256((directory/'steps.jsonl').read_bytes()).hexdigest()}


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--trials',type=Path,nargs='+',required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();results=[check(d) for d in a.trials]
    atomic_json(a.output,{'completed':True,'passed':all(r['passed'] for r in results),'results':results,'no_new_episodes':True})
    print(json.dumps(results))
