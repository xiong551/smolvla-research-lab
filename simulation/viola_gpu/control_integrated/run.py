"""Frozen development grid and separately seeded paired validation, JSON only."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=os.environ.get('SMOLVLA_CUDA_ORDER','1')
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TOKENIZERS_PARALLELISM']='false'
os.environ.setdefault('OMP_NUM_THREADS','4')
import argparse
import copy
import fcntl
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time
from collections import Counter
import numpy as np
import torch
import warp as wp

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'classical_control'))
sys.path.insert(0,str(ROOT/'smooth_control'))
sys.path.insert(0,str(ROOT.parent/'tools'))
from controller import FullChainController,REFERENCE_LIMITS,CORRECTION_LIMITS,TOTAL_LIMITS,Q_DIAG,HORIZON
from executor import IntegratedSim
from execution import SmoothViolaSim
from controllers import PositionController
from diagnose import metrics
from gpu_sim import SOURCE
from gpu_idle_guard import atomic_json,progress

MODEL=ROOT/'results/full_chain_identification_20261207_fit_v2/model.json'
DATA=ROOT/'results/full_chain_identification_20261207_v4'
SCENE=ROOT/'results/measured_scene_20261207_v1/scene'
BASELINE=ROOT/'results/measured_scene_20261207_v1/model_trial_gpu1/episode.json'
GRID=[('nominal','nominal',.02),('lqr_r002','lqr',.02),('lqr_r008','lqr',.08),
      ('mpc_r002','mpc',.02),('mpc_r008','mpc',.08)]
DEV_SEED=2026120506
VALIDATION_SEEDS=[2026120711,2026120712,2026120713]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_hashes():
    return {str(p.relative_to(ROOT)):sha(p) for p in [HERE/'controller.py',HERE/'executor.py',
            ROOT/'gpu_sim.py',ROOT/'smooth_control/execution.py',MODEL]}


def specification(label,method,weight):
    baseline=json.loads(BASELINE.read_text())
    if label=='legacy':
        return baseline['model_id'],baseline['specification']
    spec=copy.deepcopy(baseline['specification'])
    spec['motion_generator']={'library':'ruckig','version':'0.12.2','reference_limits':REFERENCE_LIMITS,
        'correction_limits':CORRECTION_LIMITS,'total_analytic_command_limits':TOTAL_LIMITS,
        'servo_dt_seconds':.001,'target_velocities':'zero','synchronization':'Time',
        'input':'raw VLA target, then independent continuous model-based correction'}
    spec['identified_model_sha256']=sha(MODEL)
    spec['outer_controller']={'method':method,'system_id':json.loads(MODEL.read_text())['id'],
        'state':'actual q/v + correction q/v/a; scaled','Q_normalized':Q_DIAG.tolist(),
        'R_normalized':weight,'feedback_ms':[10,10,10,10,10,10,7],'preview_blocks':HORIZON,
        'preview':'current VLA target held; known cloned Ruckig states; no future VLA action oracle',
        'simulated_transport_delay_ms':0,'mode_domain':'training-only joint envelope plus 0.02rad tolerance',
        'load_gate':'open request >=0.8 permits empty model; held request <0.5 and held posture permits held model',
        'out_of_domain':'continuous critically damped correction return to zero, 18rad/s pole',
        'mpc_solver':'160 CUDA ADMM iterations, no warm start; first dense block projected for both methods',
        'source_sha256':source_hashes()}
    mid='EXP1-FULLCHAIN-'+method.upper()+'-'+hashlib.sha256(json.dumps(spec,sort_keys=True,separators=(',',':')).encode()).hexdigest()[:12]
    return mid,spec


def known_results():
    registry=json.loads((HERE/'seed-model-registry.snapshot.json').read_text(encoding='utf-8-sig'))
    prior={key:row.get('canonical_reference',{}) for key,row in registry['combinations'].items()}
    for p in (ROOT/'results').glob('**/episode.json'):
        row=json.loads(p.read_text())
        if row.get('completed') and row.get('combination_key'):
            prior.setdefault(row['combination_key'],{'source_file':str(p)})
    return prior


def build_control(method,weight):
    return FullChainController(MODEL,DATA,method,weight)


def dense_limits(dense):
    v=float(np.abs(dense['planned_velocity_rad_s']).max())
    a=float(np.abs(dense['planned_acceleration_rad_s2']).max())
    j=float(np.abs(np.diff(dense['planned_acceleration_rad_s2'],axis=0)/.001).max())
    return {'command_velocity_peak_rad_s':v,'command_acceleration_peak_rad_s2':a,'command_jerk_peak_rad_s3':j,
            'command_limits_passed':v<=1.+1e-6 and a<=8.+1e-6 and j<=120.+1e-3}


def diagnose(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    rows=[]
    for label,method,weight in GRID:
        delays=[0,20,67] if label=='mpc_r002' else [0]
        control=build_control(method,weight)
        sim=IntegratedSim(SCENE,control)
        for delay in delays:
            out=args.output/(label+'_delay'+str(delay));out.mkdir()
            sim.delay_ms=delay
            obs=sim.reset(seed=2026120702)
            sim.prepare_graph()
            center=np.array(control.model['modes']['empty_home']['center_q'])
            traces=[];diags=[];before=[];after=[];requests=[]
            started=time.perf_counter()
            for k in range(100):
                t=k*.067
                goal=center+.035*np.sin(2*np.pi*.35*t+np.arange(6)*.25)*np.minimum(t,1.)
                before.append(obs['q_rad'])
                obs=sim.step(goal,1.)
                traces.append(sim.last_dense);diags.extend(sim.last_diagnostics)
                after.append(obs['q_rad']);requests.append(goal)
                if k%25==0:
                    progress('execution diagnostic '+label+' delay'+str(delay)+' '+str(k))
            dense={key:np.concatenate([d[key] for d in traces]) for key in traces[0]}
            # Queue equality uses the actual command sequence; initial queue is
            # explicitly held at reset q, not a reconstructed oracle.
            sent=dense['command_q_rad'];applied=dense['applied_q_rad']
            expect=sent if delay==0 else np.concatenate([np.repeat(np.asarray(before[0])[None,:],delay,axis=0),sent])[:len(sent)]
            queue_error=float(np.max(abs(expect-applied)))
            tracking=float(np.sqrt(np.mean((dense['q_rad']-dense['reference_q_rad'])**2)))
            row={'label':label,'method':method,'input_weight':weight,'simulated_delay_ms':delay,
                 'completed':True,'wall_seconds':time.perf_counter()-started,'tracking_rmse_rad':tracking,
                 'queue_max_difference_rad':queue_error,'identified_feedback_fraction':np.mean([d['identified_feedback_active'] for d in diags]).item(),
                 'infeasible_blocks':sum(d['first_block_infeasible'] for d in diags),
                 'max_mpc_normalized_residual':max([d['mpc_normalized_constraint_residual'] or 0 for d in diags]),
                 **dense_limits(dense),'actual_15hz_motion':metrics(after,.067),
                 'scope':'fixed empty-home excitation diagnostic; not a VLA success-rate episode',
                 'model_design_checks':{str(key):value.check for key,value in control.designs.items()}}
            row['passed']=bool(row['command_limits_passed'] and queue_error<1e-6 and row['infeasible_blocks']==0 and np.isfinite(tracking))
            atomic_json(out/'report.json',row)
            (out/'blocks.jsonl').write_text(''.join(json.dumps(d)+'\n' for d in diags))
            np.savez_compressed(out/'dense_trace.npz',**dense,requested_q_rad=np.asarray(requests))
            rows.append(row);print(json.dumps(row),flush=True)
            atomic_json(args.output/'summary.json',{'completed':False,'runs':rows,'source_sha256':source_hashes()})
        del sim,control
    atomic_json(args.output/'summary.json',{'completed':True,'passed':all(r['passed'] for r in rows),
        'runs':rows,'source_sha256':source_hashes(),
        'scope':'fixed local empty excitation including synthetic delay; no new VLA combination keys'})


def trial(plan,sim,control,policy,out,scope):
    out.mkdir(parents=True)
    policy.reset();np.random.seed(plan['seed']);torch.manual_seed(plan['seed'])
    obs=sim.reset(seed=plan['seed']);sim.prepare_graph()
    initial=sim.without_image(obs)
    report={key:plan[key] for key in ('model_id','combination_key','seed','label','specification')}
    report.update(completed=False,success=False,control_steps=0,scope=scope,
                  object_ground_truth_used_for_control=False,real_robot_connected=False,weights_modified=False,
                  physical_gpu=int(os.environ['CUDA_VISIBLE_DEVICES']),
                  wall_timing_note='All current episodes omit frame saving. Historical baseline included frame I/O; use contemporary pairs for timing.',
                  initial_observation=initial)
    dense=[];positions=[];diags=[];predictions=0
    totals=Counter()
    started=time.perf_counter()
    try:
        with (out/'steps.jsonl').open('w') as f:
            for k in range(225):
                action=policy.select(obs)
                if plan['label']=='legacy':
                    command,diagnostic=control.command(obs['q_rad'],sim.d.qvel.numpy()[0,:6],action['q_rad'])
                    obs=sim.step(command,action['gripper_open'])
                    current=[diagnostic]
                    totals['controller']+=diagnostic['controller_wall_seconds']
                else:
                    obs=sim.step(action['q_rad'],action['gripper_open'])
                    current=sim.last_diagnostics
                    totals['controller']+=obs['controller_wall_seconds']
                diags.extend(current)
                predictions+=int(action['generates_chunk'])
                totals['model_pipeline']+=action['policy_pipeline_wall_seconds']
                for name in ('environment','physics','render','trajectory_planning'):
                    totals[name]+=obs.get(name+'_wall_seconds',0.)
                dense.append(sim.last_dense);positions.append(obs['q_rad'])
                f.write(json.dumps({'step':k+1,'action':action,'controller_blocks':current,
                                    'observation':sim.without_image(obs)})+'\n');f.flush()
                report['control_steps']=k+1
                if k%20==0:
                    progress('%s seed%s action%s'%(plan['label'],plan['seed'],k+1))
                    atomic_json(out.parent/'progress.json',{'label':plan['label'],'seed':plan['seed'],
                        'step':k+1,'ever_lifted':obs['ever_lifted'],'success':obs['success']})
                if obs['success']:
                    report.update(success=True,termination='success');break
                if obs['block']['xyz'][2]<.65:
                    report['termination']='block_left_table';break
            else:
                report['termination']='fixed_step_limit'
        torch.cuda.synchronize();wp.synchronize()
        report.update(completed=True,episode_wall_seconds=time.perf_counter()-started,
            simulated_episode_seconds=obs['sim_time']-initial['sim_time'],model_predictions=predictions,
            component_total_seconds=dict(totals),actual_15hz_motion=metrics(positions,.067),final_observation=sim.without_image(obs))
        combined={key:np.concatenate([d[key] for d in dense]) for key in dense[0]}
        report.update(dense_limits(combined))
        if plan['label']!='legacy':
            report.update(identified_feedback_blocks=sum(d['identified_feedback_active'] for d in diags),
                          feedback_blocks_total=len(diags),mode_blocks=dict(Counter(d['mode'] or 'fallback' for d in diags)),
                          constraint_infeasible_blocks=sum(d['first_block_infeasible'] for d in diags),
                          max_mpc_normalized_constraint_residual=max([d['mpc_normalized_constraint_residual'] or 0 for d in diags]))
            report['correction_peak_rad']=float(np.abs(combined['command_q_rad']-combined['reference_q_rad']).max())
        np.savez_compressed(out/'dense_trace.npz',**combined)
    except BaseException as exc:
        report['exception']={'type':type(exc).__name__,'message':str(exc)}
        raise
    finally:
        atomic_json(out/'episode.json',report)
        if report['completed']:
            (out/'episodes.jsonl').write_text(json.dumps(report,sort_keys=True)+'\n')
    print(json.dumps({k:report[k] for k in ('label','seed','success','control_steps','episode_wall_seconds','simulated_episode_seconds','actual_15hz_motion')}),flush=True)
    return report


def evaluate(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    check=json.loads(args.math_check.read_text())
    diagnostic=json.loads(args.diagnostic_check.read_text())
    if not check.get('passed') or not diagnostic.get('passed'):
        raise RuntimeError('Numerical/execution prerequisite failed')
    if diagnostic['source_sha256']!=source_hashes():
        raise RuntimeError('Execution verification is for a different controller version')
    prior=known_results()
    if args.stage=='development':
        requested=[(label,method,weight,DEV_SEED) for label,method,weight in GRID]
    else:
        choice=json.loads(args.selection.read_text())
        label,method,weight=choice['selected_label'],choice['method'],choice['input_weight']
        if label=='nominal':
            raise RuntimeError('No new model-based candidate qualified; do not claim model control improvement')
        requested=[row for seed in VALIDATION_SEEDS for row in [('legacy','lqr',.04,seed),(label,method,weight,seed)]]
    plans=[]
    baseline=json.loads(BASELINE.read_text())
    for field,path in [('scene_xml_sha256',SCENE/'scene.xml'),('scene_task_sha256',SCENE/'task.json'),
                       ('environment_dynamics_sha256',ROOT/'gpu_sim.py'),('mapping_sha256',SOURCE/'calibration.official_nominal.json')]:
        if baseline['specification'][field]!=sha(path):
            raise RuntimeError('Frozen condition changed: '+str(path))
    for label,method,weight,seed in requested:
        mid,spec=specification(label,method,weight)
        key=mid+'|'+str(seed)
        plans.append({'label':label,'method':method,'input_weight':weight,'seed':seed,'model_id':mid,
                      'specification':spec,'combination_key':key,'reused':key in prior,'prior':prior.get(key)})
    args.output.mkdir(parents=True)
    atomic_json(args.output/'preregistered.json',{'stage':args.stage,'plans':plans,'source_sha256':source_hashes(),
        'baseline_development_reused':str(BASELINE),'selection_rule':'success, hard command limits, no infeasible feedback blocks; then sim time and actual 15Hz jerk considered together',
        'validation_rule':'three seeds fixed before development, pair old baseline/candidate; all failures retained, no in-validation tuning',
        'current_frame_saving':False})
    for p in HERE.glob('*.py'):
        shutil.copyfile(p,args.output/('source_'+p.name))
    if torch.cuda.mem_get_info(0)[0]<4*2**30:
        raise RuntimeError('Other users protected: less than 4GiB free')
    sys.path.insert(0,str(SOURCE.parent/'src/lerobot-official/src'))
    from exp1_policy import ExperimentOnePolicy
    policy=ExperimentOnePolicy(SOURCE/'models/pretrained_model',SOURCE/'calibration.official_nominal.json',
                              SOURCE.parent/'models/smolvlm_config',device='cuda',allow_official_nominal=True)
    controllers={};sims={};reports=[]
    for plan in plans:
        label=plan['label']
        if plan['reused']:
            reports.append({'combination_key':plan['combination_key'],'reused':True,'prior':plan['prior']})
            continue
        # Query again immediately before a switch, to catch other work.
        if plan['combination_key'] in known_results():
            reports.append({'combination_key':plan['combination_key'],'reused':True});continue
        if label not in controllers:
            if label=='legacy':
                controllers[label]=PositionController(ROOT/'results/system_identification_v1/model.json','lqr')
                sims[label]=SmoothViolaSim(SCENE,{'velocity':1.,'acceleration':8.,'jerk':120.})
            else:
                controllers[label]=build_control(plan['method'],plan['input_weight'])
                sims[label]=IntegratedSim(SCENE,controllers[label])
        report=trial(plan,sims[label],controllers[label],policy,args.output/(str(plan['seed'])+'_'+label),args.stage)
        reports.append({'reused':False,'result':str(args.output/(str(plan['seed'])+'_'+label)/'episode.json'),**report})
        atomic_json(args.output/'summary.json',{'completed':False,'stage':args.stage,'runs':reports})
    atomic_json(args.output/'summary.json',{'completed':True,'stage':args.stage,'runs':reports,
        'source_sha256':source_hashes(),'scope':'simulation prototype, nominal motor calibration; not real-arm evidence'})
    progress('integrated controller '+args.stage+' complete')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--stage',choices=['diagnostic','development','validation'],required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--math-check',type=Path)
    p.add_argument('--diagnostic-check',type=Path)
    p.add_argument('--selection',type=Path)
    args=p.parse_args()
    torch.set_num_threads(4)
    with (ROOT/'results/gpu_evaluation.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.stage=='diagnostic':
            diagnose(args)
        else:
            evaluate(args)
