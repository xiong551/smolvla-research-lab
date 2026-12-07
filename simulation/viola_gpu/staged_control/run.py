"""Whole-task three-phase automatic planning with observable transition guards.

Simulator object state supplies the task goals. No VLA, policy checkpoint,
object attachment or forced object pose is used. Results are classical-control
simulation results, separately identified from the existing VLA experiments.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES']=os.environ.get('SMOLVLA_CUDA_ORDER','1')
from pathlib import Path
import argparse
from collections import Counter
import copy,fcntl,hashlib,json,math,sys,time
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from planner import AutomaticPlanner,generate_segment,STAGE_LIMITS,gpu
from executor import PlannedSim
from physics import PathCollider,LocalLinearizer,ScheduledLQR
from routes import select_route
from online_plan import loaded_transfer,release as plan_release
from cartesian import generate as generate_cartesian

HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path.insert(0,str(ROOT.parent/'tools'));sys.path.insert(0,str(ROOT/'smooth_control'))
from gpu_idle_guard import atomic_json,progress
from diagnose import metrics
SCENE=ROOT/'results/measured_scene_20261207_v1/scene'


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


class TaskFailure(RuntimeError):pass


def identity(method,weight_scale,jitter):
    files=[HERE/n for n in ['planner.py','physics.py','executor.py','routes.py','online_plan.py','cartesian.py','run.py']]
    files += [ROOT/'gpu_sim.py',ROOT/'control_integrated/controller.py',SCENE/'scene.xml',SCENE/'task.json']
    sources={str(p.relative_to(ROOT)):sha(p) for p in files}
    spec={'scope':'classical-control known-state GPU simulation; not a VLA result','method':method,
          'LQR_input_weight_scale':weight_scale,'LQR_phase_R':{'grasp':.02*weight_scale,'transfer':.08*weight_scale,'place':.04*weight_scale},
          'LQR_phase_position_weights':{'grasp':25.,'transfer':16.,'place':36.},
          'LQR_phase_velocity_weights':{'grasp':.10,'transfer':.08,'place':.12},
          'linearization':'central 1ms GPU finite differences at actual posture/contact state; 37 probe worlds; refresh at phase boundary, >0.16rad displacement, or every 6 observation steps (0.402 simulated seconds)',
          'limits_by_stage':STAGE_LIMITS,'position_correction_limit_rad':.015,'feedback_ms':[10,10,10,10,10,10,7],
          'correction_governor':{'target_limit_rad':.01,'absolute_limit_rad':.015,'velocity_rad_s':.08,'acceleration_rad_s2':1.,'jerk_rad_s3':20.,'backup':'previous fully feasible correction continuation'},
          'ik_joint_margin_rad':.02,
          'automatic_trajectory':'CUDA multi-start IK, geometry-based cell/height search, sampled full-mesh collision filtering, local Ruckig point-to-state',
          'jitter_xy_half_range_m':jitter,'environment_id':'viola_measured_20261207_outer_tray_and_camera_v1',
          'max_episode_sim_seconds':90,'source_sha256':sources,'real_robot':False,
          'gripper':'original force/friction and 0.04m/s continuous command ramp; no attachment',
          'transition':'actual pose/speed gates, physical contact grip and proof lift, released-and-settled final success',
          'reference_continuity':'carry previous nominal q/v/a across stages; measured q/v enter feedback and planning state; no reference jump to measured tracking error'}
    mid='VIOLA-AUTO3-'+method.upper()+'-'+hashlib.sha256(json.dumps(spec,sort_keys=True,separators=(',',':')).encode()).hexdigest()[:12]
    return mid,spec


def known():
    seen={}
    registry=HERE/'seed-model-registry.snapshot.json'
    if registry.exists():seen.update(json.loads(registry.read_text(encoding='utf-8-sig'))['combinations'])
    for p in (ROOT/'results').glob('**/episode.json'):
        r=json.loads(p.read_text())
        if r.get('completed') and r.get('combination_key'):seen.setdefault(r['combination_key'],str(p))
    return seen


class Task:
    def __init__(self,sim,planner,collider,linearizer,controller,out,report):
        self.sim=sim;self.planner=planner;self.collider=collider;self.linearizer=linearizer;self.controller=controller
        self.out=out;self.report=report;self.rows=[];self.dense=[];self.events=[];self.counter=0
        self.stream=(out/'steps.jsonl').open('w');self.held=None;self.phase='grasp'
        self.obs=sim.observation();self.nominal=np.r_[self.obs['q_rad'],np.zeros(12)]
        self.finger_geom={sim.mjm.body(n).geomadr[0] for n in ['link7_left','link7_right']}
        self.cube_geom=sim.mjm.geom('blue_block_block').id
        self.timings=Counter()

    def pose(self):
        return self.planner.kin.fk(gpu(self.obs['q_rad']))[0].detach().cpu().numpy()

    def contacts(self):
        n=int(self.sim.d.nacon.numpy()[0]);pairs=self.sim.d.contact.geom.numpy()[:n]
        dist=self.sim.d.contact.dist.numpy()[:n];touches=set()
        for pair,d in zip(pairs,dist):
            a,b=map(int,pair)
            if d<=.0002 and self.cube_geom in (a,b):
                other=b if a==self.cube_geom else a
                if other in self.finger_geom:touches.add(other)
        return len(touches)

    def step(self,refs,grip,tag):
        if self.counter*.067>=90:raise TaskFailure('90 second task budget exceeded')
        obs,diag=self.sim.execute(refs,grip,self.phase,self.controller,self.linearizer)
        self.obs=obs;self.counter+=1;self.nominal=self.sim.last_dense['reference'][-1].copy()
        for name in ('physics_wall_seconds','controller_wall_seconds','environment_wall_seconds'):
            self.timings[name]+=diag[name]
        row={'step':self.counter,'stage':self.phase,'substage':tag,'controller':diag,'finger_contact_count':self.contacts(),
             'observation':self.sim.without_image(obs)}
        self.rows.append(row);self.dense.append(self.sim.last_dense)
        self.stream.write(json.dumps(row)+'\n');self.stream.flush()
        if self.counter%15==1:
            progress('automatic '+self.phase+' '+tag+' step'+str(self.counter))
            atomic_json(self.out/'progress.json',{'stage':self.phase,'substage':tag,'step':self.counter,
                'cube_xyz':obs['block']['xyz'],'ever_lifted':obs['ever_lifted'],'finger_contacts':row['finger_contact_count']})
        if obs['block']['xyz'][2]<self.sim.cfg['table_top']-.04:raise TaskFailure('cube left table')
        if not np.isfinite(self.sim.last_dense['qpos']).all():raise TaskFailure('non-finite physics')
        if self.held is not None and self.phase=='transfer':
            pose=self.pose();expected=pose[:3,3]+pose[:3,:3]@self.held[0]
            slip=float(np.linalg.norm(np.array(obs['block']['xyz'])-expected))
            if slip>.03:raise TaskFailure('payload slip during transfer: %.4fm'%slip)
        return obs

    def dwell(self,grip,seconds,tag):
        ref=np.tile(np.r_[self.nominal[:6],np.zeros(12)],(227,1))
        for _ in range(math.ceil(seconds/.067)):self.step(ref,grip,tag)

    def move(self,goal,grip,tag,validate=True):
        goal=np.asarray(goal);actual_start=self.obs['q_rad'];v=self.sim.d.qvel.numpy()[0,:6].astype(float)
        if tag in ('descend','proof_lift','lift_clearance','transfer_to_cell','descend_to_release','withdraw_up'):
            try:refs,info=generate_cartesian(self.planner.kin,self.nominal[:6],goal,STAGE_LIMITS[self.phase])
            except ValueError as e:raise TaskFailure(str(e))
        else:refs,info=generate_segment(self.nominal[:6],self.nominal[6:12],self.nominal[12:],goal,STAGE_LIMITS[self.phase])
        info.update(actual_start_q=actual_start,actual_start_velocity=v.tolist(),stage=self.phase,substage=tag)
        pathcheck=None
        if validate:
            predictedfingers=self.obs['finger_q_m']
            pathcheck=self.collider.check(refs,predictedfingers,self.obs['block']['xyz'],self.obs['block']['quat_xyzw'],
                                           self.held,allow_floor=(self.phase=='place'))
            if not pathcheck['passed']:
                atomic_json(self.out/('rejected_'+tag+'.json'),pathcheck)
                raise TaskFailure('automatic segment rejected for collision: '+tag+' '+json.dumps(pathcheck['penetrations'][:2]))
        np.savez_compressed(self.out/('reference_'+tag+'.npz'),reference=refs)
        info['collision_check']=pathcheck
        targetpose=self.planner.kin.fk(gpu(goal))[0].detach().cpu().numpy()
        padded=np.r_[refs,np.tile(np.r_[goal,np.zeros(12)],(2500,1))]
        stable=0;startstep=self.counter
        # Planned travel plus at most 2 simulated seconds to settle, judged by feedback.
        maxblocks=math.ceil(len(refs)/67)+30
        for k in range(maxblocks):
            self.step(padded[k*67:],grip,tag)
            poserr=float(np.linalg.norm(self.pose()[:3,3]-targetpose[:3,3]))
            speed=float(np.max(abs(self.sim.d.qvel.numpy()[0,:6])))
            reached=poserr<.004 and speed<.06 and k*67>=len(refs)-67
            stable=stable+1 if reached else 0
            if stable>=3:break
        else:raise TaskFailure('feedback did not settle at '+tag+' poserr%.4f speed%.3f'%(poserr,speed))
        info.update(actual_end_q=self.obs['q_rad'],actual_end_tcp=self.pose()[:3,3].tolist(),
                    actual_tcp_goal_error_m=poserr,actual_speed_max=speed,steps=self.counter-startstep,
                    transition='within 4mm and <0.06rad/s for 3 observations')
        self.events.append(info);atomic_json(self.out/'transitions.json',self.events)
        return self.obs

    def ik(self,xyz,rotation):
        r=self.planner.kin.solve(xyz,rotation,self.obs['q_rad'],multistart=6,iterations=450)
        if r['position_error_m'][0]>.003 or r['orientation_error_rad'][0]>.15:
            raise TaskFailure('automatic online IK failed at '+str(xyz))
        return r['q'][0]

    def execute(self,route):
        c=copy.deepcopy(route);rotation=np.array(c['grasp_rotation']);grasp=np.array(c['grasp_q'])
        lift,preplace,release=np.array(c['waypoint_q'])
        cube_initial=np.array(self.obs['block']['xyz'])
        self.move(lift,1.,'approach')
        cube_now=np.array(self.obs['block']['xyz'])
        if np.linalg.norm(cube_now[:2]-cube_initial[:2])>.003:
            point=np.array(c['grasp_xyz']);point[:2]=cube_now[:2]
            grasp=self.ik(point,rotation)
        self.move(grasp,1.,'descend')
        self.controller.phase=None
        self.dwell(0.,1.25,'close_and_check')
        if self.contacts()<2:raise TaskFailure('both fingertips did not contact cube after close')
        before=np.array(self.obs['block']['xyz'])
        # Provisional rigid transform is ONLY for collision prediction while
        # testing the grasp. Physics remains unconstrained; proof lift below
        # must still show real suspension and both fingertip contacts.
        contact_pose=self.pose()
        self.held=(contact_pose[:3,:3].T@(before-contact_pose[:3,3]),
                   contact_pose[:3,:3].T@Rotation.from_quat(self.obs['block']['quat_xyzw']).as_matrix())
        proof=self.pose()[:3,3].copy();proof[2]+=self.sim.cfg['cube_size_m']
        self.move(self.ik(proof,rotation),0.,'proof_lift')
        self.dwell(0.,.268,'proof_hold')
        rise=float(self.obs['block']['xyz'][2]-before[2])
        self.report['grasp_verification']={'proof_lift_m':rise,'finger_contacts':self.contacts(),
            'physical_contacts_only':True,'object_attachment':False,'passed':rise>.018 and self.contacts()==2}
        if not self.report['grasp_verification']['passed']:raise TaskFailure('physical grasp verification failed')
        pose=self.pose();cube=np.array(self.obs['block']['xyz']);r_cube=Rotation.from_quat(self.obs['block']['quat_xyzw']).as_matrix()
        self.held=(pose[:3,:3].T@(cube-pose[:3,3]),pose[:3,:3].T@r_cube)
        self.phase='transfer'
        try:
            c,loaded_plan=loaded_transfer(self,c)
        except ValueError as e:raise TaskFailure(str(e))
        atomic_json(self.out/'loaded_automatic_plan.json',loaded_plan)
        self.report['selected_cell']=c['cell']
        lift=np.array(c['q_lift_loaded']);preplace=np.array(c['q_preplace_loaded'])
        self.move(lift,0.,'lift_clearance')
        self.move(preplace,0.,'transfer_to_cell')
        # Recompute the release goal from the ACTUAL grasp offset. The selected
        # route height is retained; no hand-entered q trajectory is introduced.
        self.phase='place'
        try:
            release,release_plan=plan_release(self,c)
        except ValueError as e:raise TaskFailure(str(e))
        atomic_json(self.out/'release_automatic_plan.json',release_plan)
        self.move(release,0.,'descend_to_release')
        self.dwell(1.,1.0,'release')
        self.held=None
        self.move(preplace,1.,'withdraw_up')
        self.move(np.array(self.sim.cfg['home_q_rad']),1.,'withdraw_home')
        self.dwell(1.,.804,'settle')
        if not self.obs['success']:raise TaskFailure('released object did not satisfy original placement checker')
        self.report.update(success=True,termination='original_environment_success_after_grasp_transfer_place')

    def close(self):self.stream.close()


def run(args):
    if args.output.exists():raise FileExistsError(args.output)
    mid,spec=identity(args.method,args.weight_scale,args.jitter);key=mid+'|'+str(args.seed)
    previous=known()
    if key in previous:
        print(json.dumps({'reused':True,'combination_key':key,'prior':previous[key]}));return
    args.output.mkdir(parents=True)
    atomic_json(args.output/'preregistered.json',{'model_id':mid,'combination_key':key,'seed':args.seed,
                'specification':spec,'all_failures_retained':True,'stage':'development' if args.jitter==0 else 'fixed_configuration_layout_validation'})
    for p in HERE.glob('*.py'):(args.output/('source_'+p.name)).write_bytes(p.read_bytes())
    torch.set_num_threads(4)
    if torch.cuda.mem_get_info(0)[0]<5*2**30:raise RuntimeError('Insufficient free GPU; other users protected')
    sim=PlannedSim(SCENE)
    cfg=sim.cfg;rng=np.random.default_rng(args.seed)
    xyz=np.array(cfg['cube_start_xyz']);xyz[:2]+=rng.uniform(-args.jitter,args.jitter,2)
    obs=sim.reset(seed=args.seed,xyz=xyz);sim.prepare()
    planner=AutomaticPlanner(cfg);collider=PathCollider(sim,planner.kin);linearizer=LocalLinearizer(sim)
    planning_start=time.perf_counter()
    if args.plan is not None:
        plan=json.loads(args.plan.read_text())
        if np.linalg.norm(np.array(plan['cube_xyz'])-obs['block']['xyz'])>.0001:raise RuntimeError('Cached plan has different object initial state')
    else:plan=planner.plan(obs['q_rad'],obs['block']['xyz'])
    atomic_json(args.output/'automatic_plan.json',plan)
    def notify(message):progress(message);print(message,flush=True)
    if args.route is not None:
        prior_route=json.loads(args.route.read_text())
        route=prior_route['selected_route'];checks=prior_route['candidates']
        if not any(r.get('selected') for r in checks):raise RuntimeError('Cached route lacks a collision-selected candidate')
    else:
        route,checks=select_route(sim,planner,plan,collider,notify)
    atomic_json(args.output/'route_selection.json',{'selected':route,'candidates':checks})
    planning_seconds=time.perf_counter()-planning_start
    controller=ScheduledLQR(args.method,args.weight_scale)
    report={'model_id':mid,'combination_key':key,'seed':args.seed,'specification':spec,'completed':False,'success':False,
            'control_steps':0,'scope':'known-state classical whole-task simulation','initial_observation':sim.without_image(obs),
            'planning_and_route_check_wall_seconds':planning_seconds,'uses_VLA':False,'weights_modified':False,
            'precomputed_geometry_plan_reused':args.plan is not None,'precomputed_collision_route_reused':args.route is not None,
            'precomputed_ik_wall_seconds':plan['planning_wall_seconds'] if args.plan is not None else None,
            'object_ground_truth_used_for_control':True,'real_robot_connected':False,'object_attached':False,
            'selected_cell':route['cell'],'physical_gpu':int(os.environ['CUDA_VISIBLE_DEVICES']),
            'timing_scope':'planning separate from task; GPU derivative probes and gain design included in task wall time'}
    task=Task(sim,planner,collider,linearizer,controller,args.output,report)
    started=time.perf_counter()
    try:
        task.execute(route)
        report['completed']=True
    except TaskFailure as e:
        report.update(completed=True,success=False,termination=str(e))
    except BaseException as e:
        report.update(exception={'type':type(e).__name__,'message':str(e)})
        raise
    finally:
        task.close()
        report.update(control_steps=task.counter,episode_wall_seconds=time.perf_counter()-started,
            simulated_episode_seconds=task.counter*.067,final_observation=sim.without_image(task.obs),
            phase_steps=dict(Counter(r['stage'] for r in task.rows)),component_total_seconds=dict(task.timings),
            local_model_count=len(controller.history),successful_phase_transitions=task.events)
        atomic_json(args.output/'local_models.json',controller.history)
        if task.rows:
            report['actual_15hz_motion']=metrics([r['observation']['q_rad'] for r in task.rows],.067)
            dense={k:np.concatenate([d[k] for d in task.dense]) for k in task.dense[0]}
            np.savez_compressed(args.output/'dense_trace.npz',**dense)
            blocks=[b for r in task.rows for b in r['controller']['controller_blocks']]
            report['identified_feedback_blocks']=sum(b['identified_feedback_active'] for b in blocks)
            report['feedback_blocks_total']=len(blocks)
            report['constraint_infeasible_blocks']=sum(b['first_block_infeasible'] for b in blocks)
            report['command_peaks']={'velocity_rad_s':float(np.abs(dense['planned_velocity_rad_s']).max()),
                'acceleration_rad_s2':float(np.abs(dense['planned_acceleration_rad_s2']).max()),
                'jerk_rad_s3':float(np.abs(np.diff(dense['planned_acceleration_rad_s2'],axis=0)/.001).max())}
        atomic_json(args.output/'episode.json',report)
        if report['completed']:(args.output/'episodes.jsonl').write_text(json.dumps(report,sort_keys=True)+'\n')
        print(json.dumps({k:report.get(k) for k in ['model_id','combination_key','completed','success','termination','control_steps',
            'episode_wall_seconds','simulated_episode_seconds','phase_steps','local_model_count','identified_feedback_blocks',
            'feedback_blocks_total','constraint_infeasible_blocks','command_peaks']}),flush=True)
    progress('automatic three-stage trial complete')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--method',choices=['lqr','nominal'],default='lqr')
    p.add_argument('--weight-scale',type=float,default=1.);p.add_argument('--seed',type=int,default=2026120718)
    p.add_argument('--jitter',type=float,default=0.);p.add_argument('--output',type=Path,required=True);p.add_argument('--plan',type=Path);p.add_argument('--route',type=Path)
    args=p.parse_args()
    with (ROOT/'results/gpu_evaluation.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);run(args)
