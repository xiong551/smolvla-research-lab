"""Local automatic grasp/placement and jerk-limited planning, CUDA IK.

Task geometry is supplied explicitly. No fixed joint waypoints or trajectory
from a successful policy run are used. This is a classical control experiment,
not a VLA perception benchmark. Ruckig Community point-to-state is local.
"""
import json
import math
from pathlib import Path
import sys
import time
import xml.etree.ElementTree as ET
import numpy as np
import torch
import ruckig
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parent.parent
SOURCE=ROOT.parent/'viola_sim'
DT=.001
JOINT_LIMITS=np.array([2.27,1.57,1.57,2.27,1.57,2.27])
STAGE_LIMITS={'grasp':{'velocity':.45,'acceleration':3.,'jerk':45.},
              'transfer':{'velocity':.65,'acceleration':4.,'jerk':60.},
              'place':{'velocity':.35,'acceleration':2.,'jerk':30.}}


def gpu(x):
    if isinstance(x,list):x=np.asarray(x)
    return torch.as_tensor(x,device='cuda:0',dtype=torch.float64)


class Kinematics:
    def __init__(self,table_top):
        robot=ET.parse(SOURCE/'vendor/viola_gazebo/urdf/viola_gazebo.urdf').getroot()
        self.origins=[];self.cross=[]
        for i in range(1,7):
            joint=robot.find("joint[@name='joint%d']"%i)
            origin=joint.find('origin');rpy=[float(x) for x in origin.get('rpy').split()]
            t=np.eye(4);t[:3,:3]=Rotation.from_euler('xyz',rpy).as_matrix()
            t[:3,3]=[float(x) for x in origin.get('xyz').split()]
            axis=np.array([float(x) for x in joint.find('axis').get('xyz').split()]);axis/=np.linalg.norm(axis)
            a,b,c=axis
            self.origins.append(gpu(t))
            self.cross.append(gpu([[0,-c,b],[c,0,-a],[-b,a,0]]))
        self.base=gpu(np.eye(4));self.base[2,3]=table_top
        self.tcp=gpu(np.eye(4));self.tcp[:3,3]=gpu([0,.01009,.005])
        self.limits=gpu(JOINT_LIMITS)

    def fk(self,q):
        if q.ndim==1:q=q[None,:]
        result=self.base.expand(len(q),4,4)
        eye=torch.eye(3,device='cuda:0',dtype=torch.float64)
        for i,(origin,k) in enumerate(zip(self.origins,self.cross)):
            angle=q[:,i,None,None]
            rot=eye+torch.sin(angle)*k+(1-torch.cos(angle))*(k@k)
            t=torch.zeros((len(q),4,4),device='cuda:0',dtype=torch.float64)
            t[:,:3,:3]=rot;t[:,3,3]=1.
            result=result@origin@t
        return result@self.tcp

    def solve(self,xyz,rotation,initial,multistart=12,iterations=450):
        xyz=gpu(xyz);rotation=gpu(rotation)
        if xyz.ndim==1:xyz=xyz[None,:]
        if rotation.ndim==2:rotation=rotation[None,:,:].expand(len(xyz),3,3)
        initial=gpu(initial)
        if initial.ndim==1:initial=initial[None,:].expand(len(xyz),6)
        count=len(xyz)
        generator=torch.Generator(device='cuda:0');generator.manual_seed(2026120717)
        starts=initial[:,None,:].repeat(1,multistart,1)
        starts[:,1:]+=torch.randn((count,multistart-1,6),generator=generator,device='cuda:0',dtype=torch.float64)*.7
        if multistart>=4:
            starts[:,1]=gpu([0,-.5,.6,0,.5,0]);starts[:,2]=gpu([0,.5,-.6,0,-.5,0])
            starts[:,3]=gpu([0,0,-.4,0,1.4,1.3])
        q=torch.nn.Parameter(torch.maximum(-self.limits+.0001,torch.minimum(self.limits-.0001,starts.reshape(-1,6))))
        targetxyz=xyz[:,None,:].expand(count,multistart,3).reshape(-1,3)
        targetr=rotation[:,None,:,:].expand(count,multistart,3,3).reshape(-1,3,3)
        anchor=initial[:,None,:].expand(count,multistart,6).reshape(-1,6)
        optimizer=torch.optim.Adam([q],lr=.055)
        for k in range(iterations):
            optimizer.zero_grad(set_to_none=True)
            pose=self.fk(q)
            per=((pose[:,:3,3]-targetxyz)*120).square().sum(1)+((pose[:,:3,:3]-targetr)*1.8).square().sum((1,2))+.0001*(q-anchor).square().sum(1)
            per.sum().backward();optimizer.step()
            with torch.no_grad():q.clamp_(-self.limits+.02,self.limits-.02)
            if k==iterations*2//3:
                optimizer.param_groups[0]['lr']=.012
        with torch.no_grad():
            pose=self.fk(q)
            poserr=(pose[:,:3,3]-targetxyz).norm(dim=1)
            orientation=pose[:,:3,:3].transpose(1,2)@targetr
            angle=torch.acos(torch.clamp((orientation.diagonal(dim1=1,dim2=2).sum(1)-1)/2,-1,1))
            score=(poserr*120).square()+angle.square()*6+.0001*(q-anchor).square().sum(1)
            score=score.reshape(count,multistart)
            chosen=score.argmin(1)+torch.arange(count,device='cuda:0')*multistart
            return {'q':q[chosen].cpu().numpy(),'position_error_m':poserr[chosen].cpu().numpy(),
                    'orientation_error_rad':angle[chosen].cpu().numpy(),'score':score.min(1).values.cpu().numpy(),
                    'pose':pose[chosen].cpu().numpy()}


def cells(cfg):
    center=np.array(cfg['box_center_xy']);inner=np.array(cfg['box_inner_xy_m'])
    axis=int(cfg['box_partition_axis']);number=int(cfg['box_compartments']);t=cfg['box_partition_thickness_m']
    width=(inner[axis]-(number-1)*t)/number
    result=[]
    for i in range(number):
        lo=center-inner/2;hi=center+inner/2
        lo[axis]=center[axis]-inner[axis]/2+i*(width+t);hi[axis]=lo[axis]+width
        margin=cfg['cube_size_m']/2+.005
        result.append({'index':i,'low':lo,'high':hi,'allowed_low':lo+margin,'allowed_high':hi-margin,
                       'center':(lo+hi)/2})
    return result


def generate_segment(q,v,a,goal,limits,target_velocity=None):
    inp=ruckig.InputParameter(6);traj=ruckig.Trajectory(6)
    inp.current_position=np.asarray(q).tolist();inp.current_velocity=np.asarray(v).tolist()
    inp.current_acceleration=np.asarray(a).tolist();inp.target_position=np.asarray(goal).tolist()
    inp.target_velocity=([0.]*6 if target_velocity is None else list(target_velocity));inp.target_acceleration=[0.]*6
    inp.max_velocity=[limits['velocity']]*6;inp.max_acceleration=[limits['acceleration']]*6;inp.max_jerk=[limits['jerk']]*6
    inp.synchronization=ruckig.Synchronization.Time
    result=ruckig.Ruckig(6).calculate(inp,traj)
    if result<0:raise RuntimeError('Ruckig point-to-state failed '+str(result))
    n=max(10,int(math.ceil(traj.duration/DT)))
    rows=[]
    for i in range(n):
        p,speed,acc=traj.at_time(min((i+1)*DT,traj.duration))
        rows.append(p+speed+acc)
    data=np.array(rows,dtype=float)
    return data,{'duration_seconds':n*DT,'ruckig_minimum_duration_seconds':traj.duration,
                 'limits':limits,'initial_q':list(q),'initial_v':list(v),'initial_a':list(a),
                 'goal_q':list(goal),'goal_v':inp.target_velocity,'goal_a':[0.]*6}


class AutomaticPlanner:
    def __init__(self,cfg):
        self.cfg=cfg;self.kin=Kinematics(cfg['table_top'])

    def plan(self,q,cube_xyz):
        started=time.perf_counter();cfg=self.cfg;cube=np.array(cube_xyz)
        # Search grasp orientation jointly with an accessible placement cell.
        rotations=[];labels=[]
        for yaw in (0.,math.pi/2,-math.pi/2,math.pi):
            for tilt in (-.2,-.4,-.6):
                rotations.append(Rotation.from_euler('z',yaw).as_matrix()@Rotation.from_euler('y',tilt).as_matrix()@Rotation.from_euler('x',math.pi).as_matrix())
                labels.append({'yaw_rad':yaw,'tilt_rad':tilt})
        orientation_choices=rotations.copy();orientation_labels=labels.copy()
        rotations=[];labels=[];grasp_xyz=[]
        for height_offset in (0.,cfg['cube_size_m']*.125,cfg['cube_size_m']*.25,cfg['cube_size_m']*.375,cfg['cube_size_m']*.5):
            for rotation,label in zip(orientation_choices,orientation_labels):
                rotations.append(rotation);labels.append({**label,'height_offset_m':height_offset})
                point=cube.copy();point[2]+=height_offset;grasp_xyz.append(point)
        grasp=self.kin.solve(np.asarray(grasp_xyz),np.asarray(rotations),q,multistart=12)
        candidates=[]
        rim=cfg['table_top']+cfg['box_outer_size_m'][2]
        lift_z=rim+cfg['cube_size_m']/2+.012
        for i in range(len(rotations)):
            if grasp['position_error_m'][i]>.003 or grasp['orientation_error_rad'][i]>.12:continue
            for cell in cells(cfg):
                # Center of free cell gives symmetric jaw/wall clearance. Cell
                # choice is automatic; no hand-written release coordinate.
              for x_fraction in (0.,.5,1.):
                xy=cell['center'].copy()
                xy[0]=cell['allowed_low'][0]+.003+x_fraction*(cell['allowed_high'][0]-cell['allowed_low'][0]-.006)
                candidates.append({'orientation_index':i,'cell':cell['index'],'target_xy':xy.tolist(),
                    'grasp_q':grasp['q'][i].tolist(),'grasp_rotation':grasp['pose'][i,:3,:3].tolist(),
                    'grasp_xyz':np.asarray(grasp_xyz[i]).tolist(),
                    'orientation':labels[i],'grasp_position_error_m':float(grasp['position_error_m'][i]),
                    'lift_xyz':[cube[0],cube[1],lift_z],'preplace_xyz':[xy[0],xy[1],lift_z],
                    'release_xyz':[xy[0],xy[1],cfg['table_top']+cfg['box_wall_thickness_m']+cfg['cube_size_m']/2+.005]})
        if not candidates:
            raise RuntimeError('No reachable grasp orientation: '+json.dumps({'position_error':grasp['position_error_m'].tolist(),'rotation_error':grasp['orientation_error_rad'].tolist()}))
        allxyz=[];allrot=[];initial=[]
        for c in candidates:
            for name in ('lift_xyz','preplace_xyz','release_xyz'):
                allxyz.append(c[name]);allrot.append(c['grasp_rotation']);initial.append(c['grasp_q'])
        solved=self.kin.solve(allxyz,allrot,initial,multistart=6,iterations=550)
        feasible=[]
        for i,c in enumerate(candidates):
            ids=slice(i*3,i*3+3)
            c['waypoint_position_errors_m']=solved['position_error_m'][ids].tolist()
            c['waypoint_orientation_errors_rad']=solved['orientation_error_rad'][ids].tolist()
            c['waypoint_q']=solved['q'][ids].tolist()
            if max(c['waypoint_position_errors_m'])>.003 or max(c['waypoint_orientation_errors_rad'])>.15:continue
            chain=np.array([q,c['grasp_q'],*c['waypoint_q']])
            c['cost']=float(np.abs(np.diff(chain,axis=0)).sum()+3*max(c['waypoint_orientation_errors_rad'])+2*abs(c['orientation']['tilt_rad'])+.1*np.linalg.norm(np.array(c['target_xy'])-cube[:2]))
            feasible.append(c)
        if not feasible:
            raise RuntimeError('No continuous orientation candidate reaches lift/placement: '+json.dumps(candidates)[:3000])
        feasible.sort(key=lambda c:c['cost'])
        return {'completed':True,'planner':'CUDA batched multistart inverse kinematics + geometric cell/height search + local Ruckig',
                'candidate_count':len(candidates),'kinematically_feasible_count':len(feasible),
                'candidates':feasible,'rejected':len(candidates)-len(feasible),'planning_wall_seconds':time.perf_counter()-started,
                'cube_xyz':cube.tolist(),'rim_height_m':rim,'automatic_clearance_height_m':lift_z,
                'trajectory_manually_supplied':False,'object_pose_source':'simulator known scene; classical control scope',
                'limits_by_stage':STAGE_LIMITS,'collision_check':'required on final interpolated commands before execution; kinematic feasibility alone is insufficient'}
