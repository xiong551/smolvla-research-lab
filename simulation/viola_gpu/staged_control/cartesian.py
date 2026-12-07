"""CUDA-generated Cartesian line, C2 joint spline, automatic time scaling."""
import math
import numpy as np
from scipy.spatial.transform import Rotation,Slerp
from planner import gpu
import torch


def generate(kin,start,goal,limits,nodes=17):
    start=np.asarray(start);goal=np.asarray(goal)
    endpoints=kin.fk(gpu(np.stack([start,goal]))).detach().cpu().numpy()
    grid=np.linspace(0,1,nodes)
    xyz=endpoints[0,:3,3][None,:]+grid[:,None]*(endpoints[1,:3,3]-endpoints[0,:3,3])
    rotations=Slerp([0,1],Rotation.from_matrix(endpoints[:,:3,:3]))(grid).as_matrix()
    initial=start[None,:]+grid[:,None]*(goal-start)
    solved=kin.solve(xyz,rotations,initial,multistart=1,iterations=450)
    if max(solved['position_error_m'])>.003 or max(solved['orientation_error_rad'])>.16:
        raise ValueError('Cartesian line not reachable within pose tolerance')
    q=solved['q'];q[0]=start;q[-1]=goal
    q=gpu(q);ds=1/(nodes-1)
    slope=torch.zeros_like(q);curvature=torch.zeros_like(q)
    slope[1:-1]=(q[2:]-q[:-2])/(2*ds)
    slope[0]=(q[1]-q[0])/ds;slope[-1]=(q[-1]-q[-2])/ds
    curvature[1:-1]=(q[2:]-2*q[1:-1]+q[:-2])/(ds*ds)
    delta=q[1:]-q[:-1];v0=slope[:-1]*ds;v1=slope[1:]*ds
    a0=curvature[:-1]*ds*ds;a1=curvature[1:]*ds*ds
    c0=q[:-1];c1=v0;c2=a0/2
    c3=10*delta-6*v0-4*v1-1.5*a0+.5*a1
    c4=-15*delta+8*v0+7*v1+1.5*a0-a1
    c5=6*delta-3*v0-3*v1-.5*a0+.5*a1
    duration=max(.35,float(abs(goal-start).max())/limits['velocity']*1.9)
    for iteration in range(12):
        count=int(math.ceil(duration/.001));duration=count*.001
        t=torch.arange(1,count+1,device='cuda:0',dtype=torch.float64)*.001
        z=torch.clamp(t/duration,0,1)
        s=10*z**3-15*z**4+6*z**5
        sd=(30*z*z-60*z**3+30*z**4)/duration
        sdd=(60*z-180*z*z+120*z**3)/(duration*duration)
        sddd=(60-360*z+360*z*z)/(duration**3)
        index=torch.clamp((s/ds).long(),0,nodes-2);u=((s-index*ds)/ds)[:,None]
        p=c0[index]+c1[index]*u+c2[index]*u**2+c3[index]*u**3+c4[index]*u**4+c5[index]*u**5
        qs=(c1[index]+2*c2[index]*u+3*c3[index]*u**2+4*c4[index]*u**3+5*c5[index]*u**4)/ds
        qss=(2*c2[index]+6*c3[index]*u+12*c4[index]*u*u+20*c5[index]*u**3)/(ds*ds)
        qsss=(6*c3[index]+24*c4[index]*u+60*c5[index]*u*u)/(ds**3)
        v=qs*sd[:,None];a=qss*sd[:,None]**2+qs*sdd[:,None]
        j=qsss*sd[:,None]**3+3*qss*sd[:,None]*sdd[:,None]+qs*sddd[:,None]
        peaks=[x.abs().max().item() for x in (v,a,j)]
        ratio=max(peaks[0]/limits['velocity'],math.sqrt(peaks[1]/limits['acceleration']),
                  (peaks[2]/limits['jerk'])**(1/3))
        if ratio<=1.000001:break
        duration*=ratio*1.01
    else:raise ValueError('Cartesian time scaling did not converge')
    result=torch.cat([p,v,a],dim=1).detach().cpu().numpy()
    info={'generator':'CUDA Cartesian line IK + C2 quintic joint spline + minimum-jerk progress with automatic time scaling',
          'duration_seconds':duration,'limits':limits,'initial_q':start.tolist(),'goal_q':goal.tolist(),
          'goal_v':[0.]*6,'goal_a':[0.]*6,'pose_nodes':nodes,
          'position_node_error_max_m':float(max(solved['position_error_m'])),
          'orientation_node_error_max_rad':float(max(solved['orientation_error_rad'])),
          'analytic_peak_velocity_rad_s':peaks[0],'analytic_peak_acceleration_rad_s2':peaks[1],
          'analytic_peak_jerk_rad_s3':peaks[2],'ordinary_node_velocity':'continuous, not forced to zero',
          'start_tcp_xyz':endpoints[0,:3,3].tolist(),'goal_tcp_xyz':endpoints[1,:3,3].tolist()}
    return result,info
