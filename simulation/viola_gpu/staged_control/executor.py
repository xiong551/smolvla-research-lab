"""Execute exact planned references with 1ms smooth correction / 10ms feedback."""
from pathlib import Path
import sys
import time
import numpy as np
import warp as wp
import mujoco_warp as mw
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'smooth_control'))
from gpu_sim import GpuViolaSim
from execution import apply_schedule


@wp.kernel
def record_dense(q:wp.array2d(dtype=wp.float32),v:wp.array2d(dtype=wp.float32),
                 qs:wp.array2d(dtype=wp.float32),vs:wp.array2d(dtype=wp.float32),index:int):
    j=wp.tid()
    qs[index,j]=q[0,j]
    if j<14:vs[index,j]=v[0,j]


class PlannedSim(GpuViolaSim):
    def __init__(self,scene):
        super().__init__(scene_dir=scene)
        self.schedule=wp.zeros((67,8),dtype=wp.float32,device='cuda:0')
        self.samples_q=wp.zeros((67,15),dtype=wp.float32,device='cuda:0')
        self.samples_v=wp.zeros((67,14),dtype=wp.float32,device='cuda:0')
        self.execution_graphs={};self.last_dense=None

    def reset(self,seed=0,xyz=None):
        obs=super().reset(seed,xyz)
        self.execution_graphs={};self.fingers=np.array(obs['finger_q_m'],dtype=float)
        return obs

    def prepare(self):
        if self.execution_graphs:return
        wp.launch(apply_schedule,dim=8,inputs=[self.d.ctrl,self.schedule,0])
        wp.launch(record_dense,dim=15,inputs=[self.d.qpos,self.d.qvel,self.samples_q,self.samples_v,0])
        wp.synchronize()
        for n in (10,7):
            with wp.ScopedCapture() as cap:
                for i in range(n):
                    wp.launch(apply_schedule,dim=8,inputs=[self.d.ctrl,self.schedule,i])
                    mw.step(self.m,self.d)
                    wp.launch(record_dense,dim=15,inputs=[self.d.qpos,self.d.qvel,self.samples_q,self.samples_v,i])
            self.execution_graphs[n]=cap.graph

    def execute(self,refs,grip,phase,controller,linearizer,render=True):
        started=time.perf_counter();self.prepare()
        if len(refs)<227:
            terminal=np.r_[refs[-1,:6],np.zeros(12)]
            refs=np.r_[refs,np.tile(terminal,(227-len(refs),1))]
        q=self.d.qpos.numpy()[0,:6].astype(float)
        refreshed=False
        periodic=(self.steps-getattr(controller,'last_update_step',-1000))>=6
        if controller.method!='nominal' and (controller.phase!=phase or controller.last_center is None or np.max(abs(q-controller.last_center))>.16 or periodic):
            mode=linearizer.linearize(refs[0,:6]);controller.update(mode,phase);controller.last_update_step=self.steps;refreshed=True
        qs=[];vs=[];commands=[];plannedv=[];planneda=[];diagnostics=[]
        offset=0;physical=0.;control=0.
        for n in (10,10,10,10,10,10,7):
            q=self.d.qpos.numpy()[0,:6].astype(float);v=self.d.qvel.numpy()[0,:6].astype(float)
            begin=time.perf_counter()
            cmd,dv,da,diag=controller.command(q,v,refs[offset:],grip,n)
            control+=time.perf_counter()-begin
            sent=np.zeros((67,8),dtype=np.float32);sent[:n,:6]=cmd
            for i in range(n):
                self.fingers+=np.clip(-.03*(1-grip)-self.fingers,-.00004,.00004)
                sent[i,6:]=self.fingers
            self.schedule.assign(sent)
            begin=time.perf_counter();wp.capture_launch(self.execution_graphs[n]);wp.synchronize()
            physical+=time.perf_counter()-begin
            qs.append(self.samples_q.numpy()[:n].copy());vs.append(self.samples_v.numpy()[:n].copy())
            commands.append(sent[:n,:6].copy());plannedv.append(refs[offset:offset+n,6:12]+dv)
            planneda.append(refs[offset:offset+n,12:18]+da);diagnostics.append(diag);offset+=n
        self.ticks+=67;self.steps+=1
        self.last_dense={'qpos':np.concatenate(qs),'qvel':np.concatenate(vs),'command_q_rad':np.concatenate(commands),
                         'reference':refs[:67].copy(),'planned_velocity_rad_s':np.concatenate(plannedv),
                         'planned_acceleration_rad_s2':np.concatenate(planneda)}
        obs=self.observation() if render else None
        return obs,{'physics_wall_seconds':physical,'controller_wall_seconds':control,
                    'environment_wall_seconds':time.perf_counter()-started,'model_refreshed':refreshed,
                    'controller_blocks':diagnostics,'phase':phase}
