"""Sub-camera-rate feedback, continuous correction, real command delay queue."""
import sys
import time
from pathlib import Path
import numpy as np
import ruckig
import warp as wp
import mujoco_warp as mw

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'smooth_control'))
from execution import SmoothViolaSim, apply_schedule, record_state
from controller import REFERENCE_LIMITS, HORIZON, LIMITS


class IntegratedSim(SmoothViolaSim):
    def __init__(self, scene, controller, delay_ms=0):
        super().__init__(scene,REFERENCE_LIMITS)
        self.controller = controller
        self.delay_ms = int(delay_ms)
        self.graphs = {}

    def reset(self,seed=0,xyz=None):
        obs = super().reset(seed,xyz)
        self.controller.reset()
        self.graphs = {}
        self.delay_buffer = np.repeat(np.r_[obs['q_rad'],obs['finger_q_m']][None,:],self.delay_ms,axis=0).astype(np.float32)
        return obs

    def prepare_graph(self):
        if self.graphs:
            return
        wp.launch(apply_schedule,dim=8,inputs=[self.d.ctrl,self.schedule,0])
        wp.launch(record_state,dim=6,inputs=[self.d.qpos,self.d.qvel,self.d.xpos,
                  self.samples_q,self.samples_v,self.samples_wrist,0,self.wrist_id])
        wp.synchronize()
        for n in (10,7):
            with wp.ScopedCapture() as capture:
                for i in range(n):
                    wp.launch(apply_schedule,dim=8,inputs=[self.d.ctrl,self.schedule,i])
                    mw.step(self.m,self.d)
                    wp.launch(record_state,dim=6,inputs=[self.d.qpos,self.d.qvel,self.d.xpos,
                              self.samples_q,self.samples_v,self.samples_wrist,i,self.wrist_id])
            self.graphs[n] = capture.graph

    def reference(self,goal):
        self.trajectory_input.target_position = np.clip(goal,-LIMITS,LIMITS).tolist()
        records=[]
        for _ in range(67):
            result=self.governor.update(self.trajectory_input,self.trajectory_output)
            if result<0:
                raise RuntimeError('Ruckig error '+str(result))
            records.append(self.trajectory_output.new_position+self.trajectory_output.new_velocity+self.trajectory_output.new_acceleration)
            self.trajectory_output.pass_to_input(self.trajectory_input)
        # Separate governor, initialized from ACTUAL Ruckig state. Preview holds
        # the current VLA target; no future action or object oracle is used.
        clone=ruckig.InputParameter(6)
        for name in ('current_position','current_velocity','current_acceleration','target_position',
                     'target_velocity','target_acceleration','max_velocity','max_acceleration','max_jerk','synchronization'):
            setattr(clone,name,getattr(self.trajectory_input,name))
        preview=ruckig.Ruckig(6,.001)
        output=ruckig.OutputParameter(6)
        for _ in range(HORIZON*10+self.delay_ms):
            result=preview.update(clone,output)
            if result<0:
                raise RuntimeError('Ruckig preview error '+str(result))
            records.append(output.new_position+output.new_velocity+output.new_acceleration)
            output.pass_to_input(clone)
        return np.asarray(records,dtype=float)

    def step(self,q_rad,gripper_open,dt=None):
        started=time.perf_counter()
        q=np.asarray(q_rad,dtype=float)
        if q.shape!=(6,) or not np.isfinite(q).all() or not 0<=gripper_open<=1:
            raise ValueError('Invalid action')
        plan_start=time.perf_counter()
        refs=self.reference(q)
        planning=time.perf_counter()-plan_start
        self.prepare_graph()
        dense_q,dense_v,dense_w,sent_all,applied_all,dv_all,da_all=[],[],[],[],[],[],[]
        diagnostics=[]
        physics,control=0.,0.
        offset=0
        for n in (10,10,10,10,10,10,7):
            t=time.perf_counter()
            currentq=self.d.qpos.numpy()[0,:6].astype(float)
            currentv=self.d.qvel.numpy()[0,:6].astype(float)
            commands,dv,da,diagnostic=self.controller.command(currentq,currentv,refs[offset:],gripper_open,n,
                                                             self.delay_buffer[:,:6])
            control+=time.perf_counter()-t
            sent=np.zeros((n,8),dtype=np.float32)
            sent[:,:6]=commands
            for k in range(n):
                target=-.03*(1-gripper_open)
                self.finger_command+=np.clip(target-self.finger_command,-.00004,.00004)
                sent[k,6:]=self.finger_command
            queued=np.concatenate([self.delay_buffer,sent])
            applied=queued[:n].copy()
            self.delay_buffer=queued[n:].copy()
            buf=np.zeros((67,8),dtype=np.float32)
            buf[:n]=applied
            self.schedule.assign(buf)
            t=time.perf_counter()
            wp.capture_launch(self.graphs[n])
            wp.synchronize()
            physics+=time.perf_counter()-t
            dense_q.append(self.samples_q.numpy()[:n].copy())
            dense_v.append(self.samples_v.numpy()[:n].copy())
            dense_w.append(self.samples_wrist.numpy()[:n].copy())
            sent_all.append(sent[:,:6].copy())
            applied_all.append(applied[:,:6].copy())
            dv_all.append(dv)
            da_all.append(da)
            diagnostics.append(diagnostic)
            offset+=n
        self.ticks+=67
        self.steps+=1
        obs=self.observation()
        self.last_dense={'q_rad':np.concatenate(dense_q),'velocity_rad_s':np.concatenate(dense_v),
                         'wrist_xyz':np.concatenate(dense_w),'command_q_rad':np.concatenate(sent_all),
                         'applied_q_rad':np.concatenate(applied_all),'reference_q_rad':refs[:67,:6],
                         'planned_velocity_rad_s':refs[:67,6:12]+np.concatenate(dv_all),
                         'planned_acceleration_rad_s2':refs[:67,12:18]+np.concatenate(da_all)}
        self.last_diagnostics=diagnostics
        obs.update(physics_wall_seconds=physics,controller_wall_seconds=control,
                   trajectory_planning_wall_seconds=planning,environment_wall_seconds=time.perf_counter()-started,
                   applied_target_q_rad=self.last_dense['applied_q_rad'][-1].astype(float).tolist(),advanced_sim_seconds=.067,
                   simulated_transport_delay_ms=self.delay_ms)
        return obs
