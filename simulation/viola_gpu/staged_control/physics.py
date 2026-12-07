"""GPU path-contact validation and local servo Jacobians at actual states."""
from pathlib import Path
import sys
import time
import numpy as np
import torch
import ruckig
import mujoco
import mujoco_warp as mw
import warp as wp
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'control_integrated'))
from gpu_sim import GpuViolaSim
from controller import PreviewDesign,FullChainController
from planner import gpu


def doubling_riccati(a,b,q,r):
    """Structure-preserving GPU doubling; independently checked against DARE."""
    ak=a.clone();g=b@torch.linalg.solve(r,b.T);h=q.clone()
    eye=torch.eye(len(a),device=a.device,dtype=a.dtype)
    iterations=0
    for iterations in range(40):
        system=eye+g@h
        solve_a=torch.linalg.solve(system,ak)
        newh=h+ak.T@h@solve_a
        newg=g+ak@torch.linalg.solve(system,g)@ak.T
        newa=ak@solve_a
        newh=(newh+newh.T)*.5;newg=(newg+newg.T)*.5
        relative=(newh-h).abs().max()/torch.clamp(newh.abs().max(),min=1.)
        ak,g,h=newa,newg,newh
        if iterations>5 and relative.item()<1e-12:break
    gain=torch.linalg.solve(r+b.T@h@b,b.T@h@a)
    residual=(q+a.T@h@a-a.T@h@b@gain-h).abs().max().item()
    scale=max(1.,h.abs().max().item())
    rho=torch.linalg.eigvals(a-b@gain).abs().max().item()
    if not np.isfinite(residual) or residual/scale>1e-7 or rho>=1.:
        raise RuntimeError('GPU DARE failed: relative residual%g rho%g'%(residual/scale,rho))
    return h,gain,{'iterations':iterations+1,'residual':residual,'relative_residual':residual/scale,
                   'spectral_radius':rho,'converged':True,'solver':'structure-preserving doubling CUDA float64'}


class PathCollider:
    def __init__(self,sim,kin,batch=64):
        self.sim=sim;self.kin=kin;self.batch=batch
        self.d=mw.put_data(sim.mjm,sim.mjd,nworld=batch,nconmax=128,njmax=128)
        self.robot=set()
        self.static=set()
        self.floor=sim.mjm.geom('transparent_box_floor').id
        self.table=sim.mjm.geom('table_table').id
        self.cube=sim.mjm.geom('blue_block_block').id
        for i in range(sim.mjm.ngeom):
            body=sim.mjm.body(int(sim.mjm.geom_bodyid[i])).name
            if body.startswith('link') and body not in ('link1',):self.robot.add(i)
            if sim.mjm.geom_contype[i]==2 and i!=self.cube:self.static.add(i)
        mw.forward(sim.m,self.d);wp.synchronize()
        with wp.ScopedCapture() as cap:mw.forward(sim.m,self.d)
        self.graph=cap.graph

    def check(self,references,fingers,cube_xyz,cube_quat,held_transform=None,allow_floor=False):
        # Collision-tested samples every 10 ms, including both endpoints.
        indices=np.unique(np.r_[0,np.arange(9,len(references),10),len(references)-1]).astype(int)
        poses=references[indices,:6]
        f=np.asarray(fingers,dtype=float)
        if f.shape==(2,):f=np.repeat(f[None,:],len(poses),axis=0)
        else:f=f[indices]
        tcp=self.kin.fk(gpu(poses)).detach().cpu().numpy()
        cube_positions=np.repeat(np.array(cube_xyz)[None,:],len(poses),axis=0)
        cube_rotations=np.repeat(Rotation.from_quat(cube_quat).as_matrix()[None,:,:],len(poses),axis=0)
        if held_transform is not None:
            localp,localr=held_transform
            cube_positions=tcp[:,:3,3]+np.einsum('nij,j->ni',tcp[:,:3,:3],localp)
            cube_rotations=tcp[:,:3,:3]@localr
        quaternions=Rotation.from_matrix(cube_rotations).as_quat()
        allhits=[];minimum=1.;started=time.perf_counter()
        for start in range(0,len(poses),self.batch):
            end=min(start+self.batch,len(poses));count=end-start
            q=np.repeat(self.sim.d.qpos.numpy(),self.batch,axis=0)
            q[:count,:6]=poses[start:end];q[:count,6:8]=f[start:end]
            q[:count,self.sim.block_q:self.sim.block_q+3]=cube_positions[start:end]
            qq=quaternions[start:end]
            q[:count,self.sim.block_q+3:self.sim.block_q+7]=qq[:,[3,0,1,2]]
            if count<self.batch:q[count:]=q[count-1]
            self.d.qpos.assign(q.astype(np.float32));self.d.qvel.zero_()
            wp.capture_launch(self.graph);wp.synchronize()
            n=int(self.d.nacon.numpy()[0]);pairs=self.d.contact.geom.numpy()[:n]
            dist=self.d.contact.dist.numpy()[:n];world=self.d.contact.worldid.numpy()[:n]
            for pair,d,w in zip(pairs,dist,world):
                if w>=count:continue
                a,b=map(int,pair)
                robotstatic=(a in self.robot and b in self.static) or (b in self.robot and a in self.static)
                # Before closing, the object must fit freely between open jaws.
                # Allowing finger/cube penetration here can wedge a finger and
                # prevent the actual servo from reaching a nominally valid TCP.
                premature_object_contact=held_transform is None and ((a in self.robot and b==self.cube) or (b in self.robot and a==self.cube))
                cubestatic=(a==self.cube and b in self.static) or (b==self.cube and a in self.static)
                other=b if a==self.cube else a
                if cubestatic and (other==self.table or (allow_floor and other==self.floor)):cubestatic=False
                if robotstatic or premature_object_contact or (cubestatic and held_transform is not None):
                    minimum=min(minimum,float(d))
                    if d<-.0005:
                        allhits.append({'sample_index':int(indices[start+int(w)]),'depth_m':float(-d),
                            'geoms':[self.sim.mjm.geom(g).name or ('body:'+self.sim.mjm.body(int(self.sim.mjm.geom_bodyid[g])).name) for g in (a,b)]})
        return {'passed':not allhits,'sampling_seconds':.010,'tested_samples':len(poses),
                'minimum_reported_distance_m':minimum if minimum<1 else None,'penetrations':allhits[:30],
                'penetration_count':len(allhits),'wall_seconds':time.perf_counter()-started,
                'scope':'sampled full-mesh collision check; not a continuous-time guarantee'}


class LocalLinearizer:
    def __init__(self,sim):
        self.sim=sim;self.n=37
        self.d=mw.put_data(sim.mjm,sim.mjd,nworld=self.n,nconmax=128,njmax=128)
        self.eps=np.r_[np.full(6,.002),np.full(6,.02),np.full(6,.002)]
        mw.step(sim.m,self.d);wp.synchronize()
        with wp.ScopedCapture() as cap:mw.step(sim.m,self.d)
        self.graph=cap.graph

    def linearize(self,reference):
        started=time.perf_counter();sim=self.sim
        q=np.repeat(sim.d.qpos.numpy(),self.n,axis=0)
        v=np.repeat(sim.d.qvel.numpy(),self.n,axis=0)
        u=np.repeat(sim.d.ctrl.numpy(),self.n,axis=0)
        u[:,:6]=reference
        center=q[0,:6].astype(float).copy();initialv=v[0,:6].astype(float).copy()
        for j,eps in enumerate(self.eps):
            target=q if j<6 else (v if j<12 else u)
            axis=j if j<6 else (j-6 if j<12 else j-12)
            target[1+2*j,axis]+=eps;target[2+2*j,axis]-=eps
        self.d.qpos.assign(q);self.d.qvel.assign(v);self.d.ctrl.assign(u)
        self.d.qacc_warmstart.assign(np.repeat(sim.d.qacc_warmstart.numpy(),self.n,axis=0))
        wp.capture_launch(self.graph);wp.synchronize()
        output=np.c_[self.d.qpos.numpy()[:,:6].astype(float)-center,self.d.qvel.numpy()[:,:6].astype(float)]
        jac=np.stack([(output[1+2*j]-output[2+2*j])/(2*self.eps[j]) for j in range(18)],axis=1)
        a,b=jac[:,:12],jac[:,12:]
        c=output[0]-a@np.r_[np.zeros(6),initialv]-b@(reference-center)
        if not np.isfinite(jac).all():raise RuntimeError('Non-finite local GPU servo Jacobian')
        return {'center_q':center.tolist(),'dt_seconds':.001,'A':a.tolist(),'B':b.tolist(),'c':c.tolist(),
                'source':'central finite difference of current GPU simulation state including active finger/object contacts',
                'epsilon_q_rad':.002,'epsilon_v_rad_s':.02,'epsilon_u_rad':.002,
                'nominal_initial_velocity':initialv.tolist(),'nominal_command':np.asarray(reference).tolist(),
                'nominal_next_state':output[0].tolist(),'wall_seconds':time.perf_counter()-started,
                'linearization_worlds':37,'real_hardware_identified':False}


class ScheduledLQR(FullChainController):
    def __init__(self,method='lqr',weight_scale=1.):
        self.method=method;self.weight_scale=weight_scale;self.model={'modes':{}}
        self.designs={};self.history=[];self.last_center=None;self.phase=None
        self.reset()

    def select_mode(self,q,gripper_open):
        return 'current' if self.designs else None

    def reset(self):
        super().reset()
        self.correction_np=np.zeros(18)
        self.backup=np.zeros((1,18))

    def command(self,q,v,references,gripper_open,n,queued_commands=None):
        # LQR computes the desired future correction; a local trajectory
        # governor applies it with a certified full braking continuation.
        if self.method!='nominal' and self.designs:
            design=self.designs['current',n];center=design.center
            from controller import SCALE,HORIZON
            x=torch.cat([gpu(q)-center,gpu(v),gpu(self.correction_np)])/gpu(SCALE)
            refs=gpu(references)
            grad,_,_=design.problem(x,refs)
            controls=torch.cholesky_solve(-grad[:,None],design.chol).flatten()
            rq=refs[:n*HORIZON,:6].reshape(HORIZON,n,6)
            features=torch.cat([rq-center,torch.ones((HORIZON,n,1),device='cuda:0',dtype=torch.float64)],dim=2)
            force=features.reshape(HORIZON,n*7)@design.d.T
            free=design.f@x+design.l@force.flatten()
            prediction=(free+design.g@controls).reshape(HORIZON,30)
            goal=(prediction[10,12:18]*.015).cpu().numpy()
            goal=np.clip(goal,-.01,.01)
        else:goal=np.zeros(6)
        inp=ruckig.InputParameter(6);traj=ruckig.Trajectory(6)
        inp.current_position=self.correction_np[:6].tolist();inp.current_velocity=self.correction_np[6:12].tolist()
        inp.current_acceleration=self.correction_np[12:].tolist();inp.target_position=goal.tolist()
        inp.target_velocity=[0.]*6;inp.target_acceleration=[0.]*6
        inp.max_velocity=[.08]*6;inp.max_acceleration=[1.]*6;inp.max_jerk=[20.]*6
        inp.synchronization=ruckig.Synchronization.Time
        status=ruckig.Ruckig(6).calculate(inp,traj)
        candidate=None
        if status>=0:
            count=max(n,int(np.ceil(traj.duration/.001)))
            states=[]
            for i in range(count):
                p,speed,acc=traj.at_time(min((i+1)*.001,traj.duration));states.append(p+speed+acc)
            candidate=np.array(states)
            base=np.asarray(references[:count,:6])
            if len(base)<count:base=np.r_[base,np.tile(base[-1],(count-len(base),1))]
            from planner import JOINT_LIMITS
            valid=(np.max(abs(candidate[:,:6]))<=.015+1e-9 and
                   np.max(abs(candidate[:,6:12]))<=.08+1e-8 and np.max(abs(candidate[:,12:]))<=1.+1e-8 and
                   np.all(abs(base+candidate[:,:6])<=JOINT_LIMITS+1e-7))
            if not valid:candidate=None
        used_backup=candidate is None
        if candidate is None:candidate=self.backup.copy()
        if len(candidate)<n:candidate=np.r_[candidate,np.tile(np.r_[candidate[-1,:6],np.zeros(12)],(n-len(candidate),1))]
        chosen=candidate[:n];rest=candidate[n:]
        self.backup=rest.copy() if len(rest) else np.array([np.r_[chosen[-1,:6],np.zeros(12)]])
        self.correction_np=chosen[-1].copy();self.correction=gpu(self.correction_np)
        commands=np.asarray(references[:n,:6])+chosen[:,:6]
        from planner import JOINT_LIMITS
        if np.any(abs(commands)>JOINT_LIMITS+1e-6) or np.max(abs(chosen[:,:6]))>.015+1e-8:
            raise RuntimeError('No feasible bounded correction continuation')
        diag={'mode':'current' if self.designs else None,'identified_feedback_active':self.method!='nominal' and bool(self.designs),
              'fallback_reason':'nominal_ablation' if self.method=='nominal' else None,
              'first_block_infeasible':False,'mpc_normalized_constraint_residual':None,'predicted_pending_delay_ms':0,
              'correction_end_q_rad':chosen[-1,:6].tolist(),'desired_correction_goal_rad':goal.tolist(),
              'trajectory_governor':'local Ruckig full-trajectory bounds plus previous feasible continuation',
              'governor_used_previous_feasible_continuation':used_backup}
        return commands,chosen[:,6:12],chosen[:,12:],diag

    def update(self,mode,phase):
        if self.method=='nominal':return
        weight={'grasp':.02,'transfer':.08,'place':.04}[phase]*self.weight_scale
        # Actual-position error previously cost less than a small correction,
        # leaving gravity/load bias. Give each phase explicit tracking weights.
        position_weight={'grasp':25.,'transfer':16.,'place':36.}[phase]
        velocity_weight={'grasp':.10,'transfer':.08,'place':.12}[phase]
        import controller as frozen_implementation
        previous_q=frozen_implementation.Q_DIAG
        previous_solver=frozen_implementation.riccati
        q_diagonal=np.array([position_weight]*6+[velocity_weight]*6+[.08]*6+[.02]*6+[.004]*6)
        try:
            frozen_implementation.Q_DIAG=q_diagonal
            frozen_implementation.riccati=doubling_riccati
            designs={('current',n):PreviewDesign(mode,n,weight,capture=False) for n in (10,7)}
        finally:
            frozen_implementation.Q_DIAG=previous_q
            frozen_implementation.riccati=previous_solver
        self.designs=designs;self.model={'modes':{'current':mode}}
        self.last_center=np.array(mode['center_q']);self.phase=phase
        self.history.append({'phase':phase,'R_normalized':weight,'Q_normalized':q_diagonal.tolist(),'model':mode,
                            'design_checks':{str(n):designs['current',n].check for n in (10,7)}})
