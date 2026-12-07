"""Ruckig command trajectories + the frozen CUDA Viola physics and renderer.

Ruckig's small six-axis C++ calculation runs locally on CPU. Every physics
integration, contact calculation and rendered frame still runs on the GPU.
No cloud waypoint or paid tracking API is used.
"""
import os
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '0,1')
from pathlib import Path
import sys
import time
import numpy as np
import warp as wp
import ruckig

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from gpu_sim import GpuViolaSim


@wp.kernel
def apply_schedule(ctrl: wp.array2d(dtype=wp.float32), schedule: wp.array2d(dtype=wp.float32), index: int):
    j = wp.tid()
    ctrl[0, j] = schedule[index, j]


@wp.kernel
def record_state(q: wp.array2d(dtype=wp.float32), v: wp.array2d(dtype=wp.float32),
                 xpos: wp.array2d(dtype=wp.vec3),
                 qs: wp.array2d(dtype=wp.float32), vs: wp.array2d(dtype=wp.float32),
                 wrists: wp.array(dtype=wp.vec3), index: int, wrist_id: int):
    j = wp.tid()
    qs[index, j] = q[0, j]
    vs[index, j] = v[0, j]
    if j == 0:
        wrists[index] = xpos[0, wrist_id]


class SmoothViolaSim(GpuViolaSim):
    def __init__(self, scene_dir, limits):
        self.smooth_limits = dict(limits)
        super().__init__(scene_dir=scene_dir)
        self.smooth_graph = None
        self.schedule = wp.zeros((67, 8), dtype=wp.float32, device='cuda:0')
        self.samples_q = wp.zeros((67, 6), dtype=wp.float32, device='cuda:0')
        self.samples_v = wp.zeros((67, 6), dtype=wp.float32, device='cuda:0')
        self.samples_wrist = wp.zeros(67, dtype=wp.vec3, device='cuda:0')
        self.governor = None
        self.last_dense = None

    def reset(self, seed=0, xyz=None):
        obs = super().reset(seed=seed, xyz=xyz)
        self.smooth_graph = None
        self.governor = ruckig.Ruckig(6, .001)
        self.trajectory_input = ruckig.InputParameter(6)
        self.trajectory_output = ruckig.OutputParameter(6)
        self.trajectory_input.current_position = obs['q_rad']
        self.trajectory_input.current_velocity = self.d.qvel.numpy()[0, :6].astype(float).tolist()
        self.trajectory_input.current_acceleration = [0.] * 6
        self.trajectory_input.target_velocity = [0.] * 6
        self.trajectory_input.target_acceleration = [0.] * 6
        self.trajectory_input.max_velocity = [self.smooth_limits['velocity']] * 6
        self.trajectory_input.max_acceleration = [self.smooth_limits['acceleration']] * 6
        self.trajectory_input.max_jerk = [self.smooth_limits['jerk']] * 6
        self.trajectory_input.synchronization = ruckig.Synchronization.Time
        self.finger_command = np.array(obs['finger_q_m'])
        return obs

    def prepare_graph(self):
        if self.smooth_graph is None:
            # The first launches compile the two small recording/control kernels.
            # Do not advance physics before the measured episode starts.
            wp.launch(apply_schedule, dim=8, inputs=[self.d.ctrl, self.schedule, 0])
            wp.launch(record_state, dim=6, inputs=[self.d.qpos, self.d.qvel, self.d.xpos,
                      self.samples_q, self.samples_v, self.samples_wrist, 0, self.wrist_id])
            wp.synchronize()
            with wp.ScopedCapture() as capture:
                for i in range(67):
                    wp.launch(apply_schedule, dim=8, inputs=[self.d.ctrl, self.schedule, i])
                    import mujoco_warp as mw
                    mw.step(self.m, self.d)
                    wp.launch(record_state, dim=6, inputs=[self.d.qpos, self.d.qvel, self.d.xpos,
                              self.samples_q, self.samples_v, self.samples_wrist, i, self.wrist_id])
            self.smooth_graph = capture.graph

    def step(self, q_rad, gripper_open, dt=None):
        begin = time.perf_counter()
        q = np.asarray(q_rad, dtype=float)
        if q.shape != (6,) or not np.isfinite(q).all() or not 0 <= gripper_open <= 1:
            raise ValueError('Invalid action')
        limits = np.array([2.27, 1.57, 1.57, 2.27, 1.57, 2.27])
        q = np.clip(q, -limits, limits)
        plan_start = time.perf_counter()
        self.trajectory_input.target_position = q.tolist()
        schedule = np.empty((67, 8), dtype=np.float32)
        planned_v = np.empty((67, 6))
        planned_a = np.empty((67, 6))
        for i in range(67):
            result = self.governor.update(self.trajectory_input, self.trajectory_output)
            if result < 0:
                raise RuntimeError('Ruckig error %s' % result)
            schedule[i, :6] = self.trajectory_output.new_position
            planned_v[i] = self.trajectory_output.new_velocity
            planned_a[i] = self.trajectory_output.new_acceleration
            self.trajectory_output.pass_to_input(self.trajectory_input)
            goal = -.03 * (1 - gripper_open)
            self.finger_command += np.clip(goal - self.finger_command, -.00004, .00004)
            schedule[i, 6:] = self.finger_command
        planning_seconds = time.perf_counter() - plan_start
        self.schedule.assign(schedule)
        self.prepare_graph()
        physics_start = time.perf_counter()
        wp.capture_launch(self.smooth_graph)
        wp.synchronize()
        physics_seconds = time.perf_counter() - physics_start
        self.ticks += 67
        self.steps += 1
        obs = self.observation()
        self.last_dense = {'q_rad': self.samples_q.numpy(), 'velocity_rad_s': self.samples_v.numpy(),
                           'wrist_xyz': self.samples_wrist.numpy(), 'command_q_rad': schedule[:, :6],
                           'planned_velocity_rad_s': planned_v, 'planned_acceleration_rad_s2': planned_a}
        self.last_timing = {'physics_wall_seconds': physics_seconds,
                            'environment_wall_seconds': time.perf_counter() - begin,
                            'trajectory_planning_wall_seconds': planning_seconds}
        obs.update(self.last_timing, applied_target_q_rad=schedule[-1, :6].astype(float).tolist(),
                   advanced_sim_seconds=.067,
                   motion_governor={'library': 'ruckig', 'version': ruckig.__version__,
                                    'update_seconds': .001, 'limits': self.smooth_limits,
                                    'reference_lag_rad': (q - schedule[-1, :6]).tolist()})
        return obs
