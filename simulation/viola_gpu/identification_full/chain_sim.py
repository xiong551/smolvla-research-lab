"""Instrumented Ruckig -> simulated transport delay -> GPU position servo.

Only this diagnostic subclass inserts delay. Frozen production execution stays
unchanged. Delay is a simulation experiment, never a physical UART measurement.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = os.environ.get('SMOLVLA_CUDA_ORDER', '1')
from pathlib import Path
import sys
import time
import numpy as np
import warp as wp

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'smooth_control'))
from execution import SmoothViolaSim, apply_schedule, record_state
import mujoco_warp as mw


@wp.kernel
def record_payload(q: wp.array2d(dtype=wp.float32), cube_q: int, cube_geom: int,
                   contact_geom: wp.array(dtype=wp.vec2i), contact_dist: wp.array(dtype=wp.float32),
                   contact_count: wp.array(dtype=wp.int32), static_geom: wp.array(dtype=wp.int32),
                   positions: wp.array2d(dtype=wp.float32), static_hits: wp.array(dtype=wp.int32),
                   robot_hits: wp.array(dtype=wp.int32), index: int):
    for j in range(3):
        positions[index, j] = q[0, cube_q + j]
    external = int(0)
    fingers = int(0)
    for k in range(contact_count[0]):
        pair = contact_geom[k]
        other = int(-1)
        if pair[0] == cube_geom:
            other = pair[1]
        elif pair[1] == cube_geom:
            other = pair[0]
        if other >= 0 and contact_dist[k] <= 0.0002:
            if static_geom[other] == 1:
                external += 1
            else:
                fingers += 1
    static_hits[index] = external
    robot_hits[index] = fingers


class ChainSim(SmoothViolaSim):
    def __init__(self, scene_dir, limits):
        super().__init__(scene_dir, limits)
        self.delay_ms = 0
        self.delay_buffer = np.empty((0, 8), dtype=np.float32)
        self.last_sent = np.r_[self.cfg['home_q_rad'], 0., 0.].astype(np.float32)
        self.cube_geom = self.mjm.geom('blue_block_block').id
        mask = np.array([int(self.mjm.geom_contype[i] == 2 and i != self.cube_geom)
                         for i in range(self.mjm.ngeom)], dtype=np.int32)
        self.static_geom_mask = wp.array(mask, dtype=wp.int32, device='cuda:0')
        self.payload_positions = wp.zeros((67, 3), dtype=wp.float32, device='cuda:0')
        self.payload_static_hits = wp.zeros(67, dtype=wp.int32, device='cuda:0')
        self.payload_robot_hits = wp.zeros(67, dtype=wp.int32, device='cuda:0')

    def prepare_graph(self):
        if self.smooth_graph is not None:
            return
        payload_args = [self.d.qpos, self.block_q, self.cube_geom, self.d.contact.geom,
                        self.d.contact.dist, self.d.nacon, self.static_geom_mask,
                        self.payload_positions, self.payload_static_hits, self.payload_robot_hits]
        wp.launch(apply_schedule, dim=8, inputs=[self.d.ctrl, self.schedule, 0])
        wp.launch(record_state, dim=6, inputs=[self.d.qpos, self.d.qvel, self.d.xpos,
                  self.samples_q, self.samples_v, self.samples_wrist, 0, self.wrist_id])
        wp.launch(record_payload, dim=1, inputs=payload_args + [0])
        wp.synchronize()
        with wp.ScopedCapture() as capture:
            for i in range(67):
                wp.launch(apply_schedule, dim=8, inputs=[self.d.ctrl, self.schedule, i])
                mw.step(self.m, self.d)
                wp.launch(record_state, dim=6, inputs=[self.d.qpos, self.d.qvel, self.d.xpos,
                          self.samples_q, self.samples_v, self.samples_wrist, i, self.wrist_id])
                wp.launch(record_payload, dim=1, inputs=payload_args + [i])
        self.smooth_graph = capture.graph

    def set_transport_delay(self, milliseconds):
        if not isinstance(milliseconds, int) or milliseconds < 0:
            raise ValueError('Delay must be a nonnegative integer simulation millisecond')
        self.delay_ms = milliseconds
        self.delay_buffer = np.repeat(self.last_sent[None, :], milliseconds, axis=0)

    def reset(self, seed=0, xyz=None):
        obs = super().reset(seed, xyz)
        self.last_sent = np.r_[self.cfg['home_q_rad'], 0., 0.].astype(np.float32)
        self.set_transport_delay(0)
        return obs

    def governor_state(self):
        p = self.trajectory_input
        return {'position': list(p.current_position), 'velocity': list(p.current_velocity),
                'acceleration': list(p.current_acceleration), 'last_sent': self.last_sent.tolist()}

    def execute(self, q_rad, gripper_open, render=False):
        started = time.perf_counter()
        q = np.asarray(q_rad, dtype=float)
        if q.shape != (6,) or not np.isfinite(q).all() or not 0 <= gripper_open <= 1:
            raise ValueError('Invalid diagnostic action')
        q = np.clip(q, -np.array([2.27, 1.57, 1.57, 2.27, 1.57, 2.27]),
                    np.array([2.27, 1.57, 1.57, 2.27, 1.57, 2.27]))
        q_before = self.d.qpos.numpy()[0, :6].astype(float)
        v_before = self.d.qvel.numpy()[0, :6].astype(float)
        state_before = self.governor_state()
        plan_start = time.perf_counter()
        self.trajectory_input.target_position = q.tolist()
        sent = np.empty((67, 8), dtype=np.float32)
        planned_v, planned_a = np.empty((67, 6)), np.empty((67, 6))
        for k in range(67):
            result = self.governor.update(self.trajectory_input, self.trajectory_output)
            if result < 0:
                raise RuntimeError('Ruckig error %s' % result)
            sent[k, :6] = self.trajectory_output.new_position
            planned_v[k] = self.trajectory_output.new_velocity
            planned_a[k] = self.trajectory_output.new_acceleration
            self.trajectory_output.pass_to_input(self.trajectory_input)
            goal = -.03 * (1 - gripper_open)
            self.finger_command += np.clip(goal - self.finger_command, -.00004, .00004)
            sent[k, 6:] = self.finger_command
        planning_seconds = time.perf_counter() - plan_start
        queued = np.concatenate([self.delay_buffer, sent])
        applied = queued[:67]
        self.delay_buffer = queued[67:].copy()
        self.last_sent = sent[-1].copy()
        self.schedule.assign(applied)
        self.prepare_graph()
        physical_start = time.perf_counter()
        wp.capture_launch(self.smooth_graph)
        wp.synchronize()
        physics_seconds = time.perf_counter() - physical_start
        self.ticks += 67
        self.steps += 1
        qpos = self.d.qpos.numpy()[0]
        block = qpos[self.block_q:self.block_q + 3].astype(float)
        wrist = self.d.xpos.numpy()[0, self.wrist_id].astype(float)
        forces = self.d.actuator_force.numpy()[0, -2:].astype(float)
        obs = None
        if render:
            obs = self.observation()
        self.last_dense = {'q_rad': self.samples_q.numpy().astype(float),
                           'velocity_rad_s': self.samples_v.numpy().astype(float),
                           'sent_q_rad': sent[:, :6].astype(float),
                           'applied_q_rad': applied[:, :6].astype(float),
                           'payload_positions_m': self.payload_positions.numpy().astype(float),
                           'payload_static_contacts': self.payload_static_hits.numpy(),
                           'payload_robot_contacts': self.payload_robot_hits.numpy(),
                           'planned_velocity_rad_s': planned_v, 'planned_acceleration_rad_s2': planned_a}
        return {'q_before': q_before.tolist(), 'v_before': v_before.tolist(),
                'governor_before': state_before, 'requested_q_rad': q.tolist(),
                'q_after': qpos[:6].astype(float).tolist(), 'block_xyz': block.tolist(),
                'wrist_xyz': wrist.tolist(), 'finger_q_m': qpos[6:8].astype(float).tolist(),
                'finger_efforts_n': forces.tolist(), 'delay_ms_simulated': self.delay_ms,
                'sim_time': self.ticks * .001, 'planning_wall_seconds': planning_seconds,
                'physics_wall_seconds': physics_seconds, 'call_wall_seconds': time.perf_counter() - started,
                'observation': obs}
