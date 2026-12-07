"""Discrete commands around the existing frozen three-stage LQR controller."""
import copy
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT/'staged_control'))
from run import TaskFailure, gpu
from online_plan import loaded_transfer, release as plan_release
from planner import cells
from gpu_idle_guard import atomic_json


class SkillBackend:
    """Known-state SIMULATION backend; teacher plans are separate from commands.

    Normal demonstration calls use exactly the frozen planner's solved goals.
    Different external metric goals are IK-solved, collision checked and tested
    by the same feedback gates, rather than silently replaced by teacher goals.
    """
    def __init__(self, task, route):
        self.task = task
        self.route = copy.deepcopy(route)
        self.cached = {}
        self.place_plan = None

    def tcp_pose(self, q):
        return self.task.planner.kin.fk(gpu(q))[0].detach().cpu().numpy()

    def goal(self, q, target_ref):
        pose = self.tcp_pose(q)
        p = pose[:3, 3].copy()
        p[2] -= self.task.sim.cfg['table_top']
        return {'frame': 'robot_base', 'position_m': p.tolist(),
                'quaternion_xyzw': Rotation.from_matrix(pose[:3, :3]).as_quat().tolist(), 'target_ref': target_ref}

    def teacher_goal(self, token):
        """Privileged teacher ONLY. Returned goal becomes supervised label."""
        t = self.task
        if token == '<GRASP>':
            q = np.asarray(self.route['grasp_q'])
            target_ref = 'blue_block'
        elif token == '<TRANSFER>':
            if t.held is None:
                raise TaskFailure('transfer requires verified physical grasp')
            t.phase = 'transfer'
            self.route, plan = loaded_transfer(t, self.route)
            atomic_json(t.out/'loaded_automatic_plan.json', plan)
            t.report['selected_cell'] = self.route['cell']
            q = np.asarray(self.route['q_preplace_loaded'])
            target_ref = 'tray_cell_'+str(self.route['cell'])
        elif token == '<PLACE>':
            t.phase = 'place'
            q, self.place_plan = plan_release(t, self.route)
            atomic_json(t.out/'release_automatic_plan.json', self.place_plan)
            target_ref = 'tray_cell_'+str(self.route['cell'])
        else:
            return None
        self.cached[token] = np.asarray(q)
        return self.goal(q, target_ref)

    def resolve(self, token, goal):
        p = np.asarray(goal['position_m'], dtype=float).copy()
        p[2] += self.task.sim.cfg['table_top']
        rotation = Rotation.from_quat(goal['quaternion_xyzw']).as_matrix()
        if token in self.cached:
            q = self.cached[token]
            pose = self.tcp_pose(q)
            if np.linalg.norm(pose[:3, 3]-p) < 1e-8 and np.max(abs(pose[:3, :3]-rotation)) < 1e-8:
                return q.copy(), rotation, True
        return self.task.ik(p, rotation), rotation, False

    def check_cell(self, goal, q):
        if self.task.held is None:
            raise TaskFailure('payload transform unavailable')
        pose = self.tcp_pose(q)
        centre = pose[:3, 3] + pose[:3, :3]@self.task.held[0]
        index = int(goal['target_ref'].split('_')[-1])
        cell = next(c for c in cells(self.task.sim.cfg) if c['index'] == index)
        if np.any(centre[:2] < cell['allowed_low']) or np.any(centre[:2] > cell['allowed_high']):
            raise TaskFailure('goal payload centre is outside the requested cell')

    def execute(self, token, goal):
        t = self.task
        before = t.counter
        if token == '<STOP>':
            return {'simulation_paused': True, 'physical_steps_added': 0, 'real_robot': False}
        q, rotation, cached = self.resolve(token, goal)
        if token == '<GRASP>':
            t.phase = 'grasp'
            c = self.route
            if cached:
                # Preserve the original desired orientation used for online
                # proof-lift IK, not its small solved FK residual.
                rotation = np.asarray(c['grasp_rotation'])
            lift = np.asarray(c['waypoint_q'][0])
            if not cached:
                p = self.tcp_pose(q)[:3, 3].copy()
                p[2] = max(p[2]+.04, c['lift_xyz'][2])
                lift = t.ik(p, rotation)
            cube_initial = np.array(t.obs['block']['xyz'])
            t.move(lift, 1., 'approach')
            cube_now = np.array(t.obs['block']['xyz'])
            if cached and np.linalg.norm(cube_now[:2]-cube_initial[:2]) > .003:
                p = np.asarray(c['grasp_xyz']).copy()
                p[:2] = cube_now[:2]
                q = t.ik(p, rotation)
            t.move(q, 1., 'descend')
            t.controller.phase = None
            t.dwell(0., 1.25, 'close_and_check')
            if t.contacts() < 2:
                raise TaskFailure('both fingertips did not contact cube after close')
            before_cube = np.array(t.obs['block']['xyz'])
            pose = t.pose()
            t.held = (pose[:3, :3].T@(before_cube-pose[:3, 3]),
                      pose[:3, :3].T@Rotation.from_quat(t.obs['block']['quat_xyzw']).as_matrix())
            proof = t.pose()[:3, 3].copy()
            proof[2] += t.sim.cfg['cube_size_m']
            t.move(t.ik(proof, rotation), 0., 'proof_lift')
            t.dwell(0., .268, 'proof_hold')
            rise = float(t.obs['block']['xyz'][2]-before_cube[2])
            t.report['grasp_verification'] = {'proof_lift_m': rise, 'finger_contacts': t.contacts(),
                'physical_contacts_only': True, 'object_attachment': False, 'passed': rise > .018 and t.contacts() == 2}
            if not t.report['grasp_verification']['passed']:
                raise TaskFailure('physical grasp verification failed')
            pose = t.pose()
            cube = np.asarray(t.obs['block']['xyz'])
            t.held = (pose[:3, :3].T@(cube-pose[:3, 3]),
                      pose[:3, :3].T@Rotation.from_quat(t.obs['block']['quat_xyzw']).as_matrix())
        elif token == '<TRANSFER>':
            t.phase = 'transfer'
            self.check_cell(goal, q)
            if cached:
                lift = np.asarray(self.route['q_lift_loaded'])
            else:
                p = t.pose()[:3, 3].copy()
                p[2] = max(p[2], self.tcp_pose(q)[2, 3])
                lift = t.ik(p, rotation)
            t.move(lift, 0., 'lift_clearance')
            t.move(q, 0., 'transfer_to_cell')
            self.return_q = q.copy()
            self.cell = goal['target_ref']
        elif token == '<PLACE>':
            t.phase = 'place'
            if goal['target_ref'] != self.cell:
                raise TaskFailure('PLACE must use the cell reached by TRANSFER')
            self.check_cell(goal, q)
            t.move(q, 0., 'descend_to_release')
            t.dwell(1., 1., 'release')
            t.held = None
            t.move(self.return_q, 1., 'withdraw_up')
            t.move(np.array(t.sim.cfg['home_q_rad']), 1., 'withdraw_home')
            t.dwell(1., .804, 'settle')
            if not t.obs['success']:
                raise TaskFailure('released object did not satisfy original placement checker')
            t.report.update(success=True, termination='original_environment_success_after_grasp_transfer_place')
        return {'observation_step_begin': before, 'observation_step_end': t.counter,
                'physical_steps_added': (t.counter-before)*67, 'goal_executed': goal,
                'teacher_IK_solution_reused': cached, 'real_robot': False}
