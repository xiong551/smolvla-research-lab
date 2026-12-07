"""Explicit initial-state variation and cube-relative grasp candidate angles."""
from pathlib import Path
import copy
import hashlib
import json
import math
import sys

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT/'staged_control'))
from executor import PlannedSim
from planner import AutomaticPlanner, Kinematics
from run import identity as base_identity

POLICY = 'cube-yaw-aligned-grasp-candidates-v1'


def identify(case):
    base_id, spec = base_identity('lqr', 1., 0.)
    spec = copy.deepcopy(spec)
    spec.update(demonstration_policy=POLICY,
                initial_conditions={k: case[k] for k in ('cube_xyz', 'cube_yaw_deg', 'home_q_rad')},
                base_controller_id=base_id, controller_gains_changed=False,
                model_weights_changed=False, scope='varied known-state teacher demonstration, not VLA evaluation')
    # Logging, GPU index, data split and dispatcher source changes are not new
    # models. Actual scene/goal-policy changes are identified explicitly.
    name = 'VIOLA-DEMO-'+hashlib.sha256(json.dumps(spec, sort_keys=True, separators=(',', ':')).encode()).hexdigest()[:12]
    return name, spec


class VariedSim(PlannedSim):
    def __init__(self, scene, case):
        self.case = case
        super().__init__(scene)

    def _set_initial_cpu(self):
        self.cfg['home_q_rad'] = list(self.case['home_q_rad'])
        self.cfg['cube_start_xyz'] = list(self.case['cube_xyz'])
        super()._set_initial_cpu()
        yaw = math.radians(self.case['cube_yaw_deg'])
        self.mjd.qpos[self.block_q+3:self.block_q+7] = [math.cos(yaw/2), 0., 0., math.sin(yaw/2)]


class CubeYawKinematics(Kinematics):
    def __init__(self, height):
        super().__init__(height)
        self.align_next_solve = False
        self.cube_yaw = 0.

    def solve(self, xyz, rotation, initial, **kwargs):
        if self.align_next_solve:
            self.align_next_solve = False
            rotation = Rotation.from_euler('z', self.cube_yaw).as_matrix()@np.asarray(rotation)
        return super().solve(xyz, rotation, initial, **kwargs)


class CubeYawPlanner(AutomaticPlanner):
    def __init__(self, cfg, actual_cube_quaternion):
        self.cfg = cfg
        self.kin = CubeYawKinematics(cfg['table_top'])
        self.yaw = float(Rotation.from_quat(actual_cube_quaternion).as_euler('xyz')[2])

    def plan(self, q, cube_xyz):
        self.kin.cube_yaw = self.yaw
        self.kin.align_next_solve = True
        plan = super().plan(q, cube_xyz)
        for candidate in plan['candidates']:
            candidate['orientation']['yaw_rad'] += self.yaw
            candidate['orientation']['relative_to_cube'] = True
        plan.update(grasp_yaw_alignment_policy=POLICY, actual_cube_yaw_rad=self.yaw)
        return plan
