"""Independent checks of one-time cube-yaw rotation and scenario grouping."""
from pathlib import Path
import json
import math
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation
from variants import CubeYawKinematics, Kinematics, identify


def main(plan_file=None):
    captured = []
    def solve(self, xyz, rotation, initial, **kwargs):
        captured.append(np.asarray(rotation))
        return {}
    k = object.__new__(CubeYawKinematics)
    k.align_next_solve = True
    k.cube_yaw = math.radians(15)
    original = np.repeat(np.eye(3)[None], 2, axis=0)
    with patch.object(Kinematics, 'solve', solve):
        k.solve([[0., 0., 0.]]*2, original, [0.]*6)
        k.solve([[0., 0., 0.]]*2, original, [0.]*6)
    assert np.allclose(captured[0], Rotation.from_euler('z', 15, degrees=True).as_matrix()@original)
    assert np.array_equal(captured[1], original), 'waypoint orientations must not be rotated twice'
    plan = json.loads((Path(plan_file) if plan_file else Path(__file__).parent/'preregistration.json').read_text())
    keys = set()
    layouts = {}
    for case in plan['cases']:
        mid, spec = identify(case)
        assert mid+'|'+str(case['seed']) not in keys
        keys.add(mid+'|'+str(case['seed']))
        pose = tuple(case['cube_xyz'])+(case['cube_yaw_deg'],)
        assert pose not in layouts or layouts[pose] == case['split']
        layouts[pose] = case['split']
        changed = {**case, 'split': 'another_split', 'seed': case['seed']+1}
        assert identify(changed)[0] == mid, 'split/seed are not new control parameters'
    report = {'passed': True, 'grasp_rotation_applied_once': True,
              'waypoint_rotations_preserved': True, 'cases': len(keys),
              'no_duplicate_seed_configuration': True, 'whole_layout_split_assignment': True,
              'data_split_or_seed_does_not_change_control_id': True,
              'new_physics_episodes': 0}
    print(json.dumps(report))
    return report


if __name__ == '__main__':
    main()
