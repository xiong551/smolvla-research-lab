"""Check goal conversion/passthrough without advancing simulation physics."""
import json
from types import SimpleNamespace
import numpy as np
from backend import SkillBackend


def main():
    calls = []
    def ik(position, rotation):
        calls.append((position.copy(), rotation.copy()))
        return np.ones(6)*.1
    task = SimpleNamespace(sim=SimpleNamespace(cfg={'table_top': .72}), ik=ik)
    adapter = object.__new__(SkillBackend)
    adapter.task = task
    adapter.cached = {}
    goal = {'frame': 'robot_base', 'position_m': [.2, .04, .03],
            'quaternion_xyzw': [0., 0., 0., 1.], 'target_ref': 'blue_block'}
    q, r, cached = adapter.resolve('<GRASP>', goal)
    assert not cached and len(calls) == 1 and np.allclose(calls[0][0], [.2, .04, .75])
    assert np.allclose(calls[0][1], np.eye(3))
    adapter.cached['<GRASP>'] = np.zeros(6)
    pose = np.eye(4)
    pose[:3, 3] = [.2, .04, .75]
    adapter.tcp_pose = lambda q: pose
    q, r, cached = adapter.resolve('<GRASP>', goal)
    assert cached and len(calls) == 1
    changed = {**goal, 'position_m': [.21, .04, .03]}
    q, r, cached = adapter.resolve('<GRASP>', changed)
    assert not cached and len(calls) == 2 and np.allclose(calls[-1][0], [.21, .04, .75])
    result = {'passed': True, 'robot_base_to_world_correct': True,
              'cached_teacher_goal_reused_only_on_match': True,
              'changed_external_goal_reaches_IK': True,
              'physics_steps': 0, 'new_episodes': 0}
    print(json.dumps(result))
    return result


if __name__ == '__main__':
    main()
