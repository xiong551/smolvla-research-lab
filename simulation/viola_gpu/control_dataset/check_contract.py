"""Check invalid requests, duplicate IDs, phase guards and backend failure."""
import copy
import json
import threading
from contract import Dispatcher, CommandError, command


class Backend:
    def __init__(self):
        self.calls = []
    def execute(self, token, goal):
        self.calls.append((token, goal))
        return {'called': token}


def main():
    checks = {}
    goal = {'frame': 'robot_base', 'position_m': [.2, .04, .03],
            'quaternion_xyzw': [0., 0., 0., 1.], 'target_ref': 'blue_block'}
    backend = Backend()
    api = Dispatcher(backend)
    first = command('a', '<GRASP>', goal)
    assert api.submit(first)['status'] == 'completed'
    assert api.submit(first)['reused'] and len(backend.calls) == 1
    checks['duplicate_no_execute'] = True
    altered = copy.deepcopy(first)
    altered['goal']['position_m'][0] += .01
    try: api.submit(altered)
    except CommandError: checks['changed_duplicate_rejected'] = True
    try: api.submit(command('again', '<GRASP>', goal))
    except CommandError: checks['phase_guard'] = len(backend.calls) == 1
    bad = copy.deepcopy(first)
    bad['request_id'] = 'bad-frame'
    bad['goal']['frame'] = 'camera'
    try: api.submit(bad)
    except CommandError: checks['wrong_frame_rejected'] = len(backend.calls) == 1
    for name, field, value in [('nan', 'position_m', [float('nan'), 0, 0]),
                               ('orientation', 'quaternion_xyzw', [0, 0, 0, 2]),
                               ('far', 'position_m', [3, 0, 0])]:
        bad = copy.deepcopy(first)
        bad['goal'][field] = value
        try: api.submit(bad)
        except CommandError: checks[name+'_rejected'] = True
    target = copy.deepcopy(goal)
    target['target_ref'] = 'tray_cell_1'
    assert api.submit(command('b', '<TRANSFER>', target))['status'] == 'completed'
    assert api.submit(command('c', '<PLACE>', target))['status'] == 'completed'
    assert api.submit(command('d', '<STOP>'))['status'] == 'completed'
    checks['whole_sequence_and_stop'] = len(backend.calls) == 4 and api.halted
    class Broken:
        def execute(self, token, goal):
            raise RuntimeError('deliberate backend failure')
    broken = Dispatcher(Broken())
    result = broken.submit(command('fault', '<GRASP>', goal))
    assert result['status'] == 'failed' and broken.status('fault')['status'] == 'failed'
    try: broken.submit(command('after-failure', '<GRASP>', goal))
    except CommandError: checks['failure_halts_next_move'] = broken.halted
    entered, release = threading.Event(), threading.Event()
    class Waiting:
        def execute(self, token, goal):
            entered.set()
            assert release.wait(timeout=5)
            return {}
    concurrent = Dispatcher(Waiting())
    thread = threading.Thread(target=lambda: concurrent.submit(command('running', '<GRASP>', goal)))
    thread.start()
    assert entered.wait(timeout=5)
    try:
        assert concurrent.submit(command('running', '<GRASP>', goal))['status'] == 'running'
        try: concurrent.submit(command('other', '<GRASP>', goal))
        except CommandError: checks['busy_rejects_parallel_motion'] = True
    finally:
        release.set()
        thread.join(timeout=5)
    assert not thread.is_alive()
    assert len(checks) == 10 and all(checks.values()), checks
    return {'passed': True, 'checks': checks, 'new_physics_episodes': 0}


if __name__ == '__main__':
    print(json.dumps(main()))
