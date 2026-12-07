"""Small, model-independent control contract. No robot or GPU imports."""
import hashlib
import json
import math
import threading

VERSION = 'viola-control-command-v1'
TOKENS = {'<GRASP>': 0, '<TRANSFER>': 1, '<PLACE>': 2, '<STOP>': 3}
MODEL_INPUTS = ('image', 'q_rad', 'finger_q_m', 'instruction', 'previous_result')


class CommandError(ValueError):
    pass


def vector(value, length, name):
    if not isinstance(value, (list, tuple)) or len(value) != length:
        raise CommandError(name + ' must have length ' + str(length))
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in value):
        raise CommandError(name + ' must contain finite numbers')
    return [float(v) for v in value]


def validate_command(value):
    if not isinstance(value, dict):
        raise CommandError('command must be an object')
    if set(value) != {'schema', 'request_id', 'token', 'goal'}:
        raise CommandError('unexpected/missing command fields')
    if value['schema'] != VERSION:
        raise CommandError('unknown command schema')
    if not isinstance(value['request_id'], str) or not value['request_id'] or len(value['request_id']) > 160:
        raise CommandError('invalid request_id')
    if not isinstance(value['token'], str) or value['token'] not in TOKENS:
        raise CommandError('unsupported control token')
    goal = value['goal']
    if value['token'] == '<STOP>':
        if goal is not None:
            raise CommandError('STOP takes no goal')
    else:
        if not isinstance(goal, dict) or set(goal) != {'frame', 'position_m', 'quaternion_xyzw', 'target_ref'}:
            raise CommandError('goal requires frame, position, orientation and target_ref')
        if goal['frame'] != 'robot_base':
            raise CommandError('convert goals to robot_base before submission')
        p = vector(goal['position_m'], 3, 'position_m')
        q = vector(goal['quaternion_xyzw'], 4, 'quaternion_xyzw')
        if abs(sum(v*v for v in q) - 1) > 1e-5:
            raise CommandError('orientation quaternion must have unit norm')
        if max(abs(v) for v in p) > 1.5:
            raise CommandError('goal outside prototype workspace envelope')
        ref = goal['target_ref']
        if not isinstance(ref, str) or not (ref == 'blue_block' or ref in ('tray_cell_0', 'tray_cell_1', 'tray_cell_2')):
            raise CommandError('unknown target_ref')
        if value['token'] == '<GRASP>' and ref != 'blue_block':
            raise CommandError('GRASP target must be blue_block')
        if value['token'] != '<GRASP>' and not ref.startswith('tray_cell_'):
            raise CommandError('TRANSFER/PLACE target must be a tray cell')
    return value


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def command(request_id, token, goal=None):
    return validate_command({'schema': VERSION, 'request_id': request_id, 'token': token, 'goal': goal})


class Dispatcher:
    """Synchronous calls; duplicate IDs never execute twice. Status can be polled.

    STOP pauses this simulation session; it is not a physical robot emergency
    stop. No real device transport exists in this package.
    """
    def __init__(self, backend, on_event=lambda event: None):
        self.backend = backend
        self.on_event = on_event
        self.expected = '<GRASP>'
        self.halted = False
        self.records = {}
        self.busy = False
        self._admission_lock = threading.Lock()

    def status(self, request_id):
        return self.records.get(request_id, {}).get('result', {'status': 'unknown'})

    def submit(self, value):
        validate_command(value)
        request_id = value['request_id']
        fingerprint = digest(value)
        with self._admission_lock:
            if request_id in self.records:
                old = self.records[request_id]
                if old['fingerprint'] != fingerprint:
                    raise CommandError('request_id already used with a different payload')
                return {**old['result'], 'reused': True}
            if self.busy:
                raise CommandError('a control command is already running')
            token = value['token']
            if token != '<STOP>' and (self.halted or token != self.expected):
                raise CommandError('command is not valid for the current feedback state')
            row = {'request_id': request_id, 'token': token, 'status': 'running', 'reused': False}
            self.records[request_id] = {'fingerprint': fingerprint, 'command': value, 'result': row}
            self.busy = True
        self.on_event(dict(row))
        try:
            details = self.backend.execute(token, value['goal'])
            row.update(status='completed', details=details)
            if token == '<STOP>':
                self.halted = True
            else:
                self.expected = {'<GRASP>': '<TRANSFER>', '<TRANSFER>': '<PLACE>', '<PLACE>': '<STOP>'}[token]
        except Exception as exc:
            self.halted = True
            row.update(status='failed', error={'type': type(exc).__name__, 'message': str(exc)})
        finally:
            self.busy = False
            self.on_event(dict(row))
        return dict(row)


def schema():
    return {'version': VERSION, 'tokens': TOKENS, 'coordinate_frame': 'robot_base',
            'position_unit': 'metre', 'orientation': 'unit quaternion xyzw',
            'model_input_fields': list(MODEL_INPUTS),
            'goal_is': 'desired gripper TCP pose, NOT cube centre',
            'statuses': ['running', 'completed', 'failed'],
            'execution': 'blocking Python submit; status events persisted by collection entry',
            'idempotency': 'same request_id and payload returns saved result; changed payload is rejected',
            'stop_scope': 'pause simulation advance; no real robot emergency-stop implementation',
            'unsupported': ['VLA fallback', 'arbitrary free-form tool calls', 'real robot transport'],
            'training_interface': 'discrete control IDs; adding language-vocabulary tokens remains a separate model change'}
