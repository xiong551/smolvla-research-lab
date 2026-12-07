"""Opt-in task leases plus project-owned GPU idle cleanup (Python 3.8+).

Never use card-wide utilization or memory allocation as evidence of work.
Only our UID and an exact /proc start-time identity may be signalled.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import uuid

DEFAULT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_STATE = DEFAULT_ROOT / 'runtime/gpu-idle-guard'


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp.' + str(os.getpid()))
    temporary.write_text(json.dumps(value, indent=2))
    os.replace(str(temporary), str(path))


def process_info(pid):
    try:
        root = Path('/proc') / str(int(pid))
        raw = (root / 'stat').read_text()
        fields = raw[raw.rfind(')') + 2:].split()
        io = dict(line.split(':', 1) for line in (root / 'io').read_text().splitlines())
        return {'pid': int(pid), 'uid': root.stat().st_uid,
                'birth': int(fields[19]), 'ppid': int(fields[1]), 'state': fields[0],
                'cpu_ticks': int(fields[11]) + int(fields[12]),
                'io_bytes': int(io.get('read_bytes', 0)) + int(io.get('write_bytes', 0)),
                'cwd': str((root / 'cwd').resolve(strict=True)),
                'cmd': (root / 'cmdline').read_bytes().replace(b'\0', b' ').decode(errors='replace')}
    except (FileNotFoundError, PermissionError, ProcessLookupError, ValueError, IndexError):
        return None


def identity_matches(saved, current):
    return bool(current and current['uid'] == os.getuid()
                and current['pid'] == saved['pid'] and current['birth'] == saved['birth']
                and current['state'] != 'Z')


def under_root(path, root):
    try:
        Path(path).resolve().relative_to(Path(root).resolve())
        return True
    except ValueError:
        return False


def processes():
    found = {}
    for p in Path('/proc').iterdir():
        try:
            if p.name.isdigit() and p.stat().st_uid == os.getuid():
                info = process_info(int(p.name))
                if info:
                    found[info['pid']] = info
        except FileNotFoundError:
            continue
    return found


def descendants(root_pid, all_processes):
    selected = {root_pid}
    while True:
        extra = {p['pid'] for p in all_processes.values() if p['ppid'] in selected}
        if extra <= selected:
            return [all_processes[p] for p in selected if p in all_processes]
        selected |= extra


def gpu_activity():
    query = subprocess.run(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader,nounits'],
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=15)
    sample = subprocess.run(['nvidia-smi', 'pmon', '-c', '1', '-s', 'u'],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=15)
    if query.returncode or sample.returncode:
        raise RuntimeError('Cannot observe per-process GPU activity; cleanup deferred')
    compute = {int(s.strip()) for s in query.stdout.splitlines() if s.strip().isdigit()}
    activity = {}
    for line in sample.stdout.splitlines():
        parts = line.split()
        if len(parts) < 8 or line.lstrip().startswith('#') or not parts[1].isdigit():
            continue
        values = [int(s) for s in parts[3:9] if s.isdigit()]
        # A listed process with '-' counters is a valid zero-work sample on
        # this driver (confirmed by a retained-context sleep experiment).
        activity[int(parts[1])] = max(activity.get(int(parts[1]), 0), max(values + [0]))
    # Missing telemetry for a GPU process must not be interpreted as idle.
    return compute, activity


def progress(label='working'):
    """Call when a real iteration / result has advanced, not from a timer."""
    name = os.environ.get('SMOLVLA_GPU_LEASE')
    if name:
        path = Path(name)
        try:
            row = json.loads(path.read_text())
            row.update(progress_at=time.time(), progress_label=label)
            atomic_json(path, row)
        except FileNotFoundError:
            pass


def assess_activity(previous, members, compute, activity, progress_at):
    cpu = sum(p['cpu_ticks'] for p in members)
    io = sum(p['io_bytes'] for p in members)
    gpu_work = any(activity.get(p['pid'], 0) > 0 for p in members)
    unknown_gpu = any(p['pid'] in compute and p['pid'] not in activity for p in members)
    cpu_work = cpu - previous.get('cpu_ticks', cpu) >= max(1, round(os.sysconf('SC_CLK_TCK') * .25))
    io_work = io > previous.get('io_bytes', io)
    progress_work = progress_at > previous.get('progress_at', progress_at)
    return {'cpu_ticks': cpu, 'io_bytes': io, 'progress_at': progress_at}, bool(
        gpu_work or unknown_gpu or cpu_work or io_work or progress_work)


def stop_members(members, grace, log):
    # Capture identities before TERM; re-check identities before both signals.
    # Children first prevents an exited parent from hiding its GPU workers.
    for sig in (signal.SIGTERM, signal.SIGKILL):
        for member in reversed(members):
            if identity_matches(member, process_info(member['pid'])):
                os.kill(member['pid'], sig)
                log({'event': 'signal', 'pid': member['pid'], 'signal': int(sig)})
        if sig == signal.SIGTERM:
            deadline = time.monotonic() + grace
            while time.monotonic() < deadline:
                if not any(identity_matches(p, process_info(p['pid'])) for p in members):
                    return
                time.sleep(.1)


def daemon(args):
    args.state.mkdir(parents=True, exist_ok=True)
    lock = (args.state / 'daemon.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    history = {}
    def log(event):
        event['time'] = time.time()
        with (args.state / 'events.jsonl').open('a') as f:
            f.write(json.dumps(event) + '\n')
    log({'event': 'started', 'pid': os.getpid(), 'idle_seconds': args.idle_seconds,
         'project_root': str(args.project_root), 'uid': os.getuid()})
    while True:
        try:
            all_proc = processes()
            compute, usage = gpu_activity()
            leases = []
            for path in (args.state / 'leases').glob('*.json'):
                try:
                    row = json.loads(path.read_text())
                    row['_path'] = path
                    leases.append(row)
                except (ValueError, FileNotFoundError):
                    continue
            covered = set()
            for lease in leases:
                if identity_matches(lease, all_proc.get(lease['pid'])):
                    covered |= {p['pid'] for p in descendants(lease['pid'], all_proc)}
            if not args.no_adopt:
                for pid in compute - covered:
                    p = all_proc.get(pid)
                    if p and under_root(p['cwd'], args.project_root):
                        leases.append({**p, 'id': 'adopted-' + str(pid) + '-' + str(p['birth']),
                                       'progress_at': 0, 'adopted': True})
            statuses = []
            for row in leases:
                p = all_proc.get(row['pid'])
                if not identity_matches(row, p) or not under_root(p['cwd'], args.project_root):
                    continue
                members = descendants(row['pid'], all_proc)
                old = history.get(row['id'], {})
                counters, work = assess_activity(old, members, compute, usage, row.get('progress_at', 0))
                now = time.monotonic()
                last = now if not old or work else old['last_work']
                history[row['id']] = {**counters, 'last_work': last}
                status = {'id': row['id'], 'pid': row['pid'], 'birth': row['birth'],
                          'gpu_pids': [p['pid'] for p in members if p['pid'] in compute],
                          'idle_seconds': now - last, 'active': work}
                statuses.append(status)
                if now - last >= args.idle_seconds:
                    log({'event': 'idle_timeout', **status, 'cmd': p['cmd']})
                    if not args.dry_run:
                        stop_members(members, args.grace_seconds, log)
                        statuses[-1]['terminated'] = True
            atomic_json(args.state / 'status.json', {'time': time.time(), 'daemon_pid': os.getpid(),
                        'idle_limit_seconds': args.idle_seconds, 'tasks': statuses, 'dry_run': args.dry_run})
        except Exception as exc:
            # Failure to inspect is not evidence that a task stopped working.
            history.clear()
            log({'event': 'inspection_error_cleanup_deferred', 'error': repr(exc)})
        time.sleep(args.poll_seconds)


def run(args):
    command = args.command[1:] if args.command[:1] == ['--'] else args.command
    if not command or not under_root(Path.cwd(), args.project_root):
        raise ValueError('Run a command from inside the configured project root')
    lease_id = uuid.uuid4().hex
    path = args.state / 'leases' / (lease_id + '.json')
    env = dict(os.environ, SMOLVLA_GPU_LEASE=str(path))
    child = subprocess.Popen(command, env=env, start_new_session=True)
    info = process_info(child.pid)
    if info is None:
        return child.wait()
    atomic_json(path, {**info, 'id': lease_id, 'progress_at': time.time(), 'progress_label': 'started'})
    print(json.dumps({'managed_pid': child.pid, 'lease': str(path)}), flush=True)
    try:
        return child.wait()
    finally:
        if child.poll() is None:
            all_proc = processes()
            stop_members(descendants(child.pid, all_proc), 5, lambda event: None)
        try:
            row = json.loads(path.read_text())
            row.update(finished_at=time.time(), returncode=child.returncode)
            atomic_json(path, row)
        except FileNotFoundError:
            pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--state', type=Path, default=DEFAULT_STATE)
    parser.add_argument('--project-root', type=Path, default=DEFAULT_ROOT)
    sub = parser.add_subparsers(dest='mode', required=True)
    watch = sub.add_parser('daemon')
    watch.add_argument('--idle-seconds', type=float, default=1800)
    watch.add_argument('--poll-seconds', type=float, default=30)
    watch.add_argument('--grace-seconds', type=float, default=30)
    watch.add_argument('--no-adopt', action='store_true')
    watch.add_argument('--dry-run', action='store_true')
    worker = sub.add_parser('run')
    worker.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.mode == 'daemon':
        if min(args.idle_seconds, args.poll_seconds) <= 0 or args.grace_seconds < 0:
            raise ValueError('Timeouts must be positive')
        daemon(args)
        return 0
    return run(args)


if __name__ == '__main__':
    sys.exit(main())
