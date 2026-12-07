"""Save environment/runtime facts, source version, results index and delivery."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
import subprocess
import sys
import tarfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')


def run(*args):
    return subprocess.run(args, capture_output=True, text=True, check=True).stdout.strip()


def main():
    versions = {}
    for package in ('torch', 'numpy', 'scipy', 'Pillow', 'mujoco', 'mujoco-warp', 'warp-lang', 'ruckig'):
        versions[package] = importlib.metadata.version(package)
    write(HERE/'environment.json', {'python': sys.version, 'packages': versions,
        'physical_gpu': 1, 'CUDA_VISIBLE_DEVICES': '1', 'dependencies_upgraded': False,
        'existing_robot_assets': str(ROOT.parent/'viola_sim'), 'not_a_standalone_venv_or_container': True})
    runtime = {'checked_utc': datetime.now(timezone.utc).isoformat(), 'uid': os.getuid()}
    own = []
    for line in run('nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader,nounits').splitlines():
        if not line.strip().isdigit():
            continue
        pid = int(line)
        try:
            if Path('/proc', str(pid)).stat().st_uid == os.getuid():
                own.append(pid)
        except FileNotFoundError:
            pass
    runtime.update(own_gpu_compute_processes=own,
        gpu_memory=run('nvidia-smi', '--query-gpu=index,memory.used,memory.free', '--format=csv,noheader'),
        idle_guard_active=run('systemctl', '--user', 'is-active', 'smolvla-gpu-idle-guard.service'),
        idle_guard_enabled=run('systemctl', '--user', 'is-enabled', 'smolvla-gpu-idle-guard.service'),
        other_users_not_modified=True, all_this_task_gpu_processes_closed=not own)
    write(ROOT/'results/control_dataset_20261207_runtime_after.json', runtime)
    assert not own and runtime['idle_guard_active'] == 'active'
    code_files = sorted(list(HERE.glob('*.py'))+[HERE/'README.md', HERE/'preregistration.json', HERE/'usage.json'])
    hashes = {p.name: sha(p) for p in code_files}
    version = 'viola-control-data-'+hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()[:12]
    write(HERE/'source_version.json', {'version': version, 'source_sha256': hashes,
        'control_model_unchanged': 'VIOLA-AUTO3-LQR-b51100d99cf2',
        'historical_runtime_source_snapshots': 'control_dataset/source_history/verification.json'})
    dataset = ROOT/'results/control_dataset_20261207_pilot_v1'
    meta = json.loads((dataset/'metadata.json').read_text())
    checks = json.loads((ROOT/'results/control_dataset_20261207_platform_checks.json').read_text())
    registry = json.loads((HERE/'seed-model-registry.snapshot.json').read_text(encoding='utf-8-sig'))
    trials = []
    for seed in (2026120741, 2026120742):
        ep = json.loads((ROOT/f'results/control_dataset_20261207_live_v1/seed_{seed}/episode.json').read_text())
        assert ep['combination_key'] in registry['combinations']
        trials.append({k: ep.get(k) for k in ('seed', 'combination_key', 'success', 'termination', 'control_steps', 'simulated_episode_seconds', 'pipeline_wall_seconds')})
    summary = {'status': 'complete', 'source_version': version, 'scope': 'pre-training simulation/control-data platform',
        'implemented': ['shared command contract and feedback', 'frozen three-stage LQR skill backend',
            'automatic teacher collection and completed-key reuse', 'saved-state camera replay',
            'causal command/goal supervision', 'episode/layout splits', 'PyTorch data reader', 'data/source/trace verification'],
        'model_training_started': False, 'real_robot_connected': False, 'uses_VLA_in_this_pipeline': False,
        'new_live_trials': trials, 'new_physics_trials': 2, 'successes': 1, 'failures': 1,
        'historical_source_replays_without_physics': 5,
        'dataset': {'metadata': 'results/control_dataset_20261207_pilot_v1/metadata.json',
            'positive_samples': meta['positive_samples'], 'negative_or_audit_samples': meta['negative_or_audit_samples'],
            'samples_by_split': meta['samples_by_split'], 'labels_by_token': meta['labels_by_token']},
        'all_required_checks_passed': checks['passed'],
        'registry_unique_keys': registry['unique_completed_combinations'],
        'registry_historical_observations': registry['physical_trials_recorded'],
        'own_gpu_processes_after': own, 'automatic_idle_guard_active': True,
        'entry': 'control_dataset/prepare.py', 'usage': 'control_dataset/usage.json',
        'README': 'control_dataset/README.md',
        'evidence': {'platform_checks': 'results/control_dataset_20261207_platform_checks.json',
            'dataset_checks': 'results/control_dataset_20261207_pilot_v1/validation.json',
            'runtime_after': 'results/control_dataset_20261207_runtime_after.json',
            'source_version': 'control_dataset/source_version.json'},
        'limitations': meta['limitations'], 'no_charts': True}
    assert summary['all_required_checks_passed']
    write(HERE/'structured_results.json', summary)
    folders = [HERE, ROOT/'staged_control', ROOT/'results/control_dataset_20261207_live_v1', dataset,
               ROOT/'results/measured_scene_20261207_v1/scene']
    source_records = json.loads((dataset/'sources.json').read_text())
    folders += [ROOT/r['source'] for r in source_records]
    files = set()
    for folder in folders:
        files.update(p for p in folder.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix not in ('.tar', '.gz'))
    files.update(ROOT/name for name in ('gpu_sim.py', 'render_saved_states.py', 'smooth_control/execution.py',
        'smooth_control/diagnose.py', 'control_integrated/controller.py',
        'results/control_dataset_20261207_platform_checks.json', 'results/control_dataset_20261207_runtime_after.json'))
    manifest = {str(p.relative_to(ROOT)): {'bytes': p.stat().st_size, 'sha256': sha(p)} for p in sorted(files)}
    manifest_path = ROOT/'results/control_dataset_20261207_file_manifest.json'
    write(manifest_path, {'version': version, 'files': manifest})
    archive = ROOT/'results/viola_control_dataset_20261207.tar.gz'
    if archive.exists():
        raise FileExistsError('preserve prior delivery: '+str(archive))
    with tarfile.open(archive, 'w:gz') as tar:
        for p in sorted(files):
            tar.add(p, arcname=str(p.relative_to(ROOT)), recursive=False)
        tar.add(manifest_path, arcname=str(manifest_path.relative_to(ROOT)), recursive=False)
    delivery = {'version': version, 'archive': str(archive), 'bytes': archive.stat().st_size,
                'sha256': sha(archive), 'files': len(files), 'all_checks_passed': True}
    write(ROOT/'control_dataset_delivery_manifest.json', delivery)
    print(json.dumps(delivery), flush=True)


if __name__ == '__main__':
    main()
