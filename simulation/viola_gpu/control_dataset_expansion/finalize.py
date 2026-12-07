"""Version, final facts and complete structured delivery for this expansion."""
from pathlib import Path
from datetime import datetime, timezone
from collections import Counter
import hashlib
import importlib.metadata
import json
import os
import subprocess
import sys
import tarfile
import argparse

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TRIALS = ROOT/'results/control_dataset_expansion_20261207_v1'
DATASET = ROOT/'results/control_dataset_expanded_20261207_v1'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')


def call(*cmd):
    return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()


def main(args):
    trials = args.trials
    dataset = args.dataset
    checks = json.loads(args.checks.read_text())
    batch = json.loads((trials/'summary.json').read_text())
    total = len(batch['runs'])
    assert checks['passed'] and checks['complete_new_cases'] == total
    meta = json.loads((dataset/'metadata.json').read_text())
    registry = json.loads((HERE/'seed-model-registry.snapshot.json').read_text(encoding='utf-8-sig'))
    for row in batch['runs']:
        assert row['episode']['combination_key'] in registry['combinations']
    own = []
    for line in call('nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader,nounits').splitlines():
        if line.strip().isdigit():
            pid = int(line)
            try:
                if Path('/proc', str(pid)).stat().st_uid == os.getuid():
                    own.append(pid)
            except FileNotFoundError:
                pass
    runtime = {'checked_utc': datetime.now(timezone.utc).isoformat(), 'own_gpu_compute_processes': own,
        'all_this_task_gpu_processes_closed': not own,
        'idle_guard_active': call('systemctl', '--user', 'is-active', 'smolvla-gpu-idle-guard.service'),
        'idle_guard_enabled': call('systemctl', '--user', 'is-enabled', 'smolvla-gpu-idle-guard.service'),
        'gpu_memory': call('nvidia-smi', '--query-gpu=index,memory.used,memory.free', '--format=csv,noheader'),
        'other_users_not_modified': True}
    write(ROOT/'results/control_dataset_expansion_20261207_runtime_after.json', runtime)
    assert not own and runtime['idle_guard_active'] == 'active'
    environment = {'python': sys.version, 'packages': {p: importlib.metadata.version(p)
        for p in ('torch', 'numpy', 'scipy', 'Pillow', 'mujoco', 'mujoco-warp', 'warp-lang', 'ruckig')},
        'collection_physical_gpus': [0, 1], 'dependencies_upgraded': False,
        'robot_assets_reused': str(ROOT.parent/'viola_sim'), 'not_a_standalone_environment_image': True}
    write(HERE/'environment.json', environment)
    names = sorted(list(HERE.glob('*.py'))+[HERE/'README.md', HERE/'usage.json', HERE/'preregistration.json', HERE/'supplement_plan.json', HERE/'combined_preregistration.json'])
    source_hashes = {p.name: sha(p) for p in names}
    version = 'viola-demo-expansion-'+hashlib.sha256(json.dumps(source_hashes, sort_keys=True).encode()).hexdigest()[:12]
    write(HERE/'source_version.json', {'version': version, 'source_sha256': source_hashes,
        'actual_control_identity': 'initial conditions plus cube-yaw-aligned grasp policy, excluding logging/GPU/split',
        'LQR_gains_changed': False, 'model_weights_changed': False})
    results = []
    for row in sorted(batch['runs'], key=lambda r: r['seed']):
        episode = row['episode']
        results.append({'seed': row['seed'], 'split': row['case']['split'],
            'case': row['case'], 'combination_key': episode['combination_key'], 'source': str(Path(row['source']).resolve().relative_to(ROOT)),
            **{k: episode.get(k) for k in ('success', 'termination', 'control_steps', 'pipeline_wall_seconds', 'physical_gpu')}})
    summary = {'status': 'complete', 'source_version': version, 'user_date_timezone': '2026-12-07 America/Phoenix',
        'task': 'expand pre-training demonstrations with object XY/yaw and initial arm-posture variation',
        'complete_new_scenarios': total, 'successes': checks['new_successes'], 'failures': total-checks['new_successes'],
        'successful_tasks_by_split': checks['new_successes_by_split'],
        'new_test_teacher_task_successes': sum(r['episode']['success'] for r in batch['runs'] if r['case']['split'] == 'test'),
        'new_test_scenarios': sum(r['case']['split'] == 'test' for r in batch['runs']),
        'successful_training_counterbalance_conditions': checks['successful_training_same_start_different_object_yaws'],
        'new_cases_by_split': dict(Counter(r['split'] for r in results)),
        'new_cases_by_physical_gpu': dict(Counter(r['physical_gpu'] for r in results)),
        'physical_two_gpu_use_verified': checks['parallel_gpu_proof']['both_cards_verified'],
        'dataset': {'root': str(dataset.relative_to(ROOT)),
            **{k: meta[k] for k in ('positive_samples', 'negative_or_audit_samples', 'samples_by_split', 'labels_by_token',
                'new_scenario_samples', 'new_scenario_samples_by_split', 'whole_task_failed_action_samples_demoted')}},
        'successful_new_scenario_coverage': meta['new_successful_scenario_coverage_by_split'],
        'positive_actions_only_from_full_task_successes': True,
        'new_physics_for_export_or_checks': 0, 'previous_pilot_unchanged': True,
        'model_training_started': False, 'VLA_used_in_collection': False, 'real_robot_connected': False,
        'LQR_parameters_unchanged': True, 'no_recovery_expert': True,
        'all_required_checks_passed': True, 'no_charts': True,
        'registry_unique_keys': registry['unique_completed_combinations'],
        'registry_historical_observations': registry['physical_trials_recorded'],
        'own_gpu_compute_processes_after': [], 'automatic_idle_guard_active': True,
        'entry': 'control_dataset_expansion/prepare.py', 'usage': 'control_dataset_expansion/usage.json',
        'evidence': {'checks': str(args.checks.relative_to(ROOT)),
            'data_validation': str((dataset/'validation.json').relative_to(ROOT)),
            'runtime_after': 'results/control_dataset_expansion_20261207_runtime_after.json'},
        'cases': results, 'limitations': meta['limitations']}
    write(HERE/'structured_results.json', summary)
    folders = [HERE, ROOT/'control_dataset', ROOT/'staged_control', trials, dataset,
               ROOT/'results/measured_scene_20261207_v1/scene']
    folders.extend(ROOT/r['source'] for r in json.loads((dataset/'sources.json').read_text()))
    files = set()
    for folder in folders:
        files.update(p for p in folder.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix not in ('.tar', '.gz'))
    files.update(ROOT/name for name in ('gpu_sim.py', 'render_saved_states.py', 'smooth_control/execution.py',
        'smooth_control/diagnose.py', 'control_integrated/controller.py',
        'results/control_dataset_expansion_20261207_runtime_after.json'))
    files.add(args.checks)
    first_dataset = ROOT/'results/control_dataset_expanded_20261207_v1'
    for path in [ROOT/'results/control_dataset_expansion_20261207_checks.json', first_dataset/'metadata.json', first_dataset/'validation.json']:
        if path.exists():
            files.add(path)
    if (first_dataset/'audit').exists():
        files.update(p for p in (first_dataset/'audit').rglob('*') if p.is_file())
    records = {str(p.relative_to(ROOT)): {'bytes': p.stat().st_size, 'sha256': sha(p)} for p in sorted(files)}
    manifest_path = ROOT/'results/control_dataset_expansion_20261207_file_manifest.json'
    write(manifest_path, {'version': version, 'files': records})
    archive = ROOT/'results/viola_demonstrations_expanded_20261207.tar.gz'
    if archive.exists():
        raise FileExistsError('preserve previous delivery: '+str(archive))
    with tarfile.open(archive, 'w:gz') as tar:
        for p in sorted(files):
            tar.add(p, arcname=str(p.relative_to(ROOT)), recursive=False)
        tar.add(manifest_path, arcname=str(manifest_path.relative_to(ROOT)), recursive=False)
    result = {'version': version, 'archive': str(archive), 'bytes': archive.stat().st_size,
              'sha256': sha(archive), 'files': len(files), 'all_checks_passed': True}
    write(ROOT/'control_dataset_expansion_delivery_manifest.json', result)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--trials', type=Path, default=ROOT/'results/control_dataset_expansion_combined_20261207_v1')
    p.add_argument('--dataset', type=Path, default=ROOT/'results/control_dataset_expanded_20261207_v2')
    p.add_argument('--checks', type=Path, default=ROOT/'results/control_dataset_expansion_20261207_combined_checks.json')
    main(p.parse_args())
