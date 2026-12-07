"""Replay recorded states into causal, command-boundary supervised samples.

    Images contain the camera render only: no phase text, coordinate overlays,
    success banners or future frames. Ground truth stays in audit/ and labels.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = os.environ.get('SMOLVLA_CUDA_ORDER', '1')
from pathlib import Path
import argparse
from collections import Counter
import hashlib
import json
import sys
import time

import numpy as np
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/'staged_control'))
sys.path.insert(0, str(ROOT.parent/'tools'))
from render_saved_states import StateRenderer
from planner import Kinematics, gpu
from gpu_idle_guard import atomic_json, progress
from contract import TOKENS, command, digest, schema, validate_command

SCENE = ROOT/'results/measured_scene_20261207_v1/scene'
PHASES = {'grasp': '<GRASP>', 'transfer': '<TRANSFER>', 'place': '<PLACE>'}
REFERENCES = {'grasp': 'reference_descend.npz', 'transfer': 'reference_transfer_to_cell.npz',
              'place': 'reference_descend_to_release.npz'}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def jsonl(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(json.dumps(v, sort_keys=True, allow_nan=False)+'\n' for v in values))


def inputs(obs, previous, image):
    return {'image': image, 'q_rad': obs['q_rad'], 'finger_q_m': obs['finger_q_m'],
            'instruction': obs['task'], 'previous_result': previous}


def pose_goal(kin, q, height, target):
    pose = kin.fk(gpu(q))[0].detach().cpu().numpy()
    p = pose[:3, 3].copy()
    p[2] -= height
    return {'frame': 'robot_base', 'position_m': p.tolist(),
            'quaternion_xyzw': Rotation.from_matrix(pose[:3, :3]).as_quat().tolist(), 'target_ref': target}


def historical_commands(trial, episode, rows, kin, height):
    """Recover requested goals, never use the eventual measured endpoint as target."""
    if (trial/'commands.jsonl').exists():
        return [json.loads(x) for x in (trial/'commands.jsonl').read_text().splitlines()]
    result = []
    route_data = json.loads((trial/'route_selection.json').read_text())
    route = route_data.get('selected', route_data.get('selected_route'))
    key = episode['combination_key']
    for phase, token in PHASES.items():
        ids = [i for i, row in enumerate(rows) if row['stage'] == phase]
        if not ids:
            continue
        first, last = ids[0], ids[-1]
        assert ids == list(range(first, last+1)), 'non-contiguous phase'
        ref = trial/REFERENCES[phase]
        if not ref.exists():
            continue
        q = np.load(ref)['reference'][-1, :6]
        goal_source = REFERENCES[phase]
        if phase == 'grasp':
            q = np.asarray(route['grasp_q'])
            goal_source = 'route_selection.json#selected.grasp_q'
        target = 'blue_block' if phase == 'grasp' else 'tray_cell_'+str(episode['selected_cell'])
        goal = pose_goal(kin, q, height, target)
        complete = last < len(rows)-1 or episode['success']
        before = episode['initial_observation'] if first == 0 else rows[first-1]['observation']
        result.append({'command': command(digest([key, phase])[:20], token, goal),
            'observation_before': before, 'observation_step_before': first,
            'observation_after': rows[last]['observation'], 'observation_step_after': last+1,
            'result': {'status': 'completed' if complete else 'failed',
                       'error': None if complete else {'message': episode['termination']}},
            'label_source': 'reconstructed stored REQUESTED reference, not future measured endpoint',
            'goal_source': goal_source})
    return result


def observation_matches_saved(obs, before_step, dense):
    if before_step == 0:
        return 0.
    q = dense['qpos'][before_step*67-1]
    xyz = obs['block']['xyz']
    x, y, z, w = obs['block']['quat_xyzw']
    expected = np.r_[obs['q_rad'], obs['finger_q_m'], xyz, [w, x, y, z]]
    return float(abs(q-expected).max())


def main(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    cfg = json.loads((SCENE/'task.json').read_text())
    plan = json.loads(args.plan.read_text())
    renderer = StateRenderer(SCENE)
    kin = Kinematics(cfg['table_top'])
    scene_hash = sha(SCENE/'scene.xml')
    samples = []
    negative = []
    audit = []
    sources = []
    layout_splits = {}
    source_keys = set()
    max_pose_error = 0.
    started = time.perf_counter()
    cases = list(plan['replay_only'])
    live_root = args.live_root or ROOT/'results/control_dataset_20261207_live_v1'
    source_map = json.loads((live_root/'collection_sources.json').read_text()) if (live_root/'collection_sources.json').exists() else {}
    cases += [{'source': source_map.get(str(c['seed']),
        str((live_root/('seed_'+str(c['seed']))).resolve().relative_to(ROOT))), 'split': c['split']}
        for c in plan['new_live_cases']]
    cases += [{'source': name, 'split': 'audit_only'} for name in plan.get('negative_audit_only', [])]
    for case in cases:
        trial = ROOT/case['source']
        episode = json.loads((trial/'episode.json').read_text())
        if not episode.get('completed'):
            raise RuntimeError('not a completed source: '+str(trial))
        key = episode['combination_key']
        if key in source_keys:
            raise RuntimeError('duplicate physical episode source: '+key)
        source_keys.add(key)
        rows = [json.loads(s) for s in (trial/'steps.jsonl').read_text().splitlines()] if (trial/'steps.jsonl').exists() else []
        source = {'episode_key': key, 'split': case['split'], 'source': case['source'],
                  'success': episode['success'], 'control_steps': len(rows),
                  'hashes': {p.name: sha(p) for p in [trial/'episode.json', trial/'steps.jsonl', trial/'dense_trace.npz'] if p.exists()},
                  'new_physics_for_export': 0}
        sources.append(source)
        if not rows:
            audit.append({'episode_key': key, 'source': case['source'], 'planning_failure': True,
                          'episode': episode, 'no_supervised_command': True})
            continue
        dense = np.load(trial/'dense_trace.npz')
        assert len(dense['qpos']) == len(rows)*67
        initial = episode['initial_observation']
        layout = digest({'scene': scene_hash,
                         'cube_xyz': np.round(initial['block']['xyz'], 6).tolist(),
                         'cube_quat': np.round(initial['block']['quat_xyzw'], 6).tolist()})
        if case['split'] != 'audit_only':
            if layout in layout_splits and layout_splits[layout] != case['split']:
                raise RuntimeError('same layout in different splits')
            layout_splits[layout] = case['split']
        commands = historical_commands(trial, episode, rows, kin, cfg['table_top'])
        previous = {'token': None, 'status': 'none'}
        for ordinal, row in enumerate(commands):
            value = validate_command(row['command'])
            before = row['observation_step_before']
            after = row['observation_step_after']
            obs = row['observation_before']
            error = observation_matches_saved(obs, before, dense)
            max_pose_error = max(max_pose_error, error)
            assert error < 1e-6 and 0 <= before < after <= len(rows)
            ident = digest([key, ordinal, value])[:24]
            image_path = 'images/'+ident+'.png'
            path = args.output/image_path
            path.parent.mkdir(exist_ok=True)
            renderer.frame(obs).save(path)
            sample = {'schema': 'viola-control-sample-v1', 'sample_id': ident,
                'episode_key': key, 'layout_id': layout, 'split': case['split'],
                'inputs': inputs(obs, previous, image_path),
                'labels': {'token': value['token'], 'token_id': TOKENS[value['token']],
                           'goal': value['goal'], 'goal_valid': True},
                'provenance': {'source': case['source'], 'observation_step': before,
                    'sim_time': obs['sim_time'], 'image_sha256': sha(path),
                    'label_source': row['label_source'], 'command': value,
                    'goal_source': row.get('goal_source', 'commands.jsonl')}}
            valid = row['result']['status'] == 'completed' and case['split'] != 'audit_only'
            (samples if valid else negative).append(sample)
            audit.append({'sample_id': ident, 'observation_before_privileged': obs,
                'observation_after_privileged': row['observation_after'], 'outcome': row['result'],
                'episode_success': episode['success'], 'source_episode': case['source'],
                'positive_supervision': valid, 'observation_step_after': after})
            previous = {'token': value['token'], 'status': row['result']['status']}
        # Terminal halt is an explicit decision, including after a failed command.
        obs = episode['final_observation']
        ident = digest([key, 'terminal-halt'])[:24]
        image_path = 'images/'+ident+'.png'
        path = args.output/image_path
        renderer.frame(obs).save(path)
        stop = {'schema': 'viola-control-sample-v1', 'sample_id': ident, 'episode_key': key,
            'layout_id': layout, 'split': case['split'], 'inputs': inputs(obs, previous, image_path),
            'labels': {'token': '<STOP>', 'token_id': TOKENS['<STOP>'], 'goal': None, 'goal_valid': False},
            'provenance': {'source': case['source'], 'observation_step': len(rows), 'sim_time': obs['sim_time'],
                'image_sha256': sha(path), 'label_source': 'terminal simulation halt; no further motion',
                'command': command(ident, '<STOP>')}}
        (samples if case['split'] != 'audit_only' else negative).append(stop)
        audit.append({'sample_id': ident, 'observation_before_privileged': obs,
                      'episode_success': episode['success'], 'terminal': True, 'source_episode': case['source']})
        progress('exported causal command samples '+key)
    # Exact same model input may not cross splits. Keep the preregistered split;
    # quarantine later identical inputs rather than relabel or move episodes.
    seen_inputs = {}
    unique = []
    quarantine = []
    for sample in samples:
        x = sample['inputs']
        fingerprint = digest({**x, 'image': sample['provenance']['image_sha256']})
        sample['provenance']['model_input_sha256'] = fingerprint
        old_split = seen_inputs.get(fingerprint)
        if old_split is not None and old_split != sample['split']:
            quarantine.append({**sample, 'quarantine_reason': 'exact model-input duplicate across splits'})
            continue
        seen_inputs[fingerprint] = sample['split']
        unique.append(sample)
    for name in ('train', 'validation', 'test'):
        jsonl(args.output/'splits'/(name+'.jsonl'), [s for s in unique if s['split'] == name])
    jsonl(args.output/'audit/command_outcomes.jsonl', audit)
    jsonl(args.output/'audit/negative_commands.jsonl', negative)
    jsonl(args.output/'audit/quarantine.jsonl', quarantine)
    atomic_json(args.output/'sources.json', sources)
    atomic_json(args.output/'schema.json', schema())
    metadata = {'status': 'pilot_export_complete', 'version': 'viola-control-dataset-v1',
        'source_plan_sha256': sha(args.plan), 'physics_episodes_replayed_not_rerun': len(cases),
        'new_physics_episodes_during_export': 0, 'source_complete_episodes': len(sources),
        'positive_samples': len(unique), 'negative_or_audit_samples': len(negative),
        'quarantined_identical_inputs': len(quarantine),
        'samples_by_split': dict(Counter(s['split'] for s in unique)),
        'labels_by_token': dict(Counter(s['labels']['token'] for s in unique)),
        'maximum_saved_observation_error': max_pose_error,
        'maximum_render_assignment_error': renderer.max_state_error,
        'render_wall_seconds': time.perf_counter()-started, 'physical_gpu': 1,
        'image_shape': [480, 640, 3], 'image_contains': 'raw RGB camera; no overlays or phase/status labels',
        'state_layout': ['q1_rad', 'q2_rad', 'q3_rad', 'q4_rad', 'q5_rad', 'q6_rad', 'left_finger_m', 'right_finger_m'],
        'goal_frame': 'robot_base', 'world_to_base_translation_m': [0., 0., -cfg['table_top']],
        'labels_are_requested_reference_not_eventual_actual_pose': True,
        'split_rule': 'preregistered whole episodes; shared exact initial layout forbidden across splits; not random frames',
        'model_training_started': False, 'real_robot_connected': False,
        'limitations': plan['boundaries'],
        'not_native_unmodified_lerobot_action_dataset': True}
    atomic_json(args.output/'metadata.json', metadata)
    print(json.dumps(metadata), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan', type=Path, default=HERE/'preregistration.json')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--live-root', type=Path)
    main(p.parse_args())
