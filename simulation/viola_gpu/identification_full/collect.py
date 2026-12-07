"""Collect multi-pose, physically held-load, delayed and smoothed servo data.

No policy is evaluated again. Its already-saved commands prepare a grasp only;
bounded new excitation streams supply all identification/validation samples.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = os.environ.get('SMOLVLA_CUDA_ORDER', '1')
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import xml.etree.ElementTree as ET
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'classical_control'))
sys.path.insert(0, str(ROOT.parent / 'tools'))
from controllers import PositionController
from chain_sim import ChainSim
from gpu_idle_guard import atomic_json, progress
from kinematics import ViolaKinematics

LIMITS = {'velocity': 1., 'acceleration': 8., 'jerk': 120.}
DELAYS = [0, 20, 67]
MODES = [('empty_home', False, 25, 0), ('empty_lift', False, 25, 61),
         ('empty_tray', False, 25, 76), ('held25_lift', True, 25, 61),
         ('held25_transfer', True, 25, 66), ('held50_lift_stress', True, 50, 61)]
SPLITS = [('train', 90, 2026120701), ('validation', 60, 2026120702)]


def modified_scene(output, base, grams):
    folder = output / ('scene_%sg' % grams)
    if folder.exists():
        cfg = json.loads((folder / 'task.json').read_text())
        if cfg['cube_mass_kg'] != grams / 1000:
            raise RuntimeError('Existing mass scene differs')
        return folder
    folder.mkdir()
    tree = ET.parse(base / 'scene.xml')
    tree.getroot().find("worldbody/body[@name='blue_block']/geom").set('mass', str(grams / 1000))
    tree.write(folder / 'scene.xml', encoding='unicode')
    cfg = json.loads((base / 'task.json').read_text())
    cfg['cube_mass_kg'] = grams / 1000
    cfg['id'] += '_identification_%sg' % grams
    cfg['load_source'] = 'prototype assumed mass; 50g is hypothetical sensitivity condition'
    atomic_json(folder / 'task.json', cfg)
    return folder


def prepare(sim, controller, saved, mode, loaded, anchor_index, out):
    initial = sim.reset(seed=2026120700)
    sim.prepare_graph()
    rows = []
    def execute(target, grip, tag):
        row = sim.execute(target, grip, render=False)
        rows.append({k: v for k, v in row.items() if k != 'observation'})
        rows[-1]['stage'] = tag
        if len(rows) % 30 == 0:
            progress('prepare ' + mode + ' %s' % len(rows))
        if loaded and out.name.endswith('d000_train') and len(rows) % 3 == 0:
            frames = out / 'preparation_frames'
            frames.mkdir(exist_ok=True)
            sim.save_image(sim.observation(), frames / ('%04d.png' % (len(rows) // 3)))
        return row
    if loaded:
        # Prepare a centered vertical contact grasp instead of the VLA's
        # marginal off-center grip. Object state is allowed for this scripted
        # identification setup only. No policy evaluation or task score occurs.
        kin = ViolaKinematics(sim.cfg['table_top'])
        def waypoint(xyz, grip, tag, steps):
            q = kin.ik(xyz, initial=sim.d.qpos.numpy()[0, :6], soft_orientation=True)
            for _ in range(steps):
                execute(q, grip, tag)
            return q
        cube = sim.d.qpos.numpy()[0, sim.block_q:sim.block_q + 3]
        waypoint([*cube[:2], sim.cfg['table_top'] + .10], 1., 'centered_approach', 25)
        cube = sim.d.qpos.numpy()[0, sim.block_q:sim.block_q + 3]
        target = waypoint([*cube[:2], sim.cfg['table_top'] + .02], 1., 'centered_descend', 25)
        for _ in range(30):
            execute(target, 0., 'centered_close_on_table')
        cube = sim.d.qpos.numpy()[0, sim.block_q:sim.block_q + 3]
        target = waypoint([*cube[:2], sim.cfg['table_top'] + .13], 0., 'centered_lift', 30)
        if anchor_index != 61:
            # Change the arm yaw while retaining the successful grasp geometry
            # and height; a fresh global IK solution can rotate the fingertips
            # enough to lose an otherwise stable contact grasp.
            target = np.array(target).copy()
            target[0] += .12
            for _ in range(35):
                execute(target, 0., 'constant_grasp_yaw_transfer')
    else:
        target = np.array(sim.cfg['home_q_rad'] if anchor_index == 0 else saved[anchor_index - 1]['observation']['q_rad'])
        for _ in range(30):
            row = execute(target, 1., 'move_empty_to_pose')
    for _ in range(18):
        row = execute(target, 0. if loaded else 1., 'settle_before_excitation')
    preview = sim.observation()
    sim.save_image(preview, out / 'initial.png')
    held = row['block_xyz'][2] > sim.cfg['table_top'] + .02 + .025 and np.linalg.norm(np.array(row['block_xyz']) - row['wrist_xyz']) < .09
    report = {'mode': mode, 'loaded_requested': loaded, 'physical_payload_suspended': bool(held),
              'block_xyz': row['block_xyz'], 'finger_efforts_n': row['finger_efforts_n'],
              'wrist_xyz': row['wrist_xyz'], 'q_rad': row['q_after'],
              'object_attachment_used': False, 'object_pose_forced': False,
              'preparation_method': 'scripted centered IK contact grasp' if loaded else 'saved task posture only',
              'object_state_used_for_setup_only': loaded, 'physics_steps': len(rows)}
    (out / 'preparation.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
    atomic_json(out / 'preparation_report.json', report)
    if loaded and not held:
        raise RuntimeError('Payload was not physically suspended for ' + mode)
    return target


def main(args):
    if args.output.exists() and not args.resume:
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True, exist_ok=args.resume)
    base = ROOT / 'results/measured_scene_20261207_v1/scene'
    source_trial = ROOT / 'results/measured_scene_20261207_v1/model_trial_gpu1'
    saved = [json.loads(line) for line in (source_trial / 'steps.jsonl').read_text().splitlines()]
    prereg = {'modes': MODES, 'delays_ms_simulated': DELAYS, 'splits': SPLITS,
              'sampling': {'outer_seconds': .067, 'physical_and_recording_seconds': .001},
              'limits': LIMITS, 'transport_position': 'after Ruckig, before position servo',
              'delay_label_status': 'synthetic communication-delay sensitivity, not a real UART measurement',
              'load_status': '25g original assumed cube mass, 50g hypothetical sensitivity; actual finger contacts without attachment',
              'policy_trials_rerun': False, 'source_trial': str(source_trial),
              'preparation': 'centered scripted contact grasp; no object binding or teleport',
              'source_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in HERE.glob('*.py')}}
    if not (args.output / 'preregistered.json').exists():
        atomic_json(args.output / 'preregistered.json', prereg)
    else:
        history_path = args.output / 'resume_history.json'
        history = json.loads(history_path.read_text()) if history_path.exists() else []
        history.append({'time': time.time(), 'source_sha256': prereg['source_sha256'],
                        'reason': 'reuse valid complete streams; preserve interrupted setup and reject dropped-payload conditions'})
        atomic_json(history_path, history)
    scenes = {g: modified_scene(args.output, base, g) for g in [25, 50]}
    controller = PositionController(ROOT / 'results/system_identification_v1/model.json', 'lqr')
    completed_path = args.output / 'completed_segments.json'
    completed = json.loads(completed_path.read_text()) if args.resume and completed_path.exists() else []
    sim = None
    current_mass = None
    started = time.perf_counter()
    # Loaded nominal condition first exposes failed physical preparation early.
    ordered = [MODES[3], MODES[4], MODES[5], *MODES[:3]]
    for mode_index, (mode, loaded, grams, anchor) in enumerate(ordered):
        if any(r['mode'] == mode and not r['valid_loaded_condition'] for r in completed):
            continue
        done_mode = [r for r in completed if r['mode'] == mode and r['valid_loaded_condition']]
        if len(done_mode) == len(DELAYS) * len(SPLITS):
            continue
        if current_mass != grams:
            if sim is not None:
                del sim
            sim = ChainSim(scenes[grams], LIMITS)
            current_mass = grams
        for delay in DELAYS:
            for split, steps, split_seed in SPLITS:
                identifier = '%s_d%03d_%s' % (mode, delay, split)
                out = args.output / identifier
                if any(r['identifier'] == identifier and r['valid_loaded_condition'] for r in completed):
                    continue
                if out.exists():
                    interrupted = out.with_name(out.name + '_interrupted_' + str(int(time.time())))
                    if interrupted.resolve().parent != args.output.resolve():
                        raise RuntimeError('Interrupted path escaped result directory')
                    out.rename(interrupted)
                out.mkdir()
                atomic_json(args.output / 'progress.json', {'current': identifier, 'complete_segments': len(completed),
                            'planned_segments': len(MODES) * len(DELAYS) * len(SPLITS)})
                target = prepare(sim, controller, saved, mode, loaded, anchor, out)
                sim.set_transport_delay(delay)
                rng = np.random.default_rng(split_seed + mode_index * 101 + delay)
                phases = rng.uniform(0, 2 * np.pi, 6)
                frequencies = rng.uniform(.15, .45, 6) if loaded else rng.uniform(.3, .9, 6)
                amplitude = (.004 if anchor != 61 else .008) if loaded else .065
                center = np.array(target)
                rows, dense = [], []
                initial_governor = sim.governor_state()
                initial_q = sim.d.qpos.numpy()[0, :6].astype(float)
                initial_v = sim.d.qvel.numpy()[0, :6].astype(float)
                prbs = rng.uniform(-1, 1, 6)
                segment_started = time.perf_counter()
                for k in range(steps):
                    if k % 6 == 0:
                        prbs = rng.uniform(-1, 1, 6)
                    request = center + amplitude * (.65 * np.sin(2 * np.pi * frequencies * k * .067 + phases) + .35 * prbs)
                    row = sim.execute(request, 0. if loaded else 1.)
                    row.pop('observation', None)
                    row.update(outer_step=k, split=split)
                    rows.append(row)
                    dense.append(sim.last_dense)
                    if k % 25 == 0:
                        progress(identifier + ' sample %s' % k)
                combined = {key: np.concatenate([d[key] for d in dense]) for key in dense[0]}
                q_before = np.concatenate([initial_q[None, :], combined['q_rad'][:-1]])
                v_before = np.concatenate([initial_v[None, :], combined['velocity_rad_s'][:-1]])
                combined.update(q_before=q_before, v_before=v_before,
                                requests=np.array([r['requested_q_rad'] for r in rows]),
                                initial_q=initial_q, initial_v=initial_v)
                xyz = np.array([r['block_xyz'] for r in rows])
                wrists = np.array([r['wrist_xyz'] for r in rows])
                held_flags = (xyz[:, 2] > sim.cfg['table_top'] + .02 + .025) & (np.linalg.norm(xyz - wrists, axis=1) < .09)
                forces = np.array([r['finger_efforts_n'] for r in rows])
                report = {'identifier': identifier, 'mode': mode, 'loaded': loaded, 'mass_grams': grams,
                          'delay_ms_simulated': delay, 'split': split, 'excitation_seed': split_seed + mode_index * 101 + delay,
                          'outer_samples': steps, 'dense_samples': len(q_before),
                          'simulated_seconds': .067 * steps, 'wall_seconds': time.perf_counter() - segment_started,
                          'initial_governor': initial_governor, 'nominal_center_q': center.tolist(),
                          'actual_q_min': combined['q_rad'].min(0).tolist(), 'actual_q_max': combined['q_rad'].max(0).tolist(),
                          'excitation_amplitude_rad': amplitude, 'split_seeds_distinct': True,
                          'payload_held_fraction': float(held_flags.mean()) if loaded else None,
                          'payload_external_contacts_max_1khz': int(combined['payload_static_contacts'].max()) if loaded else None,
                          'payload_robot_contact_fraction_1khz': float((combined['payload_robot_contacts'] > 0).mean()) if loaded else None,
                          'minimum_cube_height_above_table_m': float(xyz[:, 2].min() - sim.cfg['table_top']),
                          'finger_force_abs_mean_n': abs(forces).mean(0).tolist(),
                          'valid_loaded_condition': bool(held_flags.all() and combined['payload_static_contacts'].max() == 0) if loaded else True,
                          'planning_wall_seconds': [r['planning_wall_seconds'] for r in rows],
                          'physics_wall_seconds': [r['physics_wall_seconds'] for r in rows],
                          'call_wall_seconds': [r['call_wall_seconds'] for r in rows],
                          'delay_is_real_hardware_measurement': False,
                          'collection_source_sha256': prereg['source_sha256'],
                          'transport_initial_history': 'constant initial_governor.last_sent during settled setup'}
                atomic_json(out / 'report.json', report)
                np.savez_compressed(out / 'samples.npz', **combined)
                (out / 'steps.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
                sim.save_image(sim.observation(), out / 'final.png')
                completed.append({k: report[k] for k in ['identifier', 'mode', 'loaded', 'mass_grams', 'split',
                                  'delay_ms_simulated', 'outer_samples', 'dense_samples', 'valid_loaded_condition',
                                  'payload_held_fraction', 'minimum_cube_height_above_table_m']})
                atomic_json(args.output / 'completed_segments.json', completed)
                print(json.dumps(completed[-1]), flush=True)
                if not report['valid_loaded_condition']:
                    raise RuntimeError('Payload dropped; invalid loaded segment preserved: ' + identifier)
    valid = [r for r in completed if r['valid_loaded_condition']]
    invalid = [r for r in completed if not r['valid_loaded_condition']]
    exclusions = [{'mode': r['mode'], 'reason': 'payload could not remain physically held; remaining conditions not run',
                   'invalid_segment': r['identifier'], 'mass_grams': r['mass_grams']} for r in invalid]
    atomic_json(args.output / 'summary.json', {'completed': True, 'segments': valid, 'invalid_segments': invalid,
                'coverage_exclusions': exclusions, 'original_planned_segments': 36,
                'valid_segments': len(valid), 'invalid_segments_count': len(invalid),
                'not_run_segments': 36 - len(completed),
                'wall_seconds_this_resume': time.perf_counter() - started, 'no_policy_success_rate_measured': True,
                'all_loaded_conditions_physical': all(r['valid_loaded_condition'] for r in valid)})
    progress('multi-pose load delay collection complete')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    main(args)
