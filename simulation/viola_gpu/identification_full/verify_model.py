"""Independent small CPU reference checks of saved GPU fit and data scope."""
import argparse
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--fitted', type=Path, required=True)
    parser.add_argument('--data', type=Path, required=True)
    args = parser.parse_args()
    model = json.loads((args.fitted / 'model.json').read_text())
    report = json.loads((args.fitted / 'report.json').read_text())
    manifest = json.loads((args.data / 'summary.json').read_text())
    if (args.fitted / 'verification.json').exists():
        raise FileExistsError('Keep previous verification')
    formula_errors = []
    naive = {h: {'hold': [], 'delivered_reference': []} for h in [67, 335, 670]}
    seeds = {}
    for segment in manifest['segments']:
        folder = args.data / segment['identifier']
        details = json.loads((folder / 'report.json').read_text())
        seeds.setdefault(details['mode'], {}).setdefault(details['split'], set()).add(details['excitation_seed'])
        if details['split'] != 'validation':
            continue
        m = model['modes'][details['mode']]
        data = dict(np.load(folder / 'samples.npz'))
        A, B, c, center = [np.asarray(m[k]) for k in ['A', 'B', 'c', 'center_q']]
        M = np.zeros((13, 13))
        M[:12, :12], M[:12, 12], M[-1, -1] = A, c, 1
        U = np.r_[B, np.zeros((1, 6))]
        for horizon in [67, 335, 670]:
            first = np.r_[data['q_before'][0] - center, data['v_before'][0], 1.]
            u = data['applied_q_rad'][:horizon] - center
            recursive = first.copy()
            for command in u:
                recursive = M @ recursive + U @ command
            closed = np.linalg.matrix_power(M, horizon) @ first
            power = np.eye(13)
            for k in range(horizon):
                closed += power @ U @ u[horizon - 1 - k]
                power = power @ M
            formula_errors.append(float(abs(recursive - closed).max()))
            starts = np.arange(0, len(data['q_before']) - horizon + 1, 67)
            true = data['q_rad'][starts + horizon - 1]
            naive[horizon]['hold'].append(data['q_before'][starts] - true)
            naive[horizon]['delivered_reference'].append(data['applied_q_rad'][starts + horizon - 1] - true)
    # A cube's enclosing sphere is orientation-independent. Positive distance
    # from that sphere to every static collision box proves clearance at the
    # logged instants. Do not infer continuous contact forces from this test.
    tree = ET.parse(args.data / 'scene_25g/scene.xml')
    static = []
    for body in tree.getroot().find('worldbody').findall('body'):
        if body.get('name') in ['blue_block', 'viola_base_mount']:
            continue
        origin = np.fromstring(body.get('pos', '0 0 0'), sep=' ')
        for geom in body.findall('geom'):
            if geom.get('contype') == '2' and geom.get('type') == 'box':
                static.append((origin + np.fromstring(geom.get('pos', '0 0 0'), sep=' '),
                               np.fromstring(geom.get('size'), sep=' ')))
    clearance = []
    for segment in manifest['segments']:
        if not segment['loaded']:
            continue
        folder = args.data / segment['identifier']
        rows = [json.loads(x) for x in (folder / 'steps.jsonl').read_text().splitlines()]
        xyz = np.array([row['block_xyz'] for row in rows])
        nearest = min(float(np.linalg.norm(np.maximum(abs(xyz - pos) - half, 0), axis=1).min())
                      for pos, half in static) - math.sqrt(3) * .02
        clearance.append({'segment': segment['identifier'], 'minimum_static_environment_clearance_m': nearest,
                          'sample_interval_seconds': .067,
                          'clearance_method': '4cm cube enclosing sphere vs every static collision box',
                          'all_logged_samples_clear': nearest > 0})
    naive_report = []
    for horizon, methods in naive.items():
        naive_report.append({'horizon_seconds': horizon / 1000,
                             **{key + '_rmse_deg': float(np.sqrt(np.mean(np.concatenate(values) ** 2)) * 180 / np.pi)
                                for key, values in methods.items()},
                             'delivered_reference_note': 'Privileged exact delivered reference baseline, not a blind hardware predictor'})
    checks = {'rollout_formula_matches_recursive_reference': max(formula_errors) < 1e-8,
              'train_validation_seeds_disjoint': all(x['train'].isdisjoint(x['validation']) for x in seeds.values()),
              'every_included_payload_segment_clear_of_static_environment': all(r['all_logged_samples_clear'] for r in clearance),
              'local_servo_state_matrices_stable': report['all_fitted_local_servo_A_stable'],
              'delays_recovered_from_training_streams': report['all_delay_recoveries_correct'],
              'known_smoother_regeneration_checks': report['governor_reconstruction_checks_passed']}
    result = {'passed': all(checks.values()), 'checks': checks,
              'recursive_vs_closed_form_max_difference': max(formula_errors),
              'payload_clearance_checks': clearance, 'naive_reference_checks': naive_report,
              'scope': 'Local saved-model numerical checks and sampled geometry evidence, no new model task test'}
    (args.fitted / 'verification.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)
    if not result['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
