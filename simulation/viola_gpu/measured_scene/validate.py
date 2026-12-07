"""GPU preview and tray-placement fixture checks for measured geometry."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
import argparse
import base64
import io
import json
from pathlib import Path
import sys
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / 'tools'))
from gpu_sim import GpuViolaSim
from gpu_idle_guard import progress, atomic_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--scene', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    geometry = json.loads((args.scene / 'geometry_report.json').read_text())
    if not geometry['passed']:
        raise RuntimeError('Compiled geometry check must pass')
    sim = GpuViolaSim(scene_dir=args.scene)
    initial = sim.reset(seed=2026120506)
    sim.save_image(initial, args.output / 'policy_initial.png')
    rgb = np.array(Image.open(io.BytesIO(base64.b64decode(initial['image_png_base64']))))
    blue = (rgb[:, :, 0] < 100) & (rgb[:, :, 1] > 80) & (rgb[:, :, 2] > 100) & (rgb[:, :, 2] > rgb[:, :, 0] + 40)
    yy, xx = np.where(blue)
    checks = {'measured_geometry_passed': geometry['passed'],
              'block_visible_in_policy_rgb': int(blue.sum()) > 100,
              'settled_block_matches_40mm_size': abs(initial['block']['xyz'][2] - (sim.cfg['table_top'] + .02)) < .003}
    fixtures = []
    for cell in geometry['cells']:
        progress('measured tray physical cell %s' % cell['index'])
        xyz = [*cell['center_xy'], sim.cfg['table_top'] + sim.cfg['box_wall_thickness_m'] + .02 + .01]
        sim.request('/fixture/set_block', {'purpose': 'functional_checker_test', 'xyz': xyz})
        for _ in range(10):
            sim._advance(100)
        settled = sim.observation()
        for _ in range(5):
            sim._advance(100)
        obs = sim.observation()
        checks['released_cube_accepted_cell_%s' % cell['index']] = bool(obs['success'])
        fixtures.append({'cell': cell['index'], 'settled_cube_xyz': obs['block']['xyz'],
                         'success': obs['success'], 'conditions': obs['success_conditions']})
        sim.save_image(obs, args.output / ('fixture_cell_%s.png' % cell['index']))
    boundary_y = (geometry['cells'][0]['center_xy'][1] + geometry['cells'][1]['center_xy'][1]) / 2
    obs = sim.request('/fixture/set_block', {'purpose': 'functional_checker_test',
                      'xyz': [sim.cfg['box_center_xy'][0], boundary_y, sim.cfg['table_top'] + .0225]})
    checks['cube_overlapping_divider_rejected'] = not obs['success_conditions']['inside_compartment'] and not obs['success']
    obs = sim.request('/fixture/set_block', {'purpose': 'functional_checker_test',
                      'xyz': [*geometry['cells'][1]['center_xy'], sim.cfg['table_top'] + .15]})
    checks['suspended_cube_rejected'] = not obs['success_conditions']['on_box_floor'] and not obs['success']
    report = {'checks': checks, 'passed': all(checks.values()), 'fixtures': fixtures,
              'initial_observation': sim.without_image(initial),
              'blue_block_pixel_count': int(blue.sum()),
              'blue_block_bbox_xyxy': [int(xx.min()), int(yy.min()), int(xx.max()), int(yy.max())] if len(xx) else None,
              'scope': 'physical tray and scoring fixtures; not model performance',
              'model_loaded': False, 'real_robot_connected': False,
              'physics_device': 'cuda:0', 'render_device': 'cuda:0'}
    atomic_json(args.output / 'report.json', report)
    progress('measured scene preview and fixtures complete')
    print(json.dumps(report), flush=True)
    if not report['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
