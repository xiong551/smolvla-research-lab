"""Apply user-confirmed outer dimensions and camera tilt to a frozen MJCF.

No mesh, actuator, joint, contact, or model weight is modified. Wall thickness,
equal cell division, mass, camera azimuth/FOV and layout XY remain assumptions.
"""
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation
import mujoco

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def vector(values):
    return ' '.join('%.12g' % float(v) for v in values)


def build(baseline, output, measurement_path):
    if output.exists():
        raise FileExistsError('Keep prior measured scene: ' + str(output))
    original = json.loads((baseline / 'task.json').read_text())
    measured = json.loads(measurement_path.read_text())
    cfg = copy.deepcopy(original)
    root = ET.parse(baseline / 'scene.xml').getroot()
    world = root.find('worldbody')
    width, length, total_height = measured['box_outer_size_m']
    thickness = measured['retained_assumptions']['wall_and_floor_thickness_m']
    inner = [width - 2 * thickness, length - 2 * thickness]
    height = total_height - thickness
    if min(*inner, height) <= 0:
        raise ValueError('Panel thickness consumes the tray')
    cfg.update(id='viola_measured_20261207_outer_tray_and_camera_v1',
               cube_size_m=measured['cube_size_m'], box_outer_size_m=measured['box_outer_size_m'],
               box_inner_xy_m=inner, box_wall_height_m=height,
               box_wall_thickness_m=thickness, box_partition_thickness_m=thickness,
               box_compartments=3, box_partition_axis=1,
               status='user_dimensions_and_inclination_applied_with_remaining_layout_assumptions')
    # Preserve the old initial gap above the table, not its old center height.
    clearance = original['cube_start_xyz'][2] - original['table_top'] - original['cube_size_m'] / 2
    cfg['cube_start_xyz'][2] = cfg['table_top'] + cfg['cube_size_m'] / 2 + clearance
    block = world.find("body[@name='blue_block']")
    block.set('pos', vector(cfg['cube_start_xyz']))
    block.find("geom[@name='blue_block_block']").set('size', vector([cfg['cube_size_m'] / 2] * 3))
    old_tray = world.find("body[@name='transparent_box']")
    world.remove(old_tray)
    tray = ET.SubElement(world, 'body', name='transparent_box', pos='0 0 0')
    cx, cy = cfg['box_center_xy']
    floor = cfg['table_top'] + thickness
    top = cfg['table_top'] + total_height
    mid_z = (floor + top) / 2
    edge = cfg['box_edge_width_m']

    def box(name, pos, size, rgba, collision):
        attrs = dict(name='transparent_box_' + name, type='box', pos=vector(pos),
                     size=vector(np.array(size) / 2), rgba=rgba,
                     contype='2' if collision else '0', conaffinity='3' if collision else '0',
                     friction='1.0 0.005 0.0001', solref='0.01 1')
        if collision:
            attrs['group'] = '3'
        ET.SubElement(tray, 'geom', **attrs)

    box('floor', [cx, cy, cfg['table_top'] + thickness / 2],
        [width, length, thickness], cfg['box_floor_rgba'], True)
    wall_rgba, rim_rgba = cfg['box_panel_rgba'], cfg['box_edge_rgba']
    for axis, span in enumerate([width, length]):
        for sign in [-1, 1]:
            center = [cx, cy, mid_z]
            center[axis] += sign * (span - thickness) / 2
            size = [width, length, height]
            size[axis] = thickness
            box('wall_%s_%s' % (axis, sign), center, size, wall_rgba, True)
            for tag, z in [('bottom', floor + edge / 2), ('rim', top - edge / 2)]:
                rim_size = [width, length, edge]
                rim_size[axis] = edge
                box('edge_%s_%s_%s' % (axis, sign, tag), [center[0], center[1], z], rim_size, rim_rgba, False)
    free = (inner[1] - 2 * thickness) / 3
    cells = []
    for i in range(3):
        cell_y = cy - inner[1] / 2 + free / 2 + i * (free + thickness)
        cells.append({'index': i, 'center_xy': [cx, cell_y], 'inner_xy_m': [inner[0], free]})
    for i in range(2):
        divider_y = cy - inner[1] / 2 + (i + 1) * free + (i + .5) * thickness
        box('divider_%s' % i, [cx, divider_y, mid_z], [inner[0], thickness, height], wall_rgba, True)
        for tag, z in [('bottom', floor + edge / 2), ('rim', top - edge / 2)]:
            box('divider_%s_%s' % (i, tag), [cx, divider_y, z], [inner[0], edge, edge], rim_rgba, False)
    for a in [-1, 1]:
        for b in [-1, 1]:
            box('corner_%s_%s' % (a, b), [cx + a * (width - thickness) / 2,
                cy + b * (length - thickness) / 2, mid_z], [edge, edge, height], rim_rgba, False)

    tri = measured['camera_angle_triangle']
    theta = math.asin(tri['horizontal_offset_from_plumb_m'] / tri['hypotenuse_m'])
    cam = cfg['camera']
    old_camera = original['camera']
    direction = np.array(old_camera['xyz'][:2]) - old_camera['look_at'][:2]
    direction /= np.linalg.norm(direction)
    offset = measured['camera_height_above_table_m'] * math.tan(theta)
    cam['look_at'] = [*old_camera['look_at'][:2], cfg['table_top']]
    cam['xyz'] = [*(np.array(cam['look_at'][:2]) + offset * direction),
                  cfg['table_top'] + measured['camera_height_above_table_m']]
    cam['height_above_table_m'] = measured['camera_height_above_table_m']
    cam['inclination_from_vertical_deg'] = math.degrees(theta)
    cam['optical_axis_table_horizontal_offset_m'] = offset
    cam['pose_status'] = 'user_height_and_inclination; azimuth_roll_FOV_and_table_intersection_XY_still_assumed'
    forward = np.array(cam['look_at']) - cam['xyz']
    pitch = -math.atan2(forward[2], np.linalg.norm(forward[:2]))
    yaw = math.atan2(forward[1], forward[0])
    gz = Rotation.from_euler('xyz', [cam['roll'], pitch, yaw]).as_matrix()
    rotation = np.column_stack([-gz[:, 1], gz[:, 2], -gz[:, 0]])
    quat = Rotation.from_matrix(rotation).as_quat()
    camera = world.find("camera[@name='front']")
    camera.set('pos', vector(cam['xyz']))
    camera.set('quat', vector([quat[3], *quat[:3]]))
    cfg['scene_reference']['metric_dimensions'] = 'User-confirmed tray outer dimensions and cube size; camera height approx and tilt ratio confirmed on 2026-12-07'
    cfg['scene_assumptions'] = [
        'Tray outer width/length/total height and cube size are user supplied, not image estimates.',
        'Camera is approx 0.64m above table and inclined asin(18/30) from plumb; 30cm is only a tilt ratio.',
        'Panel thickness2.5mm, equal three cells, cube mass25g and task layoutXY remain prototype assumptions.',
        'Camera azimuth, roll, FOV and table intersectionXY retain prior estimates.',
        'Motor mapping and servo dynamics are the prior nominal prototype, not physical robot identification.',
        'Geometric released-and-settled simulation success does not establish real robot accuracy.'
    ]
    cfg['user_measurements'] = measured
    output.mkdir(parents=True)
    ET.indent(root)
    path = output / 'scene.xml'
    ET.ElementTree(root).write(path, encoding='unicode')
    (output / 'task.json').write_text(json.dumps(cfg, indent=2))
    model = mujoco.MjModel.from_xml_path(str(path))
    optical_down = -Rotation.from_quat([quat[0], quat[1], quat[2], quat[3]]).as_matrix()[:, 2]
    actual_angle = math.degrees(math.acos(float(np.dot(optical_down, [0, 0, -1]))))
    bounds = []
    for g in tray.findall('geom'):
        if g.get('contype') == '2':
            pos = np.array([float(x) for x in g.get('pos').split()])
            half = np.array([float(x) for x in g.get('size').split()])
            bounds.append((pos - half, pos + half))
    lo, hi = np.min([b[0] for b in bounds], axis=0), np.max([b[1] for b in bounds], axis=0)
    checks = {'outer_collision_dimensions_match_measurement': bool(np.allclose(hi - lo, measured['box_outer_size_m'], atol=1e-10)),
              'cube_size_40mm': bool(np.allclose(model.geom('blue_block_block').size * 2, [.04] * 3)),
              'camera_height_64cm': abs(cam['xyz'][2] - cfg['table_top'] - .64) < 1e-9,
              'actual_camera_axis_matches_measured_tilt': abs(actual_angle - math.degrees(theta)) < 1e-9,
              'three_cells_can_fit_axis_aligned_cube': all(min(c['inner_xy_m']) > cfg['cube_size_m'] for c in cells),
              'two_collision_dividers': len([g for g in tray.findall('geom') if g.get('contype') == '2' and 'divider' in g.get('name')]) == 2,
              'actuators_unchanged': ET.tostring(root.find('actuator')) == ET.tostring(ET.parse(baseline / 'scene.xml').getroot().find('actuator'))}
    report = {'checks': checks, 'passed': all(checks.values()), 'outer_collision_size_m': (hi - lo).tolist(),
              'inner_xy_m': inner, 'wall_height_above_floor_m': height, 'cells': cells,
              'camera': cam, 'actual_optical_inclination_deg': actual_angle,
              'camera_to_table_optical_distance_m': measured['camera_height_above_table_m'] / math.cos(theta),
              'cube_size_m': cfg['cube_size_m'], 'measurements_sha256': hashlib.sha256(measurement_path.read_bytes()).hexdigest(),
              'baseline': str(baseline), 'model_compiles': True, 'ngeom': model.ngeom,
              'scene_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
              'task_sha256': hashlib.sha256((output / 'task.json').read_bytes()).hexdigest()}
    (output / 'geometry_report.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)
    if not report['passed']:
        raise RuntimeError('Measured scene geometry checks failed')
    return path


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--baseline', type=Path, default=ROOT / 'results/size_diagnostic_v3/scene_30mm')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--measurements', type=Path, default=HERE / 'measurements.json')
    args = parser.parse_args()
    build(args.baseline, args.output, args.measurements)
