"""Freeze explicit layouts and whole-layout train/validation/test assignment."""
from pathlib import Path
import json

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def main():
    cfg = json.loads((ROOT/'results/measured_scene_20261207_v1/scene/task.json').read_text())
    cases = []
    positions = [(.225, .030), (.240, .030), (.255, .030), (.225, .060), (.240, .060), (.255, .060)]
    for x, y in positions:
        for yaw in (-15., 15.):
            index = len(cases)
            sign = -1 if index % 2 == 0 else 1
            home = list(cfg['home_q_rad'])
            home[0] += sign*.04
            home[1] += sign*.025
            home[2] -= sign*.015
            cases.append({'seed': 2026120751+index, 'split': 'train',
                          'cube_xyz': [x, y, cfg['cube_start_xyz'][2]], 'cube_yaw_deg': yaw, 'home_q_rad': home})
    for split, layouts in [('validation', [(.2325, .0425, -8.), (.2475, .0425, 0.), (.240, .0525, 8.)]),
                           ('test', [(.2175, .045, -22.), (.2625, .045, 0.), (.240, .0675, 22.)])]:
        for x, y, yaw in layouts:
            cases.append({'seed': 2026120751+len(cases), 'split': split,
                          'cube_xyz': [x, y, cfg['cube_start_xyz'][2]], 'cube_yaw_deg': yaw,
                          'home_q_rad': cfg['home_q_rad']})
    plan = {'user_date': '2026-12-07 America/Phoenix', 'version': 'varied-demonstrations-v1', 'cases': cases,
        'purpose': 'expand teacher demonstrations before training; fixed 18 scenarios',
        'policy': 'cube-yaw-aligned-grasp-candidates-v1', 'physical_gpus': [0, 1],
        'first_two_training_cases_are_integration_checks': True,
        'no_tuning_from_validation_test': True, 'freeze_all_scenarios_before_running': True,
        'controller_gains_unchanged': True, 'failures_preserved': True,
        'no_model_training': True, 'no_real_robot': True,
        'new_targets_or_recovery_not_in_this_batch': True,
        'scope': 'fixed tray/camera; changed object XY/yaw and initial arm posture; no recovery expert',
        'rule': 'completed seed/control/initial-condition keys are reused, irrespective of success; no first-failure early termination for data collection',
        'data_split_rule': 'entire preregistered layouts and episodes remain in the assigned split'}
    target = HERE/'preregistration.json'
    if target.exists():
        assert json.loads(target.read_text()) == plan, 'do not replace an existing different plan'
    else:
        target.write_bytes((json.dumps(plan, indent=2)+'\n').encode())
    print(json.dumps({'cases': len(cases), 'split_counts': {s: sum(c['split']==s for c in cases) for s in ('train', 'validation', 'test')}}))


if __name__ == '__main__':
    main()
