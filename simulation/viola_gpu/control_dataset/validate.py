"""Verify dataset causality, source hashes, coordinate labels and split isolation."""
from pathlib import Path
import argparse
from collections import Counter
import hashlib
import json
import sys

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT.parent/'viola_sim'))
from kinematics import ViolaKinematics
from contract import MODEL_INPUTS, TOKENS, digest, validate_command
from dataset import ControlDataset


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(root):
    sources = json.loads((root/'sources.json').read_text())
    meta = json.loads((root/'metadata.json').read_text())
    rows_by_source = {}
    for source in sources:
        trial = ROOT/source['source']
        for name, expected in source['hashes'].items():
            assert sha(trial/name) == expected, ('original source changed', str(trial/name))
        if (trial/'steps.jsonl').exists():
            rows_by_source[source['source']] = [json.loads(s) for s in (trial/'steps.jsonl').read_text().splitlines()]
    layout_splits = {}
    episode_splits = {}
    input_splits = {}
    counts = Counter()
    sample_ids = set()
    max_pose = 0.
    max_rotation = 0.
    kin = ViolaKinematics(table_top=0.)
    for split in ('train', 'validation', 'test'):
        samples = [json.loads(s) for s in (root/'splits'/(split+'.jsonl')).read_text().splitlines()]
        assert samples, 'empty split: '+split
        for row in samples:
            assert row['schema'] == 'viola-control-sample-v1' and row['split'] == split
            assert row['sample_id'] not in sample_ids
            sample_ids.add(row['sample_id'])
            x = row['inputs']
            assert set(x) == set(MODEL_INPUTS), 'privileged/future input field'
            assert np.isfinite(x['q_rad']+x['finger_q_m']).all() and len(x['q_rad']) == 6 and len(x['finger_q_m']) == 2
            assert isinstance(x['instruction'], str) and x['instruction']
            label = row['labels']
            assert label['token_id'] == TOKENS[label['token']]
            assert label['goal_valid'] == (label['goal'] is not None)
            validate_command(row['provenance']['command'])
            assert row['provenance']['command']['token'] == label['token']
            assert row['provenance']['command']['goal'] == label['goal']
            image = (root/x['image']).resolve()
            assert image.is_relative_to(root.resolve()) and sha(image) == row['provenance']['image_sha256']
            with Image.open(image) as picture:
                assert picture.mode == 'RGB' and picture.size == (640, 480), 'overlaid/incorrect camera frame'
                picture.verify()
            for key, mapping in [(row['episode_key'], episode_splits), (row['layout_id'], layout_splits)]:
                assert key not in mapping or mapping[key] == split, 'cross-split episode/layout'
                mapping[key] = split
            fingerprint = digest({**x, 'image': row['provenance']['image_sha256']})
            assert fingerprint == row['provenance']['model_input_sha256']
            assert fingerprint not in input_splits or input_splits[fingerprint] == split, 'identical model input crossed splits'
            input_splits[fingerprint] = split
            source = row['provenance']['source']
            trial = ROOT/source
            ep = json.loads((trial/'episode.json').read_text())
            before = row['provenance']['observation_step']
            steps = rows_by_source[source]
            obs = ep['initial_observation'] if before == 0 else steps[before-1]['observation']
            assert x['q_rad'] == obs['q_rad'] and x['finger_q_m'] == obs['finger_q_m']
            assert x['instruction'] == obs['task'] and row['provenance']['sim_time'] == obs['sim_time']
            if label['goal_valid']:
                # Independent CPU URDF FK. Requested joint goals come from the
                # saved plan, not the arm's eventual tracking error/end state.
                if label['token'] == '<GRASP>':
                    route = json.loads((trial/'route_selection.json').read_text())
                    q = np.asarray(route['selected']['grasp_q'])
                else:
                    file = {'<TRANSFER>': 'reference_transfer_to_cell.npz', '<PLACE>': 'reference_descend_to_release.npz'}[label['token']]
                    q = np.load(trial/file)['reference'][-1, :6]
                pose = kin.fk(q)
                max_pose = max(max_pose, float(np.max(abs(pose[:3, 3]-label['goal']['position_m']))))
                expected = Rotation.from_quat(label['goal']['quaternion_xyzw']).as_matrix()
                max_rotation = max(max_rotation, float(np.max(abs(pose[:3, :3]-expected))))
                assert max_pose < 1e-6 and max_rotation < 1e-6, 'goal/frame transformation mismatch'
            counts[split] += 1
        reader = ControlDataset(root, split)
        assert len(reader) == len(samples)
        for i in range(len(reader)):
            batch = reader[i]
            assert set(batch['inputs']) == {'image', 'state', 'instruction', 'previous_control'}
            assert tuple(batch['inputs']['image'].shape) == (3, 480, 640)
            assert tuple(batch['inputs']['state'].shape) == (8,)
            assert tuple(batch['targets']['tcp_pose'].shape) == (7,)
    negatives = [json.loads(s) for s in (root/'audit/negative_commands.jsonl').read_text().splitlines()]
    assert not ({r['sample_id'] for r in negatives} & sample_ids), 'failed command used as positive supervision'
    audit = [json.loads(s) for s in (root/'audit/command_outcomes.jsonl').read_text().splitlines()]
    records = {r['sample_id']: r for r in audit}
    for sample_id in sample_ids:
        entry = records[sample_id]
        if not entry.get('terminal'):
            assert entry['positive_supervision'] and entry['outcome']['status'] == 'completed'
    from torch.utils.data import DataLoader
    batch = next(iter(DataLoader(ControlDataset(root, 'train'), batch_size=2, num_workers=0)))
    assert tuple(batch['inputs']['image'].shape[1:]) == (3, 480, 640)
    assert counts == Counter(meta['samples_by_split'])
    result = {'passed': True, 'counts': dict(counts), 'complete_source_episodes': len(sources),
              'unique_layouts': len(layout_splits), 'distinct_positive_episodes': len(episode_splits),
              'original_source_hashes_unchanged': True, 'causal_observation_matches': True,
              'exact_model_input_split_isolation': True, 'failed_commands_excluded': True,
              'model_inputs_allowlist_checked': True, 'pytorch_batch_loads': True,
              'independent_CPU_FK_position_error_m': max_pose,
              'independent_CPU_FK_rotation_matrix_error': max_rotation,
              'no_physics_rerun': True, 'model_training_started': False}
    (root/'validation.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result), flush=True)
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', type=Path, required=True)
    main(p.parse_args().dataset)
