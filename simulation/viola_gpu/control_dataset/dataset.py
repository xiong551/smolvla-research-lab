"""PyTorch reader for the new supervision, not a continuous-action trainer."""
from pathlib import Path
import json

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

from contract import MODEL_INPUTS, TOKENS


class ControlDataset(Dataset):
    def __init__(self, root, split='train'):
        if split not in ('train', 'validation', 'test'):
            raise ValueError('invalid split')
        self.root = Path(root).resolve()
        self.rows = [json.loads(s) for s in (self.root/'splits'/(split+'.jsonl')).read_text().splitlines()]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        source = row['inputs']
        if set(source) != set(MODEL_INPUTS):
            raise ValueError('unapproved model input field')
        path = (self.root/source['image']).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError('image path outside dataset')
        with Image.open(path) as image:
            rgb = np.array(image.convert('RGB'), copy=True)
        previous = source['previous_result']
        token = previous['token']
        previous_id = -1 if token is None else TOKENS[token]
        statuses = {'none': 0, 'completed': 1, 'failed': 2}
        goal = row['labels']['goal']
        return {
            # No privileged audit fields, success scores or future frames.
            'inputs': {'image': torch.from_numpy(rgb).permute(2, 0, 1).float()/255.,
                       'state': torch.tensor(source['q_rad']+source['finger_q_m'], dtype=torch.float32),
                       'instruction': source['instruction'],
                       'previous_control': torch.tensor([previous_id, statuses[previous['status']]], dtype=torch.long)},
            'targets': {'control_id': torch.tensor(row['labels']['token_id'], dtype=torch.long),
                        'tcp_pose': torch.tensor(goal['position_m']+goal['quaternion_xyzw'] if goal else [0.]*7, dtype=torch.float32),
                        'goal_valid': torch.tensor(row['labels']['goal_valid'], dtype=torch.bool),
                        'target_id': torch.tensor(-1 if goal is None else 0 if goal['target_ref'] == 'blue_block'
                            else int(goal['target_ref'].split('_')[-1])+1, dtype=torch.long)}}
