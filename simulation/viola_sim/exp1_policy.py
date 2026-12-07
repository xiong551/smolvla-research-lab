"""Original SmolVLA checkpoint adapter for this simulator.

The adapter accepts either verified calibration or explicitly selected nominal
official-range mapping for a simulation prototype. It never opens a serial port.
"""
import io
import base64
import hashlib
import json
import math
from pathlib import Path
import time


class MotorMapping:
    def __init__(self, path, allow_official_nominal=False):
        self.data = json.loads(Path(path).read_text())
        nominal = self.data.get("mode") == "official_urdf_range_nominal"
        if self.data.get("verified") is not True and not (nominal and allow_official_nominal):
            raise ValueError("Motor/URDF calibration is not verified. Supply the real driver normalization and reference-pose correspondence before model control.")
        self.channels = self.data["channels"]
        if [c["name"] for c in self.channels] != [f"Motor_{i}.pos" for i in range(6)]:
            raise ValueError("Calibration must preserve the dataset's six motor channel names and order")
        if sorted(c["sim_joint"] for c in self.channels) != [f"joint{i}" for i in range(1, 7)]:
            raise ValueError("Calibration must map the motor channels to six distinct simulated joints")
        self.sim_indices = [int(c["sim_joint"][5:])-1 for c in self.channels]
        for c in self.channels:
            if not all(isinstance(c[k], (int, float)) and math.isfinite(c[k]) for k in ["scale_rad_per_unit", "offset_rad"]):
                raise ValueError("Calibration has missing/nonfinite scale or offset")
            if c["scale_rad_per_unit"] == 0:
                raise ValueError("Motor scale must be nonzero")
        self.closed = self.data["gripper_normalized_closed"]
        self.open = self.data["gripper_normalized_open"]
        if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in [self.closed, self.open]) or self.closed == self.open:
            raise ValueError("Gripper calibration is incomplete")
        self.sha256 = hashlib.sha256(Path(path).read_bytes()).hexdigest()

    def state(self, observation):
        state = [(observation["q_rad"][index]-c["offset_rad"])/c["scale_rad_per_unit"] for index, c in zip(self.sim_indices, self.channels)]
        return state + [self.closed+(self.open-self.closed)*observation["gripper_open"]]

    def action(self, values):
        if len(values) != 7 or not all(math.isfinite(float(v)) for v in values):
            raise ValueError("Expected seven finite, denormalized model action channels")
        q = [0.0]*6
        for value, c, index in zip(values[:6], self.channels, self.sim_indices):
            q[index] = float(value)*c["scale_rad_per_unit"]+c["offset_rad"]
        opening = (float(values[6])-self.closed)/(self.open-self.closed)
        return q, min(1.0, max(0.0, opening))


class ExperimentOnePolicy:
    def __init__(self, checkpoint, calibration, tokenizer, device="cpu", allow_official_nominal=False):
        # Validate before importing torch or allocating model memory.
        self.mapping = MotorMapping(calibration, allow_official_nominal=allow_official_nominal)
        checkpoint = Path(checkpoint)
        if not (checkpoint/"model.safetensors").is_file():
            raise FileNotFoundError("Full experiment-one weights are required; metadata-only downloads cannot load a model")
        import torch
        import numpy as np
        from PIL import Image
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
        self.torch, self.np, self.Image = torch, np, Image
        self.device = device
        config = SmolVLAConfig.from_pretrained(checkpoint, local_files_only=True)
        config.device = device
        config.load_vlm_weights = False
        config.vlm_model_name = str(tokenizer)
        config.compile_model = False
        # Keep checkpoint chunk size, flow steps and execution prefix unchanged.
        self.policy = SmolVLAPolicy.from_pretrained(checkpoint, config=config, local_files_only=True, strict=True)
        self.policy.eval()
        self.pre, self.post = make_pre_post_processors(config, pretrained_path=checkpoint, preprocessor_overrides={
            "device_processor": {"device": device},
            "tokenizer_processor": {"tokenizer_name": str(tokenizer)},
        })

    def reset(self):
        self.policy.reset()
        for processor in (self.pre, self.post):
            if hasattr(processor, "reset"):
                processor.reset()

    def select(self, observation):
        total_started = time.perf_counter()
        rgb = self.np.array(self.Image.open(io.BytesIO(base64.b64decode(observation["image_png_base64"]))).convert("RGB"))
        batch = self.pre({
            "observation.state": self.torch.tensor(self.mapping.state(observation), dtype=self.torch.float32),
            "observation.images.front": self.torch.from_numpy(rgb).permute(2, 0, 1).float()/255,
            "task": observation["task"],
        })
        generates_chunk = self.policy._check_get_actions_condition()
        if self.device.startswith("cuda"):
            self.torch.cuda.synchronize(self.device)
        started = time.perf_counter()
        with self.torch.inference_mode():
            normalized_action = self.policy.select_action(batch)
        if self.device.startswith("cuda"):
            self.torch.cuda.synchronize(self.device)
        selection_seconds = time.perf_counter()-started
        motor_action = self.post(normalized_action).detach().cpu().reshape(-1).tolist()
        q, opening = self.mapping.action(motor_action)
        return {
            "q_rad": q, "gripper_open": opening,
            "motor_action": motor_action, "generates_chunk": generates_chunk,
            "action_selection_wall_seconds": selection_seconds,
            "policy_pipeline_wall_seconds": time.perf_counter()-total_started,
            "calibration_sha256": self.mapping.sha256,
        }
