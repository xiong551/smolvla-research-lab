"""One-world Viola with CUDA physics and CUDA ray rendering, without ROS/HTTP."""
import base64
import io
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
import numpy as np
from PIL import Image
import mujoco
import mujoco_warp as mw
import warp as wp

ROOT = Path(__file__).resolve().parent
SOURCE = Path(os.environ.get("VIOLA_SOURCE_ROOT", str(ROOT.parent / "viola_sim")))
sys.path.insert(0, str(SOURCE))
from task_metrics import placement_conditions


class GpuViolaSim:
    def __init__(self, url=None, scene_dir=None):
        wp.init()
        if not wp.get_cuda_devices():
            raise RuntimeError("GPU physics must not silently fall back to CPU")
        wp.set_device("cuda:0")
        self.scene_dir = Path(scene_dir) if scene_dir else ROOT/"generated"
        self.cfg = json.loads((self.scene_dir/"task.json").read_text())
        self.mjm = mujoco.MjModel.from_xml_path(str(self.scene_dir/"scene.xml"))
        self.mjd = mujoco.MjData(self.mjm)
        self.block_q = int(self.mjm.joint("blue_block_joint").qposadr[0])
        self.block_v = int(self.mjm.joint("blue_block_joint").dofadr[0])
        self.wrist_id = self.mjm.body("link6").id
        self._set_initial_cpu()
        mujoco.mj_forward(self.mjm, self.mjd)
        self.m = mw.put_model(self.mjm)
        self.d = mw.put_data(self.mjm, self.mjd, nworld=1, nconmax=512, njmax=512)
        assert self.d.qpos.device.is_cuda
        self.rc = mw.create_render_context(self.mjm, nworld=1, cam_res=(640, 480), render_rgb=[True], render_depth=[False], use_shadows=True, use_textures=False)
        self.rgb_gpu = wp.empty((1, 480, 640), dtype=wp.vec3)
        self.graphs = {}
        self.render_graph = None
        self.ticks, self.steps = 0, 0
        self.seed = 0
        self.hold_start = None
        self.ever_lifted = False
        self.finger_target = np.zeros(2)
        self.last_timing = {}
        # Compile kernels before reporting a timed episode.
        mw.step(self.m, self.d)
        self._physics_graph(67)
        self._physics_graph(100)
        mw.forward(self.m, self.d)
        mw.refit_bvh(self.m, self.d, self.rc)
        mw.render(self.m, self.d, self.rc)
        mw.get_rgb(self.rc, 0, self.rgb_gpu)
        wp.synchronize()
        with wp.ScopedCapture() as capture:
            mw.forward(self.m, self.d)
            mw.refit_bvh(self.m, self.d, self.rc)
            mw.render(self.m, self.d, self.rc)
            mw.get_rgb(self.rc, 0, self.rgb_gpu)
        self.render_graph = capture.graph
        print(json.dumps({"physics_device": str(self.d.qpos.device), "render_device": str(self.rc.rgb_data.device), "gpu": wp.get_device().name, "kernels_ready": True}), flush=True)

    def _set_initial_cpu(self):
        mujoco.mj_resetData(self.mjm, self.mjd)
        self.mjd.qpos[:6] = self.cfg["home_q_rad"]
        self.mjd.qpos[6:8] = 0
        self.mjd.qpos[self.block_q:self.block_q+3] = self.cfg["cube_start_xyz"]
        self.mjd.qpos[self.block_q+3:self.block_q+7] = [1, 0, 0, 0]
        self.mjd.ctrl[:] = np.r_[self.cfg["home_q_rad"], 0., 0.]

    def _physics_graph(self, iterations):
        if iterations not in self.graphs:
            with wp.ScopedCapture() as capture:
                for _ in range(iterations):
                    mw.step(self.m, self.d)
            self.graphs[iterations] = capture.graph
        return self.graphs[iterations]

    def _advance(self, iterations):
        wp.capture_launch(self._physics_graph(iterations))
        wp.synchronize()
        self.ticks += iterations

    def wait_ready(self, timeout=90):
        return {"status": "ready", "physics_device": str(self.d.qpos.device), "render_device": str(self.rc.rgb_data.device)}

    def reset(self, seed=0, xyz=None):
        self._set_initial_cpu()
        if xyz is not None:
            self.mjd.qpos[self.block_q:self.block_q+3] = xyz
        mujoco.mj_forward(self.mjm, self.mjd)
        self.d = mw.put_data(self.mjm, self.mjd, nworld=1, nconmax=512, njmax=512)
        # CUDA graphs reference data buffers. New reset buffers need new graphs.
        self.graphs = {}
        self.render_graph = None
        self.ticks, self.steps, self.seed = 0, 0, seed
        self.hold_start, self.ever_lifted = None, False
        self.finger_target = np.zeros(2)
        for _ in range(20):
            self._advance(100)
        return self.observation()

    def step(self, q_rad, gripper_open, dt=None):
        begin = time.perf_counter()
        duration = self.cfg["control_dt"] if dt is None else dt
        q = np.asarray(q_rad, dtype=float)
        if q.shape != (6,) or not np.isfinite(q).all() or not 0 <= gripper_open <= 1:
            raise ValueError("Expected six finite joints and a gripper fraction in [0, 1]")
        iterations = round(duration/self.cfg["physics_dt"])
        positions = self.d.qpos.numpy()[0]
        limits = np.array([2.27, 1.57, 1.57, 2.27, 1.57, 2.27])
        target = positions[:6]+np.clip(np.clip(q, -limits, limits)-positions[:6], -duration, duration)
        finger_goal = -.03*(1-gripper_open)
        # Advance the commanded trajectory even when contact stops the fingers.
        # Restarting from measured contact position caps the sustained force.
        self.finger_target += np.clip(finger_goal-self.finger_target, -.04*duration, .04*duration)
        self.d.ctrl.assign(np.r_[target, self.finger_target].astype(np.float32)[None, :])
        physics_start = time.perf_counter()
        self._advance(iterations)
        physics_seconds = time.perf_counter()-physics_start
        self.steps += 1
        obs = self.observation()
        self.last_timing = {"physics_wall_seconds": physics_seconds, "environment_wall_seconds": time.perf_counter()-begin}
        obs.update(self.last_timing, applied_target_q_rad=target.tolist(), advanced_sim_seconds=iterations*self.cfg["physics_dt"])
        return obs

    def observation(self):
        render_start = time.perf_counter()
        if self.render_graph is None:
            mw.forward(self.m, self.d)
            mw.refit_bvh(self.m, self.d, self.rc)
            mw.render(self.m, self.d, self.rc)
            mw.get_rgb(self.rc, 0, self.rgb_gpu)
            wp.synchronize()
            with wp.ScopedCapture() as capture:
                mw.forward(self.m, self.d)
                mw.refit_bvh(self.m, self.d, self.rc)
                mw.render(self.m, self.d, self.rc)
                mw.get_rgb(self.rc, 0, self.rgb_gpu)
            self.render_graph = capture.graph
        else:
            wp.capture_launch(self.render_graph)
            wp.synchronize()
        rgb = np.clip(self.rgb_gpu.numpy()[0]*255, 0, 255).astype(np.uint8)
        render_seconds = time.perf_counter()-render_start
        qpos = self.d.qpos.numpy()[0]
        qvel = self.d.qvel.numpy()[0]
        xyz = qpos[self.block_q:self.block_q+3].tolist()
        quat = qpos[self.block_q+3:self.block_q+7]
        wrist = self.d.xpos.numpy()[0, self.wrist_id].tolist()
        block = {"xyz": xyz, "quat_xyzw": [*quat[1:].tolist(), float(quat[0])], "velocity": qvel[self.block_v:self.block_v+3].tolist()}
        gripper_open = bool(qpos[6] > -.01)
        gripper_clear = bool(np.linalg.norm(np.array(wrist)-xyz) > .10)
        conditions = placement_conditions(block, self.cfg, gripper_open, gripper_clear)
        # Once the hand is away, an object on the tray floor is released.
        # Closing the empty hand later must not invalidate that completed goal.
        conditions.pop("jaws_open")
        conditions["released_and_hand_clear"] = gripper_clear
        sim_time = self.ticks*self.cfg["physics_dt"]
        self.ever_lifted |= xyz[2] > self.cfg["table_top"]+self.cfg["cube_size_m"]/2+.03
        if all(conditions.values()) and self.hold_start is None:
            self.hold_start = sim_time
        if not all(conditions.values()):
            self.hold_start = None
        success = self.hold_start is not None and sim_time-self.hold_start >= self.cfg["success_hold_seconds"]
        buf = io.BytesIO()
        Image.fromarray(rgb).save(buf, "PNG")
        efforts = self.d.actuator_force.numpy()[0, -2:].tolist() if hasattr(self.d, "actuator_force") else [None, None]
        return {"environment_id": self.cfg["id"], "prototype": True, "physics_device": str(self.d.qpos.device), "render_device": str(self.rc.rgb_data.device), "sim_time": sim_time, "image_time": sim_time, "q_rad": qpos[:6].tolist(), "finger_q_m": qpos[6:8].tolist(), "gripper_open": float(np.clip(1+qpos[6]/.03, 0, 1)), "gripper_is_open": gripper_open, "finger_efforts_n": efforts, "block": block, "wrist_xyz": wrist, "task": self.cfg["instruction"], "control_steps": self.steps, "success": bool(success), "ever_lifted": bool(self.ever_lifted), "success_conditions": conditions, "experiment1_model_mapping_verified": False, "seed": self.seed, "render_wall_seconds": render_seconds, "image_png_base64": base64.b64encode(buf.getvalue()).decode("ascii")}

    def request(self, path, payload=None):
        if path == "/health":
            return {**self.wait_ready(), "sim_time": self.ticks*self.cfg["physics_dt"]}
        if path == "/fixture/set_block" and payload.get("purpose") == "functional_checker_test":
            q = self.d.qpos.numpy()
            v = self.d.qvel.numpy()
            q[0, self.block_q:self.block_q+3] = payload["xyz"]
            q[0, self.block_q+3:self.block_q+7] = [1, 0, 0, 0]
            v[0, self.block_v:self.block_v+6] = 0
            self.d.qpos.assign(q)
            self.d.qvel.assign(v)
            self.hold_start = None
            return self.observation()
        raise ValueError("Unsupported in-process simulator request")

    @staticmethod
    def save_image(observation, path):
        Path(path).write_bytes(base64.b64decode(observation["image_png_base64"]))

    @staticmethod
    def without_image(observation):
        return {k:v for k,v in observation.items() if k != "image_png_base64"}
