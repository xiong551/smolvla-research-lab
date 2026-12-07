"""Verify dynamic RGB updates and task scoring without a model rollout."""
import base64
import io
import json
from pathlib import Path
import numpy as np
from PIL import Image
from gpu_sim import GpuViolaSim, ROOT


def centroid(obs):
    rgb = np.array(Image.open(io.BytesIO(base64.b64decode(obs["image_png_base64"])))).astype(float)
    mask = (rgb[:, :, 2] > 70) & (rgb[:, :, 2] > rgb[:, :, 0]*1.35) & (rgb[:, :, 1] > 35)
    y, x = np.nonzero(mask)
    return {"pixels": len(x), "xy": [float(x.mean()), float(y.mean())] if len(x) else None}


out = ROOT/"results/render_and_goal_corrections"
if out.exists():
    raise FileExistsError("Preserve previous functional checks")
out.mkdir(parents=True)
sim = GpuViolaSim()
first = sim.reset(seed=2026120513)
sim.save_image(first, out/"initial.png")
cfg = sim.cfg
xyz = cfg["box_center_xy"]+[cfg["table_top"]+cfg["box_wall_thickness_m"]+cfg["cube_size_m"]/2+.004]
moved = sim.request("/fixture/set_block", {"purpose": "functional_checker_test", "xyz": xyz})
sim.save_image(moved, out/"fixture_inside_before_settling.png")
for _ in range(9):
    last = sim.step(first["q_rad"], 0., .1)
sim.save_image(last, out/"released_in_tray_empty_hand_closed.png")
a, b = centroid(first), centroid(last)
shift = float(np.linalg.norm(np.array(a["xy"])-b["xy"])) if a["xy"] and b["xy"] else 0
air = sim.request("/fixture/set_block", {"purpose": "functional_checker_test", "xyz": cfg["box_center_xy"]+[cfg["table_top"]+.15]})
checks = {"block_visible_at_old_and_new_positions": a["pixels"] > 20 and b["pixels"] > 20, "rendered_block_position_updates": shift > 20, "settled_released_block_counts_with_closed_empty_hand": last["success"] and not last["gripper_is_open"] and last["success_conditions"]["gripper_clear"], "block_in_air_does_not_count": not air["success"] and not air["success_conditions"]["on_box_floor"]}
report = {"scope": "fixture_only_render_update_and_success_criterion_regression_no_neural_model", "checks": checks, "passed": all(checks.values()), "initial_blue": a, "moved_blue": b, "centroid_shift_pixels": shift, "initial": sim.without_image(first), "released_closed_hand": sim.without_image(last), "air": sim.without_image(air), "gpu_physics": str(sim.d.qpos.device), "gpu_render": str(sim.rc.rgb_data.device)}
(out/"report.json").write_text(json.dumps(report, indent=2))
print(json.dumps({k:v for k,v in report.items() if k not in ["initial", "released_closed_hand", "air"]}, indent=2), flush=True)
