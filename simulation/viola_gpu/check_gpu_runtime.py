"""Render the imported scene and measure CUDA physics/rendering separately."""
import json
import argparse
from pathlib import Path
import time
from gpu_sim import GpuViolaSim

root = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument("--output", type=Path, default=root/"results/runtime_first_check")
args = parser.parse_args()
out = args.output
if out.exists():
    raise FileExistsError("Preserve the first runtime check")
out.mkdir(parents=True)
begin = time.perf_counter()
sim = GpuViolaSim()
load = time.perf_counter()-begin
first = sim.reset(seed=2026120507)
sim.save_image(first, out/"initial.png")
last = first
timings = []
for i in range(10):
    q = list(first["q_rad"])
    q[0] += .15
    last = sim.step(q, 1.)
    timings.append({k:last[k] for k in ["physics_wall_seconds", "render_wall_seconds", "environment_wall_seconds"]})
sim.save_image(last, out/"arm_moved.png")
report = {"scope": "gpu_physics_and_gpu_rendering_mechanism_check_not_model_evaluation", "startup_and_jit_seconds": load, "physics_device": last["physics_device"], "render_device": last["render_device"], "timed_steps": timings, "initial": sim.without_image(first), "last": sim.without_image(last)}
(out/"report.json").write_text(json.dumps(report, indent=2))
print(json.dumps({k:v for k,v in report.items() if k not in ["initial", "last"]}, indent=2), flush=True)
