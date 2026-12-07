"""State-guided scripted contact check; separated from neural evaluation."""
import argparse
import json
import math
from pathlib import Path
import time
import numpy as np
from gpu_sim import GpuViolaSim, ROOT
from kinematics import ViolaKinematics


def run(sim, output):
    output = Path(output)
    if output.exists():
        raise FileExistsError("Preserve earlier physical mechanism results")
    (output/"frames").mkdir(parents=True)
    (output/"script_source.py").write_bytes(Path(__file__).read_bytes())
    cfg = sim.cfg
    kin = ViolaKinematics(cfg["table_top"])
    obs = sim.reset(seed=2026120511)
    rows = []
    report = {"scope": "state_guided_scripted_physical_contact_check_not_neural_policy", "neural_model_used": False, "object_attachment_used": False, "environment_state_used_for_script_only": True}
    start = time.perf_counter()

    def record(stage):
        rows.append({"stage": stage, **sim.without_image(obs)})
        sim.save_image(obs, output/"frames"/f"{len(rows):04d}.png")

    def move(stage, xyz, gripper):
        nonlocal obs
        q = kin.ik(xyz, initial=obs["q_rad"], soft_orientation=True)
        start_q = np.array(obs["q_rad"])
        max_joint_increment = .008 if stage == "transfer" else .04
        count = max(12, math.ceil(np.max(abs(q-start_q))/max_joint_increment))
        for i in range(count):
            a = (i+1)/count
            smooth = a*a*(3-2*a)
            command = start_q+(q-start_q)*smooth
            obs = sim.step(command.tolist(), gripper, .1)
            record(stage)

    def hold(stage, gripper, count):
        nonlocal obs
        q = list(obs["q_rad"])
        for _ in range(count):
            obs = sim.step(q, gripper, .1)
            record(stage)

    try:
        initial_cube = np.array(obs["block"]["xyz"])
        move("approach", initial_cube[:2].tolist()+[cfg["table_top"]+.095], 1.)
        # Re-read a nudged object instead of descending at a stale XY target.
        cube = obs["block"]["xyz"]
        report["block_displacement_during_approach_m"] = float(np.linalg.norm(np.array(cube)-initial_cube))
        move("recenter", cube[:2]+[cfg["table_top"]+.095], 1.)
        cube = obs["block"]["xyz"]
        move("descend", cube[:2]+[cfg["table_top"]+cfg["cube_size_m"]/2], 1.)
        hold("close", 0., 22)
        cube_before_lift = np.array(obs["block"]["xyz"])
        move("lift", cube_before_lift[:2].tolist()+[cfg["table_top"]+.095], 0.)
        hold("lift_hold", 0., 4)
        report["lift_height_m"] = float(obs["block"]["xyz"][2]-cube_before_lift[2])
        report["grasp_lift_passed"] = bool(report["lift_height_m"] > .025)
        if report["grasp_lift_passed"]:
            move("transfer", [.32, -.075, cfg["table_top"]+.095], 0.)
            hold("release", 1., 18)
            q = cfg["home_q_rad"]
            for _ in range(35):
                obs = sim.step(q, 1., .1)
                record("withdraw")
            hold("settle", 1., 8)
        report["placement_success"] = obs["success"]
        report["final"] = sim.without_image(obs)
    except Exception as exc:
        report["error"] = {"type": type(exc).__name__, "message": str(exc)}
        raise
    finally:
        report["wall_seconds"] = time.perf_counter()-start
        report["control_steps"] = len(rows)
        (output/"report.json").write_text(json.dumps(report, indent=2))
        (output/"observations.jsonl").write_text("\n".join(json.dumps(r) for r in rows)+"\n")
        print(json.dumps({k:v for k,v in report.items() if k != "final"}, indent=2), flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(GpuViolaSim(), args.output)
