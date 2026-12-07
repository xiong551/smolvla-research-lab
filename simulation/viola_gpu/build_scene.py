"""Import pinned Viola meshes and the saved three-cell task into MuJoCo Warp."""
import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation
import mujoco


def build(source, output, cube_size=None):
    source, output = Path(source), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((source/"task.json").read_text())
    original_cube_size = cfg["cube_size_m"]
    if cube_size is not None:
        cfg["cube_size_m"] = cube_size
        cfg["cube_start_xyz"][2] += (cube_size-original_cube_size)/2
    robot = ET.parse(source/"vendor/viola_gazebo/urdf/viola_gazebo.urdf").getroot()
    for mesh in robot.findall(".//mesh"):
        mesh.set("filename", str(source/"vendor/viola_gazebo/meshes"/mesh.attrib["filename"].split("/")[-1]))
    right = robot.find("joint[@name='joint7_right']")
    right.remove(right.find("mimic"))
    right.find("limit").set("lower", "-0.03")
    right.find("limit").set("upper", "0")
    mj = ET.SubElement(robot, "mujoco")
    ET.SubElement(mj, "compiler", meshdir=str(source/"vendor/viola_gazebo/meshes"), discardvisual="true", fusestatic="false", balanceinertia="true")
    imported = mujoco.MjModel.from_xml_string(ET.tostring(robot, encoding="unicode"))
    imported_file = output/"viola_imported.xml"
    mujoco.mj_saveLastXML(str(imported_file), imported)
    root = ET.parse(imported_file).getroot()
    root.set("model", "viola_three_cells_gpu")
    for asset in root.findall("asset/mesh"):
        asset.set("file", str(source/"vendor/viola_gazebo/meshes"/Path(asset.attrib["file"]).name))
    option = root.find("option")
    if option is None:
        option = ET.SubElement(root, "option")
    option.attrib.update(timestep=str(cfg["physics_dt"]), gravity="0 0 -9.81", integrator="implicitfast", solver="Newton", iterations="20", ls_iterations="10", cone="elliptic")
    visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "global", offwidth="640", offheight="480")
    ET.SubElement(visual, "rgba", haze="0.7 0.72 0.71 1")
    world = root.find("worldbody")
    robot_nodes = list(world)
    mount = ET.SubElement(world, "body", name="viola_base_mount", pos=f"0 0 {cfg['table_top']}")
    for node in robot_nodes:
        world.remove(node)
        mount.append(node)
    for geom in mount.findall(".//geom"):
        geom.attrib.update(rgba="0.14 0.15 0.15 1", contype="1", conaffinity="2", friction="1.5 0.005 0.0001", solref="0.01 1")
        # A finite finger pad also resists twisting around its contact normal.
        # Default 3-D point contacts omit that term when convexifying the STL.
        if geom.get("mesh", "").startswith("link7"):
            geom.set("condim", "4")
    for joint in mount.findall(".//joint"):
        joint.set("damping", "0.005")
    actuator = root.find("actuator")
    if actuator is None:
        actuator = ET.SubElement(root, "actuator")
    gains = [(20, .5), (40, 1), (40, 1), (10, .05), (10, .03), (10, .03)]
    for i, (kp, kd) in enumerate(gains, 1):
        ET.SubElement(actuator, "position", name=f"joint{i}_position", joint=f"joint{i}", kp=str(kp), kv=str(kd))
    for suffix in ["left", "right"]:
        ET.SubElement(actuator, "position", name=f"finger_{suffix}_position", joint="joint7_"+suffix, kp="50", kv="0.7", forcelimited="true", forcerange="-1 1")
    sdf = ET.parse(source/"generated/task.world").getroot()
    for model in sdf.findall("world/model"):
        name = model.attrib["name"]
        if name == "front_camera":
            continue
        model_pose = np.array([float(v) for v in model.findtext("pose", "0 0 0 0 0 0").split()])
        if name == "blue_block":
            model_pose[:3] = cfg["cube_start_xyz"]
        body = ET.SubElement(world, "body", name=name, pos=" ".join(map(str, model_pose[:3])))
        if name == "blue_block":
            ET.SubElement(body, "freejoint", name="blue_block_joint")
        for link in model.findall("link"):
            pos = [float(v) for v in link.findtext("pose", "0 0 0 0 0 0").split()[:3]]
            shape = link.find("visual/geometry/box/size")
            if shape is None:
                continue
            size = [float(v)/2 for v in shape.text.split()]
            if name == "blue_block":
                size = [cfg["cube_size_m"]/2]*3
            rgba = link.findtext("visual/material/diffuse", ".6 .6 .6 1")
            collision = link.find("collision") is not None
            attributes = dict(name=name+"_"+link.attrib["name"], type="box", pos=" ".join(map(str, pos)), size=" ".join(map(str, size)), rgba=rgba, contype="2" if collision else "0", conaffinity="3" if collision else "0", friction="1.0 0.005 0.0001", solref="0.01 1")
            if name == "transparent_box" and collision:
                # The ray renderer does not model acrylic transmission. Keep
                # physical panels solid and show their separate rim/edge geoms.
                attributes["group"] = "3"
            if name == "blue_block":
                attributes["mass"] = str(cfg["cube_mass_kg"])
                attributes["condim"] = "4"
            ET.SubElement(body, "geom", **attributes)
    ET.SubElement(world, "light", name="scene_light", pos="0.4 0.0 2.5", dir="-0.4 0.2 -1", directional="true", ambient="0.35 0.35 0.35", diffuse="0.60 0.60 0.60", specular="0.1 0.1 0.1", castshadow="true")
    cam = cfg["camera"]
    forward = np.array(cam["look_at"])-cam["xyz"]
    pitch = -np.arctan2(forward[2], np.linalg.norm(forward[:2]))
    yaw = np.arctan2(forward[1], forward[0])
    gz_rotation = Rotation.from_euler("xyz", [cam.get("roll", 0), pitch, yaw]).as_matrix()
    rotation = np.column_stack([-gz_rotation[:, 1], gz_rotation[:, 2], -gz_rotation[:, 0]])
    quat = Rotation.from_matrix(rotation).as_quat()
    fovy = np.rad2deg(2*np.arctan(np.tan(cam["horizontal_fov"]/2)*cam["height"]/cam["width"]))
    ET.SubElement(world, "camera", name="front", pos=" ".join(map(str, cam["xyz"])), quat=" ".join(map(str, [quat[3], *quat[:3]])), fovy=str(fovy))
    ET.indent(root)
    path = output/"scene.xml"
    ET.ElementTree(root).write(path, encoding="unicode")
    model = mujoco.MjModel.from_xml_path(str(path))
    cfg["source_environment_id"] = cfg["id"]
    cfg["id"] = "viola_three_cells_mujoco_warp_gpu_prototype_v1"
    cfg["backend"] = {"physics": "mujoco_warp_cuda", "rendering": "mujoco_warp_cuda_ray_tracing", "notice": "Different engine from Gazebo; contacts and actuator dynamics require separate functional validation"}
    (output/"task.json").write_text(json.dumps(cfg, indent=2))
    print(json.dumps({"scene": str(path), "nq": model.nq, "nv": model.nv, "nu": model.nu, "ngeom": model.ngeom, "ncamera": model.ncam, "joints": [model.joint(i).name for i in range(model.njnt)]}))
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cube-size", type=float)
    args = parser.parse_args()
    build(args.source, args.output, args.cube_size)
