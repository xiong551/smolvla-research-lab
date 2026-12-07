"""Generate a Gazebo Classic scene using the pinned, unmodified StarAI meshes.

Only derived files are changed. No fake object attachment or kinematic grasping.
"""
import argparse
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET
from tray_geometry import tray_dividers


def child(parent, tag, text=None, **attrs):
    el = ET.SubElement(parent, tag, {k: str(v) for k, v in attrs.items()})
    if text is not None:
        el.text = str(text)
    return el


def box_link(model, name, pose, size, rgba, mass=None, collision=True):
    link = child(model, "link", name=name)
    child(link, "pose", " ".join(map(str, pose)) + " 0 0 0")
    if mass:
        inertial = child(link, "inertial")
        child(inertial, "mass", mass)
        inertia = child(inertial, "inertia")
        for key, val in zip(("ixx", "iyy", "izz"), (
            mass * (size[1]**2 + size[2]**2) / 12,
            mass * (size[0]**2 + size[2]**2) / 12,
            mass * (size[0]**2 + size[1]**2) / 12,
        )):
            child(inertia, key, val)
    for kind in (["visual", "collision"] if collision else ["visual"]):
        shape = child(link, kind, name=name + "_" + kind)
        child(child(child(shape, "geometry"), "box"), "size", " ".join(map(str, size)))
        if kind == "visual":
            mat = child(shape, "material")
            child(mat, "ambient", rgba)
            child(mat, "diffuse", rgba)
            if float(rgba.split()[-1]) < 1:
                child(shape, "transparency", 1 - float(rgba.split()[-1]))
                child(mat, "specular", "0.9 0.9 0.9 1")
                child(shape, "cast_shadows", "false")
        else:
            surface = child(shape, "surface")
            ode = child(child(surface, "friction"), "ode")
            child(ode, "mu", 1.0)
            child(ode, "mu2", 1.0)
    return link


def camera_pose(cam):
    dx, dy, dz = [b-a for a, b in zip(cam["xyz"], cam["look_at"])]
    pitch = -math.atan2(dz, math.hypot(dx, dy))
    yaw = math.atan2(dy, dx)
    return cam["xyz"]+[cam.get("roll", 0), pitch, yaw]


def add_camera(parent, cam, pose=None):
    sensor = child(parent, "sensor", name="front", type="camera")
    if pose is not None:
        child(sensor, "pose", " ".join(map(str, pose)))
    child(sensor, "always_on", "true")
    child(sensor, "update_rate", cam["fps"])
    camera = child(sensor, "camera")
    child(camera, "horizontal_fov", cam["horizontal_fov"])
    im = child(camera, "image")
    child(im, "width", cam["width"])
    child(im, "height", cam["height"])
    child(im, "format", "R8G8B8")
    clip = child(camera, "clip")
    child(clip, "near", .01)
    child(clip, "far", 10)
    plugin = child(sensor, "plugin", name="front_camera", filename="libgazebo_ros_camera.so")
    child(child(plugin, "ros"), "namespace", "/viola")
    # Every supported placement keeps the checkpoint's single stream name.
    child(plugin, "camera_name", "front")
    child(plugin, "frame_name", cam.get("optical_frame", "wrist_camera_optical_frame" if cam.get("mount_link") else "front_camera_optical_frame"))


def generate(root: Path, source: Path, cfg: dict):
    out = root / "generated"
    out.mkdir(exist_ok=True)
    robot = ET.parse(source / "urdf/viola_gazebo.urdf").getroot()
    for mesh in robot.findall(".//mesh"):
        name = mesh.attrib["filename"].split("/")[-1]
        path = source / "meshes" / name
        if not path.is_file() or not path.stat().st_size:
            raise FileNotFoundError(path)
        mesh.set("filename", path.resolve().as_uri())
    child(robot, "link", name="world")
    fixed = child(robot, "joint", name="world_to_base", type="fixed")
    child(fixed, "parent", link="world")
    child(fixed, "child", link="base_link")
    child(fixed, "origin", xyz=f"0 0 {cfg['table_top']}", rpy="0 0 0")

    # The upstream right finger mimics the left. Its broad +/-3.14 metre
    # limits are replaced by the left finger's actual travel in this derivative.
    right = robot.find("joint[@name='joint7_right']/limit")
    right.set("lower", "-0.03")
    right.set("upper", "0")
    # Independent force-limited fingers share one aperture target. Do not
    # kinematically impose a finger position through a contacting object.
    right_joint = robot.find("joint[@name='joint7_right']")
    right_joint.remove(right_joint.find("mimic"))
    for link in robot.findall("link"):
        if link.attrib["name"] == "world":
            continue
        gz = child(robot, "gazebo", reference=link.attrib["name"])
        child(gz, "material", "Gazebo/DarkGrey")
        child(gz, "selfCollide", "false")
        if link.attrib["name"].startswith("link7"):
            child(gz, "mu1", 1.5)
            child(gz, "mu2", 1.5)
    control = child(robot, "ros2_control", name="GazeboSystem", type="system")
    child(child(control, "hardware"), "plugin", "gazebo_ros2_control/GazeboSystem")
    for name in [f"joint{i}" for i in range(1, 7)] + ["joint7_left", "joint7_right"]:
        joint = child(control, "joint", name=name)
        child(joint, "command_interface", name="effort")
        child(child(joint, "state_interface", name="position"), "param", "0", name="initial_value")
        child(joint, "state_interface", name="velocity")
        child(joint, "state_interface", name="effort")
    plugin = child(child(robot, "gazebo"), "plugin", name="gazebo_ros2_control", filename="libgazebo_ros2_control.so")
    child(plugin, "parameters", str(root / "controllers.yaml"))
    child(plugin, "robot_param", "robot_description")
    child(plugin, "robot_param_node", "robot_state_publisher")
    cam = cfg["camera"]
    if cam.get("mount_link"):
        if robot.find(f"link[@name='{cam['mount_link']}']") is None:
            raise ValueError("Camera mount link does not exist in the robot")
        mounting = child(robot, "gazebo", reference=cam["mount_link"])
        add_camera(mounting, cam, camera_pose(cam))
    ET.indent(robot)
    # gazebo_ros spawn_entity reads text then lxml parses Unicode; an encoding
    # declaration in that string is rejected by this upstream release.
    ET.ElementTree(robot).write(out / "viola.urdf", encoding="utf-8", xml_declaration=False)

    sdf = ET.Element("sdf", version="1.6")
    world = child(sdf, "world", name="viola_test")
    child(world, "gravity", "0 0 -9.81")
    physics = child(world, "physics", name="ode", type="ode")
    child(physics, "max_step_size", cfg["physics_dt"])
    # Bound startup time so factory service deadlines cannot expire in a few
    # wall milliseconds while the unpaused world advances at maximum speed.
    child(physics, "real_time_update_rate", 1000)
    solver = child(child(physics, "ode"), "solver")
    child(solver, "type", "quick")
    child(solver, "iters", 80)
    light = child(world, "light", name="sun", type="directional")
    child(light, "cast_shadows", "true")
    child(light, "diffuse", cfg.get("light_diffuse", "0.9 0.9 0.9 1"))
    child(light, "direction", "-0.4 0.2 -1")
    scene = child(world, "scene")
    child(scene, "ambient", cfg.get("light_ambient", "0.6 0.6 0.6 1"))
    child(scene, "background", "0.85 0.87 0.9 1")
    table_x, table_y = cfg.get("table_center_xy", [.18, 0])
    table_sx, table_sy = cfg.get("table_size_xy_m", [1., .9])
    for name, pose, size, rgba in [
        ("ground", [0, 0, -0.025], [3, 3, .05], ".70 .72 .71 1"),
        ("table", [table_x, table_y, cfg["table_top"] - .025], [table_sx, table_sy, .05], cfg.get("table_rgba", ".55 .38 .20 1")),
    ]:
        model = child(world, "model", name=name)
        child(model, "static", "true")
        box_link(model, name, pose, size, rgba)
    if cfg.get("reference_desk_details"):
        details = child(world, "model", name="reference_desk_visual_details")
        child(details, "static", "true")
        z = cfg["table_top"]+.0003
        # Stylized image-reference background marks, without collision shapes.
        for index, (x, y, sx, sy) in enumerate([
            (.01, -.12, .055, .016), (.09, -.13, .07, .012),
            (.24, .075, .22, .013), (.37, .09, .08, .010),
            (.48, -.13, .055, .018),
        ]):
            box_link(details, f"worn_finish_{index}", [x, y, z], [sx, sy, .0002], ".76 .74 .65 1", collision=False)
        for index, (x, y) in enumerate([(.20, -.10), (.20, -.025), (.20, .05), (.24, -.10), (.24, .05)]):
            box_link(details, f"placement_tape_{index}", [x, y, z+.0002], [.012, .035, .0002], ".11 .13 .13 1", collision=False)
        neighbour = child(world, "model", name="adjacent_desk")
        child(neighbour, "static", "true")
        box_link(neighbour, "top", [.29, .435, cfg["table_top"]-.025], [.65, .42, .05], ".72 .56 .20 1")
        tiles = child(world, "model", name="floor_tile_lines")
        child(tiles, "static", "true")
        for i in range(-3, 4):
            for axis in range(2):
                pos, dims = [0., 0., .0002], [3., .002, .0003]
                pos[axis] = i*.45
                if axis == 0:
                    dims = [.002, 3., .0003]
                box_link(tiles, f"line_{axis}_{i+3}", pos, dims, ".40 .42 .41 1", collision=False)
    cube = child(world, "model", name="blue_block")
    child(cube, "pose", " ".join(map(str, cfg["cube_start_xyz"])) + " 0 0 0")
    box_link(cube, "block", [0, 0, 0], [cfg["cube_size_m"]]*3, cfg.get("cube_rgba", "0.02 0.55 0.95 1"), cfg["cube_mass_kg"])
    box = child(world, "model", name="transparent_box")
    child(box, "static", "true")
    x, y = cfg["box_center_xy"]
    sx, sy = cfg["box_inner_xy_m"]
    t, h = cfg["box_wall_thickness_m"], cfg["box_wall_height_m"]
    z = cfg["table_top"]
    box_link(box, "floor", [x, y, z + t/2], [sx+2*t, sy+2*t, t], cfg.get("box_floor_rgba", ".65 .9 1 .25"))
    for axis in (0, 1):
        for sign in (-1, 1):
            pose = [x, y, z + t + h/2]
            pose[axis] += sign * ((sx if axis == 0 else sy) + t)/2
            dims = [t, sy+2*t, h] if axis == 0 else [sx+2*t, t, h]
            box_link(box, f"wall_{axis}_{sign}", pose, dims, cfg.get("box_panel_rgba", ".65 .9 1 .25"))
    edge = cfg.get("box_edge_width_m", 0)
    for divider in tray_dividers(cfg):
        cx, cy = divider["center_xy"]
        dx, dy = divider["size_xy_m"]
        name = f"divider_{divider['index']}"
        box_link(box, name, [cx, cy, z+t+h/2], [dx, dy, h], cfg.get("box_panel_rgba", ".65 .9 1 .25"))
        if edge:
            axis = cfg.get("box_partition_axis", 1)
            dims = [dx, edge, edge] if axis == 1 else [edge, dy, edge]
            for level, height in [("bottom", z+t), ("rim", z+t+h)]:
                box_link(box, name+"_"+level, [cx, cy, height], dims, cfg.get("box_edge_rgba", ".8 .9 .95 .6"), collision=False)
    if edge:
        edge_rgba = cfg.get("box_edge_rgba", ".8 .9 .95 .6")
        for axis in range(2):
            for sign in (-1, 1):
                for level, height in [("bottom", z+t), ("rim", z+t+h)]:
                    pos = [x, y, height]
                    pos[axis] += sign*((sx if axis == 0 else sy)+t)/2
                    dims = [edge, sy+2*t, edge] if axis == 0 else [sx+2*t, edge, edge]
                    box_link(box, f"edge_{axis}_{sign}_{level}", pos, dims, edge_rgba, collision=False)
        for i in (-1, 1):
            for j in (-1, 1):
                box_link(box, f"corner_{i}_{j}", [x+i*(sx+t)/2, y+j*(sy+t)/2, z+t+h/2], [edge, edge, h], edge_rgba, collision=False)
    if not cam.get("mount_link"):
        model = child(world, "model", name="front_camera")
        child(model, "static", "true")
        child(model, "pose", " ".join(map(str, camera_pose(cam))))
        add_camera(child(model, "link", name="camera_link"), cam)
    state = child(world, "plugin", name="gazebo_ros_state", filename="libgazebo_ros_state.so")
    child(child(state, "ros"), "namespace", "/gazebo")
    child(state, "update_rate", 30)
    ET.indent(sdf)
    ET.ElementTree(sdf).write(out / "task.world", encoding="utf-8", xml_declaration=True)
    (out / "task.json").write_text(json.dumps(cfg, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--source", type=Path)
    args = parser.parse_args()
    source = args.source or args.root / "vendor/viola_gazebo"
    generate(args.root, source, json.loads((args.root / "task.json").read_text()))
