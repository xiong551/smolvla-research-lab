"""Geometry checks for a cube fully inside the box; simulation units are metres."""
import numpy as np
from scipy.spatial.transform import Rotation
from tray_geometry import tray_cells


def placement_conditions(block, config, jaws_open, gripper_clear):
    position = np.asarray(block["xyz"])
    rotation = Rotation.from_quat(block["quat_xyzw"]).as_matrix()
    extent = np.abs(rotation) @ np.full(3, config["cube_size_m"]/2)
    margin = np.asarray(config["box_inner_xy_m"])/2 - np.abs(position[:2]-config["box_center_xy"])-extent[:2]
    floor = config["table_top"]+config["box_wall_thickness_m"]
    inside_cell = any(np.all(np.asarray(cell["inner_xy_m"])/2-np.abs(position[:2]-cell["center_xy"])-extent[:2] >= 0) for cell in tray_cells(config))
    return {
        "inside": bool(np.all(margin >= 0)),
        "inside_compartment": bool(inside_cell),
        "on_box_floor": bool(abs(position[2]-extent[2]-floor) < .009),
        "slow": bool(np.linalg.norm(block["velocity"]) < config["max_cube_speed_m_s"]),
        "jaws_open": bool(jaws_open),
        "gripper_clear": bool(gripper_clear),
    }
