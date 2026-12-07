"""URDF forward/IK helper for simulation mechanism checks, not model actions."""
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


class ViolaKinematics:
    def __init__(self, table_top=.72):
        path = Path(__file__).with_name("vendor")/"viola_gazebo/urdf/viola_gazebo.urdf"
        robot = ET.parse(path).getroot()
        self.base = np.eye(4)
        self.base[2, 3] = table_top
        self.origins, self.axes, low, high = [], [], [], []
        for i in range(1, 7):
            joint = robot.find(f"joint[@name='joint{i}']")
            origin = joint.find("origin")
            t = np.eye(4)
            t[:3, :3] = Rotation.from_euler("xyz", [float(x) for x in origin.attrib["rpy"].split()]).as_matrix()
            t[:3, 3] = [float(x) for x in origin.attrib["xyz"].split()]
            self.origins.append(t)
            axis = np.array([float(x) for x in joint.find("axis").attrib["xyz"].split()])
            self.axes.append(axis/np.linalg.norm(axis))
            limits = joint.find("limit").attrib
            low.append(float(limits["lower"]))
            high.append(float(limits["upper"]))
        self.bounds = (np.array(low), np.array(high))
        # Centre between the original STL fingertips; approximate grasp point.
        self.tcp = np.eye(4)
        self.tcp[:3, 3] = [0, .01009, .005]

    def fk(self, q, tcp=True):
        t = self.base.copy()
        for value, origin, axis in zip(q, self.origins, self.axes):
            r = np.eye(4)
            r[:3, :3] = Rotation.from_rotvec(axis*value).as_matrix()
            t = t@origin@r
        return t@self.tcp if tcp else t

    def ik(self, xyz, initial=None, soft_orientation=False):
        desired = Rotation.from_euler("xyz", [np.pi, 0, 0]).as_matrix()
        xyz = np.asarray(xyz)

        def residual(q):
            t = self.fk(q)
            orientation = Rotation.from_matrix(desired.T@t[:3, :3]).as_rotvec()
            return np.r_[(t[:3, 3]-xyz)*(40 if soft_orientation else 10), orientation]

        guesses = [np.zeros(6), [0, -.5, .6, 0, .5, 0], [0, .5, -.6, 0, -.5, 0]]
        if initial is not None:
            guesses.insert(0, np.asarray(initial))
        results = [least_squares(residual, np.clip(q, *self.bounds), bounds=self.bounds, max_nfev=500) for q in guesses]
        result = min(results, key=lambda r: np.linalg.norm(r.fun))
        position_error = np.linalg.norm(self.fk(result.x)[:3, 3]-xyz)
        orientation_limit = .5 if soft_orientation else .08
        if position_error > (.003 if soft_orientation else .006) or np.linalg.norm(result.fun[3:]) > orientation_limit:
            raise ValueError(f"Unreachable prototype waypoint: {xyz.tolist()}, error {position_error:.4f} m")
        return result.x
