"""Calibrated grasp profiles and integration of commanded actuator targets."""

import json
from pathlib import Path

import numpy as np

GRASPS = json.loads(Path(__file__).with_name("sharpa-size-grasps.json").read_text())
FLEX = np.array(
    [name.endswith(("PIP", "DIP", "IP", "MCP_FE")) for name in GRASPS["joint_names"]]
)
SCALE = np.r_[np.full(3, 0.015), np.full(22, 0.15)]
LOW = np.array(
    [-0.5, -0.5, 0.03, -0.1745, -0.3491, -0.5236, -0.3491, 0]
    + [-np.pi / 18, -0.3491, 0, 0] * 3
    + [0, -np.pi / 18, -0.3491, 0, 0]
)
HIGH = np.array(
    [0.5, 0.5, 0.75, 1.9199, 0.3491, 1.3963, 0.3491, 1.7453]
    + [1.5708, 0.3491, 1.7453, 1.3963] * 3
    + [0.2618, 1.5708, 0.3491, 1.7453, 1.3963]
)
GOAL = np.array([0.16, 0.0])


class Hand:
    def home(self):
        # Saturate XY from anywhere in the released reset envelope without reading it.
        self.rgb = yield "home", np.tile(np.r_[-1, -1, 1, np.zeros(22)], (36, 1))
        self.cmd = np.r_[-0.5, -0.5, 0.745, GRASPS["profiles"][1]["open"]]

    def move(self, name, xyz, fingers, speed=0.011, hold=3, ramp=0):
        start = self.cmd.copy()
        dest = np.clip(np.r_[xyz, fingers], LOW, HIGH)
        limit = np.minimum(SCALE, np.r_[np.full(3, speed), np.ones(22)])
        steps = max(1, ramp, int(np.ceil(np.max(np.abs(dest - start) / limit))))
        actions = []
        for t in range(1, steps + hold + 1):
            waypoint = start + (dest - start) * min(1, t / steps)
            action = np.clip((waypoint - self.cmd) / SCALE, -1, 1).astype(np.float32)
            self.cmd = np.clip(self.cmd + action * SCALE, LOW, HIGH)
            actions.append(action)
        self.rgb = yield name, np.array(actions)
