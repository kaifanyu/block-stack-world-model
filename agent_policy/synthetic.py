"""Offline supervised training examples only. Sample scenes without reading benchmark files."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from cube_pick.varied_boxes import VariedBoxEnv
from .geometry import project
from .hand import GRASPS


def fmt(rgb):
    return " ".join(map(str, rgb))


class PaintedEnv(VariedBoxEnv):
    def __init__(self, *args, style, **kwargs):
        self.style = style
        super().__init__(*args, **kwargs)

    def build_xml(self, config):
        xml = super().build_xml(config)
        root = ET.fromstring(xml)
        asset = root.find("asset")
        for name, paint in self.style.items():
            geom = root.find(f".//geom[@name='{name}']")
            c, d, repeat, pattern = paint
            ET.SubElement(
                asset,
                "texture",
                name=name,
                type="2d",
                builtin=pattern,
                rgb1=fmt(c),
                rgb2=fmt(d),
                width="64",
                height="64",
            )
            ET.SubElement(
                asset,
                "material",
                name=name,
                texture=name,
                texrepeat=f"{repeat} {repeat}",
                specular="0.4",
                shininess="0.5",
            )
            geom.set("material", name)
            geom.attrib.pop("rgba", None)
        return ET.tostring(root, encoding="unicode")


NAMES = ["cube", "object_1", "object_2", "object_3"]


def shard(job):
    index, count, folder = job
    rng = np.random.default_rng([83291, index])
    u = rng.uniform

    def color():
        return u(0.04, 0.99, 3) if rng.random() < 0.85 else np.repeat(u(0.04, 0.99), 3)

    style = {name: [color(), color(), u(1, 4), "checker"] for name in NAMES}
    env = PaintedEnv(seed=321, resolution=128, style=style)
    m, d = env.model, env.data
    env.renderer = mujoco.Renderer(m, height=128, width=128)
    label = mujoco.Renderer(m, height=256, width=256)
    label.enable_segmentation_rendering()
    geom = np.array(env.object_geoms)
    mats = m.geom_matid[geom].copy()
    data = np.zeros((count, 128, 128, 7), np.uint8)
    yy, xx = np.mgrid[:128, :128] + 0.5
    try:
        for i in range(count):
            view = rng.integers(2)
            m.geom_rgba[env.table_geom, :3] = (
                u(0.08, 0.74, 3) if rng.random() < 0.58 else u(0.16, 0.36, 3)
            )
            m.geom_rgba[env.ground_geom, :3] = (
                color() if rng.random() < 0.5 else [0.12, 0.15, 0.20]
            )
            m.light_diffuse[:] = u(0.36, 1.58)
            many = rng.random() < 0.32
            paint = color()
            tex = rng.random() < 0.22
            carry = rng.random() < 0.45
            nsrc = rng.integers(0, 5 - int(carry))
            if not carry and rng.random() < 0.44:
                nsrc = 4
            stack = 4 - nsrc - int(carry)
            xy = []
            goal = np.array([0.16, 0.0]) + u(-0.018, 0.018, 2)
            top = 0.0
            heights = rng.choice([0.055, 0.085], 4)
            widths = rng.choice([0.05, 0.055, 0.06], 4)
            centers = []
            for j, g in enumerate(geom):
                w, h = widths[j], heights[j]
                m.geom_size[g] = [w / 2, w / 2, h / 2]
                m.geom_matid[g] = mats[j] if tex else -1
                m.geom_rgba[g, :3] = [0.5] * 3 if tex else paint if many else color()
                if j < nsrc:
                    for _ in range(200):
                        p = u([-0.366, -0.252], [-0.068, 0.252])
                        if all(max(abs(p - q)) > 0.060 for q in xy):
                            break
                    xy.append(p)
                    pos = [*p, h / 2]
                    centers.append(project(np.array([pos]), 128)[view, 0])
                elif j < nsrc + stack:
                    goal += u(-0.007, 0.007, 2)
                    pos = [*goal, top + h / 2]
                    top += h
                else:
                    p = (
                        goal + u(-0.022, 0.022, 2)
                        if rng.random() < 0.75
                        else u([-0.365, -0.23], [-0.06, 0.23])
                    )
                    z = top + h / 2 + u(0.005, 0.105) if p[0] > 0 else u(0.12, 0.25)
                    pos = [*p, z]
                k = env.object_qids[j]
                d.qpos[k : k + 3] = pos
                quat = np.r_[
                    1.0, rng.normal(0, 0.035 if carry and j == 3 else 0.003, 3)
                ]
                d.qpos[k + 3 : k + 7] = quat / np.linalg.norm(quat)
            if carry:
                profile = GRASPS["profiles"][int(round(w * 1000 / 5)) - 9]
                a, b, c = profile["grasp_center_local"]
                d.qpos[env.qids[:3]] = (
                    np.array(pos)
                    - [c, b, -a]
                    + u([-0.011, -0.01, -0.005], [0.024, 0.011, 0.033])
                )
                d.qpos[env.qids[3:]] = np.array(profile["closed"]) + rng.normal(
                    0.0, 0.13, 22
                )
                if rng.random() < 0.08:
                    d.qpos[env.object_qids[3] + 2] = -2.0
            else:
                d.qpos[env.qids[:3]] = (
                    [-0.25, -0.25, 0.69] if i % 2 else [-0.50, -0.50, 0.745]
                )
            mujoco.mj_forward(m, d)
            for r in (env.renderer, label):
                r.update_scene(
                    d, camera=("front", "side")[view], scene_option=env.visual_options
                )
            data[i, :, :, :3] = env.renderer.render()
            seg = label.render()
            ids = np.where(seg[:, :, 1] == mujoco.mjtObj.mjOBJ_GEOM, seg[:, :, 0], -1)

            def down(mask):
                return (mask.reshape(128, 2, 128, 2).mean((1, 3)) * 255).round()

            data[i, :, :, 3] = down(np.isin(ids, geom[:nsrc]))
            if stack:
                data[i, :, :, 4] = down(ids == geom[nsrc + stack - 1])
            if carry:
                data[i, :, :, 5] = down(ids == geom[3])
            for x, y in centers:
                data[i, :, :, 6] = np.maximum(
                    data[i, :, :, 6], 255 * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / 4)
                )
        np.save(folder / f"{index:03}.npy", data)
        return index
    finally:
        label.close()
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--shards", type=int, default=68)
    p.add_argument("--size", type=int, default=256)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(8) as pool:
        for j in pool.map(shard, [(i, a.size, a.out) for i in range(a.shards)]):
            print(j, flush=True)
