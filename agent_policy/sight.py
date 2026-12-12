"""Two 128px RGB views -> silhouette estimates and metric box fits."""

import functools
from pathlib import Path
from dataclasses import dataclass
import numpy as np
import torch
from scipy import ndimage
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull

from .geometry import CORNERS, parts, project, unproject
from .net import Net


@dataclass
class Box:
    xy: np.ndarray
    w: float
    h: float
    quality: float


@functools.cache
def model():
    net = Net()
    net.load_state_dict(
        torch.load(
            Path(__file__).with_name("segment.pt"),
            map_location="cpu",
            weights_only=True,
        )
    )
    return net.eval().to(memory_format=torch.channels_last)


@functools.lru_cache(maxsize=1)
@torch.inference_mode()
def infer(raw):
    rgb = np.frombuffer(raw, np.uint8).reshape(2, 128, 128, 3)
    x = torch.from_numpy(rgb.copy()).permute(0, 3, 1, 2).float() / 127.5 - 1
    return model()(x).sigmoid().numpy().transpose(1, 0, 2, 3)


def predict(rgb):
    if rgb.shape != (2, 128, 128, 3) or rgb.dtype != np.uint8:
        raise ValueError("Expected two 128x128 RGB uint8 images")
    return infer(rgb.tobytes())


def peaks(heat):
    y, x = np.where((heat == ndimage.maximum_filter(heat, 5)) & (heat > 0.28))
    for j, i in zip(y, x):
        yy, xx = np.mgrid[
            max(0, j - 2) : min(128, j + 3), max(0, i - 2) : min(128, i + 3)
        ]
        wt = heat[yy, xx] ** 1.5
        yield (
            np.array([np.average(xx, weights=wt), np.average(yy, weights=wt)]) + 0.5,
            heat[j, i],
        )


def proposals(heat):
    # Find centers consistent in both views under a range of table heights.
    points = [list(peaks(frame)) for frame in heat]
    choices = []
    for a, ca in points[0]:
        for b, cb in points[1]:

            def ray(h):
                return np.array(
                    [unproject(a, h / 2, 0, 128), unproject(b, h / 2, 1, 128)]
                )

            lo, hi = ray(0.055), ray(0.085)
            delta = (hi[0] - hi[1]) - (lo[0] - lo[1])
            t = np.clip((lo[1] - lo[0]) @ delta / (delta @ delta), 0, 1)
            p, q = lo + (hi - lo) * t
            err = np.linalg.norm(p - q)
            if err < 0.032:
                choices.append((ca + cb - err * 35, (p + q) / 2, 0.055 + 0.030 * t))
    result = []
    for quality, xy, h in sorted(choices, key=lambda t: -t[0]):
        if (
            -0.411 < xy[0] < -0.03
            and abs(xy[1]) < 0.30
            and all(np.linalg.norm(xy - o.xy) > 0.048 for o in result)
        ):
            result.append(Box(xy, 0.055, h, quality))
    return result


def corners(xy, w, h, base=0.0):
    return project(CORNERS * [w, w, h] + [*xy, base], 128)


def cover(uv, pix):
    hull = ConvexHull(uv).equations
    d = (hull[:, :2] @ pix.T + hull[:, 2:]).max(0)
    return np.clip(0.5 - d / 1.02, 0, 1)


def refine(mask, b, others, base=0.0, fixed=False):
    patches = []
    for v, uv in enumerate(corners(b.xy, b.w, b.h, base)):
        l, t = np.maximum(np.floor(uv.min(0) - 4).astype(int), 0)
        r, d = np.minimum(np.ceil(uv.max(0) + 4).astype(int), 128)
        y, x = np.mgrid[t:d, l:r]
        pix = np.stack([x.ravel(), y.ravel()], 1) + 0.5
        wt = np.ones(len(pix))
        for o in others:
            if o is not b:
                wt *= 1 - cover(corners(o.xy, o.w + 0.003, o.h + 0.002)[v], pix)
        patches.append((pix, mask[v, y, x].ravel(), wt))

    def residual(p):
        w, h = (b.w, b.h) if fixed else p[2:]
        return np.concatenate(
            [
                (cover(u, pix) - target) * wt
                for u, (pix, target, wt) in zip(corners(p[:2], w, h, base), patches)
            ]
        )

    if fixed:
        res = least_squares(
            residual, b.xy, bounds=(b.xy - 0.025, b.xy + 0.025), max_nfev=12
        )
        w, h = b.w, b.h
    else:
        res = least_squares(
            residual,
            np.r_[b.xy, b.w, b.h],
            bounds=(
                np.r_[b.xy - 0.012, 0.046, 0.048],
                np.r_[b.xy + 0.012, 0.064, 0.092],
            ),
            max_nfev=12,
            loss="soft_l1",
            f_scale=0.36,
        )
        w, h = res.x[2:]
    area = sum(ConvexHull(u).volume for u in corners(res.x[:2], w, h, base))
    score = sum(((t * wt) ** 2).sum() for _, t, wt in patches) - (res.fun**2).sum()
    return Box(res.x[:2], w, h, score / area)


def sources(rgb):
    mask, _, _, heat = predict(rgb)
    boxes = proposals(heat)
    result = []
    initial = [refine(mask, b, boxes) for b in boxes]
    for b, rough in zip(boxes, initial):
        fit = rough
        if rough.quality < 0.86 and len(boxes) > 1:
            fit = refine(mask, rough, initial)
        if fit.quality > 0.27:
            # Snap estimates only in the immediate neighborhood of a calibrated size.
            w = np.clip(round(fit.w / 0.005) * 0.005, 0.050, 0.060)
            if abs(fit.w - w) < 0.0013:
                fit.w = w
            h = 0.055 if fit.h < 0.070 else 0.085
            if abs(fit.h - h) < 0.0027:
                fit.h = h
            result.append(fit)
    return result


def support(rgb, box, goal, base):
    t = refine(predict(rgb)[1], Box(goal, box.w, box.h, 1), [], base, True)
    return t.xy, t.quality


def held(rgb, box, guess):
    """Fit sides and bottom of the payload, allowing finger occlusion above."""
    n = rgb.shape[1]
    mask = predict(rgb)[2] > 0.45
    corners = CORNERS * [box.w, box.w, box.h]
    observed = []
    for frame, uv in zip(mask, project(corners + guess, n)):
        expected = np.r_[uv.min(0), uv.max(0)]

        def error(b):
            return np.linalg.norm((b - expected)[[0, 2, 3]])

        b = min(parts(frame), key=error, default=None)
        if b is None or error(b) > 0.11 * n:
            return None
        observed.append(b[[0, 2, 3]])

    def residual(p):
        uv = project(corners + p, n)
        return (np.c_[uv[:, :, 0].min(1), uv.max(1)] - observed).ravel()

    fit = least_squares(residual, guess, loss="soft_l1")
    if np.linalg.norm(fit.x - guess) > 0.055 or np.std(fit.fun) > 0.018 * n:
        return None
    return fit.x


def lifted(rgb, box, guess):
    """A single view can confirm surfaces that moved well above the table."""
    n = rgb.shape[1]
    corners = CORNERS * [box.w, box.w, box.h]
    for mask, uv in zip(predict(rgb)[2] > 0.45, project(corners + guess, n)):
        xy = uv.mean(0)
        yy, xx = np.where(mask)
        # Stay close to the projected payload, not the whole source region.
        hits = (abs(xx + 0.5 - xy[0]) < 0.042 * n) & (abs(yy + 0.5 - xy[1]) < 0.047 * n)
        if hits.sum() >= max(6, 0.00065 * n * n):
            return True
    return False
