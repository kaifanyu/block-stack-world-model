"""Calibrated camera projection and mask geometry. All lengths in meters."""

from itertools import product

import numpy as np
from scipy import ndimage


# Fixed world cameras in sharpa.build_xml with the mixed-task field of view.
CAM = np.array([[0.48, -0.65, 0.58], [-0.5, -0.55, 0.52]])
X = np.array([[0.804, 0.594, 0], [0.740, -0.673, 0]])
X /= np.linalg.norm(X, axis=1, keepdims=True)
Z = np.cross(X, [[-0.330, 0.447, 0.831], [0.363, 0.399, 0.842]])
Z /= np.linalg.norm(Z, axis=1, keepdims=True)
R = np.stack([X, np.cross(Z, X), Z], axis=2)
F = 0.5 / np.tan(np.radians(29))
CORNERS = np.array(list(product([-0.5, 0.5], [-0.5, 0.5], [0.0, 1.0])))


def project(points, n):
    p = (points - CAM[:, None]) @ R
    return n * (0.5 + F * p[:, :, :2] * [-1, 1] / p[:, :, 2:])


def unproject(uv, z, view, n):
    ray = R[view] @ np.r_[(uv / n - 0.5) * [1, -1] / F, -1]
    return (CAM[view] + ray * ((z - CAM[view, 2]) / ray[2]))[:2]


def parts(mask):
    labels, _ = ndimage.label(mask)
    for i, slices in enumerate(ndimage.find_objects(labels), 1):
        y, x = slices
        if (labels[slices] == i).sum() >= max(6, (len(mask) / 45) ** 2):
            yield np.array([x.start, y.start, x.stop, y.stop], float)
