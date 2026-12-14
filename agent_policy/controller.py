"""RGB-only v3, using the original command integrator and grasp calibration."""

import numpy as np

from .sight import sources, support, held, lifted
from .hand import Hand, GOAL, GRASPS, HIGH, FLEX


def grasp(box):
    # Use only width, independent of inferred or actual material.
    profile = min(
        GRASPS["profiles"][1:4], key=lambda p: abs(p["edge_mm"] - 1000 * box.w)
    )
    a, b, c = profile["grasp_center_local"]
    margin = 0.30 if box.w >= 0.0575 else 0.15
    return (
        np.array([c, b, -a]),
        np.array(profile["open"]),
        np.minimum(profile["closed"] + margin * FLEX, HIGH[3:]),
    )


def default_pick(boxes, failed):
    def cost(b):
        misses = sum(np.linalg.norm(b.xy - p) < 0.04 for p in failed)
        # Avoid descending onto a taller neighbor or dragging the palm across a box.
        obstacles = sum(
            1
            for other in boxes
            if b is not other
            and abs(b.xy[1] - other.xy[1]) < 0.097
            and (-0.035 if other.h > b.h else 0) < b.xy[0] - other.xy[0] < 0.16
        )
        # Wide, tall boxes can roll as the hand opens. Prefer a broad base.
        broad_tall = b.w >= 0.0575 and b.h > 0.07
        return misses, obstacles, not broad_tall, b.h, -b.w, -b.quality

    return min(range(len(boxes)), key=lambda i: cost(boxes[i]))


def control():
    hand = Hand()
    yield from hand.home()
    goal, top = GOAL.copy(), 0.0
    failed = []
    while True:
        boxes = sources(hand.rgb)
        if not boxes:
            return "no visible source"
        b = boxes[default_pick(boxes, failed)]
        offset, opened, closed = grasp(b)
        # Shift the 60 mm grasp back so fingertips stay under the far edge.
        wide = b.w >= 0.0575
        if wide:
            offset[0] += 0.004
        lift = max(0.17, top + b.h / 2 + 0.085)
        yield from hand.move("approach", np.r_[b.xy, 0.17] - offset, opened, 0.014)
        yield from hand.move("descend", np.r_[b.xy, b.h / 2] - offset, opened, 0.004, 5)
        yield from hand.move("grasp", hand.cmd[:3], closed, ramp=15, hold=10)
        yield from hand.move("lift", np.r_[b.xy, lift] - offset, closed, 0.006, 5)
        guess = np.r_[b.xy, lift - b.h / 2]
        obj = held(hand.rgb, b, guess)
        visible = obj is not None or lifted(hand.rgb, b, guess)
        if not visible:
            yield from hand.move("recover", hand.cmd[:3], opened, ramp=15)
            failed.append(b.xy)
            yield from hand.move("inspect", [-0.25, -0.25, 0.69], opened, 0.015)
            continue

        # Take up the repeatable in-hand shift before fine visual alignment.
        target = goal + [0.017, -0.003] if wide else goal
        yield from hand.move("carry", np.r_[target, lift] - offset, closed, 0.0065, 5)
        guess = np.r_[goal, lift - b.h / 2]
        if wide:
            guess[2] -= 0.027 if b.h > 0.07 else 0.013
        # A payload may slip out during transport. Avoid lowering an empty hand
        # onto the stack. Back off above the source side before opening.
        if held(hand.rgb, b, guess) is None and not lifted(hand.rgb, b, guess):
            yield from hand.move("back off", np.r_[b.xy, lift] - offset, closed, 0.009)
            yield from hand.move("recover", hand.cmd[:3], opened, ramp=15)
            failed.append(b.xy)
            yield from hand.move("inspect", [-0.25, -0.25, 0.69], opened, 0.015)
            continue
        # Correct from RGB, propagating the previous estimate when occluded.
        for _ in range(7):
            obj = held(hand.rgb, b, guess)
            estimate = obj if obj is not None else guess
            delta = np.r_[goal - [0.006, 0.004], top + 0.010] - estimate
            if delta[2] > -0.003:
                break
            delta = np.clip(delta, [-0.013, -0.013, -0.035], [0.013, 0.013, 0.0])
            yield from hand.move(
                "align and lower", hand.cmd[:3] + delta, closed, 0.002, 3
            )
            guess = estimate + delta
        yield from hand.move("release", hand.cmd[:3], opened, ramp=25, hold=6)
        yield from hand.move("withdraw", hand.cmd[:3] + [0, 0, 0.16], opened, 0.01, 2)
        yield from hand.move("inspect", [-0.25, -0.25, 0.69], opened, 0.015, 4)
        center, quality = support(hand.rgb, b, goal, top)
        if quality < 0.40:
            return "unverified placement"
        top += b.h
        goal = 0.75 * center + 0.25 * GOAL
