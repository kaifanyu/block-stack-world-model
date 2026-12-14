"""Five-control adapter for the frozen RGB v3 generator."""

import numpy as np

from .controller import control


class RGBv3:
    # These movement boundaries require a fresh image. All other transitions
    # only use commanded targets and may be joined inside a five-tick block.
    vision = {"home", "inspect", "lift", "carry", "align and lower"}

    def reset(self, seed=None):
        # Deliberately ignore the evaluator-supplied episode seed.
        self.program = control()
        self.pending = np.empty((0, 25))
        self.phase = None
        self.done = False

    def step(self, frame):
        """Map a tiled front/side RGB frame to five normalized 25-axis controls."""
        if frame.shape != (128, 256, 3) or frame.dtype != np.uint8:
            raise ValueError("Expected tiled front and side RGB")
        block = np.zeros((5, 25), np.float64)
        used = 0
        while used < 5 and not self.done:
            if not len(self.pending):
                reply = None
                if self.phase in self.vision:
                    if used:
                        # Hold until the next legal observation.
                        break
                    reply = np.stack(np.hsplit(frame, 2))
                try:
                    self.phase, self.pending = self.program.send(reply)
                except StopIteration:
                    self.done = True
                    break
            n = min(5 - used, len(self.pending))
            block[used : used + n] = self.pending[:n]
            self.pending = self.pending[n:]
            used += n
        if not np.isfinite(block).all() or np.abs(block).max() > 1:
            raise ValueError("Invalid actuator increments")
        return block
