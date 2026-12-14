"""Privileged diagnostic on the official scene IDs; NOT an official score."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1] / 'kai_tarined/block-stack-world-model'
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT))
import evaluate_distill


def validation_scenes(args):
    from assignment.training.data.signals import scene_split
    scenes, seed = [], 100000
    while len(scenes) < 300:
        if scene_split(seed) == 'val':
            scenes.append(seed)
        seed += 1
    if args.scenes != 300 or args.sample_seeds != [0, 2, 3] or args.horizon != 1795:
        raise ValueError('Expected 300 scenes, seeds 0 2 3, horizon 1795')
    return scenes, 'val', [0, 2, 3]


if __name__ == '__main__':
    evaluate_distill.resolve_scenes = validation_scenes
    evaluate_distill.main()
