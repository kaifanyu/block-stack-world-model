"""Break down the failures of the unranked RS-IMLE student on the 300 official validation scenes.

Reads the three no-ranking reports of ref/experiment_a_rsimle/ (900 episodes) and writes
failure_breakdown.json next to them. Scene attributes come from the scene sampler, in the
stacking order of the demonstrations (short boxes first, then by table slot).

Usage (from the repository root):
  python final_report/scripts/failure_breakdown.py
"""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import numpy as np

REPORT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPORT.parent))
from cube_pick.varied_boxes import varied_box_scene

RUNS = REPORT/'ref/experiment_a_rsimle'
HORIZON = 1795

episodes = []
for seed in (0, 2, 3):
    report = json.loads((RUNS/f'none.seed{seed}.json').read_text())
    assert report['config']['rank'] == 'none' and report['task']['horizon'] == HORIZON
    assert not report['task']['terminate_on_ground'] and len(report['episodes']) == 300
    episodes += report['episodes']
ok = [e for e in episodes if e['success']]
failed = [e for e in episodes if not e['success']]
assert all(e['steps'] == HORIZON for e in failed)
median = lambda values: float(np.median(values))

# Failures by the peak stack count they reach.
by_peak = {}
for name, peaks in (('0-2', (0, 1, 2)), ('3', (3,)), ('4', (4,))):
    rows = [e for e in failed if e['max_placed'] in peaks]
    by_peak[name] = dict(failures=len(rows), ended_below_peak=sum(e['final_count'] < e['max_placed'] for e in rows),
                         ended_at_peak=sum(e['final_count'] == e['max_placed'] for e in rows),
                         box_off_table=sum(e['ground_falls'] > 0 for e in rows))

# Pace: the control at which the stack first holds k boxes (stage_steps).
pace = {str(k+1): dict(successes=median([e['stage_steps'][k] for e in ok]),
                       failures=median([e['stage_steps'][k] for e in failed if len(e['stage_steps']) > k]),
                       failures_counted=sum(len(e['stage_steps']) > k for e in failed)) for k in range(4)}
fourth_box = [e['stage_steps'][3]-e['stage_steps'][2] for e in ok]
needed = float(np.percentile(fourth_box, 95))
three = [e for e in failed if e['max_placed'] == 3]
left = [HORIZON-e['stage_steps'][2] for e in three]
four = [e for e in failed if e['max_placed'] == 4]

# Scenes: the zero-noise student draws no noise, so the three runs of a scene are near-repeats.
scenes = defaultdict(list)
for e in episodes:
    scenes[e['scene_seed']].append(e)
fails = {s: sum(not e['success'] for e in runs) for s, runs in sorted(scenes.items())}
count = Counter(fails.values())
rate = len(failed)/len(episodes)
independent = [300*c*rate**k*(1-rate)**(3-k) for k, c in enumerate((1, 3, 3, 1))]

# Box attributes in stacking order: width and material of the first to fourth box.
features = defaultdict(list)
for s in fails:
    objects = varied_box_scene(s).objects
    order = sorted(range(4), key=lambda i: (objects[i].size[2], -round(objects[i].xy[0], 1), round(objects[i].xy[1], 1)))
    for rank, i in enumerate(order, 1):
        features[f'box {rank} width'].append(f'{round(objects[i].size[0]*1000)} mm')
        features[f'box {rank} material'].append(objects[i].material)
y = np.array(list(fails.values()), float)


def groups(y, labels):
    labels = np.asarray(labels)
    return {str(v): float(y[labels == v].mean()/3) for v in np.unique(labels)}


def spread(y, labels):
    rates = groups(y, labels).values()
    return max(rates)-min(rates)


# Permutation test over scenes; the adjusted p-value uses the largest spread of the eight features.
rng = np.random.default_rng(0)
null = np.array([[spread(p, labels) for labels in features.values()] for p in (rng.permutation(y) for _ in range(10000))])
attributes = {}
for j, (name, labels) in enumerate(features.items()):
    observed = spread(y, labels)
    attributes[name] = dict(failure_rate=groups(y, labels), spread=observed, p=float(np.mean(null[:, j] >= observed)),
                            p_adjusted=float(np.mean(null.max(1) >= observed)))

out = dict(
    source=[f'ref/experiment_a_rsimle/none.seed{seed}.json' for seed in (0, 2, 3)],
    episodes=len(episodes), failures=len(failed), peak_four=sum(e['max_placed'] == 4 for e in episodes),
    by_peak=by_peak,
    ended_below_peak=sum(e['final_count'] < e['max_placed'] for e in failed),
    box_off_table=sum(e['ground_falls'] > 0 for e in failed),
    median_controls_since_last_new_peak=median([e['steps']-(e['stage_steps'] or [0])[-1] for e in failed]),
    median_control_of_kth_placement=pace,
    fourth_box=dict(successes_controls_from_third_to_fourth=dict(median=median(fourth_box), p95=needed),
                    three_box_failures=len(three), median_controls_left_after_third=median(left),
                    with_at_least_p95_left=sum(v >= needed for v in left)),
    four_box_failures=dict(count=len(four), median_control_of_fourth_placement=median([e['stage_steps'][3] for e in four]),
                           min_controls_left=min(HORIZON-e['stage_steps'][3] for e in four),
                           successes_median_controls_from_fourth_to_end=median([e['steps']-e['stage_steps'][3] for e in ok])),
    scenes=dict(by_failed_runs={str(k): count[k] for k in range(4)},
                expected_if_independent=[round(v, 1) for v in independent],
                failures_in_scenes_failing_all_three=3*count[3],
                same_peak_in_all_three=sum(len({e['max_placed'] for e in runs}) == 1 for runs in scenes.values())),
    box_attributes=dict(test='largest minus smallest failure rate across the values of an attribute; 10,000 permutations '
                             'of the scenes, seed 0; p_adjusted compares with the largest spread among the eight attributes',
                        attributes=attributes))
(RUNS/'failure_breakdown.json').write_text(json.dumps(out, indent=1)+'\n')
print(json.dumps({k: v for k, v in out.items() if k != 'box_attributes'}, indent=1))
for name, r in attributes.items():
    print(f"{name:15s} spread {r['spread']:.3f}  p {r['p']:.3f}  adjusted {r['p_adjusted']:.3f}")
