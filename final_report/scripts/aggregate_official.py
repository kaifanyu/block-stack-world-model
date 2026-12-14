"""Validate saved official reports and derive call-weighted mean latency."""
import hashlib
import json
import os
import numpy as np
from pathlib import Path

REPORT = Path(__file__).resolve().parents[1]
ORIGINAL = Path('evaluation_final/runs/val300-20261208-215140')
workspace = os.environ.get('REPORT_WORKSPACE')
RUN = Path(workspace) / ORIGINAL if workspace else REPORT / 'ref/official_validation'
record = json.loads((REPORT / 'ref/official_results.json').read_text())
summary = json.loads((RUN / 'official_summary.json').read_text())
output = {}
reference = None
panel = {}
for model in ('rs-imle', 'rgb-fm', 'smwm-fm', 'act-jepa', 'td-mpc', 'rgbv3'):
    folder = REPORT / 'ref/rgbv3/cuda6' if model == 'rgbv3' else RUN / model
    files = sorted(folder.glob('*.json'))
    reports = [json.loads(p.read_text()) for p in files]
    assert len(reports) == 3 and {r['sample_seed'] for r in reports} == {0, 2, 3}
    for r in reports:
        episodes = r['episodes']
        scenes = [e['scene_seed'] for e in episodes]
        assert len(episodes) == len(set(scenes)) == 300
        if model == 'rgbv3':
            assert r['config'] == {'device': 'cuda'}
            assert r['policy'] == 'agent_policy/segment.pt'
            assert r['kind'] == 'df' and r['world_model'] is None
        assert r['summary']['success'] == sum(e['success'] for e in episodes) / 300
        if reference is None:
            reference = scenes
        assert scenes == reference
        assert r['task']['horizon'] == 1795 and r['task']['target_count'] == 4 and r['split'] == 'val'
        assert abs(sum(e['max_placed'] for e in episodes)/300-r['summary']['mean_max_placed']) < 1e-10
    episodes = [e for r in reports for e in r['episodes']]
    calls = sum((e['steps']+4)//5 for e in episodes)
    seconds = sum(e['agent_s'] for e in episodes)
    mean = sum(e['max_placed'] for e in episodes)/900
    if model in summary:
        assert abs(mean-summary[model]['mean_max_placed']) < 1e-10
        assert abs(seconds/900-summary[model]['mean_agent_s']) < 1e-10
    panel[model] = {key: np.mean([[e[key] for e in r['episodes']] for r in reports], axis=0)
                    for key in ('max_placed', 'success')}
    output[model] = dict(episodes=900, mean_max_placed=mean,
        per_seed={str(r['sample_seed']):r['summary']['mean_max_placed'] for r in reports},
        success_count=sum(e['success'] for e in episodes), mean_agent_s=seconds/900,
        agent_calls=calls, mean_latency_ms=1000*seconds/calls,
        sources=[dict(path=str(p.relative_to(REPORT) if model == 'rgbv3' else ORIGINAL / p.relative_to(RUN)), sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in files])
    assert output[model]['sources'] == record[model]['sources'], f'Original JSON mismatch for {model}'
# Pair within validation scene, retaining all three sampling seeds as a group.
rgb = output['rgbv3']
rgb['source_root'] = 'final_report'
rgb['comparisons'] = {}
for model, metric in [('rs-imle', 'success'), ('act-jepa', 'max_placed')]:
    change = panel['rgbv3'][metric] - panel[model][metric]
    samples = np.random.default_rng(412).choice(change, (10000, len(change)))
    rgb['comparisons'][model] = dict(metric=metric, difference=float(change.mean()),
                                     ci95=np.quantile(samples.mean(1), [0.025, 0.975]).tolist())
(REPORT/'ref/official_results.json').write_text(json.dumps(output, indent=2)+'\n')
for model, r in output.items():
    print(model, 'seeds', r['per_seed'], 'mean', round(r['mean_max_placed'], 4),
          'agent_s', round(r['mean_agent_s'], 4), 'latency', round(r['mean_latency_ms'], 4),
          'success', r['success_count'], '/ 900')
print(rgb['comparisons'])
