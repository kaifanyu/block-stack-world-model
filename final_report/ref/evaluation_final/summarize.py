"""Validate all three official seed reports and aggregate the grading metric."""
import json
from pathlib import Path
import sys


def main():
    root = Path(sys.argv[1])
    summary = {}
    for model in ('rs-imle', 'rgb-fm', 'smwm-fm', 'act-jepa', 'td-mpc'):
        reports = [json.loads(p.read_text()) for p in (root / model).glob('*.json')]
        if len(reports) != 3 or {r['sample_seed'] for r in reports} != {0, 2, 3}:
            raise ValueError(f'{model}: expected exactly three seed reports')
        scene_sets = []
        for r in reports:
            episodes = r['episodes']
            scene_sets.append({e['scene_seed'] for e in episodes})
            if len(episodes) != 300 or len(scene_sets[-1]) != 300:
                raise ValueError(f'{model}: incomplete or duplicate scenes')
            if r['task']['horizon'] != 1795 or r['task']['target_count'] != 4 or r['split'] != 'val':
                raise ValueError(f'{model}: wrong protocol')
        if any(s != scene_sets[0] for s in scene_sets):
            raise ValueError(f'{model}: seed panels differ')
        summary[model] = dict(episodes=900,
            mean_max_placed=sum(r['summary']['mean_max_placed'] for r in reports)/3,
            mean_agent_s=sum(e['agent_s'] for r in reports for e in r['episodes'])/900,
            success=sum(r['summary']['success'] for r in reports)/3,
            per_seed={str(r['sample_seed']): r['summary']['mean_max_placed'] for r in reports})
    (root / 'official_summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
