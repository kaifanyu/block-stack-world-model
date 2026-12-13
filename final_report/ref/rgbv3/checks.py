"""Verify the official class reports and matched OOD cases independently."""

import argparse, csv, hashlib, json
from pathlib import Path
from collections import Counter
import numpy as np
from stage5.official import HERE, evaluate
from stage5.panel import generate, LAYOUTS, CHANGES, COUNTS
from assignment.training.data.signals import scene_split

ROOT = HERE / "stage5"
REPORT = HERE.parent / "final_report"
BASE = HERE.parent / "planner_ws/outputs/baseline20-20261108-150811/goal"


def read(p):
    return json.loads(p.read_text())


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def mean(rows, key):
    return float(np.mean([r[key] for r in rows]))


def behavior(row):
    return {k: v for k, v in row.items() if k not in ("agent_s", "seconds")}


def stats(rows):
    calls = sum((r["steps"] + 4) // 5 for r in rows)
    seconds = sum(r["agent_s"] for r in rows)
    return dict(
        episodes=len(rows),
        mean_max_placed=mean(rows, "max_placed"),
        successes=sum(r["success"] for r in rows),
        success_rate=mean(rows, "success"),
        mean_final_count=mean(rows, "final_count"),
        histogram=dict(sorted(Counter(r["max_placed"] for r in rows).items())),
        calls=calls,
        mean_agent_s=seconds / len(rows),
        mean_latency_ms=1000 * seconds / calls,
    )


def verify_episode(r, target):
    assert 0 <= r["final_count"] <= r["max_placed"] <= target
    assert len(r["stage_steps"]) == r["max_placed"]
    assert 0 < r["steps"] <= 1795 and 0 <= r["agent_s"] <= r["seconds"]
    if r["success"]:
        assert r["final_count"] == target and r["steps"] - r["stage_steps"][-1] >= 9
    else:
        assert r["steps"] == 1795


def interval(changes):
    # Keep all observations of one scene together.
    samples = np.random.default_rng(412).choice(changes, (10000, len(changes)))
    return np.quantile(samples.mean(1), [0.025, 0.975]).tolist()


def validation(folder):
    assert digest(Path(evaluate.__file__)) == digest(
        REPORT / "ref/repository/assignment/training/planning/evaluate.py"
    )
    expected = [i for i in range(100000, 110000) if scene_split(i) == "val"][:300]
    for line in (folder / "sha256.txt").read_text().splitlines():
        checksum, path = line.split(maxsplit=1)
        assert digest(HERE / path) == checksum, path
    frozen = read(HERE / "experiments/paired-v3/manifest.json")["sha256"]
    for name in [
        "rgb3/controller.py",
        "rgb3/net.py",
        "rgb3/sight.py",
        "rgb3/segment.pt",
        "rgb2/sight.py",
        "vision.py",
        "policy.py",
    ]:
        assert digest(HERE / name) == frozen[name]
    reports = {}
    sources = {}
    for f in sorted(folder.glob("*.json")):
        data = read(f)
        seed = data["sample_seed"]
        assert seed not in reports
        assert (
            data["kind"] == "df"
            and data["split"] == "val"
            and data["policy"] == "rgb3/segment.pt"
        )
        assert (
            data["config"] == {}
            and data["goals"] is None
            and data["world_model"] is None
        )
        assert data["task"] == dict(
            horizon=1795, target_count=4, terminate_on_ground=False
        )
        rows = data["episodes"]
        assert [r["scene_seed"] for r in rows] == expected
        for r in rows:
            verify_episode(r, 4)
        calc = evaluate.summarize(rows, 4)
        calc["mean_max_placed"] = mean(rows, "max_placed")
        assert data["summary"] == calc
        reports[seed] = rows
        sources[seed] = dict(
            file=f.name, sha256=digest(f), code=data["code"], wall_s=data["wall_s"]
        )
    assert set(reports) == {0, 2, 3}
    all_rows = [r for rows in reports.values() for r in rows]
    aggregate = stats(all_rows)
    assert np.isclose(
        aggregate["mean_max_placed"],
        np.mean([mean(r, "max_placed") for r in reports.values()]),
    )
    repeats = sum(
        len({json.dumps(behavior(reports[s][i]), sort_keys=True) for s in reports}) == 1
        for i in range(300)
    )
    reference = read(REPORT / "ref/official_results.json")
    comparisons = {}
    for name, meta in reference.items():
        other = {}
        for src in meta["sources"]:
            f = HERE.parent / src["path"]
            assert digest(f) == src["sha256"]
            report = read(f)
            assert [r["scene_seed"] for r in report["episodes"]] == expected
            other[report["sample_seed"]] = report["episodes"]
        assert set(other) == set(reports)
        before = stats([r for rows in other.values() for r in rows])
        assert np.isclose(before["mean_max_placed"], meta["mean_max_placed"])
        delta = {}
        for key in ["max_placed", "success"]:
            changes = [
                float(
                    np.mean(
                        [
                            int(reports[s][i][key]) - int(other[s][i][key])
                            for s in reports
                        ]
                    )
                )
                for i in range(300)
            ]
            delta[key] = dict(diff=float(np.mean(changes)), ci95=interval(changes))
        comparisons[name] = dict(original=before, change=delta)
    return dict(
        aggregate=aggregate,
        per_seed={k: stats(v) for k, v in reports.items()},
        sources=sources,
        unique_scenes=300,
        all_seeds_identical_scenes=repeats,
        unsuccessful={
            k: [r["scene_seed"] for r in v if not r["success"]]
            for k, v in reports.items()
        },
        references=comparisons,
    )


def check_stress(folder):
    for k, v in read(folder / "hashes.json").items():
        assert digest(HERE / k) == v, k
    rows = read(folder / "results.json")
    plan = generate()
    assert read(folder / "panel.json") == plan and len(rows) == len(plan)
    assert len({r["id"] for r in rows}) == len(rows)
    for r, e in zip(rows, plan):
        for key in ("id", "family", "scene_seed", "target"):
            assert r[key] == e[key]
        assert read(folder / "episodes" / (e["id"] + ".json")) == r
        verify_episode(r, e["target"])
    grouped = {
        k: [r for r in rows if r["family"] == k] for k in LAYOUTS + CHANGES + COUNTS
    }
    out = {}
    for k, rs in grouped.items():
        assert len(rs) == 30 and [r["scene_seed"] for r in rs] == [
            r["scene_seed"] for r in grouped["free"]
        ]
        a = stats(rs)
        a["target"] = rs[0]["target"]
        if k in CHANGES:
            diff = [
                r["max_placed"] - b["max_placed"] for r, b in zip(rs, grouped["free"])
            ]
            a["mean_peak_change_from_free"] = float(np.mean(diff))
            a["change_ci95"] = interval(diff)
        out[k] = a
    out["layouts"] = stats([r for r in rows if r["family"] in LAYOUTS])
    out["stress"] = stats([r for r in rows if r["family"] in CHANGES])
    out["four_box"] = stats([r for r in rows if r["target"] == 4])
    return out


def timing(folder):
    base = read(next(BASE.glob("*.json")))
    now = read(next(folder.glob("*.json")))
    original = read(next((folder.parent / "validation").glob("*h1795.json")))
    assert base["code"] == now["code"] and base["task"] == now["task"]
    assert base["sample_seed"] == now["sample_seed"] == 0
    assert [e["scene_seed"] for e in base["episodes"]] == [
        e["scene_seed"] for e in now["episodes"]
    ]
    assert list(map(behavior, now["episodes"])) == list(
        map(behavior, original["episodes"][:20])
    )
    agent = mean(now["episodes"], "agent_s")
    planner = mean(base["episodes"], "agent_s")
    return dict(
        sample=20, workers=2, agent_s=agent, planner_s=planner, ratio=agent / planner
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--only-validation", action="store_true")
    args = p.parse_args()
    data = validation(args.root / "validation")
    print(
        json.dumps(data["aggregate"], indent=2),
        data["all_seeds_identical_scenes"],
        "scenes identical",
    )
    for name, ref in data["references"].items():
        print(name, ref["change"])
    if not args.only_validation:
        data["ood"] = check_stress(args.root / "stress")
        data["timing_subset"] = timing(args.root / "timing20")
        print("Timing subset", data["timing_subset"])
        for k, a in data["ood"].items():
            print(k, a["episodes"], round(a["mean_max_placed"], 4), a["successes"])
        (args.root / "summary.json").write_text(json.dumps(data, indent=2))
