"""Check measured runs and extract the supporting development summaries in paper order."""
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

REF = Path(__file__).resolve().parents[1] / "ref"


def read(path, digest=None):
    data = (REF / path).read_bytes()
    if digest and sha256(data).hexdigest() != digest:
        raise ValueError(f"Checksum mismatch for {path}")
    return json.loads(data)


def timing():
    """Pair each official seed-0 run with the 30-scene planner run on the RTX 5090."""
    folder = REF / "rgbv3/compute30"
    for line in (folder / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split(maxsplit=1)
        if sha256((folder / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Checksum mismatch for {name}")
    assert "RTX 5090" in (folder / "gpu.csv").read_text()
    inputs = (folder / "inputs.sha256").read_text()
    staff = read("compute_ratio/manifest.json")["inputs"]
    assert all(item["sha256"] in inputs for item in staff.values())
    planner_path, = (folder / "planner").glob("*.json")
    planner = read(planner_path)
    assert planner["kind"] == "goal" and planner["sample_seed"] == 0 and planner["split"] == "val"
    assert planner["config"] == {"candidates": 16, "generate": 16, "execute": 1, "tau": 0.25}
    assert planner["task"] == {"target_count": 4, "horizon": 1795, "terminate_on_ground": False}
    scenes = [e["scene_seed"] for e in planner["episodes"]]
    assert len(set(scenes)) == len(scenes) == 30
    baseline = mean(e["agent_s"] for e in planner["episodes"])
    print(f"Table 1: RTX 5090, 30 scenes, seed 0, planner {baseline:.6f} s/episode")
    ratios = {}
    for model, record in read("official_results.json").items():
        runs = []
        for source in record["sources"]:
            path = Path(source["path"])
            local = REF.parent / path if model == "rgbv3" else REF / "official_validation" / model / path.name
            runs.append(read(local, source["sha256"]))
        report, = [r for r in runs if r["sample_seed"] == 0]
        assert report["split"] == "val" and report["task"] == planner["task"]
        assert len(report["episodes"]) == 300
        rows = report["episodes"][:30]
        assert [e["scene_seed"] for e in rows] == scenes
        seconds = mean(e["agent_s"] for e in rows)
        ratios[model] = seconds / baseline
        print(model, f"{seconds:.6f} s/episode, ratio {ratios[model]:.6f}")
    return ratios


def ranking():
    print("Table 2: measured scores and archived ranking diagnostics")
    folder = Path("experiment_a_rsimle")
    summary = read(folder / "manifest.json")
    means = {}
    for arm, info in summary["arms"].items():
        command = summary["command"].replace("<config of the arm>", json.dumps(info["config"]))
        command = command.replace("<staff>", '"$STAFF_ROOT/dataset"')
        print(command.replace("<fresh directory>", f"outputs/ranking/{arm}"))
        episodes = []
        for seed, item in info["seeds"].items():
            data = read(folder / item["file"], item["sha256"])
            assert data["sample_seed"] == int(seed) and len(data["episodes"]) == 300
            episodes.extend(data["episodes"])
        means[arm] = mean(e["max_placed"] for e in episodes)
        assert len(episodes) == 900 and abs(means[arm] - info["mean_max_placed"]) < 0.0001
        print(arm, means[arm], sum(e["success"] for e in episodes), "/ 900",
              mean(e["agent_s"] for e in episodes), "s", info["final_subgoal_index"], info["ranking"])
    for name, pair in summary["paired"].items():
        a, b = name.split(" minus ")
        assert abs(means[a] - means[b] - pair["mean_boxes_diff"]) < 1e-8
        print(name, means[a] - means[b], "archived CI", pair["diff_ci95"])


def development():
    print("Sections 5 and 6: archived development and layout summaries")
    slides = (REF / "presentation.txt").read_text().splitlines()
    successes = int(slides[slides.index("success trajectories") - 1].replace(",", ""))
    failures = int(slides[slides.index("failed trajectories") - 1].replace(",", ""))
    print("Recorded scripted demonstrations", successes, failures, successes / (successes + failures))
    trials = read("repository/results/candidates.json")
    samplers = [t for t in trials if "/fm-steps/" in t["source"] or "raw_seed0_noise0/" in t["source"]]
    assert len(samplers) == 5 and len({t["policy_sha256"] for t in samplers}) == 1
    for trial in trials:
        print(trial["source"], trial["successes"], "/", trial["episodes"], trial["options"])
    for row in read("gen/runs/all-methods-two-per-condition-20261117/summary/summary.json")["methods"]:
        print(row["id"], row["baseline"], row["ood"])
    for model, row in read("gen/runs/kai-release-20261125/summary.json")["policies"].items():
        print(model, row["shifted"])
    for name in ("release-dev12-video", "frozen-smwm-dev12"):
        print(name, read(f"gen/jitter_second_pick/runs/{name}/summary.json"))
    for line in (REF / "gen/jitter_second_pick/README.md").read_text().splitlines():
        if "41.2" in line:
            print(line)
    correction = read("gen/full_tower_correction/runs/nominal-all-stages-v1/evaluation/summary.json")
    for layout, row in correction.items():
        for name, arm in row["arms"].items():
            print(layout, name, arm["full"], "/", arm["n"], "stable counts", arm["stable_at_least"])
    for path, record in read("ood_finetuning_audit.json").items():
        data = record["data"]
        if "heldout-" in path and "overall" in data:
            print(path, data["overall"])
        elif path.endswith("test-results.json"):
            print(path, data["layouts"]["jitter"])
        elif path.endswith("second-pick-xy.json"):
            print(path, data)


def rgbv3():
    print("Table 4: cumulative development and matched versions")
    for name, item in read("rgbv3/version_sources.json").items():
        if item["episodes"] == 50:
            print(name, item["successes"], "/", item["episodes"])
    old = read("rgbv3/versions/improve/comparison.json")["final"]["ood"]
    new = read("rgbv3/versions/experiments/comparison.json")
    for name, row in [("old", old), ("new", new["prior"]["ood"]),
                      ("original", new["test"]["original"]), ("repainted", new["test"]["repainted"])]:
        print(name, {k: v["full"] for k, v in row.items() if k.startswith("v")}, "/", row["n"])
    paired = new["test"]["repainted"]
    gains, losses = len(paired["gains"]), len(paired["regressions"])
    assert gains - losses == paired["v3"]["full"] - paired["v2"]["full"]
    print("Paired repaints", gains, "gains,", losses, "losses, CI", paired["delta_ci95"])
    waves = new["test"]["waves"]
    print("Wavy stripes", waves["v2"]["full"], waves["v3"]["full"], "/", waves["n"])
    groups = defaultdict(list)
    for panel in ("stress", "texture_check"):
        for row in read(f"rgbv3/{panel}/results.json"):
            groups[row["family"]].append(row)
    layouts = {"jitter", "cluster", "one-sided", "free"}
    harder = {"camouflage", "texture", "side_light", "dimensions", "physics", "rotation", "camera", "combined"}
    for family, rows in groups.items():
        assert len(rows) == len({r["scene_seed"] for r in rows}) == 30
        print(family, sum(r["success"] for r in rows), "/ 30", mean(r["max_placed"] for r in rows))
    for panel in (layouts, harder):
        rows = [r for family in panel for r in groups[family]]
        print("Total", sum(r["success"] for r in rows), "/", len(rows), mean(r["max_placed"] for r in rows))
    for family in ("free", "table_only"):
        traces = [r for r in read("rgbv3/background_trace.json") if r["family"] == family]
        checks = [next((e for e in r["events"] if e["phase"] == "verify"), None) for r in traces]
        print(family, "first check below threshold", sum(e is not None and e["fit"] < 0.4 for e in checks))


if __name__ == "__main__":
    timing()
    ranking()
    development()
    rgbv3()
