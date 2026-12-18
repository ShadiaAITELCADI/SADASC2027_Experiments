"""Export paired ReasonGraph effects across seeds as independent replicates."""

import argparse
import csv
import json
from pathlib import Path
import statistics
import sys


RUN_METADATA = {"seed", "data_root", "output", "download", "initial_checkpoint"}
REQUIRED_CONFIG = {
    "algorithm", "scenario", "mode", "seed", "arms", "budgets", "beta", "blend",
    "cap", "distance", "kernel", "bandwidth", "graph_recipe_version",
}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    args = parser.parse_args(argv)
    references = {}
    runs = []
    seen = set()
    for run in args.runs:
        config = json.loads((run / "config.json").read_text(encoding="utf-8"))
        key = config.get("algorithm"), config.get("scenario")
        if config.get("graph_recipe_version") is None:
            parser.error(f"{run}: graph recipe cannot be identified without graph_recipe_version")
        missing = REQUIRED_CONFIG - config.keys()
        if missing:
            reference = references.get(key)
            comparison = f" compared with {reference[0]}" if reference else ""
            parser.error(f"{run}{comparison} has missing ReasonGraph config keys: {', '.join(sorted(missing))}")
        if config["mode"] != "paired":
            parser.error(f"Expected a paired run at {run}")
        seed_key = (*key, config["seed"])
        if seed_key in seen:
            parser.error(f"Duplicate algorithm/scenario/seed {seed_key}")
        seen.add(seed_key)
        protocol = {name: value for name, value in config.items() if name not in RUN_METADATA}
        first_run, first = references.setdefault(key, (run, protocol))
        differences = sorted(name for name in first.keys() | protocol.keys()
                             if name not in first or name not in protocol or first[name] != protocol[name])
        if differences:
            parser.error(f"Incompatible protocols in {first_run} and {run}: {', '.join(differences)}")
        runs.append((run, key))
    effects = {}
    for run, key in runs:
        results = json.loads((run / "summary.json").read_text(encoding="utf-8"))
        rows = results["arms"]["attribution"]["paired_differences_pp"]
        for comparison, value in rows.items():
            if value is not None:
                effects.setdefault((*key, comparison), []).append(value["mean"])
    writer = csv.writer(sys.stdout)
    writer.writerow(("algorithm", "scenario", "reference_and_subset", "seeds", "mean_gain_pp", "sd_gain_pp"))
    for (algorithm, scenario, comparison), values in sorted(effects.items()):
        writer.writerow((algorithm, scenario, comparison, len(values), statistics.mean(values),
                         statistics.stdev(values) if len(values) > 1 else ""))


if __name__ == "__main__":
    main()
