"""Recompute main-table means and paired bootstrap intervals from the paper release."""

import argparse
import csv
import json
import math
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path

DEFAULT_INPUT = Path(__file__).resolve().parents[1] / "paper-artifacts/data/20261117/scores.csv"
SYSTEMS = ("BrickForma", "BrickGPT", "BrickNet")
ALIGNMENT = ("vqa", "pe", "siglip2")


def read_rows(path):
    by_prompt = defaultdict(dict)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            prompt = row["prompt_id"]
            system = row["system"]
            if system in by_prompt[prompt]:
                raise ValueError(f"Duplicate result for {system}, prompt {prompt}")
            by_prompt[prompt][system] = row
    for prompt, results in by_prompt.items():
        if set(results) != set(SYSTEMS):
            raise ValueError(f"Incomplete matched prompt: {prompt}")
        for field in ("caption", "level", "batch"):
            if len({row[field] for row in results.values()}) != 1:
                raise ValueError(f"Mismatched {field} for prompt {prompt}")
        if any(not math.isfinite(float(row[metric])) for row in results.values()
               for metric in ("pinv", *ALIGNMENT)):
            raise ValueError(f"Nonfinite score for prompt {prompt}")
    return dict(sorted(by_prompt.items()))


def means(prompts):
    return {
        system: {
            metric: statistics.fmean(float(rows[system][metric]) for rows in prompts)
            for metric in ("pinv", *ALIGNMENT)
        }
        for system in SYSTEMS
    }


def percentile(ordered, quantile):
    rank = (len(ordered) - 1) * quantile
    low, high = math.floor(rank), math.ceil(rank)
    return ordered[low] + (ordered[high] - ordered[low]) * (rank - low)


def bootstrap(differences, samples, seed):
    rng = random.Random(seed)
    count = len(differences)
    estimates = sorted(
        sum(differences[rng.randrange(count)] for _ in differences) / count
        for _ in range(samples)
    )
    return [percentile(estimates, 0.025), percentile(estimates, 0.975)]


def aggregate(prompt_rows, samples):
    intervals = {}
    for key in ("all", "1", "2", "3", "4", "5"):
        subset = [rows for rows in prompt_rows
                  if key == "all" or rows["BrickForma"]["level"] == key]
        intervals[key] = {
            baseline: {
                metric: bootstrap(
                    [float(rows["BrickForma"][metric]) - float(rows[baseline][metric])
                     for rows in subset],
                    samples,
                    42,
                )
                for metric in ALIGNMENT
            }
            for baseline in SYSTEMS[1:]
        }

    cohort_labels = {"A": "bf16", "B": "Q8_0"}
    cohorts = {}
    for batch, label in cohort_labels.items():
        subset = [rows for rows in prompt_rows if rows["BrickForma"]["batch"] == batch]
        cohorts[label] = {
            "prompt_count": len(subset),
            "means": means(subset),
            "l1_means": means([rows for rows in subset if rows["BrickForma"]["level"] == "1"]),
        }
    return {
        "prompts": len(prompt_rows),
        "means": means(prompt_rows),
        "cohorts": cohorts,
        "paired_bootstrap_95_percent": intervals,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--resamples", type=int, default=10_000)
    args = parser.parse_args()
    if args.resamples < 2:
        parser.error("--resamples must be at least 2")
    prompts = list(read_rows(args.scores).values())
    expected = Counter({("A", str(i)): 52 for i in range(1, 6)})
    expected.update({("B", str(i)): 53 for i in range(1, 6)})
    counts = Counter((p["BrickForma"]["batch"], p["BrickForma"]["level"]) for p in prompts)
    if counts != expected:
        raise ValueError(f"Unexpected prompt counts by cohort and level: {counts}")
    print(json.dumps(aggregate(prompts, args.resamples), indent=2))


if __name__ == "__main__":
    main()
