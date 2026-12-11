"""Align December server scores to the 525 official prompts, fill gaps and render the four paper-style charts."""

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path

import render_comparison_figures as style

plt, np, ticker = style.plt, style.np, style.ticker
SYSTEMS, METRICS, COLORS = style.SYSTEMS, style.METRICS, style.COLORS
KEYS = tuple(item[0] for item in METRICS)
ROOT = Path(__file__).resolve().parents[3]
BENCHMARK = ROOT / "camera-ready/525test"
RUN = BENCHMARK / "04-results/all1575_server_20261211"
DEFAULT_PROMPTS = BENCHMARK / "02-benchmark/manifests/all_525.jsonl"
DEFAULT_SCORES = RUN / "all1575_full/report/coverage_and_scores.csv"


def load(prompts_path, scores_path):
    prompt_list = [json.loads(line) for line in prompts_path.read_text(encoding="utf-8-sig").splitlines()
                   if line.strip()]
    prompts = {entry["prompt_id"]: entry for entry in prompt_list}
    assert len(prompt_list) == len(prompts) == 525, "Expected 525 unique official prompts"
    assert Counter(p["level"] for p in prompts.values()) == {f"L{i}": 105 for i in range(1, 6)}
    indexed = {}
    with scores_path.open(newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            prompt, system = row["prompt_id"], row["system"]
            assert prompt in prompts and system in SYSTEMS and (prompt, system) not in indexed
            for field in ("caption", "category", "level"):
                assert row[field] == prompts[prompt][field], (prompt, system, field)
            indexed[prompt, system] = row
    result = []
    for prompt, expected in prompts.items():
        for system in SYSTEMS:
            src = indexed.get((prompt, system), {})
            row = {k: expected[k] for k in ("prompt_id", "category", "level", "caption")}
            row.update(system=system, variant=src.get("variant", ""),
                       generation_status=src.get("generation_status", ""),
                       input_status=src.get("input_status", "absent_from_score_report"),
                       input_reason=src.get("input_reason", ""))
            for key in KEYS:
                val = src.get(key, "").strip()
                row[key] = float(val) if val else 0.0
                row[f"{key}_imputed"] = not val
                assert math.isfinite(row[key]), (prompt, system, key)
            result.append(row)
    return result


def summarize(rows):
    values = {k: np.array([r[k] for r in rows]) for k in KEYS}
    missing = {k: sum(r[f"{k}_imputed"] for r in rows) for k in KEYS}
    return {
        "n": len(rows), "means": {k: float(v.mean()) for k, v in values.items()},
        "imputed": missing,
        "observed_zero_pinv": sum(r["pinv"] == 0 and not r["pinv_imputed"] for r in rows),
        "variants": dict(Counter(r["variant"] for r in rows)),
    }


def save(fig, output, name, title, note):
    fig.suptitle(title, x=.075, y=.970, ha="left", fontsize=13, fontweight="bold")
    fig.text(.075, .023, note, color="#38525d", fontsize=8)
    for ext in ("pdf", "png"):
        fig.savefig(output / f"{name}.{ext}", dpi=190, facecolor="white")
    plt.close(fig)


def charts(rows, summary, output):
    groups = [[r for r in rows if r["system"] == name] for name in SYSTEMS]
    note = "StableText2Brick test prompts. Missing scores are filled with zero."
    fig, axes = plt.subplots(1, 3, figsize=(8.6, 2.9))
    fig.subplots_adjust(left=.04, right=.97, top=.79, bottom=.14, wspace=.27)
    for ax, name, color in zip(axes, SYSTEMS, COLORS):
        m = summary["overall"][name]
        n, zero, absent = m["n"], m["observed_zero_pinv"], m["imputed"]["pinv"]
        ax.pie([zero, n-zero-absent, absent], startangle=90, counterclock=False,
               colors=[color, "#e3eaed", "#e7ae55"],
               wedgeprops={"width": .26, "edgecolor": "white", "linewidth": .55})
        ax.text(0, .11, f"{zero/n:.1%}", ha="center", fontsize=16, fontweight="bold")
        ax.text(0, -.17, f"{zero} / {n}", ha="center")
        if absent:
            ax.text(0, -.43, f"{absent} missing", ha="center", fontsize=8)
        ax.set_title(name, pad=6)
    save(fig, output, "01-zero-invalid", "Outputs with measured zero invalid placements",
         "525 prompts per system. A filled zero does not count as an observed zero.")

    fig, axes = plt.subplots(2, 2, figsize=(8.6, 4.2))
    fig.subplots_adjust(left=.14, right=.97, top=.83, bottom=.15, wspace=.51, hspace=.63)
    for ax, (key, label, _, direction) in zip(axes.flat, METRICS):
        means = [summary["overall"][name]["means"][key] for name in SYSTEMS]
        width = max(means) * 1.35
        bars = ax.barh(SYSTEMS, means, height=.55, color=COLORS)
        style.title(ax, label, direction)
        ax.set_xlim(0, width)
        ax.invert_yaxis()
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ax.xaxis.set_major_locator(ticker.MaxNLocator(4))
        style.format_percent(ax.xaxis, key)
        style.grid(ax, "x")
        for bar, mean in zip(bars, means):
            label = f"{mean:.2%}" if key == "pinv" else f"{mean:.4f}"
            ax.text(mean + width*.018, bar.get_y() + bar.get_height()/2, label, va="center")
    save(fig, output, "02-means", "Mean scores across 525 prompts per system", note)

    fig, axes = plt.subplots(2, 2, figsize=(8.6, 4.8))
    fig.subplots_adjust(left=.115, right=.97, top=.78, bottom=.15, wspace=.30, hspace=.78)
    fig.supylabel("Cumulative share of outputs", x=.023)
    for index, (ax, (key, label, short, direction)) in enumerate(zip(axes.flat, METRICS)):
        data = [np.array([r[key] for r in group]) for group in groups]
        left = min(0, min(values.min() for values in data))
        right = max(values.max() for values in data)*1.035
        for values, color, line, name in zip(data, COLORS, style.STYLES, SYSTEMS):
            xs, counts = np.unique(values, return_counts=True)
            ax.step(np.r_[left, xs, right], np.r_[0, np.cumsum(counts)/525, 1],
                    where="post", linewidth=1.6, color=color, linestyle=line, label=name)
        if index == 0:
            h, labels = ax.get_legend_handles_labels()
            fig.legend(h, labels, loc="upper center", bbox_to_anchor=(.5,.905), ncol=3, frameon=False)
        style.title(ax, label, direction)
        ax.set(xlim=(left, right), ylim=(0,1.05), xlabel=f"{short} threshold")
        ax.xaxis.set_major_locator(ticker.MaxNLocator(5))
        ax.yaxis.set_major_locator(ticker.MultipleLocator(.5))
        ax.yaxis.set_major_formatter(ticker.PercentFormatter(1, decimals=0))
        style.format_percent(ax.xaxis, key)
        style.grid(ax)
    save(fig, output, "03-distributions", "Cumulative score distributions", note)

    fig, axes = plt.subplots(2, 2, figsize=(8.6, 5.0))
    fig.subplots_adjust(left=.106, right=.97, top=.78, bottom=.14, wspace=.3, hspace=.65)
    levels = [f"L{i}" for i in range(1, 6)]
    for index, (ax, (key, label, _, direction)) in enumerate(zip(axes.flat, METRICS)):
        for name, color, line, marker in zip(SYSTEMS, COLORS, style.STYLES, style.MARKERS):
            values = [summary["by_level"][level][name]["means"][key] for level in levels]
            ax.plot(levels, values, color=color, linestyle=line, marker=marker, label=name)
        if index == 0:
            h, labels = ax.get_legend_handles_labels()
            fig.legend(h, labels, loc="upper center", bbox_to_anchor=(.5,.905), ncol=3, frameon=False)
        style.title(ax, label, direction)
        ax.yaxis.set_major_locator(ticker.MaxNLocator(5))
        style.format_percent(ax.yaxis, key)
        ax.set_ylabel("Mean score")
        style.grid(ax)
    save(fig, output, "04-by-level", "Mean scores by caption level",
         "105 prompts per level and system. Missing scores are filled with zero.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompts", type=Path, default=DEFAULT_PROMPTS)
    parser.add_argument("--scores", type=Path, default=DEFAULT_SCORES)
    parser.add_argument("--out", type=Path, default=RUN / "full525_zero_fill")
    args = parser.parse_args()
    rows = load(args.prompts, args.scores)
    assert len(rows) == 1575
    summary = {"overall": {s: summarize([r for r in rows if r["system"] == s]) for s in SYSTEMS},
               "by_level": {lvl: {s: summarize([r for r in rows if r["system"] == s and r["level"] == lvl])
                                   for s in SYSTEMS} for lvl in (f"L{i}" for i in range(1, 6))}}
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "scores_525_zero_filled.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    charts(rows, summary, args.out)
    print(json.dumps(summary["overall"], indent=2))


if __name__ == "__main__":
    main()
