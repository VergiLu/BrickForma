"""Build a hashed raw-output manifest and run the existing four-score pipeline."""

import argparse
from collections import Counter
import csv
from html import escape
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys
import time
from types import SimpleNamespace

from bundle import LEVELS, SYSTEMS, catalog, lease, read, result, selected, unchanged, work_dir, write
from common import ROOT, Progress, dump, rows, sha, write_rows
from doctor import check
from run_comparison import run_stage

METRICS = ("pinv", "vqa", "pe", "siglip2")


def ensure_render_parts(assembly):
    """Build only new part meshes from the same official inset archive as the bundled meshes."""
    import numpy as np
    import meshlib.mrmeshpy as mm
    import meshlib.mrmeshnumpy as mn

    for stem in sorted({part["part_stem"] for part in assembly["instances"]}):
        collider = ROOT / "Assets/inset" / (stem + ".ply")
        target = ROOT / "Assets/render_meshes" / (stem + ".npz")
        if not collider.is_file():
            raise ValueError(f"Missing official collider for {stem}")
        if target.is_file():
            continue
        mesh = mm.loadMesh(str(collider))
        vertices = mn.getNumpyVerts(mesh).astype(np.float32, copy=True)
        faces = mn.getNumpyFaces(mesh.topology).astype(np.int32, copy=True)
        vertices[:, 2] *= -1
        temp = target.with_name(f"{target.stem}.{time.time_ns()}.tmp.npz")
        np.savez_compressed(temp, vertices=vertices, faces=faces)
        temp.replace(target)


def prepare(scope, smoke_count, out, allow_pending=False):
    from assemblies import parse_ldr
    from bricknet.data import load_catalog

    all_jobs, reuse = catalog()
    tasks = selected(scope, all_jobs, smoke_count)
    lookup = load_catalog()
    samples, audit = [], []
    progress = Progress("Audit generation records", len(SYSTEMS) * len(tasks))
    for system in SYSTEMS:
        for job in tasks:
            sid = f"{system}__{job['job_id']}"
            found = result(scope, system, job, reuse)
            row = dict(sample_id=sid, system=system, **job, run_source="pending",
                       generation_status="pending", intake_status="not_scored")
            if found:
                generation = found["record"]
                row.update(
                    run_source="reused_archived_first_pass" if found["reused"] else "server",
                    generation_status=generation["status"],
                    generation_seconds=generation.get("seconds"),
                    actual_seed=generation.get("actual_seed", generation.get("seed")),
                    generated_tokens=generation.get("generated_tokens"),
                    stop_type=generation.get("stop_type"),
                    rejection_reasons=generation.get("rejection_reasons"),
                    n_regenerations=generation.get("n_regenerations"),
                    collision_filter=generation.get("collision_filter"),
                    collision_indices=generation.get("collision_indices"),
                    missing_collider=generation.get("missing_collider"),
                    generation_sha256=sha(found["folder"] / "generation.json"),
                )
                if generation["status"] == "complete":
                    source = found["ldr"]
                    row["source_sha256"] = sha(source)
                    try:
                        assembly = parse_ldr(source.read_text(encoding="utf-8-sig"), lookup, {})
                        ensure_render_parts(assembly)
                    except (ValueError, AssertionError, UnicodeError) as exc:
                        row.update(intake_status="assembly_error", intake_error=str(exc))
                    else:
                        path = out / "assemblies" / f"{sid}.json"
                        unchanged(path, assembly)
                        row.update(intake_status="eligible", part_count=len(assembly["instances"]))
                        samples.append(dict(
                            row, caption_sha256=caption_hash(job["caption"]),
                            assembly_path=str(path.resolve()), assembly_sha256=sha(path),
                            source_path=str(source.relative_to(ROOT)), order_provenance=assembly["order_provenance"],
                            model_id=job["job_id"], variant="raw", primary=True,
                        ))
            audit.append(row)
            progress.update(len(audit), sid)
    pending = [r for r in audit if r["generation_status"] == "pending"]
    if pending and not allow_pending:
        raise RuntimeError(f"{len(pending)} generation records missing. Finish generation for this scope before scoring.")
    if not samples:
        raise RuntimeError("No scoreable LDraw assemblies for this selection")
    for path, records in ((out/"selected_manifest.jsonl", samples), (out/"coverage.jsonl", audit)):
        if path.exists():
            if [json.loads(line) for line in path.read_bytes().splitlines() if line] != records:
                raise ValueError(f"Score input differs from its previous run: {path}")
        else:
            write_rows(path, records)
    print(f"INTAKE {len(samples)} eligible / {len(audit)} expected", flush=True)


def caption_hash(text):
    import hashlib
    return hashlib.sha256(text.encode()).hexdigest()


def csv_table(path, records):
    columns = list(dict.fromkeys(key for row in records for key in row))
    with path.open("w", encoding="utf-8-sig", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=columns)
        writer.writeheader()
        writer.writerows(records)


def display_number(number):
    return "NA" if number is None else f"{number:.6f}"


def render_table(records):
    if not records:
        return ""
    cols = list(records[0])
    return "<table><thead><tr>" + "".join(f"<th>{escape(key)}</th>" for key in cols) + \
        "</tr></thead><tbody>" + "".join(
            "<tr>" + "".join(f"<td>{escape(str(row.get(key, '')))}</td>" for key in cols) + "</tr>"
            for row in records
        ) + "</tbody></table>"


def summarize(out):
    metrics = {metric: {r["sample_id"]: r for r in rows(out / f"{journal}.jsonl")}
               for metric, journal in zip(METRICS, ("structure", "vqa", "pe", "siglip2"))}
    table = []
    for row in rows(out / "coverage.jsonl"):
        item = dict(row)
        for metric, measurements in metrics.items():
            measurement = measurements.get(item["sample_id"], {})
            value = measurement.get("pinv" if metric == "pinv" else "max_score")
            item[metric] = value if isinstance(value, (float, int)) and math.isfinite(value) else None
            item[metric + "_status"] = measurement.get("status", "not_scored")
        table.append(item)
    grouped, paired = [], []
    for level in (*LEVELS, "All"):
        level_rows = [row for row in table if level == "All" or row["level"] == level]
        for system in SYSTEMS:
            group = [row for row in level_rows if row["system"] == system]
            result_row = dict(level=level, system=system, expected=len(group),
                              complete=sum(r["generation_status"] == "complete" for r in group),
                              eligible=sum(r["intake_status"] == "eligible" for r in group))
            for metric in METRICS:
                available = [row[metric] for row in group if row[metric] is not None]
                result_row[metric] = statistics.mean(available) if available else None
                result_row[metric+"_n"] = len(available)
            grouped.append(result_row)
        by_prompt = {r["job_id"]: {} for r in level_rows}
        for row in level_rows:
            by_prompt[row["job_id"]][row["system"]] = row
        for metric in METRICS:
            common = [r for r in by_prompt.values() if all(s in r and r[s][metric] is not None for s in SYSTEMS)]
            paired.append(dict(level=level, metric=metric, common_n=len(common), **{
                system: statistics.mean(row[system][metric] for row in common) if common else None
                for system in SYSTEMS
            }))
    report = out / "report"
    report.mkdir(exist_ok=True)
    csv_table(report / "scores.csv", table)
    csv_table(report / "by_level.csv", grouped)
    csv_table(report / "paired_by_level.csv", paired)
    coverage = {system: dict(Counter(r["generation_status"] for r in table if r["system"] == system))
                for system in SYSTEMS}
    dump(report / "summary.json", dict(coverage=coverage, by_level=grouped, paired_by_level=paired))
    overview = [dict(level=r["level"], system=r["system"], expected=r["expected"], complete=r["complete"],
                     **{m: f"{display_number(r[m])} (n={r[m+'_n']})" for m in METRICS}) for r in grouped]
    common_rows = [dict(level=r["level"], metric=r["metric"], common_n=r["common_n"],
                        **{s: display_number(r[s]) for s in SYSTEMS}) for r in paired]
    html = ('<!doctype html><html lang="en"><meta charset="utf-8"><title>StableText2Brick L1–L5 scores</title>'
            '<style>body{font:16px system-ui;margin:2rem auto;max-width:1100px;padding:0 1rem;color:#192632}'
            'table{border-collapse:collapse;width:100%;margin-bottom:2rem}'
            'th,td{padding:.5rem;text-align:left;border-bottom:1px solid #d8e0e8}'
            'th{background:#e8eef4}td{white-space:nowrap}</style>'
            '<h1>StableText2Brick L1–L5 scores</h1>'
            '<p>L1–L5 are the five caption positions. P<sub>inv</sub> is lower better. '
            'The image scores use the maximum across eight fixed views per model and then the mean. '
            'Missing and truncated outputs are included in coverage. Only complete, parseable LDRs '
            'enter scoring. BrickNet candidates rejected by the generation collision filter are '
            'included in coverage. Paired metrics use the same job IDs across all three systems.</p>'
            '<h2>Score coverage and means</h2>' + render_table(overview) +
            '<h2>Same-job paired means</h2>' + render_table(common_rows) +
            '<p><a href="scores.csv">Per-job scores</a> · <a href="by_level.csv">L1–L5 summaries</a> · '
            '<a href="paired_by_level.csv">Paired summaries</a> · <a href="summary.json">JSON</a></p></html>')
    write(report / "report.html", html)
    print(f"REPORT {report/'report.html'}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scope", choices=("strict", "fresh", "smoke"), default="strict")
    parser.add_argument("--smoke-count", type=int, default=1)
    parser.add_argument("--cpu-only", action="store_true")
    parser.add_argument("--prepare-only", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--out", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--device", default="cuda:0")
    a = parser.parse_args()
    out = (a.out or work_dir(a.scope) / ("scores_cpu" if a.cpu_only else "scores")).resolve()
    if a.prepare_only:
        prepare(a.scope, a.smoke_count, out)
        return 0
    with lease(out / ".score.lock"):
        environment = check(SimpleNamespace(
            cpu_only=a.cpu_only, structure_only=False, gpu_python=None, structure_python=None,
            render_python=None, out=out / "environment.json",
        ))
        if not environment["ok"]:
            raise RuntimeError("Score preflight failed. See environment.json.")
        roles = environment["roles"]
        subprocess.run([roles["structure"], "-B", str(Path(__file__)), "--prepare-only", "--out", str(out),
                        "--scope", a.scope, "--smoke-count", str(a.smoke_count)], check=True)
        manifest = out / "selected_manifest.jsonl"
        n = len(rows(manifest))
        unchanged(out / "run_config.json", dict(scope=a.scope, input_sha256=sha(manifest),
                  coverage_sha256=sha(out/"coverage.jsonl"), cpu_only=a.cpu_only, device=a.device))
        state = dict(started=time.time(), stages={})
        scripts = ROOT / "Scripts"
        run_stage("structure", [roles["structure"], "-B", str(scripts/"structure.py"), "--input", str(manifest),
                                "--out", str(out/"structure.jsonl"), "--workers", "1"], out, n, state)
        run_stage("render", [roles["render"], "-B", str(scripts/"render.py"), "--input", str(manifest),
                             "--out", str(out/"rendered")], out, 8*n, state)
        if not a.cpu_only:
            for metric in METRICS[1:]:
                run_stage(metric, [roles["gpu"], "-B", str(scripts/"evaluate_paper_images.py"),
                    "--metric", metric, "--preset", "paper-text", "--model", environment["models"][metric]["path"],
                    "--offline", "--device", a.device, "--batch-size", "1",
                    "--renders", str(out/"rendered/renders.jsonl"), "--out", str(out/f"{metric}.jsonl")],
                    out, n, state)
        summarize(out)
        state.update(current_stage="finished", finished=time.time())
        dump(out / "progress.json", state)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
