"""Identity, coverage and provenance for the 525-caption server benchmark."""

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re

from common import ROOT, dump, sha

DATA = ROOT / "Data"
SYSTEMS = ("BrickForma", "BrickGPT", "BrickNet")
LEVELS = ("L1", "L2", "L3", "L4", "L5")
MANIFEST = "9516465f5a41eda3ddfd0b3ef1e4a3e74f0d5f624b370f4807c8d0a1f03db1b7"
FORMA_SUBSET = "31297df7bebd8908501ca97f8078e5f3d4ff391c3d7d5c1d52c8bca4d80db1ba"
GGUF_HASH = "c2c0dc8e8185a0547ba27daa5e6a2a938a133a2bfbe42d629ad1bdb958b27c67"
FORMA_BACKEND = "llama.cpp b12359 CUDA"
FORMA_OPTIONS = dict(temperature=.7, top_k=20, top_p=.9,
                     samplers=["temperature", "top_k", "top_p"], cache_prompt=False, stream=True)
GPT_OPTIONS = dict(world_dim=20, temperature=.6, max_bricks=2000, max_brick_rejections=500,
                   max_regenerations=100, use_gurobi=True, use_logit_masking=True)
NET_OPTIONS = dict(do_sample=True, temperature=1., top_k=20, top_p=.95, max_new_tokens=1024)
NET_COLLISION_MODE = "bricknet_0.1.0_check_tree_before_export"
SESSION_ROOT = ROOT / "Results"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_jobs(path, expected):
    if sha(path) != expected:
        raise ValueError(f"Changed manifest: {path}")
    return [json.loads(line) for line in path.read_bytes().splitlines() if line]


def catalog():
    jobs = read_jobs(DATA / "all_525.jsonl", MANIFEST)
    keys = {}
    by_cat = defaultdict(dict)
    for r in jobs:
        jid = r["job_id"]
        if (not re.fullmatch(r"ST2B-[A-Za-z0-9-]+", jid) or jid in keys or r["seed"] != 42
                or r["split"] != "test" or not r["caption"].strip()
                or r["level"] != LEVELS[r["caption_index"] - 1]
                or jid != r["prompt_id"] + "-S42"):
            raise ValueError(f"Invalid job identity: {jid}")
        item = by_cat[r["category"]].setdefault(r["object_id"], (r["structure_id"], []))
        if item[0] != r["structure_id"]:
            raise ValueError(f"Structure mismatch: {jid}")
        item[1].append(r["level"])
        keys[jid] = r
    if len(keys) != 525 or len({r["prompt_id"] for r in jobs}) != 525 or len(by_cat) != 21:
        raise ValueError("Expected 525 distinct jobs in 21 categories")
    for category, objects in by_cat.items():
        if len(objects) != 5 or any(sorted(levels) != list(LEVELS) for _, levels in objects.values()):
            raise ValueError(f"Invalid L1–L5 level layout: {category}")
    for system in SYSTEMS[1:]:
        if read_jobs(DATA / f"{system}_run_525.jsonl", MANIFEST) != jobs:
            raise ValueError(f"Model manifest differs: {system}")
    subset = read_jobs(DATA / "BrickForma_run_430.jsonl", FORMA_SUBSET)
    reuse = read(DATA / "brickforma_reuse.json")
    for r in subset:
        if keys[r["job_id"]] != r:
            raise ValueError(f"BrickForma subset job changed: {r['job_id']}")
    if len(subset) != 430 or len(reuse) != 95 or set(keys) - {r["job_id"] for r in subset} != set(reuse):
        raise ValueError("BrickForma official reuse/run partition differs")
    return jobs, reuse


def work_dir(scope):
    return SESSION_ROOT / ("smoke" if scope == "smoke" else scope)


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8", newline="\n")
    temporary.replace(path)


@contextmanager
def lease(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as handle:
        try:
            if os.name == "nt":
                import msvcrt
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(f"Another process is using {path.parent}") from exc
        yield


def unchanged(path, value):
    if path.exists():
        if read(path) != value:
            raise ValueError(f"Run configuration changed: {path}. Move the prior run aside before changing settings.")
    else:
        dump(path, value)


def check_identity(job, record, path, is_reuse=False):
    for key, value in job.items():
        if is_reuse and key == "level":
            continue  # Original record predates the positional Level label.
        if record.get(key) != value:
            raise ValueError(f"Mismatching {key}: {path}")


def result(scope, system, job, reuse, *, verify=True):
    jid = job["job_id"]
    is_reuse = scope == "strict" and system == "BrickForma" and jid in reuse
    folder = (ROOT / "Reuse" if is_reuse else work_dir(scope) / "generation") / system / jid
    path = folder / "generation.json"
    if not path.is_file():
        if is_reuse:
            raise ValueError(f"Missing sealed reuse record: {path}")
        return None
    record = read(path)
    check_identity(job, record, path, is_reuse)
    ldr = folder / "raw_model.ldr"
    raw = folder / "raw.txt"
    if is_reuse:
        hashes = reuse[jid]
        if (record.get("backend") != FORMA_BACKEND or record.get("kv_cache") != "q8_0"
                or record.get("weights_sha256") != GGUF_HASH or record.get("stop_type") != "eos"
                or record.get("status") != "complete" or record.get("generated_tokens", 8193) > 8192):
            raise ValueError(f"Ineligible reuse record {jid}")
        if verify:
            for file in (path, raw, ldr):
                if sha(file) != hashes[file.name]:
                    raise ValueError(f"Changed reuse file: {file}")
    else:
        config = folder.parent / "run_config.json"
        if record.get("system") != system or not config.is_file() or sha(config) != record.get("config_sha256"):
            raise ValueError(f"Missing or mismatched run configuration: {path}")
        configuration = read(config)
        if (configuration.get("system") != system or configuration.get("manifest_sha256") != MANIFEST
                or configuration.get("scope") != scope
                or configuration.get("settings") != protocol_settings(system, configuration.get("max_attempts", 1))):
            raise ValueError(f"Unexpected generation protocol: {config}")
        if system == "BrickNet" and (record.get("collision_filter") is not True
                or record.get("collision_filter_mode") != NET_COLLISION_MODE):
            raise ValueError(f"BrickNet collision filtering was not verified: {path}")
        if system == "BrickNet" and record["status"] == "complete" and record.get("collision_indices") != []:
            raise ValueError(f"Complete BrickNet result lacks a clean collision check: {path}")
        if verify:
            for name, expected in record.get("file_sha256", {}).items():
                if Path(name).name != name or sha(folder / name) != expected:
                    raise ValueError(f"Changed generated output: {folder / name}")
    if record["status"] == "complete":
        if any(not file.is_file() or file.stat().st_size == 0 for file in (raw, ldr)):
            raise ValueError(f"Complete record missing raw or LDR: {path}")
        if not is_reuse and not {"raw_model.ldr", "raw.txt"} <= set(record.get("file_sha256", {})):
            raise ValueError(f"Complete record missing output hashes: {path}")
    return dict(job=job, record=record, ldr=ldr, folder=folder, reused=is_reuse)


def protocol_settings(system, max_attempts=1):
    if system == "BrickForma":
        return dict(FORMA_OPTIONS, weights_sha256=GGUF_HASH, parallel=2, n_predict=8192,
                    slot_context=8704, kv_cache="q8_0", context_shift=False)
    if system == "BrickGPT":
        return GPT_OPTIONS
    return dict(NET_OPTIONS, collision_filter=True, collision_filter_mode=NET_COLLISION_MODE,
                max_attempts=max_attempts)


def selected(scope, jobs, smoke_count=1):
    if scope == "smoke":
        if not 1 <= smoke_count <= 3:
            raise ValueError("Smoke sample count must be between 1 and 3")
        selected_ids = (0, 25, 50)
        return [jobs[i] for i in selected_ids[:smoke_count]]
    return jobs


def status(scope, smoke_count=1):
    jobs, reuse = catalog()
    tasks = selected(scope, jobs, smoke_count)
    result_data = {}
    for system in SYSTEMS:
        counts = Counter()
        for job in tasks:
            found = result(scope, system, job, reuse, verify=False)
            counts[found["record"]["status"] if found else "pending"] += 1
            if found and found["reused"]:
                counts["reused"] += 1
        print(f"{system:<10} {len(tasks)-counts['pending']:>3}/{len(tasks)} recorded | "
              f"{counts['complete']:>3} complete | {counts['reused']:>3} reused | "
              f"{counts['pending']:>3} pending | "
              f"{len(tasks)-counts['pending']-counts['complete']:>3} failed",
              flush=True)
        result_data[system] = dict(counts)
    return result_data


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("mode", choices=["plan", "status"])
    cli.add_argument("--scope", choices=["strict", "fresh", "smoke"], default="strict")
    cli.add_argument("--smoke-count", type=int, default=1)
    a = cli.parse_args()
    jobs, reuse = catalog()
    if a.mode == "status":
        status(a.scope, a.smoke_count)
        return
    for level in LEVELS:
        block = [r for r in jobs if r["level"] == level]
        kept = sum(r["job_id"] in reuse for r in block) if a.scope == "strict" else 0
        print(f"{level} | {len(block)} prompts | BrickForma reuse {kept}, run {len(block)-kept} | "
              f"BrickGPT {len(block)} | BrickNet {len(block)}")


if __name__ == "__main__":
    main()
