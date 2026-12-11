"""Build a Linux handoff from the two 2026-12-08 manifests and the existing scoring implementation."""

import argparse
from collections import Counter
import csv
import hashlib
from io import StringIO
import json
from pathlib import Path
import shutil
import tarfile
from zipfile import ZipFile


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
NAME = "Brick_L1-L5_Generate_and_Score_CollisionOn_20261208"
OLD = ROOT / "Results/stabletext2brick_official_A_20261206"
EVAL = ROOT / "Deploy/build/comparison_20261116/BrickMoreComparison_20261116"
GPT = ROOT / "Deploy/build/brickgpt_20261115/BrickGPT_A130_A260"
GEN = ROOT / "downloads/BrickGPT-Qwen3-1.7B-BrickMore-48"
ADAPTER = ROOT / "tmp/brickgpt_validation_20261115/models/adapter"
MANIFEST_HASH = "9516465f5a41eda3ddfd0b3ef1e4a3e74f0d5f624b370f4807c8d0a1f03db1b7"
GENERATION_SPECS = {
    "brickgpt-base": dict(repo="meta-llama/Llama-3.2-1B-Instruct",
        revision="9213176726f574b556790deb65791e0c5aa438b6",
        files=["config.json", "generation_config.json", "model.safetensors", "tokenizer.json",
               "tokenizer_config.json", "special_tokens_map.json", "LICENSE.txt", "USE_POLICY.md"]),
    "brickgpt-adapter": dict(repo="AvaLovelace/BrickGPT",
        revision="19737def7bfe5950b2a466825ad7c6d74b7eafe3",
        files=["adapter_config.json", "adapter_model.safetensors", "tokenizer.json",
               "tokenizer_config.json", "special_tokens_map.json"]),
    "bricknet-base": dict(repo="Qwen/Qwen3-1.7B", revision="70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
        files=["config.json", "generation_config.json", "model.safetensors.index.json",
               "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors",
               "merges.txt", "vocab.json", "tokenizer.json", "tokenizer_config.json"]),
    "bricknet-pt": dict(repo="kulits/BrickNet-1.7B-PT", revision="0f75d5e5922234f129a3bb42307c14c685f098f2",
        files=["adapter_config.json", "adapter_model.safetensors"]),
    "bricknet-sft": dict(repo="kulits/BrickNet-1.7B-SFT", revision="3fe7f4c1eef21955838a0c5222c0c469b4baf644",
        files=["adapter_config.json", "adapter_model.safetensors"]),
}


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")


def copy_file(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if source.suffix in (".py", ".sh"):
        destination.write_text(source.read_text(encoding="utf-8-sig"), encoding="utf-8", newline="\n")
    else:
        shutil.copyfile(source, destination)


def copy_tree(source, dest):
    for path in source.rglob("*"):
        if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc":
            copy_file(path, dest / path.relative_to(source))


def write_data(bundle, handoff, rerun):
    data, provenance = bundle / "Data", bundle / "Provenance"
    data.mkdir()
    provenance.mkdir()
    with ZipFile(handoff) as first, ZipFile(rerun) as second:
        for line in second.read("SHA256SUMS.txt").decode("ascii").splitlines():
            expected, name = line.split("  ", 1)
            if hashlib.sha256(second.read(name)).hexdigest() != expected:
                raise ValueError(f"Input archive digest mismatch: {name}")
        manifest = second.read("all_525.jsonl")
        if manifest != first.read("generation_jobs_L1-L5_525.jsonl") or hashlib.sha256(manifest).hexdigest() != MANIFEST_HASH:
            raise ValueError("Manifest mismatch between the two supplied archives")
        jobs = {r["job_id"]: r for r in map(json.loads, manifest.splitlines())}
        reuse_rows = list(csv.DictReader(StringIO(second.read("BrickForma_existing_102.csv").decode("utf-8-sig"))))
        approved = [r for r in reuse_rows if r["strict_eligible"] == "True"]
        reuse = {}
        for row in approved:
            jid = row["job_id"]
            source = OLD / "BrickForma" / jid
            if (OLD / row["ldr_path"]).resolve() != (source / "raw_model.ldr").resolve():
                raise ValueError(f"Unexpected archived LDR location: {jid}")
            original = json.loads((source/"generation.json").read_text(encoding="utf-8"))
            if any(original.get(k) != v for k, v in jobs[jid].items() if k != "level"):
                raise ValueError(f"Archived job does not match new benchmark: {jid}")
            hashes = dict(zip(("generation.json", "raw.txt", "raw_model.ldr"),
                              (row["generation_json_sha256"], row["raw_sha256"], row["ldr_sha256"])))
            for name, value in hashes.items():
                if sha(source/name) != value:
                    raise ValueError(f"Reuse SHA-256 mismatch: {jid}/{name}")
                copy_file(source/name, bundle / "Reuse/BrickForma" / jid / name)
            reuse[jid] = hashes
        if len(reuse_rows) != 102 or len(reuse) != 95 or Counter(jobs[jid]["level"] for jid in reuse) != {
            "L1": 19, "L2": 23, "L3": 18, "L4": 19, "L5": 16
        }:
            raise ValueError("Archived reuse counts differ")
        for name in ("all_525.jsonl", "BrickForma_run_430.jsonl", "BrickGPT_run_525.jsonl", "BrickNet_run_525.jsonl",
                     "counts_by_level.csv", "audit_525.csv", "BrickForma_existing_102.csv"):
            (data / name).write_bytes(second.read(name))
        (data / "BrickGPT_Test_L1-L5_525.csv").write_bytes(first.read("BrickGPT_Test_L1-L5_525.csv"))
        (provenance / "Original_handoff_README.md").write_bytes(first.read("README.md"))
        (provenance / "Rerun_list_README.md").write_bytes(second.read("README.md"))
        (provenance / "Rerun_list_SHA256SUMS.txt").write_bytes(second.read("SHA256SUMS.txt"))
    dump(data / "brickforma_reuse.json", reuse)
    dump(data / "generation_models.json", GENERATION_SPECS)
    copy_file(OLD / "BrickForma/run_config_llamacpp.json", provenance / "original_brickforma_run_config.json")
    copy_file(EVAL / "Data/scoring_models.json", data / "scoring_models.json")
    dump(provenance / "inputs.json", dict(
        archives={handoff.name: sha(handoff), rerun.name: sha(rerun)}, jobs_sha256=MANIFEST_HASH,
        counts_by_system={"BrickForma": dict(reuse=95, run=430), "BrickGPT": dict(reuse=0, run=525),
                          "BrickNet": dict(reuse=0, run=525)},
        bricknet_collision_filter=dict(enabled=True, reference="bricknet 0.1.0 score.check_tree",
                                       stage="before LDraw export", attempts_per_job=1),
        dataset="StableText2Brick test", revision="fd4c7b12cf925325665b7d1117615a18f1296b7a",
    ))


def tar_add(tar, bundle):
    def filter_metadata(info):
        info.uid = info.gid = 0
        info.uname = info.gname = ""
        info.mode = (0o755 if info.isdir() or info.name.endswith(".sh") else 0o644)
        return info
    tar.add(bundle, arcname=bundle.name, filter=filter_metadata)


def build(a):
    bundle = a.stage / NAME
    if bundle.exists():
        raise FileExistsError(f"Stage already exists: {bundle}")
    bundle.mkdir(parents=True)
    write_data(bundle, a.handoff, a.rerun)
    copy_tree(EVAL/"Assets", bundle/"Assets")
    score_scripts = ("assemblies.py", "common.py", "doctor.py", "download.py", "environment.sh",
                     "evaluate_paper_images.py", "fetch.py", "paper_common.py", "render.py", "report.py",
                     "run_comparison.py", "structure.py", "verify_downloads.py")
    for name in score_scripts:
        copy_file(EVAL/"Scripts"/name, bundle/"Scripts"/name)
    copy_file(GPT/"Scripts/checkpoints.py", bundle/"Scripts/checkpoints.py")
    copy_tree(GPT/"Vendor", bundle/"Vendor")
    for name in GENERATION_SPECS["brickgpt-adapter"]["files"] + ["download_provenance.json"]:
        copy_file(ADAPTER/name, bundle/"Vendor/brickgpt-adapter"/name)
    copy_file(GEN/"tokenizer.json", bundle/"Vendor/BrickForma/tokenizer.json")
    assembly_dir = "Train/algorithms/voxel_assembly_b"
    copy_file(ROOT/assembly_dir/"assembly_pipeline.py", bundle/assembly_dir/"assembly_pipeline.py")
    copy_tree(ROOT/assembly_dir/"toolkit_snapshot", bundle/assembly_dir/"toolkit_snapshot")
    review = "brickmore48_tools/pipeline/regenerate_review5.py"
    copy_file(ROOT/review, bundle/review)
    for name in ("requirements-cpu.txt", "requirements-gpu.txt"):
        copy_file(EVAL/name, bundle/name)
    for name in ("bundle.py", "assets.py", "generate.py", "score.py"):
        copy_file(HERE/name, bundle/"Scripts"/name)
    for name in ("run.sh", "setup.sh", "README_服务器运行.md", "environment.local.sh.example"):
        copy_file(HERE/name, bundle/name)
    if a.no_archive:
        return bundle
    seal(bundle, a.out)
    return bundle


def seal(bundle, out):
    contents = [p for p in sorted(bundle.rglob("*")) if p.is_file() and p.name != "CHECKSUMS.sha256"]
    checksums = bundle / "CHECKSUMS.sha256"
    checksums.write_text("".join(f"{sha(p)}  {p.relative_to(bundle).as_posix()}\n" for p in contents),
                         encoding="utf-8", newline="\n")
    out.mkdir(parents=True, exist_ok=True)
    archive = out / f"{NAME}.tar.gz"
    if archive.exists():
        raise FileExistsError(archive)
    with tarfile.open(archive, "w:gz", compresslevel=6) as tar:
        tar_add(tar, bundle)
    sidecar = out / (archive.name + ".sha256")
    sidecar.write_text(f"{sha(archive)}  {archive.name}\n", encoding="ascii", newline="\n")
    print(archive, archive.stat().st_size, sha(archive))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--handoff", type=Path, required=True)
    p.add_argument("--rerun", type=Path, required=True)
    p.add_argument("--stage", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--no-archive", action="store_true")
    a = p.parse_args()
    print(build(a))


if __name__ == "__main__":
    main()
