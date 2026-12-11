"""Build the existing four-score server package from the finalized L1–L5 cohorts."""

import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[2]
LIVE = ROOT / "Results/stabletext2brick_L1L5_collisionon_refine_20261208"
TEST = ROOT / "camera-ready/525test"
INPUTS = TEST / "04-results"
FORMAL = INPUTS / "BrickNet-new-525-CollisionOn/strict/generation/BrickNet"
GPT_ZIP = INPUTS / "BrickGPT-new-525/official_525_results_20261208.zip"
TEMPLATE = ROOT / "Deploy/build/comparison_20261116/BrickMoreComparison_20261116"
COLLIDERS = TEST / "03-handoff/collision-assets/original-inset.tar.xz"
CPU = Path(r"D:\PythonEnvs\brickmore-paper\Scripts\python.exe")
GEN_PYTHON = Path(r"D:\PythonEnvs\brickmore-eval\Scripts\python.exe")
BUILD = ROOT / "Deploy/build/st2b525_paired_scores_20261210"
NAME = "Brick_StableText2Brick525_Paired_Four_Scores_20261210"
ARCHIVE = NAME + ".tar.gz"
OUT = TEST / "03-handoff"
STATUS = LIVE / "finish_and_package_status.json"
EXPECTED_MANIFEST = "9516465f5a41eda3ddfd0b3ef1e4a3e74f0d5f624b370f4807c8d0a1f03db1b7"
SYSTEMS = ("BrickForma", "BrickGPT", "BrickNet")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(value, ensure_ascii=False, indent=2) + "\n"
    target = path.with_name(path.name + f".{os.getpid()}.tmp")
    for _ in range(8):
        try:
            target.write_text(text, encoding="utf-8", newline="\n")
            target.replace(path)
            return
        except PermissionError:
            time.sleep(.25)
    target.replace(path)


def jsonl(path, values):
    path.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in values),
                    encoding="utf-8", newline="\n")


def jobs():
    data = (LIVE / "generation_jobs.jsonl").read_bytes()
    if sha(data) != EXPECTED_MANIFEST or data != (TEST / "02-benchmark/manifests/all_525.jsonl").read_bytes():
        raise ValueError("Current BrickForma manifest differs from the 525-task test manifest")
    values = [json.loads(line) for line in data.splitlines()]
    if len(values) != 525 or len({r["job_id"] for r in values}) != 525:
        raise ValueError("Expected 525 distinct test jobs")
    return values


def forma_records(items):
    raw, refine = {}, {}
    for job in items:
        jid = job["job_id"]
        folder = LIVE / "BrickForma" / jid
        marker = folder / "generation.json"
        if not marker.is_file():
            continue
        value = read(marker)
        if any(value.get(k) != v for k, v in job.items()):
            raise ValueError(f"Raw generation identity differs for {jid}")
        raw[jid] = value
        if value["status"] != "complete" or not value.get("exportable"):
            continue
        p = LIVE / "BrickForma_refine/records" / jid / "result.json"
        if not p.is_file():
            continue
        report = read(p)
        if not report.get("refine_executed"):
            continue
        if report["job_id"] != jid or report["caption"] != job["caption"]:
            raise ValueError(f"Refine identity differs for {jid}")
        refine[jid] = report
    return raw, refine


def collect_models(items, raw, refine, *, paired_only=True):
    net_config_path = FORMAL / "run_config.json"
    net_config = read(net_config_path)
    if (net_config["manifest_sha256"] != EXPECTED_MANIFEST or net_config["scope"] != "strict"
            or net_config["settings"]["collision_filter"] is not True or net_config["settings"]["max_attempts"] != 1):
        raise ValueError("Expected the official 525-job collision-on BrickNet run")
    net_digest = file_sha(net_config_path)
    alg_digest = read(LIVE / "BrickForma_refine/run_config.json")["algorithm_sha256"]
    available, coverage = [], []
    with ZipFile(GPT_ZIP) as archive:
        for job in items:
            jid, pid = job["job_id"], job["prompt_id"]
            stem = f"results/{pid}/"
            gpt = json.loads(archive.read(stem + "report.json"))
            if any(gpt.get(k) != job[k] for k in ("prompt_id", "object_id", "structure_id", "caption_index", "seed")):
                raise ValueError(f"BrickGPT identity differs for {jid}")
            caption = gpt["prompt"]
            if caption.rstrip() != job["caption"].rstrip():
                raise ValueError(f"BrickGPT caption differs for {jid}")
            gpt_body = archive.read(stem + "output.ldr")
            n = read(FORMAL / jid / "generation.json")
            if (any(n.get(k) != v for k, v in job.items()) or n["config_sha256"] != net_digest
                    or n["actual_seed"] != 42 or n["attempts"] != 1 or n["collision_filter"] is not True):
                raise ValueError(f"BrickNet identity or collision filter differs for {jid}")
            n_base = FORMAL / jid / "raw_model.ldr"
            f_raw = raw.get(jid, {})
            f_ref = refine.get(jid, {})
            record = dict(
                job_id=jid, prompt_id=pid, category=job["category"], level=job["level"],
                brickforma_generation_status=f_raw.get("status", "pending"),
                brickforma_refine_status=f_ref.get("status", "pending" if f_raw.get("status") == "complete" else "not_applicable"),
                brickgpt_ldr=True, brickgpt_caption_exact=caption == job["caption"], bricknet_generation_status=n["status"],
                paired=False,
            )
            coverage.append(record)
            forma_ready = f_ref.get("status") == "passed"
            net_ready = n["status"] == "complete"
            if paired_only and not (forma_ready and net_ready):
                continue
            models = []
            if forma_ready:
                if f_raw["status"] != "complete" or not f_ref["validation"]["passed"]:
                    raise ValueError(f"Invalid accepted BrickForma source for {jid}")
                f_base = LIVE / "BrickForma_refine/records" / jid / "refined.ldr"
                f_body = f_base.read_bytes()
                if (sha(f_body) != f_ref["output_sha256"]["refined.ldr"]
                        or f_ref["source_code_sha256"] != alg_digest
                        or file_sha(LIVE / "BrickForma" / jid / "raw_model.ldr") != f_ref["source_sha256"]):
                    raise ValueError(f"BrickForma source hashes differ for {jid}")
                canonical = LIVE / "BrickForma_refine/refined_ldr" / (jid + ".ldr")
                if canonical.read_bytes() != f_body:
                    raise ValueError(f"Final refined LDR differs from its record for {jid}")
                models.append(("BrickForma", f_body, str(f_base.relative_to(ROOT)), "refined", dict(method=f_ref.get("method"))))
            models.append(("BrickGPT", gpt_body, f"{GPT_ZIP.name}/{stem}output.ldr", "raw",
                           dict(caption_exact=caption == job["caption"], gurobi="unverified", logit_masking="unverified")))
            if net_ready:
                n_body = n_base.read_bytes()
                if n["collision_indices"] or sha(n_body) != n["file_sha256"]["raw_model.ldr"]:
                    raise ValueError(f"Invalid accepted BrickNet source for {jid}")
                models.append(("BrickNet", n_body, str(n_base.relative_to(ROOT)), "raw_collision_on", dict(collision_filter=True)))
            available.append((job, record, models))
    return available, coverage


def stage_scores(out, available, coverage, preview, *, paired_only=True):
    sys.path.insert(0, str(TEMPLATE / "Scripts"))
    from assemblies import parse_ldr
    from bricknet.data import load_aliases, load_catalog

    catalog, aliases = load_catalog(), load_aliases()
    staged, stems = [], set()
    for job, record, models in available:
        group = []
        for system, body, source, variant, metadata in models:
            try:
                assembly = parse_ldr(body.decode("utf-8-sig"), catalog, aliases)
            except (ValueError, TypeError, KeyError, UnicodeError, AssertionError) as exc:
                if paired_only:
                    record.update(bundle_exclusion=f"{system}: {exc}")
                    break
                record.setdefault("assembly_errors", {})[system] = str(exc)
                continue
            group.append((system, body, source, variant, metadata, assembly))
        record["paired"] = len(group) == len(SYSTEMS)
        if paired_only and not record["paired"]:
            continue
        for system, body, source, variant, metadata, assembly in group:
            sample = f"{system.lower()}__{job['job_id']}__{variant}"
            layout = out / "Data/original" / system / (sample + ".ldr")
            layout.parent.mkdir(parents=True, exist_ok=True)
            layout.write_bytes(body)
            parsed = out / "Data/assemblies" / (sample + ".json")
            dump(parsed, assembly)
            stems.update(part["part_stem"] for part in assembly["instances"])
            staged.append(dict(
                sample_id=sample, system=system, model_id=job["job_id"], job_id=job["job_id"], variant=variant,
                primary=True, prompt_id=job["prompt_id"], category=job["category"], level=job["level"],
                caption=job["caption"], caption_sha256=sha(job["caption"].encode()), seed=job["seed"], batch="test",
                part_count=len(assembly["instances"]), order_provenance=assembly["order_provenance"],
                original_source=source, source_path=layout.relative_to(out).as_posix(), source_sha256=sha(body),
                assembly_path=parsed.relative_to(out).as_posix(), assembly_sha256=file_sha(parsed), **metadata,
            ))
    if not staged:
        raise RuntimeError("No three-way matched assemblies available")
    jsonl(out / "Data/manifest.jsonl", staged)
    jsonl(out / "Data/primary_manifest.jsonl", staged)
    p = out / "Provenance"
    p.mkdir()
    jsonl(p / "coverage_525.jsonl", coverage)
    shutil.copyfile(LIVE / "generation_jobs.jsonl", p / "official_jobs_525.jsonl")
    shutil.copyfile(LIVE / "BrickForma_refine/run_config.json", p / "BrickForma_refine_config.json")
    shutil.copyfile(FORMAL / "run_config.json", p / "BrickNet_run_config.json")
    summary = dict(
        cohort="StableText2Brick test L1-L5", total_prompts=525, packaged_models=len(staged),
        matched_prompts=sum(r["paired"] for r in coverage), matched_by_level=dict(Counter(r["level"] for r in coverage if r["paired"])),
        raw_generation=dict(Counter(r["brickforma_generation_status"] for r in coverage)),
        refine=dict(Counter(r["brickforma_refine_status"] for r in coverage)),
        bricknet=dict(Counter(r["bricknet_generation_status"] for r in coverage)), preview=preview,
    )
    # Test two distinct prompt levels when possible.
    first = next(r for r in coverage if r["paired"])
    second = next((r for r in coverage if r["paired"] and r["level"] != first["level"]), None)
    smoke = [r["prompt_id"] for r in (first, second) if r]
    dump(out / "Data/input_audit.json", dict(
        **summary, smoke_prompt_ids=smoke, primary_policy="Same prompt and seed, BrickForma refined / BrickGPT original / BrickNet collision-on",
    ))
    return stems, summary, len(smoke) * 3


def stage_assets(out, stems):
    import meshlib.mrmeshpy as mm
    import meshlib.mrmeshnumpy as mn
    import numpy as np
    from bricknet.data import load_catalog

    source = TEMPLATE / "Assets"
    stock = read(source / "catalog.json")
    assets = out / "Assets"
    for d in ("inset", "render_meshes"):
        (assets / d).mkdir(parents=True, exist_ok=True)
    rendered = {}
    missing = stems - stock["parts"].keys()
    for stem in sorted(stems - missing):
        item = stock["parts"][stem]
        for tag, rel in (("collider_sha256", f"inset/{stem}.ply"), ("render_sha256", f"render_meshes/{stem}.npz")):
            if file_sha(source/rel) != item[tag]:
                raise ValueError(f"Bundled asset hash differs: {rel}")
            shutil.copyfile(source/rel, assets/rel)
        rendered[stem] = item
    if missing:
        if file_sha(COLLIDERS) != stock["source_archive_sha256"]:
            raise ValueError("Official collider archive checksum differs")
        need = set(missing)
        with tarfile.open(COLLIDERS, "r|xz") as archive:
            for item in archive:
                stem = Path(item.name).stem
                if item.isfile() and stem in need and item.name.endswith(".ply"):
                    (assets / "inset" / (stem+".ply")).write_bytes(archive.extractfile(item).read())
                    need.remove(stem)
                    if not need:
                        break
        if need:
            raise ValueError(f"Official collider archive lacks {sorted(need)}")
        catalog = load_catalog()
        for stem in sorted(missing):
            path = assets/"inset"/(stem+".ply")
            target = assets/"render_meshes"/(stem+".npz")
            mesh = mm.loadMesh(str(path))
            vs = mn.getNumpyVerts(mesh).astype(np.float32, copy=True)
            fs = mn.getNumpyFaces(mesh.topology).astype(np.int32, copy=True)
            vs[:, 2] *= -1
            np.savez_compressed(target, vertices=vs, faces=fs)
            rendered[stem] = dict(part_id=catalog.stem_to_id[stem], vertices=len(vs), faces=len(fs),
                                  bounds=[vs.min(0).tolist(), vs.max(0).tolist()], collider_sha256=file_sha(path),
                                  render_sha256=file_sha(target))
    dump(assets / "catalog.json", dict(stock, parts=rendered))


def stage_runtime(out, summary, smoke_models):
    scripts = ("assemblies.py", "common.py", "doctor.py", "download.py", "environment.sh", "evaluate_paper_images.py",
               "fetch.py", "paper_common.py", "render.py", "report.py", "run_comparison.py", "structure.py", "verify_downloads.py")
    (out/"Scripts").mkdir()
    for name in scripts:
        body = (TEMPLATE/"Scripts"/name).read_text(encoding="utf-8")
        if name in ("report.py", "run_comparison.py"):
            body = body.replace("BrickMore", "BrickForma")
        if name == "report.py":
            needle = "    batch_results={}"
            assert needle in body
            body = body.replace(needle, """    paired_levels={l:paired_scores([r for r in primary_rows if r['level']==l],SYSTEMS)
                   for l in sorted({r['level'] for r in primary_rows})}
    summary['paired_by_level']=paired_levels
    batch_results={}""")
            needle = "    headers=['system','records','pinv','vqa','pe','siglip2']"
            assert needle in body
            body = body.replace(needle, """    level_rows=[dict(level=l,metric=m,common_prompts=v['common_prompts'],**v['means'])
                for l, values in paired_levels.items() for m, v in values.items()]
    write_csv(report/'paired_by_level.csv',level_rows)
    headers=['system','records','pinv','vqa','pe','siglip2']""")
        (out/"Scripts"/name).write_text(body, encoding="utf-8", newline="\n")
    for name in ("run.sh", "setup.sh", "environment.local.sh.example", "requirements-cpu.txt", "requirements-gpu.txt"):
        text = (TEMPLATE/name).read_text(encoding="utf-8")
        (out/name).write_text(text, encoding="utf-8", newline="\n")
    shutil.copyfile(TEMPLATE/"Data/scoring_models.json", out/"Data/scoring_models.json")
    details = f"""StableText2Brick L1–L5 三方配对四项测评

本包含 {summary['matched_prompts']} 条共同提示词、{summary['packaged_models']} 个 LDR。每条包含 BrickForma refine、BrickGPT 原始和 BrickNet CollisionOn 各一个。提示词来自官方 test 的 525 条清单。未凑齐三方 LDR 的任务保留在 Provenance/coverage_525.jsonl。

将 {ARCHIVE} 和同名 .sha256 上传至服务器。从上传目录执行：

    sha256sum -c {ARCHIVE}.sha256
    tar -xzf {ARCHIVE}
    cd {NAME}
    bash setup.sh --offline
    bash run.sh smoke --workers 1
    bash run.sh full --workers 1 --out Results/paired_full

小样本有 {smoke_models} 个模型和 {8*smoke_models} 张固定视角图。全量按同样的公式计算 P_inv、VQAScore、PE 和 SigLIP2。相同命令与输出目录可续跑。使用 bash run.sh status --watch --out Results/paired_full 查看进度。

环境预检会检查 CUDA、结构碰撞、渲染、以及三套图文权重缓存。找不到已有模型缓存时可按 environment.local.sh.example 指定路径，或把固定快照链接到 Downloads/models/{{vqa,pe,siglip2}}。联网机可用 python Scripts/fetch.py models --metrics pe 下载缺失指标，或用 python Scripts/fetch.py wheels 下载离线 CPU 依赖。Downloads 整目录转回服务器后重跑离线 setup。断网时用同一条命令续传 .part。

报告为 Results/paired_full/report/report.html，逐件分数在 scores.csv，同提示词分层均值在 paired_by_level.csv。用 bash run.sh export --out Results/paired_full 打包回传。

P_inv 使用 LDR 文件中的零件顺序与 BrickNet 0.1.0 碰撞内核。图文指标沿用八视角协议，对每个模型取视角最高分。BrickGPT 的 Gurobi 和 logit masking 没有可核查的运行记录。结果汇总基于成功配对的子集。
"""
    (out/"README_服务器运行.txt").write_text(details, encoding="utf-8", newline="\n")


def seal(out):
    lines = [f"{file_sha(p)}  {p.relative_to(out).as_posix()}\n" for p in sorted(out.rglob("*")) if p.is_file()]
    (out/"CHECKSUMS.sha256").write_text("".join(lines), encoding="utf-8", newline="\n")


def write_archive(out, destination):
    checksums = {}
    for line in (out/"CHECKSUMS.sha256").read_text(encoding="utf-8").splitlines():
        digest, path = line.split("  ", 1)
        checksums[f"{NAME}/{path}"] = digest
    checksums[f"{NAME}/CHECKSUMS.sha256"] = file_sha(out/"CHECKSUMS.sha256")
    directories = {parent.as_posix() for name in checksums for parent in Path(name).parents}

    def tar_mode(item):
        if item.name not in (directories if item.isdir() else checksums):
            return None
        item.uid = item.gid = 0
        item.uname = item.gname = ""
        item.mode = 0o755 if item.isdir() or item.name.endswith(".sh") else 0o644
        return item

    with tarfile.open(destination, "w:gz", compresslevel=6) as tar:
        tar.add(out, arcname=NAME, filter=tar_mode)
    with tarfile.open(destination, "r:gz") as tar:
        members = [item for item in tar.getmembers() if not item.isdir()]
        if len(members) != len(checksums) or {item.name for item in members} != checksums.keys():
            raise ValueError("Archive contents differ from the checksum manifest")
        for item in members:
            with tar.extractfile(item) as file:
                if hashlib.file_digest(file, "sha256").hexdigest() != checksums[item.name]:
                    raise ValueError(f"Archive checksum mismatch for {item.name}")


def smoke(out, test_dir, n):
    env = dict(os.environ, CPU_PYTHON=str(CPU), RENDER_PYTHON=str(CPU), BRICKMORE_LOAD_OLD_RUNTIME="0",
               PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1")
    log = test_dir.parent/"cpu_smoke.log"
    with log.open("wb") as file:
        subprocess.run([str(CPU), "-X", "utf8", "-B", str(out/"Scripts/run_comparison.py"), "smoke",
                        "--cpu-only", "--workers", "1", "--out", str(test_dir)], env=env, stdout=file,
                       stderr=subprocess.STDOUT, check=True, timeout=900)
    structures = [json.loads(x) for x in (test_dir/"structure.jsonl").read_bytes().splitlines()]
    images = list((test_dir/"rendered/views").glob("*/*.png"))
    if len(structures) != n or any(r["status"] != "ok" for r in structures) or len(images) != 8*n:
        raise RuntimeError(f"CPU smoke did not complete {n} structures and {8*n} views. See {log}")
    if not (test_dir/"report/paired_by_level.csv").is_file():
        raise RuntimeError(f"Paired report was not generated. See {log}")
    print(f"CPU smoke verified: {n} P_inv scores and {8*n} views", flush=True)


def build(items, raw, refine, preview):
    BUILD.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix="preview_" if preview else "final_", dir=BUILD))
    out = stage/NAME
    available, coverage = collect_models(items, raw, refine)
    stems, summary, count = stage_scores(out, available, coverage, preview)
    stage_assets(out, stems)
    stage_runtime(out, summary, count)
    seal(out)
    smoke(out, stage/"cpu_smoke", count)
    print(json.dumps(dict(summary, staging=str(out)), ensure_ascii=False), flush=True)
    if preview:
        return summary
    confirmed = OUT/ARCHIVE
    if confirmed.exists():
        raise FileExistsError(confirmed)
    temp = stage/ARCHIVE
    write_archive(out, temp)
    digest = file_sha(temp)
    temp.replace(confirmed)
    confirmed.with_name(ARCHIVE+".sha256").write_text(f"{digest}  {ARCHIVE}\n", encoding="ascii", newline="\n")
    summary.update(archive=str(confirmed), archive_sha256=digest)
    dump(TEST / "05-实验对账/四项配对测评_打包汇总.json", summary)
    print(f"PACKAGE READY {confirmed}", flush=True)
    return summary


def worker_exists(script):
    command = (
        "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | "
        f"Where-Object {{ $_.CommandLine -like '*stabletext2brick_L1L5_collisionon_refine_20261208*{script}*' }} | "
        "Select-Object -First 1 -ExpandProperty ProcessId"
    )
    result = subprocess.run(["powershell.exe", "-NoProfile", "-Command", command], capture_output=True,
                            check=True, timeout=25, creationflags=subprocess.CREATE_NO_WINDOW)
    return bool(result.stdout.strip())


def restart_refine():
    tag = datetime.now().strftime("%Y%m%d_%H%M%S")
    with (LIVE/f"refinement_recovery_{tag}.out.log").open("wb") as log, (LIVE/f"refinement_recovery_{tag}.err.log").open("wb") as err:
        subprocess.Popen([str(GEN_PYTHON), "-X", "utf8", "-B", "-u", str(LIVE/"refine_l1l5_resume.py")],
                         cwd=LIVE, stdout=log, stderr=err, stdin=subprocess.DEVNULL,
                         creationflags=subprocess.CREATE_NO_WINDOW)


def wait_for_results(items):
    last = None
    restarts = 0
    previous = -1
    while True:
        raw, refine = forma_records(items)
        complete = sum(r["status"] == "complete" and r.get("exportable") for r in raw.values())
        pending_refine = complete - len(refine)
        snapshot = dict(stage="waiting", generated_records=len(raw), raw_complete=complete,
                        refine_records=len(refine), refine_passed=sum(r["status"] == "passed" for r in refine.values()),
                        pending_generation=525-len(raw), pending_refine=pending_refine)
        if snapshot != last:
            dump(STATUS, snapshot)
            print(json.dumps(snapshot), flush=True)
            last = snapshot
        if len(raw) == len(items) and not pending_refine:
            return raw, refine
        if pending_refine and not worker_exists("refine_l1l5_resume.py"):
            restarts = 0 if len(refine) > previous else restarts + 1
            previous = len(refine)
            if restarts > 2:
                raise RuntimeError("Refine repeatedly exited without new records. Check the recovery log.")
            restart_refine()
        if len(raw) < len(items) and not worker_exists("supervise_brickforma.py") and not worker_exists("run_brickforma_fast.py"):
            raise RuntimeError("Generation and supervisor stopped before all 525 records were written")
        time.sleep(25)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--wait", action="store_true")
    args=parser.parse_args()
    items=jobs()
    if args.preview:
        build(items, *forma_records(items), preview=True)
        return
    try:
        raw, refine = wait_for_results(items) if args.wait else forma_records(items)
        if len(raw) != 525 or any(r["status"] == "complete" and jid not in refine for jid,r in raw.items()):
            raise RuntimeError("Final package requires all 525 records and an outcome for every complete BrickForma LDR")
        dump(STATUS, dict(stage="packaging", generated_records=len(raw), refine_records=len(refine)))
        summary = build(items, raw, refine, preview=False)
        dump(STATUS, dict(stage="complete", **summary))
    except Exception as exc:
        dump(STATUS, dict(stage="error", error=f"{type(exc).__name__}: {exc}"))
        raise


if __name__ == "__main__":
    main()
