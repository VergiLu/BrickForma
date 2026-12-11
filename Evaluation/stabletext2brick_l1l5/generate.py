"""Generate the planned jobs with the three pinned model pipelines."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import Request, urlopen

import assets
from bundle import (
    FORMA_BACKEND, FORMA_OPTIONS, GGUF_HASH, GPT_OPTIONS, MANIFEST, NET_COLLISION_MODE, NET_OPTIONS, SYSTEMS,
    catalog, lease, protocol_settings, result, selected, unchanged, work_dir, write,
)
from common import ROOT, Progress, dump, sha

os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", BRICKNET_DATA=str(ROOT / "Assets"))
sys.path.insert(0, str(ROOT / "Vendor/src"))
sys.path.insert(0, str(ROOT / "brickmore48_tools/pipeline"))


def save(folder, files, record, config_hash):
    hashes = {}
    for name, text in files.items():
        file = folder / name
        write(file, text)
        hashes[name] = sha(file)
    dump(folder / "generation.json", dict(record, config_sha256=config_hash, file_sha256=hashes))
    return record["status"]


def cleaned_result(job, system, started, status, **fields):
    return dict(job, system=system, status=status, actual_seed=job["seed"],
                seconds=round(time.monotonic()-started, 3), **fields)


def prompt_for(job):
    import regenerate_review5 as legacy
    return ("<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n"
            + legacy.instruction(job["caption"])
            + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")


def post(url, data):
    return urlopen(Request(url, data=json.dumps(data).encode(),
                           headers={"Content-Type": "application/json"}), timeout=300)


@contextmanager
def forma_server(path, model, folder):
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    command = [
        path, "--model", str(model), "--host", "127.0.0.1", "--port", str(port),
        "--device", "CUDA0", "--gpu-layers", "all", "--fit", "off", "--flash-attn", "on",
        "--ctx-size", "17408", "--parallel", "2", "--no-kv-unified", "--cache-type-k", "q8_0",
        "--cache-type-v", "q8_0", "--batch-size", "512", "--ubatch-size", "256",
        "--no-context-shift", "--no-webui", "-t", "4", "-lv", "4",
    ]
    log_path = folder / f"llama-{time.time_ns()}.log"
    print(f"BrickForma backend log: {log_path}", flush=True)
    with log_path.open("wb") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=assets.llama_env())
        try:
            for _ in range(120):
                if process.poll() is not None:
                    raise RuntimeError(f"llama.cpp exited {process.returncode}; see {log_path}")
                try:
                    with urlopen(base + "/health", timeout=2) as response:
                        if json.load(response).get("status") == "ok":
                            break
                except (URLError, TimeoutError):
                    time.sleep(1)
            else:
                raise RuntimeError(f"llama.cpp did not become ready; see {log_path}")
            log_text = log_path.read_text(encoding="utf-8", errors="replace")
            if not re.search(r"offloaded ([1-9]\d*)/\1 layers to GPU", log_text) or "n_ctx_slot = 8704" not in log_text:
                raise RuntimeError(f"CUDA offload or context does not match the archived protocol: {log_path}")
            yield base
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


def forma_one(job, folder, config_hash, base, tokenizer):
    import regenerate_review5 as legacy
    started = time.monotonic()
    text = prompt_for(job)
    ids = tokenizer.encode(text, add_special_tokens=False).ids
    with post(base + "/tokenize", {"content": text, "add_special": False, "parse_special": True}) as response:
        if json.load(response)["tokens"] != ids or len(ids) + 8192 >= 8704:
            raise RuntimeError(f"BrickForma tokenizer/context mismatch: {job['job_id']}")
    payload = dict(FORMA_OPTIONS, prompt=ids, seed=job["seed"], n_predict=8192)
    raw_parts, final, generated = [], None, 0
    last_tick = started
    print(f"START BrickForma {job['job_id']}", flush=True)
    with post(base + "/completion", payload) as response:
        for line in response:
            if not line.startswith(b"data: "):
                continue
            event = json.loads(line[6:])
            if "error" in event:
                raise RuntimeError(str(event["error"]))
            raw_parts.append(event.get("content", ""))
            generated += len(event.get("tokens", []))
            if time.monotonic() - last_tick >= 25:
                last_tick = time.monotonic()
                print(f"TOKENS {job['job_id']} {generated}", flush=True)
            if event.get("stop"):
                final = event
                break
    if final is None:
        raise RuntimeError("BrickForma stream lost its final response. Repeat the same command to resume.")
    raw = "".join(raw_parts)
    folder.mkdir(parents=True, exist_ok=True)
    bricks, report = legacy.parse(raw)
    exportable = bool(bricks and not report["format_errors"] and
                      all((brick["h"], brick["w"]) in legacy.DIMS for brick in bricks))
    eos = final.get("stop_type") == "eos" and not final.get("truncated")
    status = "complete" if eos and exportable else ("truncated" if not eos else "unparseable")
    files = {"raw.txt": raw, "raw_report.json": json.dumps(report, ensure_ascii=False, indent=2) + "\n"}
    if exportable:
        legacy.export(folder, "raw_model", bricks)
        for name in ("raw_model.ldr", "raw_model.txt", "raw_model.json"):
            files[name] = (folder / name).read_text(encoding="utf-8")
    return save(folder, files, cleaned_result(
        job, "BrickForma", started, status, backend=FORMA_BACKEND, kv_cache="q8_0",
        weights_sha256=GGUF_HASH, generated_tokens=final["tokens_predicted"],
        exportable=exportable, stop_type=final.get("stop_type"), ended_eos=eos,
        timings=final.get("timings"), prompt_sha256=hashlib.sha256(text.encode()).hexdigest(),
    ), config_hash)


@contextmanager
def forma_runner(info, folder):
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(ROOT / "Vendor/BrickForma/tokenizer.json"))
    with forma_server(info["server"], assets.forma_checkpoint(), folder) as base:
        yield lambda job, dest, cfg: forma_one(job, dest, cfg, base, tokenizer)


def gpt_runner(paths):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
    from brickgpt.models import BrickGPT, BrickGPTConfig
    from brickgpt.models.llm import LLM

    class TracedBrickGPT(BrickGPT):
        def _generate_structure(self, *args, **kwargs):
            self.eos = False
            return super()._generate_structure(*args, **kwargs)

        def generate_brick_with_rejection_sampling(self, *args, **kwargs):
            brick, reasons = super().generate_brick_with_rejection_sampling(*args, **kwargs)
            self.eos = not bool(brick)
            if time.monotonic() - self.last_tick >= 30:
                self.last_tick = time.monotonic()
                print(f"RUNNING BrickGPT {self.job_id} | elapsed {self.last_tick-self.started:.0f}s", flush=True)
            return brick, reasons

    base, adapter = paths["brickgpt-base"], paths["brickgpt-adapter"]
    tokenizer = AutoTokenizer.from_pretrained(adapter, local_files_only=True, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(base, local_files_only=True,
                                               trust_remote_code=False, dtype=torch.bfloat16)
    model = PeftModel.from_pretrained(model, adapter, local_files_only=True).merge_and_unload().to("cuda").eval()
    llm = LLM(base, "cuda", tokenizer=tokenizer, model=model)
    generate_bricks = TracedBrickGPT(BrickGPTConfig(base, device="cuda", **GPT_OPTIONS), llm=llm)

    def one(job, folder, config_hash):
        jid = job["job_id"]
        started = time.monotonic()
        generate_bricks.started = generate_bricks.last_tick = started
        generate_bricks.job_id = jid
        set_seed(job["seed"])
        print(f"START BrickGPT {jid}", flush=True)
        files = {}
        fields = {}
        try:
            with torch.inference_mode():
                result = generate_bricks(job["caption"])
            bricks = result["bricks"]
            files["raw.txt"] = bricks.to_txt()
            if len(bricks):
                files["raw_model.ldr"] = bricks.to_ldr()
            status = "empty" if not len(bricks) else ("complete" if generate_bricks.eos else "truncated")
            fields.update(brick_count=len(bricks), n_regenerations=result["n_regenerations"],
                          rejection_reasons=dict(result["rejection_reasons"]), ended_eos=generate_bricks.eos,
                          stop_type="eos" if generate_bricks.eos else "brick_limit")
        except (ValueError, IndexError) as exc:
            status = "generation_failed"
            fields.update(error=str(exc), stop_type="error")
        return save(folder, files, cleaned_result(job, "BrickGPT", started, status, **fields), config_hash)
    return one


def net_decode_output(raw, ended_eos):
    """Use BrickNet's own collision checker before accepting any LDR."""
    import bricknet
    from bricknet.score import check_tree

    if not ended_eos:
        return "truncated", None, {}
    try:
        parsed = bricknet.parse_sample(raw if raw.endswith("\n") else raw + "\n")
        if parsed.error is not None or not parsed.tree.parts:
            raise ValueError(str(parsed.error) or "empty layout")
    except (ValueError, TypeError, IndexError, KeyError, AttributeError) as exc:
        return "unparseable", None, {"parse_export_error": str(exc)}
    try:
        collisions = check_tree(parsed.tree)
    except FileNotFoundError as exc:
        return "collision_uncheckable", None, {"missing_collider": str(exc)}
    except (ValueError, TypeError, IndexError, KeyError) as exc:
        return "unparseable", None, {"parse_export_error": str(exc)}
    details = {"collision_indices": collisions}
    if collisions:
        return "collision_rejected", None, details
    try:
        ldr = bricknet.graph_to_ldr(bricknet.tree_to_graph(parsed.tree))
        if not any(line.startswith("1 ") for line in ldr.splitlines()):
            raise ValueError("LDR export contains no parts")
    except (ValueError, TypeError, IndexError, KeyError, AttributeError, RuntimeError) as exc:
        return "unparseable", None, dict(details, parse_export_error=str(exc))
    return "complete", ldr, details


def net_runner(paths):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
    from peft import PeftModel
    base = paths["bricknet-base"]
    model = AutoModelForCausalLM.from_pretrained(base, local_files_only=True, trust_remote_code=False,
                                                dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa")
    for key in ("bricknet-pt", "bricknet-sft"):
        model = PeftModel.from_pretrained(model, paths[key], local_files_only=True).merge_and_unload()
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=False)
    newline = tokenizer.encode("\n", add_special_tokens=False)
    if len(newline) != 1:
        raise ValueError("BrickNet newline token differs")
    eos = model.generation_config.eos_token_id
    eos_ids = {eos} if isinstance(eos, int) else set(eos or [tokenizer.eos_token_id])

    def one(job, folder, config_hash):
        started = time.monotonic()
        print(f"START BrickNet {job['job_id']}", flush=True)
        ids = tokenizer.encode(job["caption"], add_special_tokens=False) + newline
        encoded = torch.tensor([ids], device="cuda:0")
        set_seed(job["seed"])
        with torch.inference_mode():
            output = model.generate(encoded, attention_mask=torch.ones_like(encoded),
                                    pad_token_id=tokenizer.eos_token_id, **NET_OPTIONS)
        tokens = output[0, len(ids):].tolist()
        ended = bool(tokens and tokens[-1] in eos_ids)
        raw = tokenizer.decode(tokens, skip_special_tokens=True)
        files = {"raw.txt": raw}
        status, ldr, checks = net_decode_output(raw, ended)
        attempt = dict(attempt=0, actual_seed=job["seed"], generated_tokens=len(tokens), ended_eos=ended,
                       status=status, collision_filter=True, **checks)
        if ldr is not None:
            files["raw_model.ldr"] = ldr
        else:
            stale = folder / "raw_model.ldr"
            if stale.is_file():
                stale.rename(folder / f"raw_model.uncommitted-{time.time_ns()}.ldr")
        files["attempt_00.json"] = json.dumps(attempt, ensure_ascii=False, indent=2) + "\n"
        return save(folder, files, cleaned_result(
            job, "BrickNet", started, status, attempts=1, attempt=attempt, collision_filter=True,
            collision_filter_mode=NET_COLLISION_MODE, stop_type="eos" if ended else "token_limit", **checks,
        ), config_hash)
    return one


def process_jobs(system, todo, folder, config_hash, info, progress, processed):
    if system == "BrickForma":
        with forma_runner(info["info"], folder) as one, ThreadPoolExecutor(max_workers=2) as pool:
            futures = {pool.submit(one, job, folder/job["job_id"], config_hash): job for job in todo}
            try:
                for index, future in enumerate(as_completed(futures), processed+1):
                    state = future.result()
                    progress.update(index, f"{futures[future]['job_id']} {state}", force=True)
            except BaseException:
                for future in futures:
                    future.cancel()
                raise
    else:
        one = (gpt_runner if system == "BrickGPT" else net_runner)(info["paths"])
        for index, job in enumerate(todo, processed+1):
            state = one(job, folder/job["job_id"], config_hash)
            progress.update(index, f"{job['job_id']} {state}", force=True)


def run_one(a, system, jobs, reuse):
    scope = a.scope
    folder = work_dir(scope) / "generation" / system
    with lease(folder / ".generation.lock"):
        todo = [job for job in jobs if result(scope, system, job, reuse) is None]
        if not todo:
            print(f"{system} all {len(jobs)} jobs already accounted for", flush=True)
            return
        checks = assets.preflight([system], output=False)
        if not checks["ok"]:
            raise RuntimeError(f"Fix {system} preflight before generating")
        check = checks["systems"][system]
        specs = assets.pins()
        # File hashes and revisions bind resume to the exact checkpoints, not just path names.
        models = {key: dict(specs[key], sha256={name: sha(Path(path)/name) for name in specs[key]["files"]})
                  for key, path in check["paths"].items()}
        config = dict(system=system, scope=scope, manifest_sha256=MANIFEST,
                      settings=protocol_settings(system), runtime=check["info"], models=models, max_attempts=1)
        if system == "BrickForma":
            config.update(backend=FORMA_BACKEND, weights_sha256=GGUF_HASH,
                          tokenizer_sha256=sha(ROOT / "Vendor/BrickForma/tokenizer.json"),
                          model_revision="92d1c595f5fe076971cc2633d6844f097a84eef3")
        if system == "BrickGPT":
            config["vendor_sha256"] = sha(ROOT / "Vendor/PROVENANCE.json")
        path = folder / "run_config.json"
        unchanged(path, config)
        file_hash = sha(path)
        processed = len(jobs) - len(todo)
        progress = Progress(system, len(jobs), processed)
        progress.update(processed, f"resuming {len(todo)} jobs", force=True)
        process_jobs(system, todo, folder, file_hash, check, progress, processed)


def replay():
    jobs, reuse = catalog()
    samples = [job for job in jobs if job["job_id"] in reuse][:2]
    folder = ROOT / "Results/replay"
    with lease(folder / ".replay.lock"):
        check = assets.preflight(["BrickForma"], output=False)
        if not check["ok"]:
            raise RuntimeError("BrickForma preflight failed")
        config = folder / "run_config.json"
        dump(config, dict(system="BrickForma", settings=protocol_settings("BrickForma"),
                          runtime=check["systems"]["BrickForma"]["info"]))
        process_jobs("BrickForma", samples, folder, sha(config), check["systems"]["BrickForma"],
                     Progress("BrickForma replay", 2), 0)
        comparisons = []
        for job in samples:
            jid = job["job_id"]
            candidate = folder / jid
            original = ROOT / "Reuse/BrickForma" / jid
            row = json.loads((candidate/"generation.json").read_text(encoding="utf-8"))
            def same_text(name):
                current = candidate / name
                return current.is_file() and current.read_text(encoding="utf-8") == (original/name).read_text(encoding="utf-8")
            comparison = dict(job_id=jid, status=row["status"], ended_eos=row["ended_eos"],
                              raw_sha256_match=row["file_sha256"]["raw.txt"] == reuse[jid]["raw.txt"],
                              ldr_sha256_match=row["file_sha256"].get("raw_model.ldr") == reuse[jid]["raw_model.ldr"],
                              raw_normalized_text_match=same_text("raw.txt"),
                              ldr_normalized_text_match=same_text("raw_model.ldr"))
            comparisons.append(comparison)
        checked = all(item["status"] == "complete" for item in comparisons)
        dump(folder / "comparison.json", dict(protocol_replay_ok=checked, jobs=comparisons))
        print(json.dumps(comparisons, indent=2), flush=True)
        return int(not checked)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scope", choices=["strict", "fresh", "smoke"], default="strict")
    parser.add_argument("--system", choices=["all", *SYSTEMS], default="all")
    parser.add_argument("--smoke-count", type=int, default=1)
    parser.add_argument("--replay", action="store_true")
    a = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)
    if a.replay:
        return replay()
    jobs, reuse = catalog()
    systems = SYSTEMS if a.system == "all" else [a.system]
    for system in systems:
        run_one(a, system, selected(a.scope, jobs, a.smoke_count), reuse)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
