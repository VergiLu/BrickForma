"""Pinned generation models and offline environment preflight."""

import argparse
import importlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import time
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import urlopen

from bundle import DATA, GGUF_HASH, SYSTEMS, lease, read
from common import ROOT, dump, sha
from checkpoints import authorization, download_file, file_hash, linked_sha256, request, safetensors_header
from download import api
from fetch import linux312_rank

DOWNLOADS = ROOT / "Downloads"
OLD_RUNTIME = Path("/mnt/brickmore-data/brickmore-jrd-20261025/runtime")
LLAMA_TAG = "b12359"
LLAMA_ASSETS = (
    ("llama-b12359-bin-ubuntu-cuda-12.8-x64.tar.gz", 199223370, "50c937bec5bbd9f74c99138034f7403283ee21f1943f2429d7b1e4c079eafc11"),
    ("cudart-llama-b12359-bin-ubuntu-cuda-12.8-x64.tar.gz", 594371571, "75a12d227f44a391608992329241765343bd143ee9445b90dc62e154ee726e5d"),
)
PATCH_WHEELS = dict(peft="0.18.0", accelerate="1.10.1", networkx="3.4.2", gurobipy="14.0.0")
COLLIDER_ARCHIVE = DOWNLOADS / "bricknet/original-inset.tar.xz"
COLLIDER_SIZE = 368855964
COLLIDER_SHA = "7c859381d585a7ca0f197c33cac6455fb25586e1a31e0789029cd2863a011c10"
COLLIDER_URL = "https://keeper.mpdl.mpg.de/seafhttp/f/77b868746e6d41baa791/?op=view"
SYSTEM_MODELS = {"BrickForma": (), "BrickGPT": ("brickgpt-base", "brickgpt-adapter"),
                 "BrickNet": ("bricknet-base", "bricknet-pt", "bricknet-sft")}


def pins():
    return read(DATA / "generation_models.json")


def verify_model(path, spec, exact_snapshot=False):
    if not path.is_dir():
        return None
    required = [name for name in spec["files"] if name not in ("LICENSE.txt", "USE_POLICY.md")]
    for name in required:
        p = path / name
        if not p.is_file() or not p.stat().st_size:
            return None
    if not exact_snapshot:
        marker = path / "download_provenance.json"
        if not marker.is_file():
            return None
        value = read(marker)
        if value.get("repo") != spec["repo"] or value.get("revision") != spec["revision"]:
            return None
        if not set(required) <= set(value.get("files", {})):
            return None
        for name in required:
            evidence = value["files"][name]
            size = evidence["size"]
            prefix = f"blob {size}\0".encode() if evidence["algorithm"] == "sha1" else None
            if (path / name).stat().st_size != size or file_hash(path/name, evidence["algorithm"], prefix) != evidence["hash"]:
                raise ValueError(f"Checkpoint checksum mismatch: {path/name}")
    for name in required:
        if name.endswith(".safetensors"):
            safetensors_header(path / name)
    return path


def locate_model(key, spec):
    hub_name = "models--" + spec["repo"].replace("/", "--")
    explicit = os.environ.get(key.upper().replace("-", "_"))
    if explicit:
        candidate = Path(explicit)
        return verify_model(candidate, spec, candidate.resolve().name == spec["revision"]
                            and candidate.resolve().parent.name == "snapshots"
                            and candidate.resolve().parent.parent.name == hub_name)
    if key == "brickgpt-adapter":
        path = verify_model(ROOT / "Vendor/brickgpt-adapter", spec)
        if path:
            return path
    path = verify_model(DOWNLOADS / "models" / key, spec)
    if path:
        return path
    hf_home = Path(os.environ.get("HF_HOME", str(Path.home() / ".cache/huggingface")))
    hub_dirs = [hf_home / "hub", OLD_RUNTIME / "cache/huggingface/hub"]
    for env_key in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"):
        if os.environ.get(env_key):
            hub_dirs.insert(0, Path(os.environ[env_key]))
    for base in dict.fromkeys(hub_dirs):
        candidate = base / hub_name / "snapshots" / spec["revision"]
        path = verify_model(candidate, spec, True)
        if path:
            return path
    return None


def fetch_models(keys):
    specs = pins()
    for key in keys:
        spec = specs[key]
        local = locate_model(key, spec)
        if local:
            print(f"CACHED {key} {local}", flush=True)
            continue
        repo, revision = spec["repo"], spec["revision"]
        secret = authorization() if key == "brickgpt-base" else None
        if key == "brickgpt-base" and not secret:
            raise RuntimeError(f"Access to {repo} is required. Set HF_TOKEN on the connected host.")
        url = f"https://huggingface.co/api/models/{repo}/tree/{revision}"
        for attempt in range(6):
            try:
                with urlopen(request(url, secret), timeout=35) as response:
                    tree = json.load(response)
                break
            except OSError as exc:
                if isinstance(exc, HTTPError) and exc.code in (401, 403, 404):
                    raise RuntimeError(f"Cannot access pinned checkpoint {repo}@{revision}: HTTP {exc.code}") from None
                if attempt == 5:
                    raise
                time.sleep(min(2**attempt, 15))
        entries = {item["path"]: item for item in tree if item["type"] == "file"}
        dest = DOWNLOADS / "models" / key
        provenance = {}
        for i, name in enumerate(spec["files"], 1):
            print(f"MODEL {key} {i}/{len(spec['files'])}: {name}", flush=True)
            item = entries[name]
            url = f"https://huggingface.co/{repo}/resolve/{revision}/{quote(name)}?download=true"
            lfs = item.get("lfs")
            if lfs:
                digest = lfs["oid"]
                if not re.fullmatch(r"[a-f0-9]{64}", digest):
                    digest = linked_sha256(url, secret)
                algorithm = "sha256"
            else:
                digest, algorithm = item["oid"], "sha1"
            download_file(url, dest/name, item["size"], (algorithm, digest), secret=secret)
            provenance[name] = dict(size=item["size"], algorithm=algorithm, hash=digest)
        dump(dest / "download_provenance.json", dict(repo=repo, revision=revision, files=provenance))
        verify_model(dest, spec)


def fetch_llama():
    for name, size, checksum in LLAMA_ASSETS:
        uri = f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_TAG}/{name}"
        download_file(uri, DOWNLOADS / "llama" / name, size, ("sha256", checksum))


def fetch_colliders():
    download_file(COLLIDER_URL, COLLIDER_ARCHIVE, COLLIDER_SIZE, ("sha256", COLLIDER_SHA))


def install_colliders():
    target = ROOT / "Assets/inset"
    marker = ROOT / ".runtime/bricknet_colliders.json"
    with lease(ROOT / ".runtime/bricknet_colliders.lock"):
        if marker.is_file() and read(marker).get("sha256") == COLLIDER_SHA:
            print("BrickNet collider supplement already installed.", flush=True)
            return
        stock = read(ROOT/"Assets/catalog.json")
        if stock.get("source_archive_sha256") != COLLIDER_SHA:
            raise ValueError("Collider supplement does not match the bundled scoring assets")
        if (not COLLIDER_ARCHIVE.is_file() or COLLIDER_ARCHIVE.stat().st_size != COLLIDER_SIZE
                or sha(COLLIDER_ARCHIVE) != COLLIDER_SHA):
            raise ValueError(f"Missing or mismatched collider archive: {COLLIDER_ARCHIVE}")
        count = 0
        with tarfile.open(COLLIDER_ARCHIVE, "r|xz") as archive:
            for item in archive:
                name = item.name.removeprefix("./")
                if not item.isfile() or not re.fullmatch(r"[A-Za-z0-9._+-]+\.ply", name):
                    continue
                target_file = target / name
                if not target_file.exists():
                    temp = target_file.with_suffix(".ply.tmp")
                    with archive.extractfile(item) as source, temp.open("wb") as output:
                        shutil.copyfileobj(source, output)
                    if temp.stat().st_size != item.size:
                        raise IOError(f"Incomplete collider: {target_file}")
                    temp.replace(target_file)
                count += 1
                if count % 2000 == 0:
                    print(f"BrickNet collider archive: {count} files processed", flush=True)
        dump(marker, dict(sha256=COLLIDER_SHA, files=count))
        print(f"BrickNet collider archive installed: {count} files", flush=True)


def fetch_gen_wheels():
    for name, version in PATCH_WHEELS.items():
        metadata = api(f"https://pypi.org/pypi/{name}/{version}/json")
        candidates = [f for f in metadata["urls"] if linux312_rank(f["filename"]) >= 0]
        if not candidates:
            raise RuntimeError(f"No supported Linux CPython 3.12 wheel for {name} {version}")
        file = max(candidates, key=lambda f: linux312_rank(f["filename"]))
        download_file(file["url"], DOWNLOADS / "generation_wheels" / file["filename"], file["size"],
                      ("sha256", file["digests"]["sha256"]))
        dump(DOWNLOADS / "generation_wheels" / (file["filename"] + ".json"),
             dict(file=file["filename"], sha256=file["digests"]["sha256"]))


def install_llama():
    target = ROOT / ".runtime/llama"
    if (target / "installed.json").is_file():
        return
    for name, size, checksum in LLAMA_ASSETS:
        p = DOWNLOADS / "llama" / name
        if not p.is_file() or p.stat().st_size != size or sha(p) != checksum:
            raise RuntimeError(f"Missing/corrupt runtime archive: {p}. Run fetch llama on the connected host.")
        folder = target / name.removesuffix(".tar.gz")
        folder.mkdir(parents=True, exist_ok=True)
        with tarfile.open(p, "r:gz") as archive:
            archive.extractall(folder, filter="data")
    dump(target / "installed.json", {name: checksum for name, _, checksum in LLAMA_ASSETS})


def enable_patch_wheels():
    target = ROOT / ".runtime/generation-deps"
    if target.is_dir():
        sys.path.insert(0, str(target))


def install_gen_wheels():
    folder = DOWNLOADS / "generation_wheels"
    wheels = []
    for sidecar in sorted(folder.glob("*.whl.json")):
        value = read(sidecar)
        if Path(value["file"]).name != value["file"]:
            raise ValueError(f"Bad wheel metadata: {sidecar}")
        file = sidecar.with_name(value["file"])
        if sha(file) != value["sha256"]:
            raise ValueError(f"Changed wheel: {file}")
        wheels.append(str(file))
    if not wheels:
        print("No generation patch wheels staged; using server Python packages.")
        return
    subprocess.run([sys.executable, "-m", "pip", "install", "--no-index", "--no-deps", "--upgrade",
                    "--target", str(ROOT / ".runtime/generation-deps"), *wheels], check=True)


def llama_env():
    env = os.environ.copy()
    installed = ROOT / ".runtime/llama"
    if installed.exists():
        libs = sorted({p.parent for p in installed.rglob("*.so*") if p.is_file()})
        env["LD_LIBRARY_PATH"] = os.pathsep.join([*(str(p) for p in libs), env.get("LD_LIBRARY_PATH", "")]).rstrip(os.pathsep)
    return env


def llama_path():
    explicit = os.environ.get("LLAMA_SERVER")
    candidates = list((ROOT / ".runtime/llama").rglob("llama-server"))
    fallback = shutil.which("llama-server")
    if explicit:
        return Path(explicit)
    return next(iter(candidates), Path(fallback) if fallback else None)


def forma_checkpoint():
    return Path(os.environ.get("FORMA_GGUF", str(DOWNLOADS / "models/BrickForma/brickmore-bf16.gguf")))


def forma_preflight():
    server = llama_path()
    if server is None or not server.is_file():
        raise RuntimeError("llama-server missing. Stage the b12359 CUDA runtime or set LLAMA_SERVER.")
    env = llama_env()
    def inspect(flag):
        final = subprocess.run([str(server), flag], env=env, capture_output=True, text=True, timeout=25)
        if final.returncode or "error while loading shared libraries" in final.stderr:
            raise RuntimeError((final.stderr + final.stdout)[-700:])
        return final.stdout + final.stderr
    version = inspect("--version")
    if not re.search(r"\b12359\b", version):
        raise RuntimeError(f"Expected {LLAMA_TAG}, got {version.strip()}")
    devices = inspect("--list-devices")
    if not re.search(r"\bCUDA0:", devices):
        raise RuntimeError("llama.cpp CUDA0 missing; verify runtime libraries and NVIDIA driver.")
    path = forma_checkpoint()
    if not path.is_file() or sha(path) != GGUF_HASH:
        raise RuntimeError(f"Missing or mismatched BrickForma BF16 GGUF: {path}")
    return dict(server=str(server), version=version.strip(), cuda_device=next(
        (line.strip().split(" (")[0] for line in devices.splitlines() if "CUDA0:" in line), "CUDA0"))


def preflight(systems, *, output=True, validate_gurobi=True):
    enable_patch_wheels()
    details, errors = {}, []
    specs = pins()
    for name in systems:
        try:
            if name == "BrickForma":
                import tokenizers
                info = forma_preflight()
                paths = {}
                info["tokenizers"] = tokenizers.__version__
            else:
                import torch
                import transformers
                import peft
                if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
                    raise RuntimeError("CUDA BF16 GPU required")
                if transformers.__version__ != "4.57.1" or peft.__version__ != "0.18.0":
                    raise RuntimeError(f"Expected transformers 4.57.1 + peft 0.18.0, "
                                       f"got {transformers.__version__} + {peft.__version__}")
                paths = {key: locate_model(key, specs[key]) for key in SYSTEM_MODELS[name]}
                missing = [key for key, path in paths.items() if path is None]
                if missing:
                    raise RuntimeError("Missing pinned checkpoints: " + ", ".join(missing))
                info = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                            transformers=transformers.__version__, peft=peft.__version__)
                if name == "BrickNet":
                    os.environ["BRICKNET_DATA"] = str(ROOT / "Assets")
                    bricknet = importlib.import_module("bricknet")
                    if bricknet.__version__ != "0.1.0":
                        raise RuntimeError("BrickNet 0.1.0 is required")
                    from bricknet.collision import _mesh
                    catalog = bricknet.load_catalog()
                    bundled = read(ROOT/"Assets/catalog.json")["parts"]
                    missing_meshes = [stem for stem in bundled
                                      if not (ROOT / "Assets/inset" / (stem + ".ply")).is_file()]
                    if missing_meshes:
                        raise RuntimeError(f"Missing BrickNet collision meshes: {missing_meshes[:6]}")
                    _mesh(catalog.stem_to_id["3001"])
                    info["bricknet"] = bricknet.__version__
                    verified = ROOT / ".runtime/bricknet_colliders.json"
                    info["collision_assets_sha256"] = (
                        COLLIDER_SHA if verified.is_file() and read(verified).get("sha256") == COLLIDER_SHA
                        else sha(ROOT / "Assets/catalog.json")
                    )
                if name == "BrickGPT":
                    import networkx
                    import gurobipy as gp
                    if validate_gurobi:
                        with gp.Env(empty=True) as env:
                            env.setParam("OutputFlag", 0)
                            env.start()
                            with gp.Model(env=env) as solver:
                                solver.addVars(2001, lb=0)
                                solver.optimize()
                                if solver.Status != gp.GRB.OPTIMAL:
                                    raise RuntimeError(f"Gurobi license test failed, status={solver.Status}")
                    info["gurobi"] = ".".join(map(str, gp.gurobi.version()))
                    info["networkx"] = networkx.__version__
            details[name] = dict(ok=True, info=info, paths={key: str(path) for key, path in paths.items()})
        except Exception as exc:
            details[name] = dict(ok=False, error=f"{type(exc).__name__}: {exc}")
            errors.append(name)
        print(f"{name} {'READY' if details[name]['ok'] else 'MISSING'} "
              f"{details[name]['paths'] if details[name]['ok'] else details[name]['error']}", flush=True)
    disk = shutil.disk_usage(ROOT).free
    print(f"DISK {disk / 2**30:.2f} GiB free on bundle filesystem", flush=True)
    report = dict(ok=not errors, systems=details, free_gib=disk / 2**30)
    if output:
        dump(ROOT / ".runtime/generation_environment.json", report)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("check", "fetch-models", "fetch-llama", "fetch-wheels",
                                           "install-llama", "install-wheels", "fetch-colliders", "install-colliders"))
    parser.add_argument("items", nargs="*")
    a = parser.parse_args()
    if a.action == "check":
        return int(not preflight(a.items or SYSTEMS)["ok"])
    if a.action == "fetch-models":
        fetch_models(a.items or list(pins()))
    elif a.action == "fetch-llama":
        fetch_llama()
    elif a.action == "fetch-wheels":
        fetch_gen_wheels()
    elif a.action == "install-llama":
        install_llama()
    elif a.action == "install-wheels":
        install_gen_wheels()
    elif a.action == "fetch-colliders":
        fetch_colliders()
    elif a.action == "install-colliders":
        install_colliders()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
