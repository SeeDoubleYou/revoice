"""`revoice setup ENGINE`: install engines that need their own Python environment."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import venv
from pathlib import Path

# Chatterbox pins torch 2.6 / transformers 5.2; it gets its own venv so it can't break the rest.
CHATTERBOX = ["chatterbox-tts==0.1.7"]
TORCH = ["torch==2.6.0", "torchaudio==2.6.0"]
CUDA_INDEX = "https://download.pytorch.org/whl/cu124"

VOXCPM = ["voxcpm==2.0.3"]
VOXCPM_TORCH = ["torch==2.14.1", "torchaudio==2.11.0"]
VOXCPM_CUDA = "https://download.pytorch.org/whl/cu126"
VOXCPM_MODEL = ("openbmb/VoxCPM2", "7936080b41163874f38610f46f438e2c0757f9fd")
VOXCPM_MEMORY = 5_900       # MB of graphics memory


def envs_root() -> Path:
    return Path(os.environ.get("REVOICE_HOME", Path.home() / ".revoice")) / "envs"


def env_python(name: str) -> Path:
    d = envs_root() / name
    return d / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def has_nvidia_gpu() -> bool:
    return shutil.which("nvidia-smi") is not None and \
        subprocess.run(["nvidia-smi", "-L"], capture_output=True).returncode == 0


def setup_chatterbox(*, cpu: bool = False) -> Path:
    if sys.version_info >= (3, 14):
        raise SystemExit("Chatterbox needs Python 3.10 to 3.13 for its environment.")
    target = envs_root() / "chatterbox"
    print(f"Creating {target} ...")
    venv.EnvBuilder(with_pip=True, clear=True).create(target)
    py = str(env_python("chatterbox"))
    pip = [py, "-m", "pip", "install", "--upgrade"]
    subprocess.run(pip + ["pip"], check=True)
    torch_args = TORCH if cpu or not has_nvidia_gpu() else TORCH + ["--index-url", CUDA_INDEX]
    print("Installing PyTorch" + ("" if "--index-url" not in torch_args else " with CUDA") + " ...")
    subprocess.run(pip + torch_args, check=True)
    print("Installing Chatterbox ...")
    subprocess.run(pip + CHATTERBOX, check=True)
    print(f"Chatterbox is ready ({py}). The model (~3 GB) downloads on the first dub.")
    return Path(py)


def _voxcpm_model() -> Path:
    """Says where the model is, once everything is installed."""
    return envs_root() / "voxcpm" / "model.txt"


def voxcpm_ready() -> bool:
    try:
        return env_python("voxcpm").exists() and \
            Path(_voxcpm_model().read_text(encoding="utf-8")).is_dir()
    except OSError:
        return False


def voxcpm_command(device: str) -> tuple[list[str], dict[str, str]]:
    from .workers import voxcpm_worker
    model = _voxcpm_model().read_text(encoding="utf-8")
    return [str(env_python("voxcpm")), voxcpm_worker.__file__, device, model], \
        {"HF_HUB_OFFLINE": "1"}


def best_local_voice() -> str:
    """The voice engine to install here: VoxCPM2 where the graphics card can hold it."""
    if not has_nvidia_gpu():
        return "chatterbox"
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout
    sizes = [int(x) for x in out.split() if x.isdigit()]
    return "voxcpm" if sizes and max(sizes) >= VOXCPM_MEMORY else "chatterbox"


def setup_voxcpm(*, cpu: bool = False) -> Path:
    target = envs_root() / "voxcpm"
    print(f"Creating {target} ...", flush=True)
    venv.EnvBuilder(with_pip=True).create(target)       # not cleared: the model is in there too
    py = str(env_python("voxcpm"))
    pip = [py, "-m", "pip", "install"]
    cuda = not cpu and has_nvidia_gpu()
    print("Installing PyTorch" + (" with CUDA" if cuda else "") + " ...", flush=True)
    subprocess.run(pip + VOXCPM_TORCH + (["--index-url", VOXCPM_CUDA] if cuda else []), check=True)
    print("Installing VoxCPM2 ...", flush=True)
    subprocess.run(pip + VOXCPM, check=True)
    print("Downloading the model (5 GB) ...", flush=True)
    env = {**os.environ, "HF_HOME": str(target / "hf"), "PYTHONIOENCODING": "utf-8"}
    code = "import sys; from huggingface_hub import snapshot_download; " \
           "print(snapshot_download(sys.argv[1], revision=sys.argv[2]))"
    model = subprocess.run([py, "-c", code, *VOXCPM_MODEL], check=True, env=env, encoding="utf-8",
                           stdout=subprocess.PIPE).stdout.strip().splitlines()[-1]
    _voxcpm_model().write_text(model, encoding="utf-8")
    print(f"VoxCPM2 is ready ({py}).")
    return Path(py)


def main(argv: list[str]) -> int:
    import argparse
    p = argparse.ArgumentParser(prog="revoice setup",
                                description="Install an engine that needs its own environment.")
    p.add_argument("engine", choices=["voxcpm", "chatterbox"])
    p.add_argument("--cpu", action="store_true", help="install the CPU build of PyTorch")
    args = p.parse_args(argv)
    if args.engine == "chatterbox":
        setup_chatterbox(cpu=args.cpu)
    else:
        setup_voxcpm(cpu=args.cpu)
    return 0
