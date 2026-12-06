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


def main(argv: list[str]) -> int:
    import argparse
    p = argparse.ArgumentParser(prog="revoice setup",
                                description="Install an engine that needs its own environment.")
    p.add_argument("engine", choices=["chatterbox"])
    p.add_argument("--cpu", action="store_true", help="install the CPU build of PyTorch")
    args = p.parse_args(argv)
    if args.engine == "chatterbox":
        setup_chatterbox(cpu=args.cpu)
    return 0
