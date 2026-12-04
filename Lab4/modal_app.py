"""Run a Lab4 training job on a Modal A100 GPU.

The PhoMT dataset and checkpoints live in a persistent Modal Volume named
``lab4-phomt``. Upload the dataset under ``/phomt`` before running this app.
"""
from __future__ import annotations

import subprocess
import sys

import modal

APP_NAME = "lab4-phomt-a100"
VOLUME_NAME = "lab4-phomt"
VOLUME_MOUNT = "/mnt/lab4"
REMOTE_CODE = "/root/lab4"

app = modal.App(APP_NAME)
volume = modal.Volume.from_name(VOLUME_NAME, version=2, create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch==2.15.0",
        index_url="https://download.pytorch.org/whl/cu132",
        extra_index_url="https://pypi.org/simple",
    )
    .pip_install("rouge-score>=0.1.2")
    .add_local_dir(
        ".",
        remote_path=REMOTE_CODE,
        ignore=lambda path: any(
            part in {".venv", "checkpoints", "results", "__pycache__"}
            or part == "data"
            for part in path.parts
        ),
    )
)


@app.function(
    image=image,
    gpu="A100",
    cpu=8,
    memory=32768,
    timeout=6 * 60 * 60,
    volumes={VOLUME_MOUNT: volume},
)
def train_on_a100(
    model: str,
    epochs: int,
    patience: int,
    batch_size: int,
    eval_batch_size: int,
    learning_rate: float,
    resume: bool,
) -> None:
    command = [
        sys.executable,
        "-u",
        "main.py",
        "--model", model,
        "--data-dir", f"{VOLUME_MOUNT}/phomt",
        "--output-dir", f"{VOLUME_MOUNT}/checkpoints",
        "--epochs", str(epochs),
        "--patience", str(patience),
        "--batch-size", str(batch_size),
        "--eval-batch-size", str(eval_batch_size),
        "--learning-rate", str(learning_rate),
    ]
    if resume:
        command.append("--resume")
    try:
        subprocess.run(command, cwd=REMOTE_CODE, check=True)
    finally:
        # Ensure the best checkpoint and metrics survive container shutdown.
        volume.commit()


@app.local_entrypoint()
def run(
    model: str = "baseline",
    epochs: int = 20,
    patience: int = 5,
    batch_size: int = 64,
    eval_batch_size: int = 64,
    learning_rate: float = 0.001,
    resume: bool = False,
):
    if model not in {"baseline", "bahdanau", "luong"}:
        raise ValueError("model must be baseline, bahdanau, or luong")
    train_on_a100.remote(model, epochs, patience, batch_size, eval_batch_size, learning_rate, resume)
