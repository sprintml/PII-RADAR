"""Environment and device helpers shared by training and evaluation."""

from __future__ import annotations

import os
import random

import numpy as np
import torch


def in_slurm_job() -> bool:
    return bool(os.environ.get("SLURM_JOB_ID"))


def model_device() -> torch.device:
    """Choose CUDA only inside a Slurm allocation."""
    if in_slurm_job() and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def set_seed(seed: int = 2137) -> None:
    """Seed CPU state everywhere and CUDA state only under Slurm."""
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.random.default_generator.manual_seed(seed)
    if in_slurm_job():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
