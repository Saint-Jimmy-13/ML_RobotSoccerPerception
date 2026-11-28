"""Configuration and reproducibility utilities."""

import os
import random
from pathlib import Path
import numpy as np

SEED = 42
PROJECT_ROOT = Path(__file__).resolve().parent.parent


def resolve_data_dir(data_dir=None):
    """Resolve the dataset directory from an explicit argument, env var, or defaults."""
    if data_dir is not None:
        return Path(data_dir)
    env_dir = os.environ.get("SPQR_DATA_DIR")
    if env_dir:
        return Path(env_dir)
    for candidate in (PROJECT_ROOT / "spqr_dataset", Path("/workspace/spqr_dataset")):
        if candidate.exists():
            return candidate
    return PROJECT_ROOT / "spqr_dataset"


def resolve_models_dir(models_dir=None):
    """Resolve the trained models directory."""
    if models_dir is not None:
        return Path(models_dir)
    env_dir = os.environ.get("SPQR_MODELS_DIR")
    if env_dir:
        return Path(env_dir)
    return PROJECT_ROOT / "models"


def set_seed(seed=SEED):
    """Fix random seeds across Python, NumPy, and TensorFlow."""
    import tensorflow as tf

    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
