import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).parent.parent
CACHE_DIR = BASE_DIR / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

EMB_NPY_PATH = CACHE_DIR / "embeddings.npy"

def _load_cached_matrix() -> np.ndarray | None:
    if EMB_NPY_PATH.exists():
        print("cache exists!")
        return np.load(EMB_NPY_PATH)  # shape (N, D)
    print("NO CACHE DETECTED!")
    return None

def _save_matrix(mat: np.ndarray) -> None:
    np.save(EMB_NPY_PATH, mat.astype(np.float32, copy=False))

def _append_matrix(old: np.ndarray | None, new: np.ndarray) -> np.ndarray:
    if old is None:
        return new
    return np.vstack([old, new])
