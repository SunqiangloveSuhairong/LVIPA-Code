# utils.py
import random
from dataclasses import dataclass
from typing import Dict, List, Tuple, Any

import numpy as np
import torch
from torch.utils.data import Dataset
import scipy.io as sio


# -------------------------
# Reproducibility
# -------------------------
def set_seed(seed: int, deterministic: bool = True):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


# -------------------------
# MAT loader
# -------------------------
def load_mat_X_gnd(mat_path: str) -> Tuple[List[np.ndarray], np.ndarray]:
    mat = sio.loadmat(mat_path)
    if "X" not in mat or "gnd" not in mat:
        raise KeyError("MAT must contain keys: X (cell array) and gnd (label vector).")

    X = mat["X"]
    gnd = mat["gnd"].reshape(-1)

    views = []
    if X.shape[0] == 1:
        V = X.shape[1]
        for i in range(V):
            views.append(np.array(X[0, i], dtype=np.float32))
    elif X.shape[1] == 1:
        V = X.shape[0]
        for i in range(V):
            views.append(np.array(X[i, 0], dtype=np.float32))
    else:
        V = X.shape[0]
        for i in range(V):
            views.append(np.array(X[i], dtype=np.float32))

    labels = np.array(gnd, dtype=np.int64)
    if labels.min() == 1:
        labels = labels - 1

    return views, labels


# -------------------------
# Standardization fitted on an index set (source)
# -------------------------
@dataclass
class Normalizer:
    mean: np.ndarray
    std: np.ndarray

    def transform(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean) / self.std


def fit_normalizers(
    views_all: List[np.ndarray],
    selected_views: List[int],
    fit_idx: np.ndarray,
    eps: float = 1e-8
) -> Dict[int, Normalizer]:
    norms: Dict[int, Normalizer] = {}
    for v in selected_views:
        Xv = views_all[v][fit_idx]
        mean = Xv.mean(axis=0, keepdims=True).astype(np.float32)
        std = Xv.std(axis=0, keepdims=True).astype(np.float32)
        std = np.maximum(std, eps)
        norms[v] = Normalizer(mean=mean, std=std)
    return norms


# -------------------------
# Baseline-protocol OSDA split
# -------------------------
def split_osda_baseline_protocol(
    labels0: np.ndarray,
    seed: int,
    known_max_label_1based: int = 7,
    base_src_frac: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
    assert 0.05 < base_src_frac < 0.95

    rng = np.random.RandomState(seed)

    known_max0 = known_max_label_1based - 1
    if known_max0 < 0:
        raise ValueError("known_max_label_1based must be >= 1")

    C = int(labels0.max() + 1)
    if known_max0 >= C:
        raise ValueError(f"known_max_label_1based={known_max_label_1based} exceeds #classes={C}.")

    K_known = known_max0 + 1
    unknown_id = K_known

    src_idx_list = []
    tgt_idx_list = []
    for c in range(C):
        idx_c = np.where(labels0 == c)[0]
        rng.shuffle(idx_c)
        n_c = len(idx_c)
        if n_c <= 1:
            tgt_idx_list.append(idx_c)
            continue
        n_src = int(np.round(base_src_frac * n_c))
        n_src = np.clip(n_src, 1, n_c - 1)
        src_idx_list.append(idx_c[:n_src])
        tgt_idx_list.append(idx_c[n_src:])

    src_idx_base = np.concatenate(src_idx_list).astype(np.int64)
    tgt_idx_all = np.concatenate(tgt_idx_list).astype(np.int64)
    assert len(np.intersect1d(src_idx_base, tgt_idx_all)) == 0

    y_src_base = labels0[src_idx_base]
    src_idx_known = src_idx_base[y_src_base <= known_max0]

    y_tgt = labels0[tgt_idx_all].copy()
    y_tgt_eval = np.where(y_tgt <= known_max0, y_tgt, unknown_id).astype(np.int64)

    return src_idx_known, tgt_idx_all, y_tgt_eval, K_known, unknown_id


def print_osda_split_stats(labels0: np.ndarray, src_idx: np.ndarray, tgt_idx: np.ndarray,
                           y_tgt_eval: np.ndarray, K_known: int, unknown_id: int):
    C = int(labels0.max() + 1)
    src_y = labels0[src_idx]
    tgt_y = y_tgt_eval

    print("========== OSDA Split Stats (Baseline Protocol) ==========")
    print(f"Total original classes: {C}")
    print(f"K_known={K_known}, unknown_id={unknown_id}")
    print(f"Source size (known-only): {len(src_idx)}")
    print(f"Target size (all):        {len(tgt_idx)}")
    print(f"Target unknown ratio (mapped): {(tgt_y == unknown_id).mean():.4f}")
    print("Source class counts (known part only):")
    for k in range(K_known):
        print(f"  class {k:2d}: {(src_y==k).sum():5d}")
    print("Target class counts (mapped labels K+1):")
    for k in range(K_known):
        print(f"  known {k:2d}: {(tgt_y==k).sum():5d}")
    print(f"  unk  {unknown_id:2d}: {(tgt_y==unknown_id).sum():5d}")
    print("=========================================================\n")


# -------------------------
# Target train/val/test stratified split (on mapped labels y_tgt_eval)
# Returns BOTH indices and corresponding mapped labels for each split.
# -------------------------
def split_target_train_val_test(
    tgt_idx_all: np.ndarray,
    y_tgt_eval: np.ndarray,
    train_frac: float,
    val_frac: float,
    test_frac: float,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    fr = train_frac + val_frac + test_frac
    if abs(fr - 1.0) > 1e-6:
        raise ValueError(f"train/val/test fractions must sum to 1.0, got {fr:.6f}")

    rng = np.random.RandomState(seed)

    y = y_tgt_eval.reshape(-1)
    assert y.shape[0] == tgt_idx_all.shape[0]

    classes = np.unique(y)
    train_parts, val_parts, test_parts = [], [], []

    for c in classes:
        idx_local = np.where(y == c)[0]
        rng.shuffle(idx_local)
        n = len(idx_local)
        if n == 0:
            continue

        n_train = int(np.floor(train_frac * n))
        n_val = int(np.floor(val_frac * n))
        n_test = n - n_train - n_val

        # try keep test non-empty if possible
        if test_frac > 0 and n >= 3 and n_test == 0:
            n_test = 1
            if n_train > 0:
                n_train -= 1
            elif n_val > 0:
                n_val -= 1

        a = idx_local[:n_train]
        b = idx_local[n_train:n_train + n_val]
        cpart = idx_local[n_train + n_val:n_train + n_val + n_test]

        train_parts.append(a)
        val_parts.append(b)
        test_parts.append(cpart)

    train_local = np.concatenate(train_parts) if len(train_parts) else np.array([], dtype=np.int64)
    val_local = np.concatenate(val_parts) if len(val_parts) else np.array([], dtype=np.int64)
    test_local = np.concatenate(test_parts) if len(test_parts) else np.array([], dtype=np.int64)

    rng.shuffle(train_local)
    rng.shuffle(val_local)
    rng.shuffle(test_local)

    tgt_train_idx = tgt_idx_all[train_local].astype(np.int64)
    tgt_val_idx = tgt_idx_all[val_local].astype(np.int64)
    tgt_test_idx = tgt_idx_all[test_local].astype(np.int64)

    y_train = y[train_local].astype(np.int64)
    y_val = y[val_local].astype(np.int64)
    y_test = y[test_local].astype(np.int64)

    assert len(np.intersect1d(tgt_train_idx, tgt_val_idx)) == 0
    assert len(np.intersect1d(tgt_train_idx, tgt_test_idx)) == 0
    assert len(np.intersect1d(tgt_val_idx, tgt_test_idx)) == 0

    return tgt_train_idx, y_train, tgt_val_idx, y_val, tgt_test_idx, y_test


def to_device(batch: Any, device: torch.device):
    if isinstance(batch, (list, tuple)):
        return tuple(to_device(x, device) for x in batch)
    if isinstance(batch, dict):
        return {k: to_device(v, device) for k, v in batch.items()}
    if torch.is_tensor(batch):
        return batch.to(device)
    return batch


# -------------------------
# Datasets
# -------------------------
class SourceDataset(Dataset):
    def __init__(
        self,
        views_all: List[np.ndarray],
        labels0: np.ndarray,
        src_idx: np.ndarray,
        view_a: int,
        view_b: int,
        normalizers: Dict[int, Normalizer],
    ):
        self.Xa = normalizers[view_a].transform(views_all[view_a][src_idx])
        self.Xb = normalizers[view_b].transform(views_all[view_b][src_idx])
        self.y = labels0[src_idx].astype(np.int64)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i: int):
        return (
            torch.from_numpy(self.Xa[i]).float(),
            torch.from_numpy(self.Xb[i]).float(),
            torch.tensor(self.y[i]).long(),
        )


class TargetDataset(Dataset):
    """
    IMPORTANT CHANGE:
      return (Xb, Xc, pos) where pos is the in-dataset index [0..len-1].
    This enables epoch-level unknown mask lookup: unk_mask_epoch[pos].
    """
    def __init__(
        self,
        views_all: List[np.ndarray],
        tgt_idx: np.ndarray,
        view_b: int,
        view_c: int,
        normalizers: Dict[int, Normalizer],
    ):
        self.Xb = normalizers[view_b].transform(views_all[view_b][tgt_idx])
        self.Xc = normalizers[view_c].transform(views_all[view_c][tgt_idx])

    def __len__(self):
        return self.Xb.shape[0]

    def __getitem__(self, i: int):
        return (
            torch.from_numpy(self.Xb[i]).float(),
            torch.from_numpy(self.Xc[i]).float(),
            torch.tensor(i).long(),  # pos
        )


class TargetEvalDataset(Dataset):
    def __init__(
        self,
        views_all: List[np.ndarray],
        y_tgt_eval: np.ndarray,
        tgt_idx: np.ndarray,
        view_b: int,
        view_c: int,
        normalizers: Dict[int, Normalizer],
    ):
        self.Xb = normalizers[view_b].transform(views_all[view_b][tgt_idx])
        self.Xc = normalizers[view_c].transform(views_all[view_c][tgt_idx])
        self.y = y_tgt_eval.astype(np.int64)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i: int):
        return (
            torch.from_numpy(self.Xb[i]).float(),
            torch.from_numpy(self.Xc[i]).float(),
            torch.tensor(self.y[i]).long(),
        )
