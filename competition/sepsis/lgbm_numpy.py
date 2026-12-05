"""Pure-NumPy LightGBM text-model evaluator so judge_eval.py needs no lightgbm install inside the Halo vLLM image."""

from pathlib import Path

import numpy as np


def load_trees(model_path: str | Path) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Parse numerical LightGBM model.txt trees into (split_feature, threshold, left_child, right_child, leaf_value)."""
    trees = []
    cur = {}
    for line in Path(model_path).read_text(encoding="utf-8").splitlines():
        if line.startswith("Tree="):
            if cur:
                trees.append(_pack(cur))
            cur = {}
        elif "=" in line and cur is not None:
            k, v = line.split("=", 1)
            if k in ("split_feature", "threshold", "left_child", "right_child", "leaf_value", "num_cat"):
                cur[k] = v
    if cur and "leaf_value" in cur:
        trees.append(_pack(cur))
    return trees


def _pack(cur: dict[str, str]):
    if int(cur.get("num_cat", "0")) != 0:
        raise ValueError("categorical splits not supported in pure-NumPy evaluator")
    sf = np.fromstring(cur["split_feature"], sep=" ", dtype=np.int32)
    th = np.fromstring(cur["threshold"], sep=" ", dtype=np.float64)
    lc = np.fromstring(cur["left_child"], sep=" ", dtype=np.int32)
    rc = np.fromstring(cur["right_child"], sep=" ", dtype=np.int32)
    lv = np.fromstring(cur["leaf_value"], sep=" ", dtype=np.float64)
    return sf, th, lc, rc, lv


def predict(model_path: str | Path, x: np.ndarray) -> np.ndarray:
    """Evaluate all trees on dense float64 array x (n_samples, n_features) -> (n_samples,)."""
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    out = np.zeros(n, dtype=np.float64)
    row_idx = np.arange(n)
    for sf, th, lc, rc, lv in load_trees(model_path):
        node = np.zeros(n, dtype=np.int32)
        active = np.ones(n, dtype=bool)
        while active.any():
            idx = row_idx[active]
            nd = node[idx]
            go_left = x[idx, sf[nd]] <= th[nd]
            nxt = np.where(go_left, lc[nd], rc[nd])
            leaf = nxt < 0
            if leaf.any():
                out[idx[leaf]] += lv[~nxt[leaf]]  # -k -> index k - 1 == ~(-k)
                active[idx[leaf]] = False
            if (~leaf).any():
                node[idx[~leaf]] = nxt[~leaf]
    return out
