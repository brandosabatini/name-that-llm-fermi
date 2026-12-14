"""Physics-inspired prompt reconstruction, common-mode rejection, and Pauli-exclusion assignment."""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.special import logsumexp


def capped_average_linkage_cached(
    S: np.ndarray,
    cap: int = 18,
    thr: float = 0.65,
) -> np.ndarray:
    """Exact row-cached capped average-linkage clustering on a cosine similarity matrix S.

    Enforces cluster size <= cap (18 candidate models per prompt) and stops when
    the highest inter-cluster average similarity falls below `thr`.
    """
    n = S.shape[0]
    if n <= 1:
        return np.zeros(n, dtype=np.int32)

    A = S.astype(np.float32, copy=True)
    np.fill_diagonal(A, -np.inf)
    size = np.ones(n, dtype=np.int32)
    alive = np.ones(n, dtype=bool)
    lab = np.arange(n, dtype=np.int32)

    # Row-wise cached best partner and score
    row_best_j = np.argmax(A, axis=1)
    row_best_s = A[np.arange(n), row_best_j].copy()

    while True:
        best_i = int(np.argmax(row_best_s))
        best_s = float(row_best_s[best_i])
        if not np.isfinite(best_s) or best_s < thr:
            break
        best_j = int(row_best_j[best_i])
        if not (alive[best_i] and alive[best_j]) or best_i == best_j:
            # Recompute stale row
            row_best_s[best_i] = -np.inf
            continue
        if size[best_i] + size[best_j] > cap:
            # Invalidate this pair and refresh best_i
            A[best_i, best_j] = -np.inf
            A[best_j, best_i] = -np.inf
            valid = alive & (size + size[best_i] <= cap)
            valid[best_i] = False
            if np.any(valid):
                cand = np.where(valid, A[best_i], -np.inf)
                j_new = int(np.argmax(cand))
                row_best_j[best_i] = j_new
                row_best_s[best_i] = float(cand[j_new])
            else:
                row_best_s[best_i] = -np.inf
            continue

        # Merge best_j into best_i
        si, sj = int(size[best_i]), int(size[best_j])
        new_row = (si * A[best_i] + sj * A[best_j]) / (si + sj)
        A[best_i] = new_row
        A[:, best_i] = new_row
        A[best_i, best_i] = -np.inf
        A[best_j, :] = -np.inf
        A[:, best_j] = -np.inf

        size[best_i] = si + sj
        alive[best_j] = False
        row_best_s[best_j] = -np.inf
        lab[lab == best_j] = best_i

        # Update cached maxima for alive rows
        alive_idx = np.where(alive)[0]
        for r in alive_idx:
            if r == best_i or row_best_j[r] == best_i or row_best_j[r] == best_j or size[r] + size[best_i] > cap:
                valid = alive & (size + size[r] <= cap)
                valid[r] = False
                if np.any(valid):
                    cand = np.where(valid, A[r], -np.inf)
                    jn = int(np.argmax(cand))
                    row_best_j[r] = jn
                    row_best_s[r] = float(cand[jn])
                else:
                    row_best_s[r] = -np.inf
            else:
                if A[r, best_i] > row_best_s[r]:
                    row_best_j[r] = best_i
                    row_best_s[r] = float(A[r, best_i])

    _, inv = np.unique(lab, return_inverse=True)
    return inv.astype(np.int32)


def common_mode_rejection(
    log_probs: np.ndarray,
    groups: np.ndarray,
    alpha: float = 0.7,
) -> np.ndarray:
    """Subtract prompt-cluster common-mode bias while preserving global class calibration."""
    Z = np.asarray(log_probs, dtype=np.float64).copy()
    global_mean = Z.mean(axis=0, keepdims=True)
    for g in np.unique(groups):
        m = groups == g
        cnt = int(m.sum())
        if 2 <= cnt <= 18:
            Z[m] = Z[m] - alpha * (Z[m].mean(axis=0, keepdims=True) - global_mean)
    return Z


def soft_pauli_cluster(
    log_p: np.ndarray,
    n_iter: int = 20,
    strength: float = 0.85,
) -> np.ndarray:
    """Fermi-Dirac Soft-Pauli projection: row sum = 1, column sum <= 1 (no forced lower bound)."""
    L = np.asarray(log_p, dtype=np.float64).copy()
    if L.shape[0] <= 1:
        return L - logsumexp(L, axis=1, keepdims=True)
    for _ in range(n_iter):
        L = L - logsumexp(L, axis=1, keepdims=True)
        col_sum = np.exp(logsumexp(L, axis=0))
        excess = np.maximum(col_sum, 1.0)
        L = L - strength * np.log(excess)[None, :]
    return L - logsumexp(L, axis=1, keepdims=True)


def purity_gated_pauli_assign(
    log_probs: np.ndarray,
    sim_matrix: np.ndarray | None,
    groups: np.ndarray,
    pure_thr: float = 0.62,
    soft_thr: float = 0.45,
    soft_strength: float = 0.85,
) -> np.ndarray:
    """Assign 1 of 18 models per passage using purity-gated Pauli exclusion."""
    n = log_probs.shape[0]
    preds = log_probs.argmax(axis=1).astype(np.int32)

    for g in np.unique(groups):
        idx = np.where(groups == g)[0]
        k = len(idx)
        if k <= 1 or k > 18:
            continue

        if sim_matrix is not None:
            sub_s = sim_matrix[np.ix_(idx, idx)]
            tri = sub_s[np.triu_indices(k, k=1)]
            purity = float(np.percentile(tri, 10)) if len(tri) > 0 else 0.0
        else:
            purity = 1.0

        if purity >= pure_thr:
            r, c = linear_sum_assignment(-log_probs[idx])
            preds[idx[r]] = c
        elif purity >= soft_thr:
            z_soft = soft_pauli_cluster(log_probs[idx], strength=soft_strength)
            preds[idx] = z_soft.argmax(axis=1)

    return preds
