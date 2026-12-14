"""Tests for forensic stylometry and Fermi-Pauli prompt-cluster assignment."""

import numpy as np
from src.fermi_pauli import (
    capped_average_linkage_cached,
    common_mode_rejection,
    purity_gated_pauli_assign,
)
from src.forensic_stylometry import extract_forensic_features


def test_forensic_features_shape_and_finite():
    texts = [
        "When a language dies—an entire cosmos dims; time's breath stops.",
        "In physics, conservation laws dictate symmetry under continuous transformations.",
    ]
    X = extract_forensic_features(texts)
    assert X.shape == (2, 27)
    assert np.isfinite(X).all()


def test_capped_agglo_respects_cap():
    rng = np.random.default_rng(0)
    E = rng.normal(size=(40, 16))
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    S = E @ E.T
    labs = capped_average_linkage_cached(S, cap=18, thr=0.1)
    _, counts = np.unique(labs, return_counts=True)
    assert counts.max() <= 18


def test_pauli_assign_enforces_uniqueness_in_pure_cluster():
    # Two passages in a pure cluster that both slightly prefer class 0,
    # but passage 1 has class 1 very close -> Pauli assignment should separate them.
    lp = np.log(
        np.array(
            [
                [0.60, 0.10] + [0.30 / 16] * 16,
                [0.45, 0.44] + [0.11 / 16] * 16,
            ]
        )
    )
    S = np.array([[1.0, 0.9], [0.9, 1.0]], dtype=np.float32)
    groups = np.array([0, 0])
    zc = common_mode_rejection(lp, groups, alpha=0.5)
    preds = purity_gated_pauli_assign(zc, S, groups, pure_thr=0.62)
    assert len(set(preds.tolist())) == 2
