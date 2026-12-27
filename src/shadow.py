"""part2 经典影子与去随机化实验辅助层：直接委托最新 qmeas 正式接口执行。"""

from __future__ import annotations

import numpy as np
from qiskit.quantum_info import Pauli, PauliList

from qmeas.estimator import (
    allocate_shots_by_weights,
    derandomize_pauli_bases as _qmeas_derandomize_pauli_bases,
)
from qmeas.random import (
    batched_rotate_probs,
    encode_paulis,
    estimate_shadow_memory as estimate_memory_comparison,
    run_random_shadow_trial,
    u_from_angles,
    verify_dense_equivalence,
)


def derandomize_pauli_bases(
    pauli_codes: np.ndarray,
    num_measurements: int,
    eta: float = 0.9,
    ensure_full_cover: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """调用 qmeas.estimator.derandomize_pauli_bases 并返回编码矩阵与频次权重。"""
    code_to_char = {0: "I", 1: "X", 2: "Y", 3: "Z"}
    n = pauli_codes.shape[1]
    labels = [
        "".join(code_to_char[int(row[k])] for k in reversed(range(n)))
        for row in pauli_codes
    ]
    meas_pauli_ls, weights = _qmeas_derandomize_pauli_bases(
        PauliList(labels),
        num_measurements=num_measurements,
        eta=eta,
        ensure_full_cover=ensure_full_cover,
    )
    unique_bases = encode_paulis(meas_pauli_ls)
    return unique_bases, weights


def run_derandomized_trials(
    sv_data: np.ndarray,
    num_qubits: int,
    pauli_codes: np.ndarray,
    unique_bases: np.ndarray,
    base_weights: np.ndarray,
    total_budget: int,
    num_trials: int,
    seed: int,
) -> tuple[np.ndarray, dict]:
    """在 qmeas 去随机化测量基上执行 num_trials 轮等预算多项分布精确采样。"""
    n = num_qubits
    num_groups = unique_bases.shape[0]
    num_paulis = pauli_codes.shape[0]

    shots_per_group = np.asarray(
        allocate_shots_by_weights(base_weights, total_budget), dtype=np.int32
    )

    theta = np.where(unique_bases == 3, 0.0, np.pi / 2.0)
    phi = np.where(unique_bases == 2, np.pi / 2.0, 0.0)
    u_batch = u_from_angles(theta, phi)
    probs = batched_rotate_probs(sv_data, u_batch, device="CPU")

    shifts2 = (2 * np.arange(n, dtype=np.uint32))[None, :]
    basis_packed = np.sum(unique_bases.astype(np.uint32) << shifts2, axis=1)
    pauli_packed = np.sum(pauli_codes.astype(np.uint32) << shifts2, axis=1)
    pauli_2bit_mask = np.sum(
        ((pauli_codes != 0).astype(np.uint32) * 3) << shifts2, axis=1
    )
    bit_shifts = np.arange(n, dtype=np.uint32)
    pauli_masks = np.sum(
        ((pauli_codes != 0).astype(np.uint32)) << bit_shifts[None, :], axis=1
    )

    compat_groups: list[np.ndarray] = []
    eff_shots = np.zeros(num_paulis, dtype=np.int64)
    cover_groups = np.zeros(num_paulis, dtype=np.int32)
    for i in range(num_paulis):
        matched = np.nonzero((basis_packed & pauli_2bit_mask[i]) == pauli_packed[i])[0]
        compat_groups.append(matched)
        cover_groups[i] = matched.size
        if matched.size > 0:
            eff_shots[i] = int(shots_per_group[matched].sum())

    pop_parity = np.array(
        [1.0 if (x.bit_count() & 1) == 0 else -1.0 for x in range(1 << n)],
        dtype=np.float64,
    )

    exact_check = np.zeros(num_paulis, dtype=np.float64)
    all_b = np.arange(1 << n, dtype=np.uint32)
    for i in range(num_paulis):
        matched = compat_groups[i]
        if matched.size == 0:
            continue
        p_sign = pop_parity[all_b & pauli_masks[i]]
        g_evs = probs[matched] @ p_sign
        w_s = shots_per_group[matched].astype(np.float64)
        exact_check[i] = float(np.dot(w_s, g_evs) / w_s.sum())

    rng = np.random.default_rng(seed)
    evs_trials = np.zeros((num_trials, num_paulis), dtype=np.float64)
    for t in range(num_trials):
        counts_mat = np.asarray(
            [rng.multinomial(int(shots_per_group[g]), probs[g]) for g in range(num_groups)],
            dtype=np.float64,
        )
        for i in range(num_paulis):
            matched = compat_groups[i]
            if matched.size == 0:
                evs_trials[t, i] = 0.0
                continue
            p_sign = pop_parity[all_b & pauli_masks[i]]
            evs_trials[t, i] = float(
                np.sum(counts_mat[matched] @ p_sign) / float(eff_shots[i])
            )

    meta = {
        "num_unique_bases": int(num_groups),
        "actual_total_shots": int(shots_per_group.sum()),
        "covered_terms": int(np.sum(cover_groups > 0)),
        "uncovered_terms": int(np.sum(cover_groups == 0)),
        "mean_cover_groups": float(cover_groups.mean()),
        "mean_effective_shots": float(eff_shots.mean()),
        "min_effective_shots": int(eff_shots.min()),
        "exact_check": exact_check,
    }
    return evs_trials, meta


__all__ = [
    "derandomize_pauli_bases",
    "encode_paulis",
    "estimate_memory_comparison",
    "run_derandomized_trials",
    "run_random_shadow_trial",
    "verify_dense_equivalence",
]
