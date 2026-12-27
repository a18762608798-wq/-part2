"""初态制备线路与两类 10 比特测试哈密顿量构造。"""

from __future__ import annotations

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp

ALPHABET = ("I", "X", "Y", "Z")


def build_brickwall_state(num_qubits: int = 10) -> QuantumCircuit:
    """构造非平庸、易在 1D 链上制备的浅层纠缠态（2 层砖墙 CNOT + 确定性非 Clifford 旋转）。"""
    qc = QuantumCircuit(num_qubits)
    for k in range(num_qubits):
        qc.ry(np.pi * (k + 1) / (num_qubits + 1), k)
    # 偶键 CNOT 层
    for k in range(0, num_qubits - 1, 2):
        qc.cx(k, k + 1)
    # 奇键 CNOT 层
    for k in range(1, num_qubits - 1, 2):
        qc.cx(k, k + 1)
    for k in range(num_qubits):
        qc.rz(np.pi * (2 * k + 1) / (2 * num_qubits + 1), k)
        qc.ry(np.pi * (num_qubits - k) / (num_qubits + 2), k)
    return qc


def sample_random_pauli_hamiltonian(
    num_qubits: int = 10,
    num_terms: int = 1000,
    seed: int = 2026,
) -> SparsePauliOp:
    """从 4^n - 1 个非恒等 Pauli 串中无放回均匀随机抽取 num_terms 项，系数全为 1。"""
    rng = np.random.default_rng(seed)
    total_non_id = 4**num_qubits - 1
    if not (1 <= num_terms <= total_non_id):
        raise ValueError(f"num_terms 必须在 [1, {total_non_id}] 范围内")

    # 直接在 [1, 4^n - 1] 上无放回抽样并做 4 进制展开，避免枚举全部 4^n 项
    indices = rng.choice(total_non_id, size=num_terms, replace=False) + 1
    labels = []
    for idx in indices:
        val = int(idx)
        chars = []
        for _ in range(num_qubits):
            chars.append(ALPHABET[val & 3])
            val >>= 2
        labels.append("".join(reversed(chars)))
    labels.sort()
    return SparsePauliOp(labels, coeffs=np.ones(num_terms, dtype=float))


def build_all_to_all_1_2_body(num_qubits: int = 10) -> SparsePauliOp:
    """构造全连接 1-body + 2-body 局域算符全池（10 比特下共 30 + 405 = 435 项）。"""
    labels: list[str] = []
    for i in range(num_qubits):
        for p in ("X", "Y", "Z"):
            arr = ["I"] * num_qubits
            arr[i] = p
            labels.append("".join(arr))
    for i in range(num_qubits):
        for j in range(i + 1, num_qubits):
            for p1 in ("X", "Y", "Z"):
                for p2 in ("X", "Y", "Z"):
                    arr = ["I"] * num_qubits
                    arr[i] = p1
                    arr[j] = p2
                    labels.append("".join(arr))
    labels.sort()
    return SparsePauliOp(labels, coeffs=np.ones(len(labels), dtype=float))


def sample_random_1_2_body(
    num_qubits: int = 10,
    num_terms: int = 100,
    seed: int = 2026,
) -> SparsePauliOp:
    """从全部 1-body + 2-body 局域 Pauli 算符池中无放回均匀随机抽取 num_terms 项，系数全为 1。"""
    full_labels = list(build_all_to_all_1_2_body(num_qubits).paulis.to_labels())
    if not (1 <= num_terms <= len(full_labels)):
        raise ValueError(f"num_terms 必须在 [1, {len(full_labels)}] 范围内")
    rng = np.random.default_rng(seed)
    chosen = sorted(rng.choice(full_labels, size=num_terms, replace=False).tolist())
    return SparsePauliOp(chosen, coeffs=np.ones(num_terms, dtype=float))
