"""10 比特统一口径数值实验内核：QWC 与 GC 分组压缩、电路开销、等预算精度及跨组数据复用对比。"""

from __future__ import annotations

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp, Statevector
from qiskit_aer import AerSimulator

from qmeas.estimator import AerEstimatorOptions, EstimatorConfig, run_estimator
from qmeas.estimator.basis import (
    QubitwiseBasis,
    add_meas,
    bind_group_rotation,
    collect_unique_paulis,
    expand_qwc_groups,
    group_qubitwise,
    rebuild_op_vals,
)
from qmeas.estimator.derand import fill_idle_gc_plans, fill_idle_qwc_bases
from qmeas.estimator.gc import (
    GeneralBasis,
    build_gc_circuit,
    expand_gc_plans,
    group_general_commuting,
)

from .models import (
    build_brickwall_state,
    sample_random_1_2_body,
    sample_random_pauli_hamiltonian,
)


async def run_scenario(
    name: str,
    label: str,
    h: SparsePauliOp,
    qc: QuantumCircuit,
    total_budget: int = 200_000,
    num_trials: int = 200,
    seed: int = 2026,
) -> dict:
    """在指定初态与哈密顿量上，运行 QWC / GC 统一口径对比（含关/开跨组复用）。"""
    all_paulis = collect_unique_paulis([h])
    sv = Statevector.from_instruction(qc)
    exact_term_evs = np.array(
        [float(np.real(sv.expectation_value(p))) for p in all_paulis], dtype=float
    )
    exact_total = float(np.real(sv.expectation_value(h)))
    weights = np.array(
        [sum(1 for c in p.to_label() if c != "I") for p in all_paulis], dtype=int
    )
    nontrivial_count = int(np.sum(np.abs(exact_term_evs) > 1e-3))
    max_abs_term_ev = float(np.max(np.abs(exact_term_evs)))

    num_qubits = qc.num_qubits
    dim = 1 << num_qubits
    bit_labels = [format(b, f"0{num_qubits}b") for b in range(dim)]

    out: dict = {
        "name": name,
        "label": label,
        "num_qubits": num_qubits,
        "num_terms": len(h),
        "mean_pauli_weight": float(weights.mean()),
        "exact_total": exact_total,
        "nontrivial_terms_gt_1e3": nontrivial_count,
        "max_abs_term_ev": max_abs_term_ev,
        "total_budget_target": total_budget,
        "num_trials": num_trials,
    }

    for mode in ("qwc", "gc"):
        # 1) 无采样精确校验（关 / 开复用，经由 qmeas.estimator 官方路径）
        nl_off = await run_estimator(
            EstimatorConfig(
                qc=qc,
                observables=[h],
                runner_opts=AerEstimatorOptions(
                    method="statevector", grouping=mode, shots=None, reuse_shots=False
                ),
            )
        )
        nl_on = await run_estimator(
            EstimatorConfig(
                qc=qc,
                observables=[h],
                runner_opts=AerEstimatorOptions(
                    method="statevector", grouping=mode, shots=None, reuse_shots=True
                ),
            )
        )
        abs_err_nl_off = abs(float(np.real(nl_off["evs"][0])) - exact_total)
        abs_err_nl_on = abs(float(np.real(nl_on["evs"][0])) - exact_total)
        reuse_counts = np.array(
            [nl_on["effective_shots"][p] for p in all_paulis], dtype=float
        )

        reuse_by_weight = {}
        for w in sorted(set(weights.tolist())):
            mask = weights == w
            reuse_by_weight[str(w)] = {
                "count": int(mask.sum()),
                "mean_reuse": float(reuse_counts[mask].mean()),
                "max_reuse": float(reuse_counts[mask].max()),
            }

        # 2) 分组与电路统计（默认启用零 CNOT 空闲自由度补轴 fill_idle_basis=True）
        if mode == "qwc":
            groups, raw_bases = group_qubitwise([h])
            idle_qubits_total = int(sum(b.to_label().count("I") for b in raw_bases))
            hits_before_idle = int(
                sum(len(g) for g in expand_qwc_groups(all_paulis, raw_bases))
            )
            bases = fill_idle_qwc_bases(all_paulis, raw_bases)
            hits_after_idle = int(
                sum(len(g) for g in expand_qwc_groups(all_paulis, bases))
            )
            qc_p, tx, ty = add_meas(qc.copy(), num_qubits)
            circuits = [
                bind_group_rotation(qc_p, i, bases, tx, ty) for i in range(len(groups))
            ]
            basis = QubitwiseBasis()
            expanded_plans = None
            plans = None
            cnot_counts = [0] * len(groups)
            oneq_counts = [
                int(sum(1 for c in b.to_label() if c in ("X", "Y"))) for b in bases
            ]
        else:
            groups, raw_plans = group_general_commuting([h])
            idle_qubits_total = int(
                sum(num_qubits - len(p.generators) for p in raw_plans)
            )
            hits_before_idle = int(
                sum(len(ep.paulis) for ep in expand_gc_plans(all_paulis, raw_plans))
            )
            plans = fill_idle_gc_plans(all_paulis, raw_plans)
            expanded_plans = expand_gc_plans(all_paulis, plans)
            hits_after_idle = int(sum(len(ep.paulis) for ep in expanded_plans))
            circuits = [build_gc_circuit(qc, p, measure=True) for p in plans]
            basis = GeneralBasis()
            bases = None
            cnot_counts = [sum(1 for g in p.gates if g[0] == "cx") for p in plans]
            oneq_counts = [sum(1 for g in p.gates if g[0] != "cx") for p in plans]

        group_sizes = [len(g) for g in groups]
        num_groups = len(groups)
        shots_per_group = max(1, total_budget // num_groups)
        actual_total_shots = shots_per_group * num_groups

        # 预先精确计算每组测量线路的 Born 概率分布（与重复跑 Aer statevector 严格同分布）
        probs_list = []
        for circ in circuits:
            c_no_meas = circ.remove_final_measurements(inplace=False)
            p_vec = np.abs(Statevector.from_instruction(c_no_meas).data) ** 2
            p_vec /= p_vec.sum()
            probs_list.append(p_vec)

        # 3) num_trials 轮等预算共享采样：同时评估关/开跨组复用
        total_errs_off = np.zeros(num_trials, dtype=float)
        total_errs_on = np.zeros(num_trials, dtype=float)
        term_sq_errs_off = np.zeros(len(all_paulis), dtype=float)
        term_sq_errs_on = np.zeros(len(all_paulis), dtype=float)

        seed_offset = 4000 if mode == "qwc" else 5000
        rng = np.random.default_rng(seed + seed_offset)
        for t in range(num_trials):
            hists = []
            for p_vec in probs_list:
                cnts = rng.multinomial(shots_per_group, p_vec)
                nz = np.nonzero(cnts)[0]
                hists.append({bit_labels[idx]: int(cnts[idx]) for idx in nz})

            ev_off = {}
            if mode == "qwc":
                for g, hist in zip(groups, hists):
                    ev_off.update(basis.recover(g, hist, shots_per_group))
                ev_on, _ = basis.recover_reuse(all_paulis, bases, hists, shots_per_group)
            else:
                for p, hist in zip(plans, hists):
                    ev_off.update(basis.recover(p, hist, shots_per_group))
                ev_on, _ = basis.recover_reuse(expanded_plans, hists, shots_per_group)

            total_errs_off[t] = (
                float(np.real(rebuild_op_vals([h], ev_off)[0])) - exact_total
            )
            total_errs_on[t] = (
                float(np.real(rebuild_op_vals([h], ev_on)[0])) - exact_total
            )

            vec_off = np.array([ev_off[p] for p in all_paulis], dtype=float)
            vec_on = np.array([ev_on[p] for p in all_paulis], dtype=float)
            term_sq_errs_off += (vec_off - exact_term_evs) ** 2
            term_sq_errs_on += (vec_on - exact_term_evs) ** 2

        term_rmse_off = np.sqrt(term_sq_errs_off / num_trials)
        term_rmse_on = np.sqrt(term_sq_errs_on / num_trials)
        total_rmse_off = float(np.sqrt(np.mean(total_errs_off**2)))
        total_rmse_on = float(np.sqrt(np.mean(total_errs_on**2)))

        out[mode] = {
            "num_groups": num_groups,
            "mean_group_size": float(np.mean(group_sizes)),
            "max_group_size": int(np.max(group_sizes)),
            "singleton_groups": int(sum(1 for s in group_sizes if s == 1)),
            "mean_cnot_per_group": float(np.mean(cnot_counts)),
            "max_cnot_per_group": int(np.max(cnot_counts)),
            "total_cnot": int(np.sum(cnot_counts)),
            "mean_1q_per_group": float(np.mean(oneq_counts)),
            "max_1q_per_group": int(np.max(oneq_counts)),
            "shots_per_group": shots_per_group,
            "actual_total_shots": actual_total_shots,
            "noiseless_abs_err_off": abs_err_nl_off,
            "noiseless_abs_err_on": abs_err_nl_on,
            "fill_idle_basis": True,
            "idle_qubits_total": idle_qubits_total,
            "compat_hits_before_idle_fill": hits_before_idle,
            "compat_hits_after_idle_fill": hits_after_idle,
            "mean_reuse_factor": float(reuse_counts.mean()),
            "median_reuse_factor": float(np.median(reuse_counts)),
            "max_reuse_factor": float(reuse_counts.max()),
            "reused_term_fraction": float(np.mean(reuse_counts > 1.0)),
            "reuse_by_weight": reuse_by_weight,
            "mean_term_rmse_off": float(term_rmse_off.mean()),
            "mean_term_rmse_on": float(term_rmse_on.mean()),
            "term_rmse_gain": float(term_rmse_off.mean() / term_rmse_on.mean()),
            "total_rmse_off": total_rmse_off,
            "total_rmse_on": total_rmse_on,
            "total_rmse_gain": float(total_rmse_off / total_rmse_on),
        }

    q_g = out["qwc"]["num_groups"]
    g_g = out["gc"]["num_groups"]
    out["basis_compression_ratio"] = q_g / g_g
    out["basis_reduction_pct"] = (1.0 - g_g / q_g) * 100.0
    out["rmse_ratio_qwc_over_gc_off"] = (
        out["qwc"]["total_rmse_off"] / out["gc"]["total_rmse_off"]
    )
    return out


async def run_unified_benchmark(
    num_qubits: int = 10,
    total_budget: int = 200_000,
    num_trials: int = 200,
    seed: int = 2026,
) -> list[dict]:
    """运行论文第 3 节的全部三个 10 比特测试实例。"""
    qc = build_brickwall_state(num_qubits)
    scenarios = [
        (
            "random_500",
            "全空间随机 (L=500)",
            sample_random_pauli_hamiltonian(num_qubits, num_terms=500, seed=seed),
        ),
        (
            "random_1000",
            "全空间随机 (L=1000)",
            sample_random_pauli_hamiltonian(num_qubits, num_terms=1000, seed=seed),
        ),
        (
            "local_12body",
            "随机 1+2-body (L=100)",
            sample_random_1_2_body(num_qubits, num_terms=100, seed=seed),
        ),
    ]

    results = []
    for name, label, h in scenarios:
        res = await run_scenario(
            name=name,
            label=label,
            h=h,
            qc=qc,
            total_budget=total_budget,
            num_trials=num_trials,
            seed=seed,
        )
        results.append(res)
    return results
