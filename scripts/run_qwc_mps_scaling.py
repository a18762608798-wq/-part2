#!/usr/bin/env python3
"""大尺度 1+2-body 局域低权重哈密顿量（n=10..50，固定 23% 空间占比）GPU-MPS 尺度扩展实验。

全部电路构造、分组、补轴与 GPU 批处理右正交 MPS 条件采样直接委托 qmeas（零代码重写）：
  - 对比方案（全部 0-CNOT 单比特方案，GC 保持 10 比特基准不变）：
    1. QWC（跨组复用 + 零 CNOT 空闲补轴）
    2. 去随机化 Pauli（M=100, 200）
    3. 随机正交 Pauli（N_U=200,000 x 1）
    4. 随机单比特 Haar（N_U=200,000 x 1）
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import numpy as np
from qiskit.quantum_info import PauliList

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qmeas.estimator import (  # noqa: E402
    allocate_shots_by_weights,
    derandomize_pauli_bases,
    fill_idle_qwc_bases,
    group_qubitwise,
)
from qmeas.estimator.basis import collect_unique_paulis  # noqa: E402
from qmeas.random import (  # noqa: E402
    encode_paulis,
    mps_from_circuit,
    mps_pauli_expectation,
    mps_run_basis_reuse_trials,
    mps_run_random_shadow_trial,
)
from src.models import build_brickwall_state, sample_random_1_2_body  # noqa: E402


def _summarize(evs_trials: np.ndarray, exact_terms: np.ndarray, exact_total: float) -> dict:
    term_rmse = np.sqrt(np.mean((evs_trials - exact_terms[None, :]) ** 2, axis=0))
    tot_ests = np.sum(evs_trials, axis=1)
    return {
        "mean_term_rmse": float(term_rmse.mean()),
        "median_term_rmse": float(np.median(term_rmse)),
        "max_term_rmse": float(term_rmse.max()),
        "total_rmse": float(np.sqrt(np.mean((tot_ests - exact_total) ** 2))),
        "total_bias": float(np.mean(tot_ests) - exact_total),
    }


def main() -> None:
    t_all = time.perf_counter()
    # 固定占 1+2-body 全池 100/435 ≈ 22.99% 比例
    density = 100.0 / 435.0
    qubit_list = [10, 20, 30, 40, 50]
    total_budget = 200_000
    num_trials = 50
    base_seed = 2026

    # GPU 内核预热
    qc_w = build_brickwall_state(10)
    mps_w = mps_from_circuit(qc_w)
    h_w = sample_random_1_2_body(10, 20, seed=1)
    c_w = encode_paulis(collect_unique_paulis([h_w]))
    _ = mps_run_random_shadow_trial(mps_w, c_w, "pauli", 100, 1, 1, device="GPU", batch_size=100, precision="single")
    _ = mps_run_random_shadow_trial(mps_w, c_w, "haar", 100, 1, 1, device="GPU", batch_size=100, precision="single")

    results: list[dict] = []
    for n in qubit_list:
        pool_size = 3 * n + 9 * (n * (n - 1) // 2)
        num_terms = int(round(pool_size * density))
        print(f"\n================ n={n} (1+2-body pool={pool_size}, L={num_terms}, {100*num_terms/pool_size:.2f}%) ================")

        t0 = time.perf_counter()
        qc = build_brickwall_state(n)
        mps = mps_from_circuit(qc)
        h = sample_random_1_2_body(n, num_terms=num_terms, seed=base_seed)
        paulis = collect_unique_paulis([h])
        codes = encode_paulis(paulis)
        exact_terms = mps_pauli_expectation(mps, codes)
        exact_total = float(exact_terms.sum())
        t_setup = time.perf_counter() - t0
        print(f"  MPS (chi={mps.max_bond_dim}) + exact <H>={exact_total:.6f} ({t_setup:.2f}s)")

        # 1. QWC (跨组复用 + 零 CNOT 空闲补轴)
        t0 = time.perf_counter()
        _, raw_bases = group_qubitwise([h])
        idle_bits = int(sum(b.to_label().count("I") for b in raw_bases))
        filled_bases = fill_idle_qwc_bases(paulis, raw_bases)
        t_grp = time.perf_counter() - t0
        q_codes = encode_paulis(filled_bases)
        q_shots = np.full(len(filled_bases), total_budget // len(filled_bases), dtype=np.int64)
        t0 = time.perf_counter()
        evs_qwc, meta_qwc = mps_run_basis_reuse_trials(
            mps, codes, q_codes, q_shots, num_trials=num_trials, seed=base_seed + 100 * n,
            device="GPU", precision="single", shot_chunk=200_000,
        )
        t_qwc_sim = time.perf_counter() - t0
        st_qwc = _summarize(evs_qwc, exact_terms, exact_total)
        print(
            f"  [QWC+复用+补轴] grp={len(filled_bases):3d} (idle={idle_bits:3d}, grp {t_grp:.2f}s, sim {t_qwc_sim:.2f}s) | "
            f"reuse={meta_qwc['mean_reuse_factor']:.2f}x ({meta_qwc['reused_term_fraction']*100:.1f}%) | "
            f"term={st_qwc['mean_term_rmse']:.5f}, tot={st_qwc['total_rmse']:.4f}"
        )

        # 2. 去随机化 Pauli (M=100)
        t0 = time.perf_counter()
        dr_bases, dr_weights = derandomize_pauli_bases(
            PauliList(paulis), num_measurements=100, eta=0.9, ensure_full_cover=True
        )
        t_dr_opt = time.perf_counter() - t0
        dr_codes = encode_paulis(dr_bases)
        dr_shots = np.asarray(allocate_shots_by_weights(dr_weights, total_budget), dtype=np.int64)
        t0 = time.perf_counter()
        evs_dr, meta_dr = mps_run_basis_reuse_trials(
            mps, codes, dr_codes, dr_shots, num_trials=num_trials, seed=base_seed + 200 * n,
            device="GPU", precision="single", shot_chunk=200_000,
        )
        t_dr_sim = time.perf_counter() - t0
        st_dr = _summarize(evs_dr, exact_terms, exact_total)
        print(
            f"  [去随机化 M=100] uniq={len(dr_bases):3d} (opt {t_dr_opt:.2f}s, sim {t_dr_sim:.2f}s) | "
            f"reuse={meta_dr['mean_reuse_factor']:.2f}x | "
            f"term={st_dr['mean_term_rmse']:.5f}, tot={st_dr['total_rmse']:.4f}"
        )

        # 3. 随机 Pauli & 随机 Haar (200,000 x 1, GPU-MPS FP32)
        shadow_out = {}
        for ens, s_off in (("pauli", 10_000), ("haar", 20_000)):
            t0 = time.perf_counter()
            evs_sh = np.empty((num_trials, num_terms), dtype=np.float64)
            for t in range(num_trials):
                evs_sh[t] = mps_run_random_shadow_trial(
                    mps, codes, ens, total_budget, 1,
                    seed=base_seed + s_off + n * 1000 + t,
                    device="GPU", batch_size=20_000, precision="single",
                )
            dt = time.perf_counter() - t0
            st = _summarize(evs_sh, exact_terms, exact_total)
            shadow_out[ens] = {"runtime_sec": round(dt, 2), **st}
            print(
                f"  [随机 {ens:5s} 200kx1] {num_trials} tr in {dt:5.2f}s ({dt/num_trials:.3f}s/tr) | "
                f"term={st['mean_term_rmse']:.5f}, tot={st['total_rmse']:.4f}"
            )

        results.append(
            {
                "num_qubits": n,
                "pool_size": pool_size,
                "num_terms": num_terms,
                "density": num_terms / pool_size,
                "mps_max_bond_dim": mps.max_bond_dim,
                "exact_total": exact_total,
                "qwc": {
                    "num_groups": len(filled_bases),
                    "idle_qubits_total": idle_bits,
                    "group_time_sec": round(t_grp, 3),
                    "sim_time_sec": round(t_qwc_sim, 3),
                    **meta_qwc,
                    **st_qwc,
                },
                "derandomized_m100": {
                    "num_unique_bases": len(dr_bases),
                    "opt_time_sec": round(t_dr_opt, 3),
                    "sim_time_sec": round(t_dr_sim, 3),
                    **meta_dr,
                    **st_dr,
                },
                "random_pauli_200kx1": shadow_out["pauli"],
                "random_haar_200kx1": shadow_out["haar"],
            }
        )

    out_path = ROOT / "data" / "exp_qwc_mps_scaling.json"
    out_path.write_text(
        json.dumps(
            {
                "meta": {
                    "qubit_list": qubit_list,
                    "density": density,
                    "total_budget": total_budget,
                    "num_trials": num_trials,
                    "backend": "cupy_mps",
                    "precision": "single",
                    "total_elapsed_sec": round(time.perf_counter() - t_all, 2),
                },
                "scaling": results,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\n全部大尺度 GPU-MPS 实验已写入 {out_path}（总耗时 {time.perf_counter() - t_all:.1f}s）")


if __name__ == "__main__":
    main()
