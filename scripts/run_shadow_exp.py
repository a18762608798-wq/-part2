#!/usr/bin/env python3
"""运行 10 比特 Classical Shadow（随机 Pauli / 随机 Haar / 去随机化 Pauli）统一口径对比实验。

与 scripts/run_unified_exp.py 保持完全一致的初态、三组哈密顿量、总预算（2e5 shots）与
独立重复轮数（T=200），默认启用 GPU FP32（自动回退 CPU），输出保存至 data/exp_shadow_results.json。
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from qiskit.quantum_info import Pauli, Statevector

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qmeas.random.shadow import _detect_gpu_backend
from src.models import (
    build_all_to_all_1_2_body,
    build_brickwall_state,
    sample_random_1_2_body,
    sample_random_pauli_hamiltonian,
)
from src.shadow import (
    derandomize_pauli_bases,
    encode_paulis,
    estimate_memory_comparison,
    run_derandomized_trials,
    run_random_shadow_trial,
    verify_dense_equivalence,
)

# 全局只读共享数据，用于多进程 CPU worker 避免重复序列化大对象
_G_SV_DATA: np.ndarray | None = None
_G_CODES: np.ndarray | None = None
_G_PRECISION: str = "single"
_G_BATCH_SIZE: int = 2000


def _init_worker(
    sv_data: np.ndarray, codes: np.ndarray, precision: str, batch_size: int
) -> None:
    global _G_SV_DATA, _G_CODES, _G_PRECISION, _G_BATCH_SIZE
    _G_SV_DATA = sv_data
    _G_CODES = codes
    _G_PRECISION = precision
    _G_BATCH_SIZE = batch_size


def _worker_random_trial(task: tuple[str, int, int, int, int]) -> tuple[int, np.ndarray]:
    ensemble, num_settings, shots_per_setting, trial_idx, seed = task
    assert _G_SV_DATA is not None and _G_CODES is not None
    est = run_random_shadow_trial(
        sv_data=_G_SV_DATA,
        num_qubits=10,
        pauli_codes=_G_CODES,
        ensemble=ensemble,
        num_settings=num_settings,
        shots_per_setting=shots_per_setting,
        seed=seed,
        device="CPU",
        batch_size=_G_BATCH_SIZE,
        precision=_G_PRECISION,
    )
    return trial_idx, est


def _summarize_trials(
    evs_trials: np.ndarray, exact_term_evs: np.ndarray, exact_total: float
) -> dict:
    """按与主文完全一致的统计口径计算逐项平均 RMSE、中位 RMSE 与总期望 RMSE。"""
    term_rmse = np.sqrt(np.mean((evs_trials - exact_term_evs[None, :]) ** 2, axis=0))
    total_ests = np.sum(evs_trials, axis=1)
    total_rmse = float(np.sqrt(np.mean((total_ests - exact_total) ** 2)))
    total_bias = float(np.mean(total_ests) - exact_total)
    return {
        "mean_term_rmse": float(term_rmse.mean()),
        "median_term_rmse": float(np.median(term_rmse)),
        "max_term_rmse": float(term_rmse.max()),
        "total_rmse": total_rmse,
        "total_bias": total_bias,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="运行 10 比特 Classical Shadow 对比实验")
    parser.add_argument("--only-pauli-merge", action="store_true")
    parser.add_argument("--device", default="auto", choices=["auto", "GPU", "CPU"])
    parser.add_argument("--precision", default="single", choices=["single", "double"])
    parser.add_argument("--batch-size", type=int, default=None)
    args = parser.parse_args()

    only_pauli_merge = args.only_pauli_merge
    backend = _detect_gpu_backend(args.device)
    use_gpu = backend != "numpy"
    batch_size = args.batch_size if args.batch_size is not None else (20_000 if use_gpu else 2_000)

    t_start = time.perf_counter()
    num_qubits = 10
    total_budget = 200_000
    num_trials = 200
    base_seed = 2026

    # 1. 4 比特严格等价性校验
    qc4 = build_brickwall_state(4)
    h4 = build_all_to_all_1_2_body(4)
    equiv_check = verify_dense_equivalence(qc4, h4, num_settings=8, seed=42)
    print(f"[等价校验 4q Dense vs Factorized] {equiv_check}")

    # 2. 构造与主文完全一致的 10 比特初态与三个哈密顿量
    qc = build_brickwall_state(num_qubits)
    sv = Statevector.from_instruction(qc)
    sv_data = sv.data

    scenarios = [
        (
            "random_500",
            "全空间随机 (L=500)",
            sample_random_pauli_hamiltonian(num_qubits, num_terms=500, seed=base_seed),
        ),
        (
            "random_1000",
            "全空间随机 (L=1000)",
            sample_random_pauli_hamiltonian(num_qubits, num_terms=1000, seed=base_seed),
        ),
        (
            "local_12body",
            "随机 1+2-body (L=100)",
            sample_random_1_2_body(num_qubits, num_terms=100, seed=base_seed),
        ),
    ]

    # 合并全部待测 Pauli 串（随机 Classical Shadow 一次采样同时评估全部 3 个实例）
    all_labels = sorted(set().union(*(h.paulis.to_labels() for _, _, h in scenarios)))
    all_paulis = [Pauli(lbl) for lbl in all_labels]
    mem_benchmarks = [
        estimate_memory_comparison(10, nu, len(all_paulis), batch_size=2000)
        for nu in (200, 2_000, 20_000, 200_000)
    ]
    all_codes = encode_paulis(all_paulis)
    all_exact = np.array(
        [float(np.real(sv.expectation_value(p))) for p in all_paulis], dtype=np.float64
    )
    label_to_idx = {lbl: i for i, lbl in enumerate(all_labels)}

    scenario_slices = {}
    for name, label, h in scenarios:
        ids = np.array([label_to_idx[lbl] for lbl in h.paulis.to_labels()], dtype=np.int64)
        scenario_slices[name] = {
            "label": label,
            "num_terms": len(h),
            "ids": ids,
            "exact_terms": all_exact[ids],
            "exact_total": float(all_exact[ids].sum()),
        }

    # 3. 随机 Classical Shadow：pauli & haar，扫描 4 个 (N_U, N_M) 配比（N_U * N_M = 200,000）
    configs = [
        (200, 1000),
        (2_000, 100),
        (20_000, 10),
        (200_000, 1),
    ]
    max_workers = 1 if use_gpu else min(32, max(1, (os.cpu_count() or 4) * 2 // 3))
    print(
        f"[运行配置] backend={backend}, precision={args.precision}, "
        f"batch_size={batch_size}, workers={max_workers}, trials={num_trials}, "
        f"total_budget={total_budget}"
    )

    ensembles_to_run = ("pauli",) if only_pauli_merge else ("pauli", "haar")
    random_results: dict[str, dict[str, list[dict]]] = {
        name: {ens: [] for ens in ensembles_to_run} for name, _, _ in scenarios
    }

    if use_gpu:
        # 预热 GPU 内核（避免 NVRTC 编译时间计入首轮）
        for ens in ensembles_to_run:
            _ = run_random_shadow_trial(
                sv_data=sv_data,
                num_qubits=num_qubits,
                pauli_codes=all_codes,
                ensemble=ens,
                num_settings=100,
                shots_per_setting=1,
                seed=1,
                device="GPU",
                batch_size=100,
                precision=args.precision,
            )

        for ensemble in ensembles_to_run:
            ens_offset = 10_000 if ensemble == "pauli" else 20_000
            for cfg_idx, (num_u, num_m) in enumerate(configs):
                t0 = time.perf_counter()
                evs_all = np.empty((num_trials, len(all_paulis)), dtype=np.float64)
                for t in range(num_trials):
                    evs_all[t] = run_random_shadow_trial(
                        sv_data=sv_data,
                        num_qubits=num_qubits,
                        pauli_codes=all_codes,
                        ensemble=ensemble,
                        num_settings=num_u,
                        shots_per_setting=num_m,
                        seed=base_seed + ens_offset + cfg_idx * 1000 + t,
                        device="GPU",
                        batch_size=batch_size,
                        precision=args.precision,
                    )
                dt = time.perf_counter() - t0
                print(
                    f"[{ensemble:5s} N_U={num_u:6d} x N_M={num_m:4d}] "
                    f"{num_trials} trials done in {dt:.1f}s ({backend}/{args.precision})"
                )

                for name, _, _ in scenarios:
                    sc = scenario_slices[name]
                    sub_evs = evs_all[:, sc["ids"]]
                    stats = _summarize_trials(sub_evs, sc["exact_terms"], sc["exact_total"])
                    random_results[name][ensemble].append(
                        {
                            "num_settings": num_u,
                            "shots_per_setting": num_m,
                            "actual_total_shots": num_u * num_m,
                            "runtime_sec_all_trials": round(dt, 2),
                            **stats,
                        }
                    )
                    print(
                        f"    {name:12s}: term_rmse={stats['mean_term_rmse']:.5f}, "
                        f"total_rmse={stats['total_rmse']:.4f}"
                    )
    else:
        with ProcessPoolExecutor(
            max_workers=max_workers,
            initializer=_init_worker,
            initargs=(sv_data, all_codes, args.precision, batch_size),
        ) as pool:
            for ensemble in ensembles_to_run:
                ens_offset = 10_000 if ensemble == "pauli" else 20_000
                for cfg_idx, (num_u, num_m) in enumerate(configs):
                    t0 = time.perf_counter()
                    tasks = [
                        (
                            ensemble,
                            num_u,
                            num_m,
                            t,
                            base_seed + ens_offset + cfg_idx * 1000 + t,
                        )
                        for t in range(num_trials)
                    ]
                    evs_all = np.empty((num_trials, len(all_paulis)), dtype=np.float64)
                    for t_idx, est in pool.map(_worker_random_trial, tasks):
                        evs_all[t_idx] = est
                    dt = time.perf_counter() - t0
                    print(f"[{ensemble:5s} N_U={num_u:6d} x N_M={num_m:4d}] {num_trials} trials done in {dt:.1f}s")

                    for name, _, _ in scenarios:
                        sc = scenario_slices[name]
                        sub_evs = evs_all[:, sc["ids"]]
                        stats = _summarize_trials(sub_evs, sc["exact_terms"], sc["exact_total"])
                        random_results[name][ensemble].append(
                            {
                                "num_settings": num_u,
                                "shots_per_setting": num_m,
                                "actual_total_shots": num_u * num_m,
                                "runtime_sec_all_trials": round(dt, 2),
                                **stats,
                            }
                        )
                        print(
                            f"    {name:12s}: term_rmse={stats['mean_term_rmse']:.5f}, "
                            f"total_rmse={stats['total_rmse']:.4f}"
                        )

    out_path = ROOT / "data" / "exp_shadow_results.json"
    if only_pauli_merge and out_path.exists():
        existing = json.loads(out_path.read_text(encoding="utf-8"))
        for sc_entry in existing["scenarios"]:
            sc_entry["random_pauli"] = random_results[sc_entry["name"]]["pauli"]
        out_path.write_text(json.dumps(existing, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n已将 random_pauli 增量合并写入 {out_path}（耗时 {time.perf_counter() - t_start:.1f}s）")
        return

    # 4. 去随机化 Pauli 测量（HKP 2021 确定性 0-CNOT）：确保 100% 覆盖以保证严格无偏
    derand_specs = {
        "local_12body": [
            {"tag": "steps100_eta0.9", "steps": 100, "eta": 0.9},
            {"tag": "steps200_eta0.9", "steps": 200, "eta": 0.9},
            {"tag": "steps500_eta0.9", "steps": 500, "eta": 0.9},
        ],
        "random_500": [
            {"tag": "steps1000_eta4.0", "steps": 1000, "eta": 4.0},
        ],
        "random_1000": [
            {"tag": "steps1000_eta8.0", "steps": 1000, "eta": 8.0},
        ],
    }

    derand_results: dict[str, list[dict]] = {name: [] for name, _, _ in scenarios}
    for name, _, h in scenarios:
        sc = scenario_slices[name]
        p_list = [Pauli(lbl) for lbl in h.paulis.to_labels()]
        c_h = encode_paulis(p_list)
        for spec_idx, spec in enumerate(derand_specs[name]):
            t0 = time.perf_counter()
            ub, bw = derandomize_pauli_bases(c_h, spec["steps"], eta=spec["eta"])
            evs_tr, meta = run_derandomized_trials(
                sv_data=sv_data,
                num_qubits=num_qubits,
                pauli_codes=c_h,
                unique_bases=ub,
                base_weights=bw,
                total_budget=total_budget,
                num_trials=num_trials,
                seed=base_seed + 30_000 + spec_idx * 100,
            )
            dt = time.perf_counter() - t0
            nl_err = float(np.max(np.abs(meta["exact_check"] - sc["exact_terms"])))
            stats = _summarize_trials(evs_tr, sc["exact_terms"], sc["exact_total"])
            entry = {
                "tag": spec["tag"],
                "steps": spec["steps"],
                "eta": spec["eta"],
                "num_unique_bases": meta["num_unique_bases"],
                "actual_total_shots": meta["actual_total_shots"],
                "covered_terms": meta["covered_terms"],
                "uncovered_terms": meta["uncovered_terms"],
                "mean_cover_groups": meta["mean_cover_groups"],
                "mean_effective_shots": meta["mean_effective_shots"],
                "min_effective_shots": meta["min_effective_shots"],
                "noiseless_max_term_err": nl_err,
                "runtime_sec": round(dt, 2),
                **stats,
            }
            derand_results[name].append(entry)
            print(
                f"[derand {name:12s} {spec['tag']}] uniq={meta['num_unique_bases']:4d}, "
                f"cov={meta['covered_terms']}/{len(p_list)}, nl={nl_err:.2e}, "
                f"term_rmse={stats['mean_term_rmse']:.5f}, total_rmse={stats['total_rmse']:.4f} ({dt:.2f}s)"
            )

    # 5. 保存统一 JSON 结果
    out_data = {
        "meta": {
            "num_qubits": num_qubits,
            "total_budget_target": total_budget,
            "num_trials": num_trials,
            "seed": base_seed,
            "backend": backend,
            "precision": args.precision,
            "batch_size": batch_size,
            "total_elapsed_sec": round(time.perf_counter() - t_start, 2),
            "dense_vs_factorized_4q_check": equiv_check,
            "memory_comparison_10q": mem_benchmarks,
        },
        "scenarios": [
            {
                "name": name,
                "label": scenario_slices[name]["label"],
                "num_terms": scenario_slices[name]["num_terms"],
                "exact_total": scenario_slices[name]["exact_total"],
                "random_pauli": random_results[name]["pauli"],
                "random_haar": random_results[name]["haar"],
                "derandomized": derand_results[name],
            }
            for name, _, _ in scenarios
        ],
    }

    out_path = ROOT / "data" / "exp_shadow_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out_data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n结果已写入 {out_path}（总耗时 {out_data['meta']['total_elapsed_sec']:.1f}s）")


if __name__ == "__main__":
    main()
