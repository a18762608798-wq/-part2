"""NVIDIA RTX PRO 4000 Blackwell 双精度 (FP64) vs 单精度 (FP32) 速度与精度基准测试。

全部计算直接委托 qmeas（无代码重写），覆盖：
1. 纯态矢批处理旋转内核 (batched_rotate_probs): n=10, 12, 14, 16 下 CPU FP64 / GPU FP64 / GPU FP32 耗时与 Born 概率误差；
2. 10 比特端到端经典影子 (run_random_shadow_trial, N_U=200,000, N_M=1, L=1,600):
   CPU FP64 / GPU FP64 / GPU Mixed(FP32演化+FP64后处理) / GPU FP32 耗时对比；
3. 精度深度诊断：
   - 相同随机数下，FP32 Born 概率舍入导致的比特串翻转率；
   - 固定相同比特串下，纯后处理 FP32 vs FP64 在低权重 (1+2-body, 3^2) 与高权重 (w=7..10, 3^10) 及极限权重 (n=14, w=14, 3^14) 下的舍入误差；
   - 多轮 (T=30) 统计 RMSE 对比（验证 FP32/Mixed 是否引入可观测统计偏差）。
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import numpy as np
from qiskit.quantum_info import Pauli, Statevector

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from qmeas.random import (  # noqa: E402
    batched_rotate_probs,
    encode_paulis,
    evaluate_haar_shadow_batch,
    evaluate_pauli_shadow_batch,
    run_random_shadow_trial,
    sample_bitstrings,
    u_from_angles,
)
from qmeas.random.ensemble import create_parameter_generator  # noqa: E402
from src.models import (  # noqa: E402
    build_brickwall_state,
    sample_random_1_2_body,
    sample_random_pauli_hamiltonian,
)


def _sync_gpu() -> None:
    import cupy as cp

    cp.cuda.Stream.null.synchronize()


def _bench_rotate_kernel() -> list[dict]:
    import cupy as cp

    print("\n=== 1. 纯态矢旋转内核 batched_rotate_probs (CPU FP64 vs GPU FP64 vs GPU FP32) ===")
    configs = [
        (10, 20_000),
        (12, 8_000),
        (14, 2_000),
        (16, 512),
    ]
    rows: list[dict] = []
    for n, bsz in configs:
        qc = build_brickwall_state(n)
        sv = Statevector.from_instruction(qc).data
        rng = np.random.default_rng(2026 + n)
        th = rng.uniform(0.0, np.pi, (bsz, n))
        ph = rng.uniform(0.0, 2.0 * np.pi, (bsz, n))
        u64 = u_from_angles(th, ph, precision="double")
        u32 = u_from_angles(th, ph, precision="single")

        # Warmup GPU kernels
        _ = batched_rotate_probs(sv, u64[:16], device="GPU", precision="double")
        _ = batched_rotate_probs(sv, u32[:16], device="GPU", precision="single")
        _sync_gpu()

        # CPU FP64 (scale down batch for large n to keep runtime quick)
        cpu_bsz = min(bsz, 2000 if n <= 12 else (512 if n == 14 else 128))
        t0 = time.perf_counter()
        p_cpu64 = batched_rotate_probs(sv, u64[:cpu_bsz], device="CPU", precision="double")
        t_cpu64 = (time.perf_counter() - t0) * (bsz / cpu_bsz)

        # GPU FP64 (average over 3 repeats)
        _sync_gpu()
        t0 = time.perf_counter()
        for _ in range(3):
            p_gpu64 = batched_rotate_probs(sv, u64, device="GPU", precision="double")
            _sync_gpu()
        t_gpu64 = (time.perf_counter() - t0) / 3.0

        # GPU FP32 (average over 3 repeats)
        _sync_gpu()
        t0 = time.perf_counter()
        for _ in range(3):
            p_gpu32 = batched_rotate_probs(sv, u32, device="GPU", precision="single")
            _sync_gpu()
        t_gpu32 = (time.perf_counter() - t0) / 3.0

        # Accuracy comparison on full batch (GPU FP64 vs GPU FP32) and CPU vs GPU FP64
        max_cpu_gpu64 = float(np.max(np.abs(p_cpu64 - p_gpu64[:cpu_bsz])))
        diff32 = np.abs(p_gpu64 - p_gpu32.astype(np.float64))
        max_prob_err = float(np.max(diff32))
        mean_tvd = float(0.5 * np.mean(np.sum(diff32, axis=1)))
        max_tvd = float(0.5 * np.max(np.sum(diff32, axis=1)))

        row = {
            "n": n,
            "batch_size": bsz,
            "t_cpu64_ms": round(t_cpu64 * 1e3, 2),
            "t_gpu64_ms": round(t_gpu64 * 1e3, 2),
            "t_gpu32_ms": round(t_gpu32 * 1e3, 2),
            "speedup_gpu64_vs_cpu": round(t_cpu64 / t_gpu64, 2),
            "speedup_gpu32_vs_cpu": round(t_cpu64 / t_gpu32, 2),
            "speedup_fp32_vs_fp64": round(t_gpu64 / t_gpu32, 2),
            "max_diff_cpu_gpu64": max_cpu_gpu64,
            "max_prob_err_fp32": max_prob_err,
            "mean_tvd_fp32": mean_tvd,
            "max_tvd_fp32": max_tvd,
        }
        rows.append(row)
        print(
            f"  n={n:2d} (B={bsz:5d}): CPU64={row['t_cpu64_ms']:8.2f} ms | "
            f"GPU64={row['t_gpu64_ms']:6.2f} ms ({row['speedup_gpu64_vs_cpu']:5.1f}x) | "
            f"GPU32={row['t_gpu32_ms']:6.2f} ms ({row['speedup_gpu32_vs_cpu']:5.1f}x, "
            f"FP32/FP64={row['speedup_fp32_vs_fp64']:4.2f}x) | "
            f"max|Δp|={max_prob_err:.2e}, meanTVD={mean_tvd:.2e}"
        )
        cp.get_default_memory_pool().free_all_blocks()
    return rows


def _bench_end_to_end_10q() -> dict:
    print("\n=== 2. 10 比特端到端 Classical Shadow (N_U=200,000, N_M=1, L=1,600 联合评估) ===")
    n = 10
    num_settings = 200_000
    qc = build_brickwall_state(n)
    sv = Statevector.from_instruction(qc)
    sv_data = sv.data

    h_500 = sample_random_pauli_hamiltonian(n, 500, seed=2026)
    h_1000 = sample_random_pauli_hamiltonian(n, 1000, seed=2027)
    h_local = sample_random_1_2_body(n, 100, seed=2026)
    scenarios = [
        ("random_500", h_500),
        ("random_1000", h_1000),
        ("local_12body", h_local),
    ]

    all_paulis: list[Pauli] = []
    slices: dict[str, tuple[int, int, np.ndarray, float]] = {}
    offset = 0
    for name, h in scenarios:
        p_list = [Pauli(lbl) for lbl in h.paulis.to_labels()]
        exact_terms = np.array([float(np.real(sv.expectation_value(p))) for p in p_list])
        slices[name] = (offset, offset + len(p_list), exact_terms, float(exact_terms.sum()))
        all_paulis.extend(p_list)
        offset += len(p_list)

    all_codes = encode_paulis(all_paulis)
    weights = np.sum(all_codes != 0, axis=1)

    # Warmup GPU
    for ens in ("pauli", "haar"):
        for prec in ("double", "single"):
            _ = run_random_shadow_trial(
                sv_data, n, all_codes, ens, 1000, 1, 1,
                device="GPU", batch_size=1000, precision=prec,
            )
    _sync_gpu()

    speed_report: dict[str, dict] = {}
    single_trial_est: dict[str, dict[str, np.ndarray]] = {"pauli": {}, "haar": {}}

    for ens in ("pauli", "haar"):
        print(f"\n  --- Ensemble: {ens} ---")
        speed_report[ens] = {}

        # 1-core CPU FP64 (1 trial)
        t0 = time.perf_counter()
        est_cpu64 = run_random_shadow_trial(
            sv_data, n, all_codes, ens, num_settings, 1, 2026,
            device="CPU", batch_size=2000, precision="double",
        )
        t_cpu64 = time.perf_counter() - t0
        speed_report[ens]["cpu_1core_fp64_sec"] = round(t_cpu64, 3)
        single_trial_est[ens]["cpu64"] = est_cpu64
        print(f"    CPU 1-core FP64 (B=2000) : {t_cpu64:6.3f} s / trial")

        for mode_name, sim_p, post_p, bsz in [
            ("gpu_fp64", "double", "double", 20_000),
            ("gpu_mixed_fp32_fp64", "single", "double", 20_000),
            ("gpu_fp32", "single", "single", 20_000),
        ]:
            _sync_gpu()
            t0 = time.perf_counter()
            est = run_random_shadow_trial(
                sv_data, n, all_codes, ens, num_settings, 1, 2026,
                device="GPU", batch_size=bsz, precision=sim_p, postprocess_precision=post_p,
            )
            _sync_gpu()
            dt = time.perf_counter() - t0
            speed_report[ens][f"{mode_name}_sec"] = round(dt, 4)
            single_trial_est[ens][mode_name] = est
            ref_est = single_trial_est[ens]["gpu_fp64"]
            diff_vs_gpu64 = float(np.max(np.abs(est - ref_est)))
            print(
                f"    {mode_name:22s} (B={bsz}): {dt:6.4f} s / trial "
                f"(vs CPU1c={t_cpu64/dt:5.1f}x) | max|Δ vs GPU64(同B)|={diff_vs_gpu64:.3e}"
            )

    # 3. 诊断误差来源：比特串翻转率 + 固定样本下的纯后处理 FP32 vs FP64 舍入误差
    print("\n=== 3. 误差来源拆解（相同随机种子下的 Born 采样翻转 vs 3^w 后处理累加舍入） ===")
    diag_report: dict[str, dict] = {}
    bit_shifts = np.arange(n, dtype=np.uint32)
    pauli_masks = np.sum(((all_codes != 0).astype(np.uint32)) << bit_shifts[None, :], axis=1)
    pauli_weights = weights.astype(np.int32)

    for ens in ("pauli", "haar"):
        gen = create_parameter_generator(ens, seed=2026)
        rng_u = np.random.default_rng(2026 + 999_983)
        bsz = 20_000
        flips = 0
        total_draws = 0
        contrib64 = np.zeros(len(all_paulis), dtype=np.float64)
        contrib32 = np.zeros(len(all_paulis), dtype=np.float32)

        for _ in range(num_settings // bsz):
            th_nb, ph_nb = gen.angle_sampler(n, bsz, gen.rng)
            theta, phi = th_nb.T, ph_nb.T
            u_rand = rng_u.random((bsz, 1))

            p64 = batched_rotate_probs(sv_data, u_from_angles(theta, phi, precision="double"), device="GPU", precision="double")
            p32 = batched_rotate_probs(sv_data, u_from_angles(theta, phi, precision="single"), device="GPU", precision="single")

            cdf64 = np.cumsum(p64, axis=1); cdf64[:, -1] = 1.0
            cdf32 = np.cumsum(p32, axis=1); cdf32[:, -1] = np.float32(1.0)
            s64 = np.array([np.searchsorted(cdf64[i], u_rand[i], side="right")[0] for i in range(bsz)], dtype=np.uint32)[:, None]
            s32 = np.array([np.searchsorted(cdf32[i], np.float32(u_rand[i, 0]), side="right") for i in range(bsz)], dtype=np.uint32)[:, None]
            flips += int(np.sum(s64 != s32))
            total_draws += bsz

            # 固定相同比特串 s64，纯测后处理 FP64 vs FP32 舍入误差
            if ens == "pauli":
                bc = np.full((bsz, n), 3, dtype=np.uint8)
                is_xy = theta > 0.5
                is_y = is_xy & (phi > 0.5)
                bc[is_xy & (~is_y)] = 1
                bc[is_y] = 2
                contrib64 += evaluate_pauli_shadow_batch(bc, s64, all_codes, pauli_masks, pauli_weights, precision="double")
                contrib32 += evaluate_pauli_shadow_batch(bc, s64, all_codes, pauli_masks, pauli_weights, precision="single")
            else:
                contrib64 += evaluate_haar_shadow_batch(theta, phi, s64, all_codes, precision="double")
                contrib32 += evaluate_haar_shadow_batch(theta, phi, s64, all_codes, precision="single")

        ev64 = contrib64 / num_settings
        ev32 = (contrib32 / np.float32(num_settings)).astype(np.float64)
        post_diff = np.abs(ev64 - ev32)

        by_sc = {}
        for name, (s_i, e_i, _, _) in slices.items():
            by_sc[name] = {
                "post_max_abs_err": float(np.max(post_diff[s_i:e_i])),
                "post_mean_abs_err": float(np.mean(post_diff[s_i:e_i])),
                "post_total_abs_err": float(abs(ev64[s_i:e_i].sum() - ev32[s_i:e_i].sum())),
            }
        # Weight-10 specific check
        w10_mask = weights == 10
        w10_max = float(np.max(post_diff[w10_mask])) if np.any(w10_mask) else 0.0
        diag_report[ens] = {
            "bitstring_flips": flips,
            "total_draws": total_draws,
            "flip_rate": flips / total_draws,
            "w10_count": int(np.sum(w10_mask)),
            "w10_post_max_abs_err": w10_max,
            "by_scenario": by_sc,
        }
        print(
            f"  [{ens:5s}] bitstring flips: {flips}/{total_draws} ({100*flips/total_draws:.5f}%) | "
            f"pure-postproc FP32 err: local max={by_sc['local_12body']['post_max_abs_err']:.2e}, "
            f"rand1000 max={by_sc['random_1000']['post_max_abs_err']:.2e}, "
            f"w=10 max={w10_max:.2e}"
        )

    # 4. 多轮统计 RMSE (T=30 trials on GPU): FP64 vs Mixed vs FP32
    num_trials = 30
    print(f"\n=== 4. 多轮统计 RMSE 对比 (T={num_trials}, N_U=200,000, GPU) ===")
    stat_report: dict[str, dict] = {}
    for ens in ("pauli", "haar"):
        stat_report[ens] = {}
        for mode_name, sim_p, post_p in [
            ("gpu_fp64", "double", "double"),
            ("gpu_mixed_fp32_fp64", "single", "double"),
            ("gpu_fp32", "single", "single"),
        ]:
            _sync_gpu()
            t0 = time.perf_counter()
            trials = np.zeros((num_trials, len(all_paulis)), dtype=np.float64)
            for t in range(num_trials):
                trials[t] = run_random_shadow_trial(
                    sv_data, n, all_codes, ens, num_settings, 1, 2026 + t * 1000,
                    device="GPU", batch_size=20_000, precision=sim_p, postprocess_precision=post_p,
                )
            _sync_gpu()
            dt = time.perf_counter() - t0
            sc_stats = {}
            for name, (s_i, e_i, exact_terms, exact_total) in slices.items():
                sub = trials[:, s_i:e_i]
                term_rmse = float(np.mean(np.sqrt(np.mean((sub - exact_terms[None, :]) ** 2, axis=0))))
                tot_est = sub.sum(axis=1)
                tot_rmse = float(np.sqrt(np.mean((tot_est - exact_total) ** 2)))
                sc_stats[name] = {
                    "mean_term_rmse": round(term_rmse, 6),
                    "total_rmse": round(tot_rmse, 4),
                }
            stat_report[ens][mode_name] = {
                "total_sec_30trials": round(dt, 3),
                "sec_per_trial": round(dt / num_trials, 4),
                "scenarios": sc_stats,
            }
            print(
                f"  [{ens:5s} {mode_name:20s}] 30 trials = {dt:5.2f}s ({dt/num_trials:.3f}s/tr) | "
                f"local term/tot={sc_stats['local_12body']['mean_term_rmse']:.5f}/{sc_stats['local_12body']['total_rmse']:.4f} | "
                f"rand1000 term/tot={sc_stats['random_1000']['mean_term_rmse']:.4f}/{sc_stats['random_1000']['total_rmse']:.2f}"
            )

    # 5. 极限权重应力测试: n=14, w=14 (3^14 = 4,782,969) 纯后处理 FP32 vs FP64
    print("\n=== 5. 极限高权重应力测试 (n=14, w=14, 3^14 = 4.78e6, N_U=50,000 Haar) ===")
    n14 = 14
    qc14 = build_brickwall_state(n14)
    sv14 = Statevector.from_instruction(qc14).data
    p14 = [Pauli("X" * n14), Pauli("Y" * n14), Pauli("Z" * n14), Pauli("XY" * (n14 // 2))]
    c14 = encode_paulis(p14)
    est14_64 = run_random_shadow_trial(sv14, n14, c14, "haar", 50_000, 1, 99, device="GPU", batch_size=2000, precision="double")
    est14_mix = run_random_shadow_trial(sv14, n14, c14, "haar", 50_000, 1, 99, device="GPU", batch_size=2000, precision="single", postprocess_precision="double")
    est14_32 = run_random_shadow_trial(sv14, n14, c14, "haar", 50_000, 1, 99, device="GPU", batch_size=2000, precision="single", postprocess_precision="single")
    stress_14q = {
        "fp64": est14_64.tolist(),
        "mixed_max_diff_vs_fp64": float(np.max(np.abs(est14_mix - est14_64))),
        "fp32_max_diff_vs_fp64": float(np.max(np.abs(est14_32 - est14_64))),
        "fp64_abs_scale": float(np.max(np.abs(est14_64))),
    }
    print(
        f"  w=14 (scale ~ {stress_14q['fp64_abs_scale']:.1f}): "
        f"mixed vs fp64 max_diff={stress_14q['mixed_max_diff_vs_fp64']:.3e} | "
        f"pure fp32 vs fp64 max_diff={stress_14q['fp32_max_diff_vs_fp64']:.3e}"
    )

    return {
        "speed_single_trial": speed_report,
        "error_decomposition": diag_report,
        "multi_trial_rmse": stat_report,
        "stress_14q_w14": stress_14q,
    }


def main() -> None:
    import cupy as cp

    props = cp.cuda.runtime.getDeviceProperties(0)
    gpu_name = props["name"].decode()
    print(f"GPU: {gpu_name} | VRAM: {props['totalGlobalMem'] / (1024**3):.2f} GiB | CuPy {cp.__version__}")

    rot = _bench_rotate_kernel()
    e2e = _bench_end_to_end_10q()

    out = {
        "gpu_name": gpu_name,
        "vram_gib": round(props["totalGlobalMem"] / (1024**3), 2),
        "cupy_version": cp.__version__,
        "rotate_kernel": rot,
        **e2e,
    }
    out_path = ROOT / "data" / "bench_gpu_precision.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n完整基准数据已写入 {out_path}")


if __name__ == "__main__":
    main()
